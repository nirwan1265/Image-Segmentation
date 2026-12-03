"""New-backend UI/batch integration using three tiny synthetic images only."""

import csv
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock,patch

import test_workspace_ui as fixtures
import contrast_segmentation as backend
import batch_inference
from PIL import Image


class ContrastUITests(unittest.TestCase):
    setUpClass=classmethod(fixtures.WorkspaceTests.setUpClass.__func__)
    tearDownClass=classmethod(fixtures.WorkspaceTests.tearDownClass.__func__)
    tearDown=fixtures.WorkspaceTests.tearDown

    def setUp(self):
        fixtures.WorkspaceTests.setUp(self)
        self.app.contrast.apply_settings(self.app.contrast.DEFAULTS)
        self.app.model_type_var.set('contrast');self.app._on_model_type_change()
        gray=fixtures.np.full((90,120),245,fixtures.np.uint8)
        gray[10:65,20:23]=20;gray[25:50,80:85]=20
        self.rgb=fixtures.np.repeat(gray[:,:,None],3,axis=2)
        self.app.img=self.rgb.copy();self.app.img_orig=self.rgb.copy();self.app.img_path='/synthetic/contrast.png'
        self.app.sr=None;self.app.batch_images=[];self.app.chk_rotate.set(False);self.app.rot_angle.set(0)
        self.app.sam2_model=None;self.app.tipseg_model=None;self.app.yolo.model=None
        self.app.text_labels.enabled.set(False);self.app.text_labels.folder_enabled.set(False)
        self.root.update()

    def drain(self):
        deadline=time.monotonic()+5
        while self.app.contrast.busy and time.monotonic()<deadline:
            self.root.update();time.sleep(.01)
        self.root.update();self.assertFalse(self.app.contrast.busy)

    def test_modes_are_independent_and_controls_follow_selection(self):
        sam,custom,yolo=object(),object(),object()
        self.app.sam2_model=sam;self.app.tipseg_model=custom;self.app.yolo.model=yolo
        for mode in ('sam2','yolo','tip','contrast'):
            self.app.model_type_var.set(mode);self.app._on_model_type_change();self.root.update()
            self.assertEqual(bool(self.app.contrast.frame.winfo_manager()),mode=='contrast')
            self.assertEqual(bool(self.app._sam_parameters_frame.winfo_manager()),mode=='sam2')
            self.assertEqual(bool(self.app.yolo.parameters.winfo_manager()),mode=='yolo')
            self.assertIs(self.app.sam2_model,sam);self.assertIs(self.app.tipseg_model,custom);self.assertIs(self.app.yolo.model,yolo)

    def test_segment_needs_no_weights_and_bypasses_other_backends_and_adjustments(self):
        self.app.target_use_tipseg.set(True)
        with patch.object(self.app,'_segment_worker') as sam,patch.object(self.app,'_tipseg_worker') as custom,\
             patch.object(self.app.yolo,'segment') as yolo,patch.object(self.app,'_apply_enhance_pipeline') as enhance:
            self.app.segment();self.drain()
            sam.assert_not_called();custom.assert_not_called();yolo.assert_not_called();enhance.assert_not_called()
        self.assertEqual(len(self.app.sr.masks),1)
        self.assertEqual(self.app.sr.masks[0]['meta']['source'],'contrast')
        self.assertIn('no weights',self.app._weights_label.cget('text'))

    def test_settings_round_trip_and_background_presets(self):
        self.app.contrast.preset('light',50);self.app.contrast.min_area.set(12)
        self.app.s_contrast.set(1.3)
        saved=self.app._get_all_settings();json.dumps(saved)
        self.assertEqual(saved['contrast'],1.3)
        self.assertEqual(saved['contrast_segmentation']['threshold'],50)
        self.app.contrast.preset('dark',205);self.app._apply_settings(saved)
        self.assertEqual(self.app.model_type_var.get(),'contrast')
        self.assertEqual(self.app.contrast.options(),backend.ContrastOptions(50,'light',12,False))
        self.assertEqual(self.app.s_contrast.get(),1.3)
        self.assertIsNone(self.app.sam2_model);self.assertIsNone(self.app.yolo.model)

    def test_first_component_visible_pickable_and_individually_inspectable(self):
        self.app.contrast.split_components.set(True);self.app.segment();self.drain()
        self.assertEqual(len(self.app.sr.masks),2);self.app._pick_blacklist={0}
        self.assertNotIn('all-region',self.app.workspace.region_hint.cget('text'))
        self.assertFalse(self.app._pick_blocked(0));self.assertIn(0,self.app._mask_candidates_at(21,20))
        overlay=self.app._overlay_all_masks_colored(self.rgb)
        self.assertFalse(fixtures.np.array_equal(overlay[20,21],self.rgb[20,21]))
        self.app.lb.selection_set(0);self.app.on_select_mask()
        self.assertLess(self.app._img_for_preview.shape[0],self.rgb.shape[0])
        fields=self.app._mask_identity_fields(self.app.sr.masks[0]);self.assertEqual(fields['model_source'],'contrast')
        self.assertEqual(fields['confidence'],'');self.assertEqual(fields['model_weights'],'')

    def test_invalid_threshold_preserves_masks_and_does_not_start_worker(self):
        self.app.contrast.threshold.set(300)
        with patch('contrast_panel.threading.Thread') as thread,patch('contrast_panel.messagebox.showerror') as error:
            self.app.segment();thread.assert_not_called();error.assert_called_once()
        self.assertIsNone(self.app.sr)

    def test_changed_settings_discard_stale_result(self):
        self.app.segment();self.app.contrast.threshold.set(0);self.drain()
        self.assertIsNone(self.app.sr);self.assertIn('stale',self.app.contrast.status.get())

    def test_light_on_black_preset_selects_the_same_roots(self):
        self.app.img=(255-self.rgb).copy();self.app.contrast.preset('light',50)
        self.app.segment();self.drain()
        expected=self.rgb[:,:,0]<205
        fixtures.np.testing.assert_array_equal(self.app.sr.masks[0]['segmentation'],expected)

    def test_legacy_adjustment_settings_do_not_replace_backend_options(self):
        self.app._apply_settings(dict(contrast=1.4,segmentation_backend='contrast'))
        self.assertEqual(self.app.s_contrast.get(),1.4)
        self.assertEqual(self.app.contrast.options(),backend.ContrastOptions())

    def test_repeat_segmentation_can_be_undone(self):
        self.app.segment();self.drain();original=self.app.sr.masks[0]['segmentation'].copy()
        self.app.contrast.threshold.set(0);self.app.segment();self.drain()
        self.assertEqual(self.app.sr.masks,[])
        self.app.undo();fixtures.np.testing.assert_array_equal(self.app.sr.masks[0]['segmentation'],original)

    def test_frozen_batch_uses_original_image_and_weight_free_fingerprint(self):
        runner=batch_inference.capture(self.app)
        self.app.contrast.threshold.set(0)
        with patch.object(batch_inference.ModelIdentities,'fingerprint',side_effect=AssertionError('No weights should be inspected')):
            identity=runner.model_fingerprint(batch_inference.ModelIdentities())
        self.assertEqual(identity['primary']['kind'],'grayscale_threshold')
        masks,preview,rgb=runner.predict(self.rgb)
        self.assertEqual(len(masks),1);fixtures.np.testing.assert_array_equal(preview,self.rgb)
        fixtures.np.testing.assert_array_equal(rgb,self.rgb)

    def test_folder_runs_three_examples_and_resumes_without_new_thresholding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'in';source.mkdir();out=root/'out'
            paths=[]
            for i in range(3):
                p=source/f'roots_{i}.png';Image.fromarray(self.rgb).save(p);paths.append(str(p))
            self.app.batch_images=paths
            def wait_folder():
                deadline=time.monotonic()+10
                while self.app.folder_exports.run is not None and time.monotonic()<deadline:
                    self.root.update();time.sleep(.005)
                self.root.update();self.assertIsNone(self.app.folder_exports.run)
            with patch('folder_exports.filedialog.askdirectory',return_value=str(out)),\
                 patch('folder_exports.messagebox.askyesno',return_value=True),\
                 patch('contrast_segmentation.predict_masks',wraps=backend.predict_masks) as predict:
                self.app.segment_all_batch();wait_folder();self.assertEqual(predict.call_count,3)
                index=json.loads((out/'batch_results.json').read_text());self.assertEqual(index['n_images'],3)
                for item in index['images']:
                    bundle=json.loads((out/item['bundle']).read_text())
                    self.assertEqual(bundle['masks'][0]['meta']['source'],'contrast')
                    self.assertTrue((out/item['phenotypes_csv']).is_file());self.assertTrue((out/item['annotated_png']).is_file())
                predict.reset_mock();self.app.segment_all_batch();wait_folder();predict.assert_not_called()
                self.app.contrast.threshold.set(200)
                self.app.segment_all_batch();wait_folder();self.assertEqual(predict.call_count,3)


if __name__=='__main__':unittest.main()
