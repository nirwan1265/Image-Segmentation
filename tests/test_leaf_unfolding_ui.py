"""Native automatic/explicit crease review and portable transformed exports."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import test_workspace_ui as fixtures
from test_leaf_unfolding import parts
from gui_app import SegResult
import mask_exports
import batch_resume
import phenotype_measurements as traits
from batch_phenotypes import measure_image


class UnfoldingUITests(unittest.TestCase):
    setUpClass=classmethod(fixtures.WorkspaceTests.setUpClass.__func__)
    tearDownClass=classmethod(fixtures.WorkspaceTests.tearDownClass.__func__)
    tearDown=fixtures.WorkspaceTests.tearDown

    def setUp(self):
        fixtures.WorkspaceTests.setUp(self)
        self.static,self.flap,self.rgb=parts()
        app=self.app;app._cancel_leaf_unfolding()
        app.img_path='/synthetic/folded.png';app.img=app.img_orig=self.rgb.copy()
        records=[dict(segmentation=m.copy(),area=int(m.sum()),bbox=list(cv2.boundingRect(m.astype(np.uint8))))
                 for m in (self.static,self.flap)]
        app.sr=SegResult(records,self.rgb.copy(),self.rgb.copy(),False)
        app._rebuild_mask_list();app.lb.selection_set(0,1)
        app.workspace.pages.select(3);app.show_image(app.img);self.root.update()

    def preview(self):
        self.app._preview_leaf_unfolding();self.root.update()
        return self.app._unfold_pending

    def world_click(self,point):
        y1,y2,x1,x2=self.app._unfold_crop_bounds;canvas=self.app._unfold_orig_canvas;s=canvas._scale
        x=(canvas.winfo_width()-(x2-x1)*s)/2+(point[0]-x1)*s
        y=(canvas.winfo_height()-(y2-y1)*s)/2+(point[1]-y1)*s
        self.app._unfold_crease_click(SimpleNamespace(x=x,y=y))

    def test_automatic_preview_chooses_supported_flap_and_draws_visible_crease(self):
        pending=self.preview()
        self.assertEqual(pending['fold_idx'],1);self.assertFalse(pending['warnings'])
        self.assertEqual(str(self.app._unfold_update_btn.cget('state')),'normal')
        self.assertTrue(self.app._unfold_orig_canvas.find_withtag('crease-guide'))
        self.assertTrue(np.all(pending['result'][self.static]))

    def test_uncertain_disjoint_parts_cannot_silently_apply(self):
        self.app.sr.masks[0]['segmentation']&=~self.flap
        pending=self.preview();self.assertTrue(pending['warnings'])
        self.assertEqual(str(self.app._unfold_update_btn.cget('state')),'disabled')
        self.app._apply_leaf_unfolding();self.assertEqual(len(self.app.sr.masks),2)
        self.app._unfold_allow_warning.set(True);self.app._unfold_update_preview()
        self.assertEqual(str(self.app._unfold_update_btn.cget('state')),'normal')

    def test_manual_two_click_crease_uses_source_coordinates_after_zoom(self):
        self.preview();self.app._unfold_zoom_by(1.25);self.app._unfold_draw_crease()
        self.world_click((99.5,40));self.world_click((99.5,120))
        self.assertFalse(self.app._unfold_draw_mode)
        self.assertEqual(self.app._unfold_pending['crease']['method'],'manual_two_points')
        self.assertAlmostEqual(self.app._unfold_pending['crease']['pivot'][0],99.5,places=6)

    def test_clicks_outside_image_and_too_close_points_do_not_create_a_crease(self):
        self.preview();self.app._unfold_draw_crease()
        self.app._unfold_crease_click(SimpleNamespace(x=-100,y=-100))
        self.assertEqual(self.app._unfold_points,[])
        self.world_click((99,80));self.world_click((99,80))
        self.assertTrue(self.app._unfold_draw_mode);self.assertIsNone(self.app._unfold_manual)
        self.app._unfold_cancel_draw();self.assertFalse(self.app._unfold_draw_mode)

    def test_drag_and_zoom_reuse_the_cached_crease(self):
        self.preview()
        with patch('leaf_unfolding.estimate_crease',side_effect=AssertionError('Crease refit on drag')):
            self.app._unfold_offset=[2,3];self.app._unfold_update_preview();self.app._unfold_zoom_fit()

    def test_clipped_result_has_warning_and_no_border_stripe(self):
        self.preview();self.app._unfold_offset=[400,0];self.app._unfold_update_preview()
        pending=self.app._unfold_pending
        self.assertTrue(pending['warnings']);self.assertFalse(pending['mirrored_mask'].any())
        self.assertEqual(str(self.app._unfold_update_btn.cget('state')),'disabled')

    def test_apply_keeps_originals_by_choice_supports_undo_and_marks_estimated(self):
        before=copy.deepcopy(self.app.sr.masks);self.preview()
        with patch('gui_app.messagebox.askyesno',return_value=False):self.app._apply_leaf_unfolding()
        self.assertEqual(len(self.app.sr.masks),3)
        result=self.app.sr.masks[-1]
        self.assertEqual(result['meta']['geometry_source'],'estimated_or_completed')
        self.assertEqual(result['meta']['unfolding']['flap_source_index'],1)
        np.testing.assert_array_equal(self.app.sr.img_color,self.rgb)
        self.app.undo();self.assertEqual(len(self.app.sr.masks),2)
        for current,original in zip(self.app.sr.masks,before):np.testing.assert_array_equal(current['segmentation'],original['segmentation'])

    def test_apply_can_replace_original_parts_in_one_undoable_step(self):
        self.preview()
        with patch('gui_app.messagebox.askyesno',return_value=True):self.app._apply_leaf_unfolding()
        self.assertEqual(len(self.app.sr.masks),1);self.app.undo();self.assertEqual(len(self.app.sr.masks),2)

    def test_stale_image_or_masks_cannot_be_overwritten(self):
        self.preview();self.app.sr.masks[0]['segmentation'][1,1]=True
        self.app._apply_leaf_unfolding();self.assertEqual(len(self.app.sr.masks),2)
        self.assertEqual(self.app._undo_stack,[])
        self.app.sr=copy.deepcopy(self.app.sr);self.app._apply_leaf_unfolding()
        self.assertEqual(len(self.app.sr.masks),2)

    def test_distant_parts_need_a_drawn_crease_not_a_silent_pca_guess(self):
        mask=self.app.sr.masks[1]['segmentation'];mask[:]=False;mask[5:20,170:190]=True
        self.preview();self.assertIsNone(self.app._unfold_pending)
        self.assertEqual(str(self.app._unfold_update_btn.cget('state')),'disabled')

    def test_export_uses_mirrored_texture_and_roundtrips_json_and_csv(self):
        pending=self.preview();expected=pending['result_img'].copy();expected_mask=pending['result'].copy()
        with patch('gui_app.messagebox.askyesno',return_value=True):self.app._apply_leaf_unfolding()
        with tempfile.TemporaryDirectory() as directory:
            dest,bundle,rows=mask_exports.write_package(directory,self.app.img_path,self.app.sr,
                phenotype_rows=measure_image(self.app.sr,self.app.img_path,None),annotation_labels=True)
            record=self.app.sr.masks[0];row=rows[0];x,y,w,h=row['crop_bbox']
            rgba=np.array(Image.open(row['crop_png']));selected=expected_mask[y:y+h,x:x+w]
            np.testing.assert_array_equal(rgba[...,:3][selected],expected[y:y+h,x:x+w][selected])
            self.assertTrue(Path(row['unfolded_image_png']).is_file())
            reloaded=self.app._load_bundle_as_segresult(bundle)
            np.testing.assert_array_equal(reloaded.masks[0]['meta']['unfolded_image'],record['meta']['unfolded_image'])
            self.assertIn('unfolding',reloaded.masks[0]['meta'])
            _,_,csv_masks,_=self.app._load_masks_from_csv(dest/'mask_manifest.csv')
            np.testing.assert_array_equal(csv_masks[0]['meta']['unfolded_image'],record['meta']['unfolded_image'])
            measured=traits.measure_record(self.app.sr.img_color,record,0)
            self.assertEqual(measured['geometry_source'],'estimated_or_completed')

    def test_missing_transformed_texture_is_a_core_resume_failure_not_silent_repair(self):
        self.preview()
        with patch('gui_app.messagebox.askyesno',return_value=True):self.app._apply_leaf_unfolding()
        with tempfile.TemporaryDirectory() as directory:
            dest,bundle,rows=mask_exports.write_package(directory,self.app.img_path,self.app.sr,
                phenotype_rows=measure_image(self.app.sr,self.app.img_path,None),annotation_labels=True,
                resume_proof=dict(source_image=self.app.img_path,source_sha256='source',inference_hash='model',export_hash='export'))
            data=json.loads(bundle.read_text())
            self.assertEqual(batch_resume.verify(bundle,data,'source','model','export'),'reused')
            Path(rows[0]['unfolded_image_png']).unlink()
            self.assertIsNone(batch_resume.verify(bundle,data,'source','model','export'))

    def test_preview_apply_are_pinned_on_a_smaller_window(self):
        self.root.geometry('1080x700');self.preview()
        for button in (self.app._unfold_preview_btn,self.app._unfold_update_btn):
            self.assertTrue(button.winfo_ismapped())
            self.assertLessEqual(button.winfo_rooty()+button.winfo_height(),self.root.winfo_rooty()+self.root.winfo_height())


if __name__=='__main__':unittest.main()
