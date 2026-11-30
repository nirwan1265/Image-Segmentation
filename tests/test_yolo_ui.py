"""YOLO UI/routing regressions using mocked inference and temporary exports."""

from pathlib import Path
import csv
import importlib
import json
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import test_workspace_ui as fixtures

gui = importlib.import_module('gui_app')
panel = importlib.import_module('yolo_panel')


class YoloUITests(unittest.TestCase):
    setUpClass = classmethod(fixtures.WorkspaceTests.setUpClass.__func__)
    tearDownClass = classmethod(fixtures.WorkspaceTests.tearDownClass.__func__)
    tearDown = fixtures.WorkspaceTests.tearDown
    load_fixture = fixtures.WorkspaceTests.load_fixture

    def setUp(self):
        fixtures.WorkspaceTests.setUp(self)
        app = self.app
        app.yolo.model = None
        app.yolo.loaded_path = None
        app.yolo.path.set('')
        app.yolo.apply_settings(app.yolo.DEFAULTS)
        app.sam2_model = None
        app.tipseg_model = None
        app.batch_images = []
        app._batch_mask_cache.clear()
        app.model_type_var.set('sam2')
        app._on_model_type_change()
        self.root.update()

    def prepare_yolo(self):
        image, masks = self.load_fixture()
        for mask in masks:
            mask['meta'] = dict(source='yolo', class_id=0, class_name='leaf', confidence=.9, model='best.pt')
        app = self.app
        app.yolo.model = Mock(names={0: 'leaf'}, task='segment')
        app.yolo.loaded_path = '/synthetic/best.pt'
        app.yolo.path.set(app.yolo.loaded_path)
        app.model_type_var.set('yolo')
        app._on_model_type_change()
        self.root.update()
        return image, masks

    def drain_jobs(self):
        end = time.monotonic() + 6
        while self.app.yolo.busy and time.monotonic() < end:
            self.root.update()
            time.sleep(.01)
        self.root.update()
        self.assertFalse(self.app.yolo.busy, 'Background YOLO job did not finish')

    def test_mode_switch_preserves_other_loaded_models_and_settings(self):
        sam, custom, yolo = object(), object(), object()
        self.app.sam2_model, self.app.tipseg_model, self.app.yolo.model = sam, custom, yolo
        self.app.m_pred_iou_thresh.set(.91)
        self.app.yolo.vars['confidence'].set(.38)
        for mode in ('yolo', 'tip', 'sam2'):
            self.app.model_type_var.set(mode)
            self.app._on_model_type_change()
            self.root.update()
            self.assertIs(self.app.sam2_model, sam)
            self.assertIs(self.app.tipseg_model, custom)
            self.assertIs(self.app.yolo.model, yolo)
            self.assertEqual(self.app.target_use_tipseg.get(), mode == 'tip')
        self.assertEqual(self.app.m_pred_iou_thresh.get(), .91)
        self.assertEqual(self.app.yolo.vars['confidence'].get(), .38)

    def test_only_selected_backend_parameters_are_shown(self):
        for mode in ('yolo', 'sam2', 'tip'):
            self.app.model_type_var.set(mode)
            self.app._on_model_type_change()
            self.root.update()
            self.assertEqual(bool(self.app.yolo.parameters.winfo_manager()), mode == 'yolo')
            self.assertEqual(bool(self.app._sam_parameters_frame.winfo_manager()), mode == 'sam2')

    def test_settings_restore_never_imports_loads_or_downloads_yolo(self):
        self.prepare_yolo()
        self.app.yolo.vars['classes'].set('0')
        settings = self.app._get_all_settings()
        json.dumps(settings)
        with patch.object(panel.backend, 'require_ultralytics') as dependency, \
             patch.object(panel.backend, 'download_model') as download:
            self.app._apply_settings(settings)
            dependency.assert_not_called()
            download.assert_not_called()
        self.assertEqual(self.app.model_type_var.get(), 'yolo')
        self.assertEqual(self.app.yolo.vars['classes'].get(), '0')

    def test_yolo_routing_ignores_legacy_custom_checkbox(self):
        self.prepare_yolo()
        self.app.target_use_tipseg.set(True)
        with patch.object(self.app.yolo, 'segment') as segment, \
             patch.object(self.app, '_segment_worker') as sam:
            self.app.segment()
            segment.assert_called_once_with()
            sam.assert_not_called()

    def test_sam_selection_does_not_touch_yolo_runtime(self):
        image, masks = self.load_fixture()
        self.app.sam2_model = object()
        self.app.target_use_tipseg.set(True)  # stale setting must not override the selector
        self.app.model_type_var.set('sam2')
        with patch.object(self.app, '_show_busy'), \
             patch.object(gui.threading, 'Thread') as thread, \
             patch.object(panel.backend, 'require_ultralytics') as dependency:
            self.app.segment()
            self.assertEqual(thread.call_args.kwargs['target'], self.app._segment_worker)
            dependency.assert_not_called()

    def test_first_yolo_instance_is_visible_selectable_and_inspectable(self):
        image, masks = self.prepare_yolo()
        x, y, w, h = masks[0]['bbox']
        ys, xs = fixtures.np.where(masks[0]['segmentation'])
        point = (int(xs[len(xs) // 2]), int(ys[len(ys) // 2]))
        self.assertIn(0, self.app._mask_candidates_at(*point))
        self.assertFalse(self.app._pick_blocked(0))
        overlay = self.app._overlay_all_masks_colored(image)
        self.assertFalse(fixtures.np.array_equal(overlay[point[1], point[0]], image[point[1], point[0]]))
        self.app._picks = {0}
        self.app._sync_listbox_selection_from_picks()
        self.app.on_select_mask()
        self.app.workspace.refresh_regions()
        self.assertEqual(self.app.lb.curselection(), (0,))
        self.assertEqual(self.app._img_for_preview.shape[:2], (h, w))
        self.assertIn('leaf', self.app.workspace.region_details.cget('text'))
        self.assertIn('90.0%', self.app.workspace.region_details.cget('text'))

    def test_single_image_job_publishes_without_sam(self):
        image, masks = self.prepare_yolo()
        with patch.object(panel.backend, 'predict_instances', return_value=masks) as predict:
            self.app.segment()
            self.drain_jobs()
        self.assertIsNone(self.app.sam2_model)
        self.assertEqual(len(self.app.sr.masks), 2)
        self.assertEqual(self.app.sr.masks[0]['meta']['source'], 'yolo')
        self.assertIsNone(self.app._busy_win)
        fixtures.np.testing.assert_array_equal(predict.call_args.args[1], image)

    def test_failure_restores_controls_and_preserves_existing_masks(self):
        self.prepare_yolo()
        before = self.app.sr
        with patch.object(panel.backend, 'predict_instances', side_effect=RuntimeError('fixture error')):
            self.app.segment()
            self.drain_jobs()
        self.assertIs(self.app.sr, before)
        self.assertIsNone(self.app._busy_win)
        self.assertIn('fixture error', self.app.yolo.status.get())

    def test_explicit_download_sets_path_but_does_not_load(self):
        with patch.object(panel.backend, 'download_model', return_value=Path('/tmp/yolo11n-seg.pt')) as download, \
             patch.object(panel.backend, 'load_local_model') as load:
            self.app.yolo.download()
            self.drain_jobs()
            download.assert_called_once()
            load.assert_not_called()
        self.assertEqual(self.app.yolo.path.get(), '/tmp/yolo11n-seg.pt')

    def test_batch_caches_each_image_without_sam_and_exports_metadata(self):
        image, masks = self.prepare_yolo()
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name in ('leaf1.png', 'leaf2.png'):
                path = Path(folder) / name
                fixtures.Image.fromarray(image).save(path)
                paths.append(str(path))
            self.app.batch_images = paths
            self.app.img_path = paths[0]
            with patch.object(panel.backend, 'predict_instances', return_value=masks) as predict, \
                    patch.object(gui.filedialog, 'askdirectory', return_value=str(Path(folder)/'automatic')):
                self.app.segment_all_batch()
                self.drain_jobs()
                self.assertEqual(predict.call_count, 2)
            self.assertEqual(set(self.app._batch_mask_cache), set(paths))
            automatic = Path(folder)/'automatic'/'leaf1'
            self.assertTrue((automatic/'leaf1_0001.mask.png').exists())
            self.assertTrue((automatic/'leaf1_0001.mask.crop.png').exists())
            self.assertTrue((automatic/'leaf1_0001.crop.png').exists())
            output = Path(folder) / 'export'; output.mkdir()
            with patch.object(gui.filedialog, 'askdirectory', return_value=str(output)):
                self.app.save_all_batch_results()
            bundle = json.loads((output / 'leaf1' / 'leaf1.mask_bundle.json').read_text())
            self.assertEqual(bundle['masks'][0]['meta']['source'], 'yolo')
            self.assertEqual(bundle['masks'][0]['meta']['class_id'], 0)

    def test_json_and_csv_roundtrip_keep_class_score_and_instance_zero(self):
        self.prepare_yolo()
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(gui.filedialog, 'askdirectory', return_value=folder):
                self.app.save_all_masks()
            manifest = Path(folder) / 'leaf-demo' / 'leaf-demo.mask_bundle.json'
            _, _, masks, _ = self.app._load_masks_from_json(manifest)
            self.assertEqual(masks[0]['meta']['class_id'], 0)
            self.assertAlmostEqual(masks[0]['meta']['confidence'], .9)
            _, _, masks, _ = self.app._load_masks_from_csv(Path(folder) / 'leaf-demo' / 'mask_manifest.csv')
            self.assertEqual(masks[0]['meta']['source'], 'yolo')
            self.assertEqual(masks[0]['meta']['class_name'], 'leaf')

    def test_yolo_sidebar_controls_fit_small_window(self):
        self.prepare_yolo()
        self.root.geometry('1080x720')
        self.root.update()
        pending = [self.app.yolo.frame, self.app.yolo.parameters]
        while pending:
            widget = pending.pop()
            pending.extend(widget.winfo_children())
            if isinstance(widget, fixtures.FlowRow) and widget.winfo_width() > 80:
                for child in widget.winfo_children():
                    if child.winfo_manager() == 'place':
                        self.assertLessEqual(child.winfo_x() + child.winfo_width(), widget.winfo_width() + 2)


if __name__ == '__main__':
    unittest.main()
