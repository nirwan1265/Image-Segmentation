"""Real Tk safe-stop/resume flow, mocked inference and actual saved packages."""

import csv
import json
from pathlib import Path
import threading
import time
import unittest
from unittest.mock import Mock, patch

import test_folder_exports_ui as fixtures
from test_folder_exports_ui import drain_folder
import gui_app
import batch_inference
import torch
from PIL import Image


class FolderResumeUITests(unittest.TestCase):
    setUpClass = classmethod(fixtures.FolderExportUITests.setUpClass.__func__)
    tearDownClass = classmethod(fixtures.FolderExportUITests.tearDownClass.__func__)
    setUp = fixtures.FolderExportUITests.setUp
    tearDown = fixtures.FolderExportUITests.tearDown
    load_fixture = fixtures.FolderExportUITests.load_fixture
    inputs = fixtures.FolderExportUITests.inputs
    run_sam = fixtures.FolderExportUITests.run_sam

    def index(self, output):
        return json.loads((output/'batch_results.json').read_text())

    def wait_for(self, condition, seconds=10):
        until = time.monotonic()+seconds
        while not condition() and time.monotonic()<until:
            self.root.update(); time.sleep(.005)
        self.assertTrue(condition(), 'Background operation timed out')

    def stop_first(self, image, masks, output):
        started, release = threading.Event(), threading.Event()
        main_thread = threading.get_ident()
        def infer(*_args, **_kwargs):
            self.assertNotEqual(threading.get_ident(), main_thread)
            started.set()
            if not release.wait(10):
                raise RuntimeError('Test worker timed out')
            return masks, image, image
        self.addCleanup(release.set)
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch.object(self.app, '_segment_sync_for_array', side_effect=infer) as predict:
            self.app.segment_all_batch()
            self.wait_for(started.is_set)
            heartbeat = []
            self.root.after(1, lambda: heartbeat.append(True))
            self.wait_for(lambda: bool(heartbeat))
            self.assertEqual(float(self.app.folder_exports.progress['maximum']), len(self.app.batch_images))
            button = self.app.folder_exports.stop_button
            window = self.app.folder_exports.window
            self.assertTrue(button.winfo_ismapped())
            self.assertLessEqual(button.winfo_rooty()+button.winfo_height(), window.winfo_rooty()+window.winfo_height())
            self.app.folder_exports.stop_button.invoke()
            self.assertTrue(self.app.folder_exports.run['stop'].is_set())
            release.set(); drain_folder(self.app)
            self.assertEqual(predict.call_count, 1)

    def test_stop_finishes_current_saves_then_resume_only_remaining(self):
        image, masks, paths = self.inputs(('one.png', 'two.png', 'three.png'))
        output = self.root_dir/'out'
        self.stop_first(image, masks, output)
        index = self.index(output)
        self.assertEqual(index['status'], 'stopped')
        self.assertEqual(index['progress']['pending'], paths[1:])
        self.assertEqual(index['n_images'], 1)
        first = output/index['images'][0]['bundle']; before = first.read_bytes()
        self.assertTrue((first.parent/'one_annotated.png').exists())
        self.assertTrue((first.parent/'one_phenotypes.csv').exists())
        self.assertEqual(float(self.app.folder_exports.progress['value']), 1)
        self.assertFalse((output/'.segment-folder.lock').exists())
        with (output/'phenotypes_combined.csv').open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), len(masks))
        _, predict = self.run_sam(image, masks)
        self.assertEqual(predict.call_count, 2)
        self.assertEqual(first.read_bytes(), before)
        index = self.index(output)
        self.assertEqual(index['progress']['reused'], 1)
        self.assertEqual(index['n_images'], 3)
        self.assertEqual(index['progress']['pending'], [])
        self.assertEqual(index['phenotypes']['combined_rows'], 3*len(masks))
        self.assertFalse((output/'batch_export').exists())
        self.assertTrue((output/'batch_results.previous_001.json').exists())

    def test_each_completed_image_checkpoint_exists_before_next_finishes(self):
        image, masks, _ = self.inputs()
        output = self.root_dir/'out'
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        calls = []
        def infer(*_args, **_kwargs):
            calls.append(1)
            if len(calls)==2:
                started.set(); release.wait(10)
            return masks, image, image
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch.object(self.app, '_segment_sync_for_array', side_effect=infer):
            self.app.segment_all_batch(); self.wait_for(started.is_set)
            self.assertEqual(self.index(output)['n_images'], 1)
            self.assertTrue((output/'one'/'one_phenotypes.csv').exists())
            self.assertTrue((output/'one'/'one_annotated.png').exists())
            self.app.folder_exports.request_stop(); release.set(); drain_folder(self.app)
        self.assertEqual(self.index(output)['n_images'], 2)

    def test_corrupt_derived_reports_repaired_without_inference(self):
        image, masks, _ = self.inputs(('one.png',))
        output, _ = self.run_sam(image, masks)
        (output/'one'/'one_phenotypes.csv').unlink()
        (output/'one'/'one_annotated.png').write_bytes(b'broken')
        _, predict = self.run_sam(image, masks)
        predict.assert_not_called()
        index = self.index(output)
        self.assertEqual(index['progress']['repaired'], 1)
        self.assertNotEqual(index['images'][0]['name'], 'one')
        self.assertTrue((output/'one'/'one.mask_bundle.json').exists())
        self.assertTrue((output/index['images'][0]['annotated_png']).exists())

    def test_padding_or_label_change_reexports_without_inference(self):
        image, masks, _ = self.inputs(('one.png',))
        output, _ = self.run_sam(image, masks)
        self.app.save_crop_padding.set(17)
        self.app.measurement_overlay.labels.set(not self.app.measurement_overlay.labels.get())
        _, predict = self.run_sam(image, masks)
        predict.assert_not_called()
        index = self.index(output)
        data = json.loads((output/index['images'][0]['bundle']).read_text())
        self.assertEqual(index['progress']['repaired'], 1)
        self.assertEqual(data['masks'][0]['crop_padding_px'], 17)

    def test_changed_source_reprocesses_only_that_image(self):
        image, masks, paths = self.inputs()
        output, _ = self.run_sam(image, masks)
        changed = image.copy(); changed[0, 0] = 0
        Image.fromarray(changed).save(paths[1])
        _, predict = self.run_sam(image, masks)
        self.assertEqual(predict.call_count, 1)
        self.assertEqual(self.index(output)['progress']['reused'], 1)
        self.assertTrue((output/'two'/'two.mask_bundle.json').exists())

    def test_changed_generator_setting_and_corrupt_core_require_inference(self):
        image, masks, _ = self.inputs(('one.png',))
        output, _ = self.run_sam(image, masks)
        self.app.m_crop_n_points_downscale_factor.set(self.app.m_crop_n_points_downscale_factor.get()+1)
        _, predict = self.run_sam(image, masks)
        self.assertEqual(predict.call_count, 1)
        index = self.index(output); bundle = output/index['images'][0]['bundle']
        data = json.loads(bundle.read_text()); (bundle.parent/data['masks'][0]['mask_png']).write_bytes(b'broken')
        _, predict = self.run_sam(image, masks)
        self.assertEqual(predict.call_count, 1)

    def test_reloaded_identical_torch_model_reuses_across_identity_cache(self):
        image, masks, _ = self.inputs(('one.png',))
        self.app.sam2_model = torch.nn.Linear(2, 2)
        output, _ = self.run_sam(image, masks)
        reload = torch.nn.Linear(2, 2); reload.load_state_dict(self.app.sam2_model.state_dict())
        self.app.sam2_model = reload
        self.app.folder_exports.identities = batch_inference.ModelIdentities()
        _, predict = self.run_sam(image, masks)
        predict.assert_not_called()
        self.assertEqual(self.index(output)['progress']['reused'], 1)

    def test_missing_index_recovers_published_packages_and_zero_masks(self):
        image, _, _ = self.inputs(('one.png',))
        output, _ = self.run_sam(image, [])
        (output/'batch_results.json').unlink()
        (output/'phenotypes_combined.csv').unlink()
        _, predict = self.run_sam(image, [])
        predict.assert_not_called()
        self.assertEqual(self.index(output)['progress']['reused'], 1)
        self.assertEqual(self.index(output)['images'][0]['n_masks'], 0)

    def test_failed_image_retried_and_other_image_skipped(self):
        image, masks, _ = self.inputs()
        output = self.root_dir/'out'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch.object(self.app, '_segment_sync_for_array', side_effect=[(masks, image, image), RuntimeError('failure')]):
            self.app.segment_all_batch(); drain_folder(self.app)
        self.assertEqual(len(self.index(output)['failures']), 1)
        _, predict = self.run_sam(image, masks)
        self.assertEqual(predict.call_count, 1)
        self.assertEqual(self.index(output)['failures'], [])

    def test_legacy_masks_require_explicit_confirmation(self):
        image, masks, _ = self.inputs(('one.png',))
        output, _ = self.run_sam(image, masks)
        bundle = output/'one'/'one.mask_bundle.json'; data = json.loads(bundle.read_text()); del data['resume']
        bundle.write_text(json.dumps(data))
        with patch('folder_exports.messagebox.askyesno', side_effect=[True, False]) as ask:
            _, predict = self.run_sam(image, masks)
        self.assertEqual(ask.call_count, 2)
        self.assertEqual(predict.call_count, 1)

    def test_stop_during_preparation_does_not_start_inference(self):
        image, masks, _ = self.inputs(('one.png',))
        output = self.root_dir/'out'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch.object(self.app, '_segment_sync_for_array') as predict:
            self.app.segment_all_batch()
            self.app.folder_exports.request_stop()
            drain_folder(self.app)
        predict.assert_not_called()
        self.assertFalse((output/'.segment-folder.lock').exists())
        self.assertFalse(list(output.glob('*/*.mask_bundle.json')))

    def test_approved_legacy_reuses_exact_input_pixels_without_inference(self):
        image, masks, _ = self.inputs(('one.png',))
        output, _ = self.run_sam(image, masks)
        bundle = output/'one'/'one.mask_bundle.json'; data = json.loads(bundle.read_text()); del data['resume']
        bundle.write_text(json.dumps(data))
        _, predict = self.run_sam(image, masks)
        predict.assert_not_called()
        index = self.index(output)
        adopted = json.loads((output/index['images'][0]['bundle']).read_text())
        self.assertTrue(adopted['resume']['adopted_legacy'])

    def test_source_edit_during_inference_rejected_and_retried(self):
        image, masks, paths = self.inputs(('one.png',))
        output = self.root_dir/'out'
        def changed(*_args, **_kwargs):
            updated = image.copy(); updated[0, 0] = 0
            Image.fromarray(updated).save(paths[0])
            return masks, image, image
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch.object(self.app, '_segment_sync_for_array', side_effect=changed):
            self.app.segment_all_batch(); drain_folder(self.app)
        self.assertEqual(self.index(output)['n_images'], 0)
        self.assertIn('Source image changed', self.index(output)['failures'][0]['error'])
        _, predict = self.run_sam(image, masks)
        self.assertEqual(predict.call_count, 1)

    def test_empty_current_index_does_not_load_incompatible_old_directories(self):
        image, masks, _ = self.inputs(('one.png',))
        output, _ = self.run_sam(image, masks)
        (output/'batch_results.json').write_text(json.dumps(dict(images=[], status='stopped')))
        with patch('gui_app.filedialog.askdirectory', return_value=str(output)), \
                patch.object(self.app, '_load_bundle_as_segresult') as load:
            self.app.load_batch_results()
        load.assert_not_called()
        self.assertIn('No completed images', gui_app.messagebox.showwarning.call_args[0][1])

    def test_custom_and_yolo_resume_without_sam(self):
        image, masks, _ = self.inputs(('one.png',))
        self.app.sam2_model = None; self.app.tipseg_model = object(); self.app.model_type_var.set('tip')
        self.app.tipseg_use_tiles.set(True)
        output = self.root_dir/'custom'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch.object(self.app, '_tipseg_sliding_window', return_value=masks[0]['segmentation']) as predict:
            self.app.segment_all_batch(); drain_folder(self.app)
            self.app.segment_all_batch(); drain_folder(self.app)
        self.assertEqual(predict.call_count, 1)
        self.assertEqual(self.index(output)['progress']['reused'], 1)
        self.app.model_type_var.set('yolo'); self.app.yolo.model = Mock(names={0: 'leaf'}, task='segment')
        self.app.yolo.loaded_path = '/synthetic/best.pt'; self.app.yolo.path.set('/synthetic/best.pt')
        output = self.root_dir/'yolo'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch('yolo_segmentation.predict_instances', return_value=masks) as predict:
            self.app.segment_all_batch(); drain_folder(self.app)
            self.app.segment_all_batch(); drain_folder(self.app)
        self.assertEqual(predict.call_count, 1)
        self.assertEqual(self.index(output)['progress']['reused'], 1)


if __name__ == '__main__':
    unittest.main()
