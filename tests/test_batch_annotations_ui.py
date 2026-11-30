"""Batch annotation artifacts through real UI commands with mocked inference."""

import csv
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import test_workspace_ui as fixtures
import test_folder_exports_ui as folder_fixtures
import measurement_overlay as mo


class BatchAnnotationUITests(unittest.TestCase):
    setUpClass = classmethod(fixtures.WorkspaceTests.setUpClass.__func__)
    tearDownClass = classmethod(fixtures.WorkspaceTests.tearDownClass.__func__)
    tearDown = fixtures.WorkspaceTests.tearDown
    load_fixture = fixtures.WorkspaceTests.load_fixture
    inputs = folder_fixtures.FolderExportUITests.inputs
    run_sam = folder_fixtures.FolderExportUITests.run_sam

    def setUp(self):
        folder_fixtures.FolderExportUITests.setUp(self)
        overlay = self.app.measurement_overlay
        overlay.enabled.set(False); overlay.labels.set(True); overlay.scope.set('All regions')
        self.app.phenotypes._calibrations.clear(); self.app.phenotypes._folder_scale = None
        self.app.phenotypes.same_scale.set(False)
        self.app.ph_all.set(True)

    def test_all_batch_images_get_annotations_regardless_of_canvas_visibility_and_selection(self):
        image, masks, _ = self.inputs()
        self.app.measurement_overlay.scope.set('Selected regions'); self.app.lb.selection_set(1)
        with patch.object(mo, 'save_annotated', wraps=mo.save_annotated) as save:
            output, _ = self.run_sam(image, masks)
        self.assertEqual(len(save.call_args_list), 2)
        for call in save.call_args_list:
            self.assertEqual([item.index for item in call.args[2]], [0, 1])
            fixtures.np.testing.assert_array_equal(call.args[1], image)
        index = json.loads((output/'batch_results.json').read_text())
        self.assertEqual(index['annotated_images']['saved'], 2)
        self.assertEqual(index['annotated_images']['errors'], 0)
        for item in index['images']:
            self.assertTrue((output/item['annotated_png']).exists())
            self.assertEqual(item['annotation_error'], '')

    def test_report_calibration_matches_csv_and_run_start_label_setting(self):
        image, masks, paths = self.inputs()
        self.app.phenotypes._calibrations[paths[0]] = 10
        self.app.measurement_overlay.labels.set(False)
        output = self.root_dir/'out'
        self.root.after(1, lambda: self.app.measurement_overlay.labels.set(True))
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch.object(self.app, '_segment_sync_for_array', return_value=(masks, image, image)), \
                patch.object(mo, 'save_annotated', wraps=mo.save_annotated) as save:
            self.app.segment_all_batch()
            folder_fixtures.drain_folder(self.app)
        self.assertEqual([call.args[4] for call in save.call_args_list], [10, None])
        self.assertTrue(all(call.args[3] is False for call in save.call_args_list))
        with (output/'one'/'one_phenotypes.csv').open() as stream:
            row = next(csv.DictReader(stream))
        self.assertIn(f'Area: {float(row["area_mm2"]):.4g} mm^2', save.call_args_list[0].args[2][0].lines)
        for name in ('one', 'two'):
            with fixtures.Image.open(output/name/f'{name}_annotated.png') as report:
                self.assertEqual(report.size, (image.shape[1], image.shape[0]))
        self.assertFalse(json.loads((output/'batch_results.json').read_text())['annotated_images']['labels'])

    def test_annotation_failure_is_nonfatal_to_masks_csv_and_combined_table(self):
        image, masks, _ = self.inputs()
        original = mo.save_annotated
        def save(path, *args, **kwargs):
            if Path(path).name == 'one_annotated.png':
                raise OSError('PNG fixture failure')
            return original(path, *args, **kwargs)
        with patch.object(mo, 'save_annotated', side_effect=save):
            output, _ = self.run_sam(image, masks)
        index = json.loads((output/'batch_results.json').read_text())
        self.assertEqual(index['n_images'], 2)
        self.assertEqual(index['annotated_images']['saved'], 1)
        self.assertEqual(index['annotated_images']['errors'], 1)
        self.assertEqual(index['phenotypes']['combined_rows'], 4)
        self.assertIn('PNG fixture failure', index['images'][0]['annotation_error'])
        self.assertEqual(index['images'][0]['annotated_png'], '')
        self.assertTrue((output/'one'/'one_0001.mask.png').exists())
        self.assertTrue((output/'one'/'one_phenotypes.csv').exists())

    def test_empty_detections_still_get_annotated_png_and_empty_csv(self):
        image, _, _ = self.inputs(('one.png',))
        output, _ = self.run_sam(image, [])
        index = json.loads((output/'batch_results.json').read_text())
        self.assertEqual(index['images'][0]['n_masks'], 0)
        self.assertEqual(index['annotated_images']['saved'], 1)
        self.assertTrue((output/'one'/'one_annotated.png').exists())

    def test_failed_inference_does_not_export_annotations_from_stale_cache(self):
        image, masks, paths = self.inputs()
        self.app._batch_mask_cache[paths[1]] = self.app.sr
        output = self.root_dir/'out'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch.object(self.app, '_segment_sync_for_array', side_effect=[(masks, image, image), RuntimeError('fixture failure')]), \
                patch('traceback.print_exc'):
            self.app.segment_all_batch()
            folder_fixtures.drain_folder(self.app)
        index = json.loads((output/'batch_results.json').read_text())
        self.assertEqual(index['annotated_images']['saved'], 1)
        self.assertFalse((output/'two').exists())

    def test_cached_batch_reexport_generates_original_named_png(self):
        image, masks, _ = self.inputs(('one.png',))
        output, _ = self.run_sam(image, masks)
        with patch('gui_app.filedialog.askdirectory', return_value=str(output)):
            self.app.load_batch_results()
        destination = self.root_dir/'cached'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(destination)):
            self.app.save_all_batch_results()
        self.assertTrue((destination/'one'/'one_annotated.png').exists())
        self.assertFalse(list(destination.rglob('*image_annotated.png')))


if __name__ == '__main__':
    unittest.main()
