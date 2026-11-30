"""Actual folder commands with mocked model inference, real PNG/JSON/CSV I/O."""

import csv
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import test_workspace_ui as fixtures
import gui_app
import mask_exports as me
import yolo_panel


def drain_folder(app, seconds=20):
    deadline = time.monotonic()+seconds
    while app.folder_exports.run is not None and time.monotonic() < deadline:
        app.root.update(); time.sleep(.005)
    app.root.update()
    if app.folder_exports.run is not None:
        raise AssertionError('Folder job did not finish')


class FolderExportUITests(unittest.TestCase):
    setUpClass = classmethod(fixtures.WorkspaceTests.setUpClass.__func__)
    tearDownClass = classmethod(fixtures.WorkspaceTests.tearDownClass.__func__)
    tearDown = fixtures.WorkspaceTests.tearDown
    load_fixture = fixtures.WorkspaceTests.load_fixture

    def setUp(self):
        fixtures.WorkspaceTests.setUp(self)
        app = self.app
        app.folder_exports.run = None; app.folder_exports.failed_cache.clear()
        app.batch_images = []; app._batch_mask_cache.clear(); app._batch_bundle_paths = {}
        app.model_type_var.set('sam2'); app.sam2_model = object(); app.tipseg_model = None
        app.yolo.model = None; app.yolo.loaded_path = None
        app.save_crop_padding.set(8)
        app.s_halo_erode.set(0); app.s_halo_feather.set(0); app.s_close_iters.set(0)
        app.chk_rotate.set(False); app.rot_angle.set(37)
        app.target_filter_enable.set(False)
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root_dir = Path(self.temp.name)

    def inputs(self, names=('one.png', 'two.png')):
        image, masks = self.load_fixture()
        paths = []
        for name in names:
            path = self.root_dir/name
            fixtures.Image.fromarray(image).save(path)
            paths.append(str(path))
        self.app.batch_images = paths; self.app.batch_dir = str(self.root_dir)
        self.app.img_path = paths[0]
        return image, masks, paths

    def run_sam(self, source, masks, output='out'):
        output = self.root_dir/output
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch.object(self.app, '_segment_sync_for_array', return_value=(masks, source, source)) as infer:
            self.app.segment_all_batch()
            drain_folder(self.app)
        return output, infer

    def test_segment_folder_automatically_saves_each_image_both_masks_and_index(self):
        image, masks, paths = self.inputs()
        before = self.app.img_path
        with patch.object(self.app, '_rotate_any', side_effect=AssertionError('Rotation disabled')):
            output, infer = self.run_sam(image, masks)
        self.assertEqual(infer.call_count, 2)
        index = json.loads((output/'batch_results.json').read_text())
        self.assertEqual(index['n_images'], 2)
        self.assertFalse(index['failures'])
        for item in index['images']:
            bundle = output/item['bundle']; data = json.loads(bundle.read_text())
            self.assertEqual(len(data['masks']), 2)
            for mask in data['masks']:
                self.assertTrue((bundle.parent/mask['mask_png']).exists())
                self.assertTrue((bundle.parent/mask['mask_crop_png']).exists())
                self.assertTrue((bundle.parent/mask['crop_png']).exists())
        self.assertEqual(self.app.img_path, before)
        self.assertIs(self.app.sr, self.app._batch_mask_cache[paths[0]])

    def test_same_stem_inputs_get_different_image_folders(self):
        image, masks, _ = self.inputs(('leaf.png', 'leaf.jpg'))
        output, _ = self.run_sam(image, masks)
        names = [item['name'] for item in json.loads((output/'batch_results.json').read_text())['images']]
        self.assertEqual(set(names), {'leaf__png', 'leaf__jpg'})

    def test_selected_all_and_batch_export_use_same_mask_ids(self):
        image, masks, _ = self.inputs(('one.png',))
        output, _ = self.run_sam(image, masks)
        self.app.lb.selection_set(1)
        single = self.root_dir/'single'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(single)):
            self.app.save_selected_masks()
        selected = json.loads((single/'one'/'one.mask_bundle.json').read_text())['masks'][0]
        whole = json.loads((output/'one'/'one.mask_bundle.json').read_text())['masks'][1]
        self.assertEqual(selected['segment_id'], 'one_0002')
        self.assertEqual(selected['mask_png'], whole['mask_png'])
        self.assertEqual(selected['crop_bbox'], whole['crop_bbox'])

    def test_both_masks_mandatory_even_with_legacy_settings(self):
        self.inputs(('one.png',)); self.app.save_mask_full.set(False); self.app.save_mask_crop.set(False)
        output = self.root_dir/'single'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)):
            self.app.save_all_masks()
        bundle = json.loads((output/'one'/'one.mask_bundle.json').read_text())
        self.assertTrue(all(item['mask_png'] and item['mask_crop_png'] for item in bundle['masks']))

    def test_failed_image_does_not_export_previous_cached_masks(self):
        image, masks, paths = self.inputs()
        stale = self.app.sr; self.app._batch_mask_cache[paths[1]] = stale
        output = self.root_dir/'out'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch.object(self.app, '_segment_sync_for_array', side_effect=[(masks, image, image), RuntimeError('fixture inference failed')]):
            self.app.segment_all_batch()
            drain_folder(self.app)
        data = json.loads((output/'batch_results.json').read_text())
        self.assertEqual(data['n_images'], 1)
        self.assertIn('fixture inference failed', data['failures'][0]['error'])
        self.assertFalse((output/'two').exists())
        again = self.root_dir/'resave'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(again)):
            self.app.save_all_batch_results()
        self.assertEqual(json.loads((again/'batch_results.json').read_text())['n_images'], 1)

    def test_zero_target_masks_not_replaced_with_unfiltered_background(self):
        image, _, _ = self.inputs(('one.png',))
        self.app.target_filter_enable.set(True); self.app.target_filter_stats = {'fixture': True}
        output, infer = self.run_sam(image, [])
        self.assertEqual(infer.call_count, 1)
        bundle = json.loads((output/'one'/'one.mask_bundle.json').read_text())
        self.assertEqual(bundle['masks'], [])
        self.assertEqual(json.loads((output/'batch_results.json').read_text())['images'][0]['n_masks'], 0)

    def test_custom_model_folder_path_does_not_require_sam(self):
        image, masks, _ = self.inputs(('one.png',))
        self.app.sam2_model = None; self.app.tipseg_model = object(); self.app.model_type_var.set('tip')
        self.app.tipseg_use_tiles.set(True)
        output = self.root_dir/'custom'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch.object(self.app, '_tipseg_sliding_window', return_value=masks[0]['segmentation']):
            self.app.segment_all_batch()
            drain_folder(self.app)
        self.assertGreater(json.loads((output/'batch_results.json').read_text())['total_masks'], 0)
        self.assertTrue((output/'one'/'one_phenotypes.csv').exists())
        self.assertTrue((output/'phenotypes_combined.csv').exists())
        self.assertTrue((output/'one'/'one_annotated.png').exists())

    def test_json_and_csv_load_reconstruct_padded_crops_and_logical_names(self):
        self.inputs(('one.png',))
        output = self.root_dir/'single'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)):
            self.app.save_all_masks()
        directory = output/'one'; bundle = directory/'one.mask_bundle.json'
        expected = [mask['segmentation'].copy() for mask in self.app.sr.masks]
        for item in json.loads(bundle.read_text())['masks']:
            (directory/item['mask_png']).unlink()
        for load, path in ((self.app._load_masks_from_json, bundle),
                           (self.app._load_masks_from_csv, directory/'mask_manifest.csv')):
            _, _, masks, _ = load(path)
            for original, loaded in zip(expected, masks):
                fixtures.np.testing.assert_array_equal(loaded['segmentation']>0, original)
        with patch('gui_app.filedialog.askopenfilename', return_value=str(bundle)):
            self.app.load_masks()
        repeat = self.root_dir/'repeat'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(repeat)):
            self.app.save_all_masks()
        self.assertTrue((repeat/'one'/'one_0001.mask.png').exists())

    def test_folder_cancel_and_existing_run_are_safe(self):
        image, masks, _ = self.inputs(('one.png',))
        with patch('folder_exports.filedialog.askdirectory', return_value=''), \
                patch.object(self.app, '_segment_sync_for_array') as infer:
            self.app.segment_all_batch(); infer.assert_not_called()
        output, _ = self.run_sam(image, masks)
        before = (output/'one'/'one.mask_bundle.json').read_bytes()
        _, resumed = self.run_sam(image, masks)
        resumed.assert_not_called()
        self.assertEqual((output/'one'/'one.mask_bundle.json').read_bytes(), before)
        self.assertEqual(json.loads((output/'batch_results.json').read_text())['progress']['reused'], 1)

    def test_portable_batch_reload_and_phenotype_ids_match_filenames(self):
        image, masks, _ = self.inputs(('one.png',))
        output, _ = self.run_sam(image, masks)
        with patch('gui_app.filedialog.askdirectory', return_value=str(output)):
            self.app.load_batch_results()
        self.assertEqual(len(self.app.sr.masks), 2)
        self.assertEqual(self.app.sr.source_name, 'one.png')
        reexport = self.root_dir/'reexport'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(reexport)):
            self.app.save_all_batch_results()
        self.assertTrue((reexport/'one'/'one_0001.mask.png').exists())
        self.app.lb.selection_set(1)
        destination = self.root_dir/'phenotypes'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(destination)):
            self.app.save_all_outputs()
        with (destination/'one'/'one_phenotypes_individual.csv').open() as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row['Segment'], 'one_0002')
        self.assertTrue((destination/'one'/'one_0002.mask.png').exists())

    def test_failed_package_is_recorded_without_partial_folder(self):
        image, masks, _ = self.inputs(('one.png',))
        with patch('mask_exports._image', side_effect=OSError('Disk full fixture')):
            output, _ = self.run_sam(image, masks)
        data = json.loads((output/'batch_results.json').read_text())
        self.assertEqual(data['n_images'], 0)
        self.assertIn('Disk full', data['failures'][0]['error'])
        self.assertFalse((output/'one').exists())

    def test_sam_enhancements_match_single_pipeline_without_overwriting_rgb(self):
        image, masks, _ = self.inputs(('one.png',))
        enhanced = fixtures.np.zeros_like(image)
        generator = Mock(); generator.generate.return_value = masks
        with patch.object(self.app, '_apply_enhance_pipeline', return_value=enhanced) as pipeline, \
                patch.object(self.app, 'build_mask_generator', return_value=generator), \
                patch('gui_app.dedupe_by_mask_iou', side_effect=lambda items, **_: items), \
                patch('gui_app.split_masks_by_cc', side_effect=lambda items, **_: items):
            _, result, original = self.app._segment_sync_for_array(image)
        pipeline.assert_called_once()
        self.assertIs(result, enhanced)
        fixtures.np.testing.assert_array_equal(original, image)

    def test_yolo_auto_export_skips_failed_images_without_sam(self):
        image, masks, paths = self.inputs()
        for mask in masks:
            mask['meta'] = dict(source='yolo', class_id=0, confidence=.9)
        self.app.sam2_model = None; self.app.model_type_var.set('yolo')
        self.app.yolo.model = Mock(names={0: 'leaf'}, task='segment')
        self.app.yolo.loaded_path = '/synthetic/best.pt'; self.app.yolo.path.set('/synthetic/best.pt')
        self.app._batch_mask_cache[paths[1]] = self.app.sr
        output = self.root_dir/'yolo'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch.object(yolo_panel.backend, 'predict_instances', side_effect=[masks, RuntimeError('YOLO fixture failure')]):
            self.app.segment_all_batch()
            drain_folder(self.app)
            deadline = time.monotonic()+8
            while (self.app.folder_exports.run is not None or self.app.yolo.busy) and time.monotonic() < deadline:
                self.root.update(); time.sleep(.01)
        self.assertIsNone(self.app.folder_exports.run)
        index = json.loads((output/'batch_results.json').read_text())
        self.assertEqual(index['n_images'], 1)
        self.assertIn('YOLO fixture failure', index['failures'][0]['error'])
        self.assertFalse((output/'two').exists())
        self.assertEqual(index['phenotypes']['combined_rows'], len(masks))
        self.assertTrue((output/'one'/'one_phenotypes.csv').exists())
        self.assertTrue((output/'one'/'one_annotated.png').exists())

    def test_legacy_settings_cannot_disable_pair_and_padding_is_saved(self):
        self.app._apply_settings({'save_mask_full': False, 'save_mask_crop': False, 'save_crop_padding': 4})
        self.assertEqual(self.app._get_mask_save_flags(), (True, True))
        self.assertEqual(self.app.save_crop_padding.get(), 4)
        self.assertEqual(self.app._get_all_settings()['save_crop_padding'], 4)


if __name__ == '__main__':
    unittest.main()
