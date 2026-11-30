"""Paired-mask pixel integrity, portable packages and stable export names."""

import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import numpy as np
from PIL import Image
import mask_exports as me
from export_names import folder_names, image_name


class MaskExportTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((90, 120, 3), (50, 120, 70), np.uint8)
        first = np.zeros((90, 120), bool); first[0:20, 2:30] = True; first[5:10, 10:15] = False
        second = np.zeros_like(first); second[40:60, 60:80] = True; second[70, 100] = True
        self.masks = [first, second]
        self.sr = SimpleNamespace(img_color=self.rgb, img_seg=self.rgb.copy(), rotate_applied=False,
                                  masks=[dict(segmentation=mask, area=-1, bbox=np.array([0, 0, 1, 1])) for mask in self.masks])

    def test_both_masks_and_paired_rgba_crop_share_exact_bounds(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = me.write_records(self.sr, '/images/leaf.png', [0], folder)
            row = rows[0]; x, y, w, h = row['crop_bbox']
            self.assertEqual(row['area_px2'], int(self.masks[0].sum()))
            self.assertEqual(row['bbox'], [2, 0, 28, 20])
            self.assertEqual((x, y), (0, 0))
            with Image.open(row['mask_png']) as full, Image.open(row['mask_crop_png']) as crop, Image.open(row['crop_png']) as rgba:
                np.testing.assert_array_equal(np.array(full)>0, self.masks[0])
                np.testing.assert_array_equal(np.array(crop)>0, self.masks[0][y:y+h, x:x+w])
                np.testing.assert_array_equal(np.array(rgba)[..., 3]>0, np.array(crop)>0)
                self.assertEqual(rgba.size, crop.size)
                self.assertEqual(full.size, (120, 90))

    def test_selected_subset_keeps_original_mask_number(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = me.write_records(self.sr, 'leaf.v1.tif', [1], folder)
            self.assertEqual(rows[0]['segment_id'], 'leaf.v1_0002')
            self.assertEqual(rows[0]['segment_idx'], 1)
            again = me.write_records(self.sr, 'leaf.v1.tif', [0, 1], folder)
            self.assertEqual(rows[0]['segment_id'], again[1]['segment_id'])

    def test_zero_padding_and_visual_cleanup_do_not_change_binary_pixels(self):
        with tempfile.TemporaryDirectory() as folder:
            row = me.write_records(self.sr, 'leaf.png', [0], folder, me.ExportOptions(padding=0, erode=2, feather=2, close=2))[0]
            self.assertEqual(row['bbox'], row['crop_bbox'])
            with Image.open(row['mask_png']) as file:
                np.testing.assert_array_equal(np.asarray(file)>0, self.masks[0])

    def test_package_files_are_relative_and_reload_cropped_only_losslessly(self):
        with tempfile.TemporaryDirectory() as folder:
            directory, bundle, rows = me.write_package(folder, '/images/leaf.png', self.sr)
            data = json.loads(bundle.read_text())
            self.assertEqual(data['source_name'], 'leaf.png')
            for item, expected in zip(data['masks'], self.masks):
                self.assertFalse(Path(item['mask_png']).is_absolute())
                (directory/item['mask_png']).unlink()
                actual, _ = me.read_mask(item, directory, self.rgb.shape)
                np.testing.assert_array_equal(actual, expected)
            self.assertTrue(Path(rows[0]['crop_png']).exists())
            with (directory/'mask_manifest.csv').open() as stream:
                item = next(csv.DictReader(stream))
            actual, _ = me.read_mask(item, directory, self.rgb.shape)
            np.testing.assert_array_equal(actual, self.masks[0])

    def test_existing_output_is_never_silently_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            first, _, _ = me.write_package(folder, 'leaf.png', self.sr)
            sentinel = first/'notes.txt'; sentinel.write_text('keep me')
            second, _, _ = me.write_package(folder, 'leaf.png', self.sr)
            self.assertNotEqual(first, second)
            self.assertEqual(sentinel.read_text(), 'keep me')

    def test_same_stem_names_and_portable_characters_do_not_collide(self):
        paths = ['/a/leaf.png', '/a/leaf.jpg', '/b/leaf.png', '/a/LEAF.PNG']
        names = folder_names(paths)
        self.assertEqual(len(set(name.casefold() for name in names.values())), 4)
        self.assertEqual(folder_names(list(reversed(paths))), names)
        self.assertEqual(image_name('/a/CON.png'), 'image_CON')
        self.assertNotIn(':', image_name('/a/leaf:one.png'))

    def test_failed_write_or_invalid_mask_leaves_no_partial_image_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch('mask_exports._image', side_effect=OSError('Disk full')):
                with self.assertRaises(OSError):
                    me.write_package(folder, 'leaf.png', self.sr)
            self.assertEqual(list(Path(folder).iterdir()), [])
            self.sr.masks[1]['segmentation'] = np.ones((5, 5), bool)
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                me.write_package(folder, 'leaf.png', self.sr)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_predicted_provenance_and_class_zero_survive_bundle(self):
        extension = self.masks[0].copy()
        self.sr.masks[0]['meta'] = dict(source='yolo', class_id=0, confidence=.9, extended_bool=extension)
        with tempfile.TemporaryDirectory() as folder:
            directory, bundle, _ = me.write_package(folder, 'leaf.png', self.sr, [0])
            item = json.loads(bundle.read_text())['masks'][0]
            self.assertEqual(item['meta']['class_id'], 0)
            self.assertEqual(item['meta']['geometry_source'], 'estimated_or_completed')
            with Image.open(directory/item['predicted_mask_png']) as file:
                np.testing.assert_array_equal(np.array(file)>0, extension)

    def test_empty_detections_still_get_image_package_and_manifest(self):
        self.sr.masks = []
        with tempfile.TemporaryDirectory() as folder:
            directory, bundle, _ = me.write_package(folder, 'empty.png', self.sr)
            self.assertEqual(json.loads(bundle.read_text())['masks'], [])
            self.assertTrue((directory/'empty.image.png').exists())
            self.assertEqual(len((directory/'mask_manifest.csv').read_text().splitlines()), 1)

    def test_logical_source_name_preserved_after_loading_portable_image(self):
        self.sr.source_name = 'original.tif'
        with tempfile.TemporaryDirectory() as folder:
            directory, bundle, rows = me.write_package(folder, '/export/original.image.png', self.sr, [1])
            self.assertEqual(directory.name, 'original')
            self.assertEqual(rows[0]['segment_id'], 'original_0002')
            self.assertEqual(me.manifest_source_name(bundle), 'original.tif')
            self.assertEqual(me.manifest_source_name(directory/'mask_manifest.csv'), 'original.tif')

    def test_legacy_tight_crop_and_invalid_padding_or_bounds(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'legacy.png'
            Image.fromarray(self.masks[0][:20, 2:30].astype(np.uint8)*255).save(path)
            actual, _ = me.read_mask(dict(mask_png=path.name, bbox=[2, 0, 28, 20]), folder, self.rgb.shape)
            np.testing.assert_array_equal(actual, self.masks[0])
            with self.assertRaises(ValueError):
                me.read_mask(dict(mask_png=path.name, crop_bbox=[100, 80, 28, 20]), folder, self.rgb.shape)
            for value in (-1, 1025):
                with self.assertRaises(ValueError):
                    me.write_package(folder, 'leaf.png', self.sr, options=me.ExportOptions(padding=value))


if __name__ == '__main__':
    unittest.main()
