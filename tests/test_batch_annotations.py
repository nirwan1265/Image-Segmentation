"""Native-resolution batch presentation images, provenance and failure safety."""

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
import measurement_overlay as mo
import batch_phenotypes as bp
import phenotype_measurements as pm


class BatchAnnotationTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((130, 190, 3), (231, 238, 224), np.uint8)
        mask = np.zeros(self.rgb.shape[:2], bool); mask[30:50, 40:100] = True
        self.rgb[mask] = (50, 140, 60)
        self.sr = SimpleNamespace(img_color=self.rgb, img_seg=np.zeros_like(self.rgb),
            rotate_applied=False, source_name='leaf.tif', masks=[dict(segmentation=mask)])
        self.flags = {key: True for key in pm.GROUPS}

    def test_package_report_matches_calibration_geometry_and_preserves_sources(self):
        rgb_before, mask_before = self.rgb.copy(), self.sr.masks[0]['segmentation'].copy()
        phenotype_rows = bp.measure_image(self.sr, 'leaf.tif', self.flags, 10)
        with tempfile.TemporaryDirectory() as root, patch.object(mo, 'save_annotated', wraps=mo.save_annotated) as save:
            directory, bundle, _ = me.write_package(root, 'leaf.tif', self.sr,
                phenotype_rows=phenotype_rows, annotation_labels=True, annotation_scale=10)
            info = json.loads(bundle.read_text())
            self.assertEqual(info['annotated_png'], 'leaf_annotated.png')
            self.assertEqual(info['annotation_error'], '')
            self.assertEqual(info['annotation_scale_px_per_mm'], 10)
            self.assertIn('PCA length: 6 mm', save.call_args.args[2][0].lines)
            self.assertIn('PCA width: 2 mm', save.call_args.args[2][0].lines)
            self.assertIn('Area: 12 mm^2', save.call_args.args[2][0].lines)
            with Image.open(directory/info['annotated_png']) as report, Image.open(directory/info['image_png']) as source:
                self.assertGreater(report.width, self.rgb.shape[1])
                np.testing.assert_array_equal(np.asarray(source), self.rgb)
                np.testing.assert_array_equal(np.asarray(report)[:10, :190], self.rgb[:10])
            self.assertTrue((directory/'leaf_phenotypes.csv').exists())
        np.testing.assert_array_equal(self.rgb, rgb_before)
        np.testing.assert_array_equal(self.sr.masks[0]['segmentation'], mask_before)

    def test_labels_off_exports_axes_at_original_dimensions(self):
        with tempfile.TemporaryDirectory() as root:
            directory, bundle, _ = me.write_package(root, 'leaf.tif', self.sr, annotation_labels=False)
            info = json.loads(bundle.read_text())
            self.assertFalse(info['annotation_labels'])
            with Image.open(directory/info['annotated_png']) as report:
                self.assertEqual(report.size, (190, 130))
                self.assertFalse(np.array_equal(np.asarray(report), self.rgb))

    def test_zero_detections_include_source_and_explicit_empty_legend(self):
        self.sr.masks = []
        with tempfile.TemporaryDirectory() as root, patch.object(mo, '_card', wraps=mo._card) as card:
            directory, bundle, _ = me.write_package(root, 'leaf.tif', self.sr, annotation_labels=True)
            self.assertIn('No regions detected.', card.call_args.args[2])
            with Image.open(directory/json.loads(bundle.read_text())['annotated_png']) as report:
                np.testing.assert_array_equal(np.asarray(report)[:130, :190], self.rgb)
            directory, bundle, _ = me.write_package(root, 'leaf.tif', self.sr, annotation_labels=False)
            with Image.open(directory/json.loads(bundle.read_text())['annotated_png']) as report:
                np.testing.assert_array_equal(np.asarray(report), self.rgb)

    def test_png_failure_keeps_masks_and_csv_and_removes_partial_report(self):
        rows = bp.measure_image(self.sr, 'leaf.tif', self.flags)
        def fail(path, *_args):
            Path(path).write_bytes(b'partial png')
            raise OSError('PNG fixture error')
        with tempfile.TemporaryDirectory() as root, patch.object(mo, 'save_annotated', side_effect=fail):
            directory, bundle, _ = me.write_package(root, 'leaf.tif', self.sr, phenotype_rows=rows, annotation_labels=True)
            info = json.loads(bundle.read_text())
            self.assertEqual(info['annotated_png'], '')
            self.assertIn('PNG fixture error', info['annotation_error'])
            self.assertFalse((directory/'leaf_annotated.png').exists())
            self.assertTrue((directory/'leaf_0001.mask.png').exists())
            self.assertTrue((directory/'leaf_phenotypes.csv').exists())

    def test_error_rows_have_warning_cards_not_plausible_numeric_labels(self):
        with patch('batch_phenotypes.pm.measure_record', side_effect=ValueError('measurement fixture')):
            rows = bp.measure_image(self.sr, 'leaf.tif', self.flags)
        with tempfile.TemporaryDirectory() as root, patch.object(mo, 'save_annotated', wraps=mo.save_annotated) as save:
            _, bundle, _ = me.write_package(root, 'leaf.tif', self.sr, phenotype_rows=rows, annotation_labels=True)
            lines = save.call_args.args[2][0].lines
            self.assertEqual(lines, ('Region 000', 'CSV measurement error; review QC.'))
            self.assertEqual(json.loads(bundle.read_text())['annotation_qc_error_regions'], [0])

    def test_sparse_export_does_not_annotate_unexported_masks(self):
        self.sr.masks.insert(0, dict(segmentation=np.ones((3, 3), bool)))
        with tempfile.TemporaryDirectory() as root, patch.object(mo, 'save_annotated', wraps=mo.save_annotated) as save:
            _, bundle, _ = me.write_package(root, 'leaf.tif', self.sr, indices=[1], annotation_labels=True)
            self.assertEqual([item.index for item in save.call_args.args[2]], [1])
            self.assertEqual(json.loads(bundle.read_text())['masks'][0]['segment_id'], 'leaf_0002')

    def test_reexport_keeps_logical_name_and_never_replaces_old_png(self):
        with tempfile.TemporaryDirectory() as root:
            first, _, _ = me.write_package(root, '/exports/leaf.image.png', self.sr, annotation_labels=True)
            before = (first/'leaf_annotated.png').read_bytes()
            second, bundle, _ = me.write_package(root, '/exports/leaf.image.png', self.sr, annotation_labels=False)
            self.assertNotEqual(first, second)
            self.assertEqual((first/'leaf_annotated.png').read_bytes(), before)
            self.assertEqual(json.loads(bundle.read_text())['annotated_png'], 'leaf_annotated.png')

    def test_plain_mask_package_does_not_gain_unrequested_report(self):
        with tempfile.TemporaryDirectory() as root:
            directory, bundle, _ = me.write_package(root, 'leaf.tif', self.sr)
            self.assertNotIn('annotated_png', json.loads(bundle.read_text()))
            self.assertFalse((directory/'leaf_annotated.png').exists())


if __name__ == '__main__':
    unittest.main()
