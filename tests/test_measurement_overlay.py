"""Annotation geometry, rendering, and lossless/separate file export checks."""

from pathlib import Path
import math
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

import cv2
import numpy as np
from PIL import Image
import phenotype_measurements as pm
import measurement_overlay as mo


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((160, 240, 3), (230, 236, 228), dtype=np.uint8)
        self.mask = np.zeros(self.rgb.shape[:2], bool)
        self.mask[40:60, 60:120] = True
        self.record = dict(segmentation=self.mask)
        self.rgb[self.mask] = (70, 145, 50)

    def test_axes_and_labels_agree_with_canonical_measurements(self):
        item = mo.build_annotations(self.rgb.shape, [self.record])[0]
        row = pm.compute_traits(self.rgb, self.mask)
        self.assertAlmostEqual(math.dist(*item.axes[:2]), row['length_major_px'])
        self.assertAlmostEqual(math.dist(*item.axes[2:]), row['width_minor_px'])
        self.assertIn('PCA length: 60 px', item.lines)
        self.assertIn('PCA width: 20 px', item.lines)
        self.assertIn('Area: 1200 px^2', item.lines)
        self.assertIn('Orientation: 0 deg', item.lines)
        self.assertNotIn('_axes', row)

    def test_rotated_translated_axes_have_correct_source_coordinates(self):
        mask = np.zeros((160, 240), np.uint8)
        cv2.fillPoly(mask, [cv2.boxPoints(((130, 85), (90, 25), 37)).astype(np.int32)], 1)
        item = mo.build_annotations(mask.shape, [dict(segmentation=mask)])[0]
        row = pm.geometry(mask)[0]
        self.assertAlmostEqual(math.dist(*item.axes[:2]), row['length_major_px'])
        self.assertAlmostEqual(math.dist(*item.axes[2:]), row['width_minor_px'])
        dx, dy = np.subtract(item.axes[1], item.axes[0])
        self.assertAlmostEqual(math.degrees(math.atan2(dy, dx)), row['orientation_deg'])
        self.assertAlmostEqual(item.center[0], row['centroid_x_px'])
        self.assertGreater(item.axes[0][0], 70)

    def test_mm_length_and_squared_area_use_applied_scale(self):
        item = mo.build_annotations(self.rgb.shape, [self.record], 10)[0]
        self.assertIn('PCA length: 6 mm', item.lines)
        self.assertIn('PCA width: 2 mm', item.lines)
        self.assertIn('Area: 12 mm^2', item.lines)

    def test_estimated_and_ambiguous_shapes_are_explicit(self):
        self.record['meta'] = {'geometry_source': 'estimated_or_completed'}
        item = mo.build_annotations(self.rgb.shape, [self.record])[0]
        self.assertTrue(item.estimated)
        self.assertIn('ESTIMATED', item.lines[0])
        self.mask[:] = False; self.mask[30:60, 60:90] = True
        item = mo.build_annotations(self.rgb.shape, [self.record])[0]
        self.assertIn('(ambiguous)', item.lines[-1])

    def test_all_components_and_holes_are_drawn(self):
        self.mask[43:47, 70:80] = False
        self.mask[110:120, 190:200] = True
        item = mo.build_annotations(self.rgb.shape, [self.record])[0]
        self.assertEqual(len(item.contours), 3)
        self.assertIn(f'Area: {self.mask.sum()} px^2', item.lines)

    def test_mismatches_rejected_and_empty_masks_skipped(self):
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            mo.build_annotations(self.rgb.shape, [dict(segmentation=np.ones((5, 5)))])
        self.assertEqual(mo.build_annotations(self.rgb.shape, [dict(segmentation=np.zeros_like(self.mask))]), [])

    def test_layers_transparent_hide_labels_and_use_canvas_transform(self):
        items = mo.build_annotations(self.rgb.shape, [self.record])
        plain = mo.overlay_layer((500, 400), items, (1.5, 1.7, 20, -10), labels=False)
        labeled = mo.overlay_layer((500, 400), items, (1.5, 1.7, 20, -10), labels=True)
        self.assertEqual(plain.mode, 'RGBA')
        self.assertEqual(plain.getpixel((0, 0))[3], 0)
        self.assertGreater(np.count_nonzero(np.asarray(labeled)[..., 3]),
                           np.count_nonzero(np.asarray(plain)[..., 3]))
        center = items[0].center
        x, y = (int((center[0]+.5)*1.5+20-.5), int((center[1]+.5)*1.7-10-.5))
        self.assertEqual(plain.getpixel((x, y))[3], 255)

    def test_export_preserves_native_source_and_adds_label_rail(self):
        items = mo.build_annotations(self.rgb.shape, [self.record], 10)
        image_before, mask_before = self.rgb.copy(), self.mask.copy()
        report = mo.annotated_image(self.rgb, items, labels=True, pixels_per_mm=10)
        self.assertGreater(report.width, self.rgb.shape[1])
        self.assertGreaterEqual(report.height, self.rgb.shape[0])
        np.testing.assert_array_equal(np.asarray(report)[:20, :240], self.rgb[:20])
        axes_only = mo.annotated_image(self.rgb, items, labels=False)
        self.assertEqual(axes_only.size, (240, 160))
        np.testing.assert_array_equal(self.rgb, image_before)
        np.testing.assert_array_equal(self.mask, mask_before)

    def test_png_and_jpeg_exports_and_source_overwrite_guard(self):
        items = mo.build_annotations(self.rgb.shape, [self.record])
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'source.png'
            Image.fromarray(self.rgb).save(source)
            before = source.read_bytes()
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                mo.save_annotated(source, self.rgb, items, source_path=source)
            self.assertEqual(source.read_bytes(), before)
            for suffix in ('.png', '.jpg'):
                path = Path(folder) / ('annotated' + suffix)
                size = mo.save_annotated(path, self.rgb, items)
                with Image.open(path) as result:
                    self.assertEqual(result.size, size)
                    self.assertEqual(result.mode, 'RGB')
            with self.assertRaisesRegex(ValueError, 'filename'):
                mo.save_annotated(Path(folder)/'no.gif', self.rgb, items)
            self.assertFalse(list(Path(folder).glob('tmp*')))

    def test_failed_save_leaves_no_partial_file(self):
        items = mo.build_annotations(self.rgb.shape, [self.record])
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder)/'report.png'
            destination.write_bytes(b'previous report')
            with patch.object(Image.Image, 'save', side_effect=OSError('Disk full')):
                with self.assertRaisesRegex(OSError, 'Disk full'):
                    mo.save_annotated(destination, self.rgb, items)
            self.assertEqual(destination.read_bytes(), b'previous report')
            self.assertEqual(len(list(Path(folder).iterdir())), 1)


if __name__ == '__main__':
    unittest.main()
