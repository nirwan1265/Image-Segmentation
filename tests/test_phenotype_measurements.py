"""Synthetic, known-geometry/color checks; no learned model required."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
try:
    import numpy as np
    import cv2
    import phenotype_measurements as pm
except ImportError as exc:
    raise unittest.SkipTest(str(exc))


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((120, 160, 3), [40, 120, 60], dtype=np.uint8)
        self.mask = np.zeros((120, 160), bool)
        self.mask[30:50, 40:100] = True

    def test_known_rectangle_geometry(self):
        row = pm.compute_traits(self.image, self.mask)
        self.assertEqual(row['area_px2'], 1200)
        self.assertAlmostEqual(row['length_major_px'], 60)
        self.assertAlmostEqual(row['width_minor_px'], 20)
        self.assertAlmostEqual(row['caliper_length_px'], 60)
        self.assertAlmostEqual(row['caliper_width_px'], 20)
        self.assertEqual(row['bbox_height_px'], 20)
        self.assertAlmostEqual(row['centroid_x_px'], 69.5)
        self.assertAlmostEqual(row['centroid_y_px'], 39.5)
        self.assertEqual(row['extent'], 1.)
        self.assertEqual(row['solidity'], 1.)
        self.assertAlmostEqual(row['feret_max_px'], np.hypot(60, 20), places=5)

    def test_translated_mask_geometry_does_not_depend_on_image_padding(self):
        a = pm.compute_traits(self.image, self.mask)
        shifted = np.roll(self.mask, (20, 20), axis=(0, 1))
        b = pm.compute_traits(self.image, shifted)
        for key in ('area_px2', 'length_major_px', 'width_minor_px', 'extent', 'solidity'):
            self.assertAlmostEqual(a[key], b[key])
        self.assertEqual(b['centroid_x_px'] - a['centroid_x_px'], 20.)

    def test_rotated_long_object_is_not_clipped_by_deskew(self):
        mask = np.zeros((160, 160), dtype=np.uint8)
        points = cv2.boxPoints(((80, 80), (90, 18), 38)).astype(np.int32)
        cv2.fillPoly(mask, [points], 1)
        row = pm.compute_traits(np.zeros((160, 160, 3), np.uint8), mask)
        self.assertAlmostEqual(row['length_major_px'], 90, delta=3)
        self.assertAlmostEqual(row['width_minor_px'], 18, delta=3)
        self.assertAlmostEqual(row['orientation_deg'], 38, delta=2)

    def test_all_fragments_contribute_to_perimeter_and_hull(self):
        first = pm.compute_traits(self.image, self.mask)
        self.mask[80:90, 120:130] = True
        row = pm.compute_traits(self.image, self.mask)
        self.assertEqual(row['area_px2'], 1300)
        self.assertEqual(row['components'], 2)
        self.assertGreater(row['perimeter_px'], first['perimeter_px'])
        self.assertGreater(row['hull_area_px2'], first['hull_area_px2'])
        self.assertIn('multiple_components', row['qc_flags'])

    def test_holes_are_preserved_and_reported(self):
        self.mask[35:40, 50:60] = False
        row = pm.compute_traits(self.image, self.mask)
        self.assertEqual(row['area_px2'], 1150)
        self.assertEqual(row['holes'], 1)
        self.assertEqual(row['hole_area_px2'], 50)
        self.assertIn('holes_present', row['qc_flags'])

    def test_color_uses_tissue_not_background(self):
        self.image[~self.mask] = [255, 0, 255]
        row = pm.compute_traits(self.image, self.mask)
        self.assertEqual(row['mean_R'], 40)
        self.assertEqual(row['mean_G'], 120)
        self.assertEqual(row['mean_B'], 60)
        self.assertEqual(row['std_G'], 0.)
        self.assertEqual(row['green_frac'], 1.)

    def test_lab_lightness_uses_zero_to_one_hundred_not_opencv_uint8(self):
        row = pm.compute_traits(np.full_like(self.image, 255), self.mask)
        self.assertAlmostEqual(row['mean_L_star'], 100., places=2)
        self.assertAlmostEqual(row['mean_a_star'], 0., places=2)

    def test_calibration_converts_lengths_and_areas_with_different_powers(self):
        row = pm.compute_traits(self.image, self.mask, pixels_per_mm=10)
        self.assertEqual(row['length_major_mm'], 6.)
        self.assertEqual(row['width_minor_mm'], 2.)
        self.assertEqual(row['area_mm2'], 12.)
        raw = pm.compute_traits(self.image, self.mask)
        self.assertNotIn('area_mm2', raw)

    def test_invalid_calibration_is_rejected(self):
        for scale in (0, -1, float('nan'), float('inf'), True):
            with self.assertRaises(ValueError):
                pm.compute_traits(self.image, self.mask, pixels_per_mm=scale)

    def test_mismatched_mask_is_rejected_not_stretched(self):
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            pm.compute_traits(self.image, self.mask[20:60, 20:120])

    def test_legacy_public_measurement_and_length_helpers_use_same_engine(self):
        import phenotyping
        row = phenotyping.compute_phenotypes(self.image, self.mask)
        self.assertEqual(row['length_major_px'], 60.)
        self.assertEqual(phenotyping._length_width_after_deskew(self.mask)['length_px'], 60.)
        self.assertEqual(phenotyping._pca_major_minor(self.mask)[:2], (60., 20.))

    def test_known_predicted_pixels_excluded_from_color(self):
        extension = np.zeros_like(self.mask)
        extension[30:40, 40:100] = True
        self.image[extension] = [255, 0, 0]
        row = pm.compute_traits(self.image, self.mask, metadata={'extended_bool': extension})
        self.assertEqual(row['area_px2'], 1200)
        self.assertEqual(row['observed_area_px2'], 600)
        self.assertEqual(row['predicted_area_px2'], 600)
        self.assertEqual(row['mean_R'], 40.)
        self.assertIn('estimated_geometry', row['qc_flags'])

    def test_unknown_completed_color_is_not_fabricated(self):
        row = pm.compute_traits(self.image, self.mask, metadata={'predicted': True})
        self.assertIsNone(row['mean_G'])
        self.assertIsNone(row['predicted_area_px2'])
        self.assertEqual(row['color_pixel_count'], 0)

    def test_empty_and_single_pixel_do_not_crash_or_fake_color(self):
        empty = pm.compute_traits(self.image, np.zeros_like(self.mask))
        self.assertEqual(empty['area_px2'], 0)
        self.assertIsNone(empty['mean_R'])
        self.assertIn('empty_mask', empty['qc_flags'])
        self.mask[:] = False; self.mask[3, 4] = True
        tiny = pm.compute_traits(self.image, self.mask)
        self.assertEqual(tiny['length_major_px'], 1.)
        self.assertEqual(tiny['width_minor_px'], 1.)
        self.assertIsNone(tiny['circularity'])

    def test_flags_do_not_tie_vegetation_or_hsv_variance_to_color_checkbox(self):
        row = pm.compute_traits(self.image, self.mask, {'veg': True, 'hsvvar': True})
        self.assertIn('exg_mean', row)
        self.assertIn('var_H', row)
        self.assertNotIn('mean_R', row)

    def test_summary_distinguishes_summed_and_union_area(self):
        a = pm.compute_traits(self.image, self.mask)
        summary = pm.summarize_rows([a, a], [self.mask, self.mask])
        self.assertEqual(summary['area_px2_total'], 2400)
        self.assertEqual(summary['union_area_px2'], 1200)
        self.assertEqual(summary['overlap_counted_twice_px2'], 1200)
        self.assertNotIn('circularity_total', summary)

    def test_orientation_summary_is_axial_not_naive_arithmetic(self):
        row = pm.summarize_rows([{'orientation_deg': 89.}, {'orientation_deg': -89.}])
        self.assertAlmostEqual(abs(row['orientation_deg_mean']), 90.)

    def test_csv_retains_columns_when_some_regions_are_not_calibrated(self):
        raw = pm.compute_traits(self.image, self.mask)
        scaled = pm.compute_traits(self.image, self.mask, pixels_per_mm=10)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'traits.csv'
            pm.write_rows([raw, scaled], path)
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]['area_mm2'], '')
            self.assertEqual(float(rows[1]['area_mm2']), 12.)


if __name__ == '__main__':
    unittest.main()
