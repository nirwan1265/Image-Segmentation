"""Known manual measurements, exact mask ROIs, and portable-file safety."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import numpy as np
import roi_geometry as rg


class ROIGeometryTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((100, 150, 3), (50, 140, 60), np.uint8)
        self.shape = self.image.shape
        self.signature = rg.image_signature(self.image)

    def curve(self):
        return rg.new_roi('Leaf midrib', 'curve', self.shape, points=[(10, 10), (40, 50), (70, 50)])

    def test_polyline_measures_traced_path_not_endpoint_chord(self):
        row = rg.measurements(self.curve(), self.shape, 10)
        self.assertEqual(row['path_length_px'], 80)
        self.assertEqual(row['path_length_mm'], 8)
        self.assertGreater(row['path_length_px'], np.hypot(60, 40))

    def test_angles_minor_angle_and_vertex_are_unambiguous(self):
        for points, expected in (([(10, 30), (10, 10), (30, 10)], 90),
                                 ([(10, 10), (20, 10), (30, 10)], 180),
                                 ([(10, 10), (20, 10), (10, 10)], 0),
                                 ([(20, 20), (10, 10), (20, 10)], 45)):
            roi = rg.new_roi('Angle', 'angle', self.shape, points=points)
            self.assertAlmostEqual(rg.measurements(roi, self.shape, 10)['angle_deg'], expected)

    def test_zero_arm_and_invalid_coordinate_rejected(self):
        with self.assertRaisesRegex(ValueError, 'nonzero'):
            rg.new_roi('Angle', 'angle', self.shape, points=[(10, 10), (10, 10), (20, 20)])
        for value in (float('nan'), float('inf'), -1, 151, True, '10'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                rg.new_roi('Curve', 'curve', self.shape, points=[(value, 10), (20, 20)])

    def test_too_short_curve_and_invalid_names(self):
        for points in ([], [(10, 10)], [(10, 10), (10.1, 10.1)]):
            with self.assertRaises(ValueError):
                rg.new_roi('Curve', 'curve', self.shape, points=points)
        for name in ('', ' ', 'a\nb', 'x'*101, None):
            with self.assertRaises(ValueError):
                rg.new_roi(name, 'curve', self.shape, points=[(10, 10), (20, 20)])

    def test_polygon_area_is_raster_pixel_count_and_calibrates_squared(self):
        roi = rg.new_roi('Blade region', 'polygon', self.shape,
                         points=[(20, 20), (40, 20), (40, 40), (20, 40), (20, 20)])
        self.assertEqual(len(roi['points']), 4)
        row = rg.measurements(roi, self.shape, 10)
        self.assertEqual(row['area_px2'], 441)
        self.assertEqual(row['area_mm2'], 4.41)

    def test_crossed_flat_and_repeated_polygon_borders_rejected(self):
        for points in ([(10, 10), (50, 50), (10, 50), (50, 10)],
                       [(10, 10), (20, 20), (30, 30)],
                       [(10, 10), (20, 10), (20, 10), (20, 20)]):
            with self.assertRaises(ValueError):
                rg.new_roi('Bad border', 'polygon', self.shape, points=points)

    def test_exact_mask_roundtrip_preserves_holes_fragments_and_estimate(self):
        mask = np.zeros(self.shape[:2], bool)
        mask[20:60, 30:80] = True; mask[30:40, 40:50] = False; mask[80, 120] = True
        roi = rg.new_roi('Mask region', 'mask', self.shape, mask=mask, estimated=True)
        np.testing.assert_array_equal(rg.decode_mask(roi['runs'], self.shape), mask)
        row = rg.measurements(roi, self.shape, 5)
        self.assertEqual(row['area_px2'], mask.sum())
        self.assertEqual(row['area_mm2'], mask.sum()/25)
        self.assertTrue(row['estimated_geometry'])

    def test_mask_alignment_and_bad_runs_rejected(self):
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            rg.new_roi('Bad mask', 'mask', self.shape, mask=np.ones((10, 10), bool))
        for runs in ([], [[-1, 1]], [[0, 2], [1, 2]], [[14999, 2]], [[0, 0]], [[True, 1]], [[0., 1]]):
            with self.subTest(runs=runs), self.assertRaises(ValueError):
                rg.decode_mask(runs, self.shape)

    def test_fingerprint_checks_pixels_dimensions_and_not_compression(self):
        self.assertEqual(rg.image_signature(self.image.copy()), self.signature)
        changed = self.image.copy(); changed[0, 0, 0] += 1
        self.assertNotEqual(rg.image_signature(changed), self.signature)
        self.assertNotEqual(rg.image_signature(self.image.transpose(1, 0, 2)), self.signature)

    def test_json_roundtrip_and_csv_include_units_provenance_not_invented_scale(self):
        records = [self.curve(), rg.new_roi('Corner', 'angle', self.shape, points=[(10, 30), (10, 10), (30, 10)])]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'rois.json'
            rg.save_rois(path, self.signature, records, '/original/image.png', 10)
            loaded = rg.load_rois(path, self.signature)
            self.assertEqual(loaded, records)
            rg.write_csv(Path(folder)/'measurements.csv', self.signature, loaded, None, '/moved/image.png')
            with (Path(folder)/'measurements.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(float(rows[0]['path_length_px']), 80)
            self.assertNotIn('path_length_mm', rows[0])
            self.assertEqual(rows[0]['image_sha256'], self.signature['sha256'])
            self.assertEqual(rows[0]['scale_px_per_mm'], '')

    def test_invalid_import_never_returns_partial_records(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'rois.json'
            rg.save_rois(path, self.signature, [self.curve()])
            original = json.loads(path.read_text())
            for transform in (lambda p: p.update(version=100),
                              lambda p: p['image'].update(sha256='wrong'),
                              lambda p: p['rois'].append(dict(p['rois'][0])),
                              lambda p: p['rois'][0].update(points=[[float('nan'), 10], [20, 20]]),
                              lambda p: p['rois'][0].update(kind='executable')):
                payload = json.loads(json.dumps(original)); transform(payload)
                path.write_text(json.dumps(payload))
                with self.assertRaises(ValueError):
                    rg.load_rois(path, self.signature)

    def test_source_overwrite_wrong_suffix_and_failed_write_are_safe(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/'source.png'; source.write_bytes(b'original')
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                rg.save_rois(source, self.signature, [self.curve()], source)
            with self.assertRaisesRegex(ValueError, 'filename'):
                rg.write_csv(Path(folder)/'no.txt', self.signature, [self.curve()])
            destination = Path(folder)/'rois.json'; destination.write_text('previous')
            with patch('roi_geometry.os.replace', side_effect=OSError('Disk full')):
                with self.assertRaises(OSError):
                    rg.save_rois(destination, self.signature, [self.curve()])
            self.assertEqual(source.read_bytes(), b'original')
            self.assertEqual(destination.read_text(), 'previous')
            self.assertEqual(len(list(Path(folder).iterdir())), 2)


if __name__ == '__main__':
    unittest.main()
