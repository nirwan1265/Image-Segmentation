"""Atomic per-image tables, empty detections, error rows and mixed-unit merge."""

import csv
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import numpy as np
import batch_phenotypes as bp
import mask_exports as me
import phenotype_measurements as pm


class BatchPhenotypeTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((80, 120, 3), (50, 140, 70), np.uint8)
        binary = np.zeros((80, 120), bool); binary[20:40, 30:90] = True
        self.sr = SimpleNamespace(img_color=self.rgb, img_seg=self.rgb.copy(), rotate_applied=False,
                                  source_name='leaf.tif', masks=[dict(segmentation=binary)])
        self.flags = {key: True for key in pm.GROUPS}

    def read(self, path):
        with Path(path).open(newline='', encoding='utf-8') as stream:
            reader = csv.DictReader(stream)
            return reader.fieldnames, list(reader)

    def test_canonical_measurements_and_logical_source_are_unchanged(self):
        row = bp.measure_image(self.sr, '/exports/leaf.image.png', self.flags, 10)[0]
        expected = pm.measure_record(self.rgb, self.sr.masks[0], 0, 'leaf.tif', self.flags, 10)
        for key in ('area_px2', 'area_mm2', 'length_major_px', 'length_major_mm', 'mean_G', 'qc_flags'):
            self.assertEqual(row[key], expected[key])
        self.assertEqual(row['Segment'], 'leaf_0001')
        self.assertEqual(row['source_name'], 'leaf.tif')

    def test_table_included_in_atomic_package_and_portable_links(self):
        with tempfile.TemporaryDirectory() as root:
            rows = bp.measure_image(self.sr, 'leaf.tif', self.flags, 10)
            directory, _, _ = me.write_package(root, 'leaf.tif', self.sr, phenotype_rows=rows)
            _, saved = self.read(directory/'leaf_phenotypes.csv')
            self.assertEqual(saved[0]['image_folder'], 'leaf')
            self.assertEqual(saved[0]['segment_id'], 'leaf_0001')
            for key in ('mask_png', 'mask_crop_png', 'crop_png'):
                self.assertTrue((Path(root)/saved[0]['image_folder']/saved[0][key]).is_file())
            self.assertNotIn('.mask-export-', str(saved))

    def test_empty_image_and_all_empty_batch_have_headers_without_fake_rows(self):
        self.sr.masks = []
        with tempfile.TemporaryDirectory() as root:
            directory, _, _ = me.write_package(root, 'leaf.tif', self.sr, phenotype_rows=[])
            header, rows = self.read(directory/'leaf_phenotypes.csv')
            self.assertIn('source_image', header); self.assertEqual(rows, [])
            combined = Path(root)/bp.COMBINED_NAME
            self.assertEqual(bp.combine_csvs([directory/'leaf_phenotypes.csv'], combined), 0)
            self.assertEqual(self.read(combined)[1], [])
            self.assertEqual(bp.combine_csvs([], combined), 0)

    def test_mixed_calibrations_merge_union_of_columns_with_blank_unavailable_mm(self):
        with tempfile.TemporaryDirectory() as root:
            tables = []
            for name, scale in (('scaled', 10), ('pixels', None)):
                self.sr.source_name = name+'.png'
                rows = bp.measure_image(self.sr, name+'.png', self.flags, scale)
                directory, _, _ = me.write_package(root, name+'.png', self.sr, phenotype_rows=rows)
                tables.append(directory/bp.csv_name(name+'.png'))
            combined = Path(root)/bp.COMBINED_NAME
            self.assertEqual(bp.combine_csvs(tables, combined), 2)
            _, rows = self.read(combined)
            self.assertEqual(float(rows[0]['area_mm2']), 12)
            self.assertEqual(rows[1]['area_mm2'], '')
            self.assertEqual(rows[1]['scale_px_per_mm'], '')
            self.assertEqual(float(rows[1]['area_px2']), 1200)

    def test_measurement_error_keeps_identifiers_and_no_fabricated_values(self):
        with patch('batch_phenotypes.pm.measure_record', side_effect=RuntimeError('QC fixture')):
            rows = bp.measure_image(self.sr, 'leaf.tif', self.flags, 10)
        self.assertEqual(rows[0]['qc_flags'], 'measurement_error')
        self.assertEqual(rows[0]['Segment'], 'leaf_0001')
        self.assertNotIn('area_px2', rows[0])
        with tempfile.TemporaryDirectory() as root:
            directory, _, _ = me.write_package(root, 'leaf.tif', self.sr, phenotype_rows=rows)
            self.assertEqual(self.read(directory/'leaf_phenotypes.csv')[1][0]['measurement_error'], 'QC fixture')

    def test_failed_image_csv_rolls_back_package_and_failed_merge_preserves_destination(self):
        with tempfile.TemporaryDirectory() as root:
            rows = bp.measure_image(self.sr, 'leaf.tif', self.flags)
            with patch('batch_phenotypes._write_atomic', side_effect=OSError('Disk full')):
                with self.assertRaises(OSError):
                    me.write_package(root, 'leaf.tif', self.sr, phenotype_rows=rows)
            self.assertEqual(list(Path(root).iterdir()), [])
            destination = Path(root)/bp.COMBINED_NAME; destination.write_text('previous')
            with self.assertRaises(FileNotFoundError):
                bp.combine_csvs([Path(root)/'missing.csv'], destination)
            self.assertEqual(destination.read_text(), 'previous')

    def test_table_rows_must_match_masks_and_write_errors_leave_no_temporary_file(self):
        with tempfile.TemporaryDirectory() as root:
            rows = bp.measure_image(self.sr, 'leaf.tif', self.flags)
            with self.assertRaises(ValueError):
                me.write_package(root, 'leaf.tif', self.sr, phenotype_rows=[])
            self.assertEqual(list(Path(root).iterdir()), [])
            with patch('batch_phenotypes.os.replace', side_effect=OSError('fixture write failure')):
                with self.assertRaises(OSError):
                    bp._write_atomic(Path(root)/'table.csv', bp.BASE_COLUMNS, [])
            self.assertEqual(list(Path(root).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
