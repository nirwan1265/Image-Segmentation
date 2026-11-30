"""Automatic phenotype CSVs through real folder commands and mocked inference."""

import csv
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import test_workspace_ui as fixtures
import test_folder_exports_ui as folder_fixtures
import batch_phenotypes as bp
import phenotype_measurements as pm


class BatchPhenotypeUITests(unittest.TestCase):
    setUpClass = classmethod(fixtures.WorkspaceTests.setUpClass.__func__)
    tearDownClass = classmethod(fixtures.WorkspaceTests.tearDownClass.__func__)
    tearDown = fixtures.WorkspaceTests.tearDown
    load_fixture = fixtures.WorkspaceTests.load_fixture
    inputs = folder_fixtures.FolderExportUITests.inputs
    run_sam = folder_fixtures.FolderExportUITests.run_sam

    def setUp(self):
        folder_fixtures.FolderExportUITests.setUp(self)
        panel = self.app.phenotypes
        panel._calibrations.clear(); panel._folder_scale = None; panel.same_scale.set(False)
        self.app.ph_all.set(True)

    @staticmethod
    def rows(path):
        with Path(path).open(newline='', encoding='utf-8') as stream:
            return list(csv.DictReader(stream))

    def test_automatic_per_image_and_combined_values_match_engine_and_mask_files(self):
        image, masks, paths = self.inputs()
        self.app.phenotypes._calibrations[paths[0]] = 10
        output, _ = self.run_sam(image, masks)
        first = self.rows(output/'one'/'one_phenotypes.csv')
        second = self.rows(output/'two'/'two_phenotypes.csv')
        combined = self.rows(output/bp.COMBINED_NAME)
        self.assertEqual(len(first), 2); self.assertEqual(len(second), 2); self.assertEqual(len(combined), 4)
        expected = pm.measure_record(image, masks[0], 0, paths[0], self.app._phen_flags(), 10)
        for key in ('area_px2', 'area_mm2', 'length_major_px', 'mean_G'):
            self.assertAlmostEqual(float(first[0][key]), expected[key])
        self.assertEqual(combined[2]['area_mm2'], '')
        for row in combined:
            self.assertTrue((output/row['image_folder']/row['mask_png']).exists())
            self.assertTrue(row['mask_png'].startswith(row['Segment']))
        index = json.loads((output/'batch_results.json').read_text())
        self.assertEqual(index['phenotypes']['combined_rows'], 4)
        self.assertEqual(index['phenotypes']['measurement_errors'], 0)
        self.assertTrue(all((output/item['phenotypes_csv']).exists() for item in index['images']))

    def test_same_stem_images_have_distinct_join_keys_in_combined_table(self):
        image, masks, _ = self.inputs(('leaf.png', 'leaf.jpg'))
        output, _ = self.run_sam(image, masks)
        rows = self.rows(output/bp.COMBINED_NAME)
        self.assertEqual(len({(row['image_folder'], row['segment_id']) for row in rows}), 4)
        self.assertEqual({row['source_name'] for row in rows}, {'leaf.png', 'leaf.jpg'})

    def test_empty_images_have_header_only_csvs_and_zero_batch_rows(self):
        image, _, _ = self.inputs()
        output, _ = self.run_sam(image, [])
        self.assertEqual(self.rows(output/'one'/'one_phenotypes.csv'), [])
        self.assertEqual(self.rows(output/'two'/'two_phenotypes.csv'), [])
        self.assertEqual(self.rows(output/bp.COMBINED_NAME), [])
        self.assertEqual(json.loads((output/'batch_results.json').read_text())['phenotypes']['combined_rows'], 0)

    def test_failed_segmentation_has_no_phenotype_rows_from_stale_cache(self):
        image, masks, paths = self.inputs()
        self.app._batch_mask_cache[paths[1]] = self.app.sr
        output = self.root_dir/'out'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch.object(self.app, '_segment_sync_for_array', side_effect=[(masks, image, image), RuntimeError('fixture failure')]), \
                patch('traceback.print_exc'):
            self.app.segment_all_batch()
            folder_fixtures.drain_folder(self.app)
        self.assertEqual({r['source_image'] for r in self.rows(output/bp.COMBINED_NAME)}, {paths[0]})
        self.assertFalse((output/'two').exists())

    def test_per_region_measurement_failures_are_flagged_not_faked_or_dropped(self):
        image, masks, _ = self.inputs(('one.png',))
        original = pm.measure_record
        def measure(*args, **kwargs):
            if args[2] == 1:
                raise ValueError('fixture measurement failure')
            return original(*args, **kwargs)
        with patch('batch_phenotypes.pm.measure_record', side_effect=measure):
            output, _ = self.run_sam(image, masks)
        rows = self.rows(output/bp.COMBINED_NAME)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]['qc_flags'], 'measurement_error')
        self.assertEqual(rows[1]['area_px2'], '')
        self.assertEqual(rows[1]['segment_id'], 'one_0002')
        self.assertTrue((output/'one'/rows[1]['mask_png']).exists())
        self.assertEqual(json.loads((output/'batch_results.json').read_text())['phenotypes']['measurement_errors'], 1)

    def test_calibration_and_measurement_groups_are_snapshotted_at_run_start(self):
        image, masks, paths = self.inputs()
        self.app.phenotypes._calibrations[paths[0]] = 10
        output = self.root_dir/'out'
        def change_controls():
            self.app.ph_all.set(False); self.app.ph_color.set(False)
            self.app.phenotypes._calibrations[paths[0]] = 20
            self.app.phenotypes._calibrations[paths[1]] = 2
        self.root.after(1, change_controls)
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch.object(self.app, '_segment_sync_for_array', return_value=(masks, image, image)):
            self.app.segment_all_batch()
            folder_fixtures.drain_folder(self.app)
        rows = self.rows(output/bp.COMBINED_NAME)
        self.assertEqual(float(rows[0]['scale_px_per_mm']), 10)
        self.assertEqual(rows[2]['scale_px_per_mm'], '')
        self.assertEqual(float(rows[0]['mean_G']), 145)

    def test_combined_csv_failure_keeps_image_tables_and_is_reported_in_index(self):
        image, masks, _ = self.inputs(('one.png',))
        with patch('batch_phenotypes.combine_csvs', side_effect=OSError('Combined disk error')):
            output, _ = self.run_sam(image, masks)
        self.assertTrue((output/'one'/'one_phenotypes.csv').exists())
        index = json.loads((output/'batch_results.json').read_text())
        self.assertIn('Combined disk error', index['phenotypes']['combined_error'])
        self.assertEqual(index['phenotypes']['combined_csv'], '')
        self.assertFalse((output/bp.COMBINED_NAME).exists())

    def test_cached_batch_export_also_includes_tables_and_does_not_overwrite_old_report(self):
        image, masks, _ = self.inputs(('one.png',))
        self.run_sam(image, masks)
        destination = self.root_dir/'cached'; destination.mkdir()
        sentinel = destination/bp.COMBINED_NAME; sentinel.write_text('previous report')
        with patch('folder_exports.filedialog.askdirectory', return_value=str(destination)):
            self.app.save_all_batch_results()
        self.assertEqual(sentinel.read_text(), 'previous report')
        root = destination/'batch_export'
        self.assertEqual(len(self.rows(root/bp.COMBINED_NAME)), 2)
        self.assertTrue((root/'one'/'one_phenotypes.csv').exists())

    def test_per_image_csv_write_failure_does_not_publish_partial_image_package(self):
        image, masks, _ = self.inputs(('one.png',))
        write = bp._write_atomic
        def fail_image(path, *args, **kwargs):
            if Path(path).name == 'one_phenotypes.csv':
                raise OSError('Per-image CSV disk failure')
            return write(path, *args, **kwargs)
        with patch('batch_phenotypes._write_atomic', side_effect=fail_image):
            output, _ = self.run_sam(image, masks)
        self.assertFalse((output/'one').exists())
        self.assertFalse(list(output.glob('.mask-export-*')))
        self.assertEqual(self.rows(output/bp.COMBINED_NAME), [])
        index = json.loads((output/'batch_results.json').read_text())
        self.assertEqual(index['n_images'], 0)
        self.assertIn('Per-image CSV disk failure', index['failures'][0]['error'])


if __name__ == '__main__':
    unittest.main()
