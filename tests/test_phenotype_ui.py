"""Measurement table, calibration, edits, and export regression checks."""

import csv
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import test_workspace_ui as fixtures
import gui_app as gui
import phenotype_panel


class PhenotypeUITests(unittest.TestCase):
    setUpClass = classmethod(fixtures.WorkspaceTests.setUpClass.__func__)
    tearDownClass = classmethod(fixtures.WorkspaceTests.tearDownClass.__func__)
    tearDown = fixtures.WorkspaceTests.tearDown
    load_fixture = fixtures.WorkspaceTests.load_fixture

    def setUp(self):
        fixtures.WorkspaceTests.setUp(self)
        panel = self.app.phenotypes
        panel._calibrations.clear()
        panel._folder_scale = None
        panel.same_scale.set(False)
        panel.scale_var.set('')
        self.app.batch_dir = None
        self.app.batch_images = []
        self.app._batch_mask_cache.clear()
        self.app._batch_bundle_paths = {}
        self.app.ph_all.set(True)
        if getattr(panel, 'window', None) is not None and panel.window.winfo_exists():
            panel.window.destroy()

    def wait_measurements(self):
        panel = self.app.phenotypes
        end = time.monotonic() + 6
        while time.monotonic() < end:
            self.root.update()
            if panel._scheduled is None and not panel._jobs and not panel._auto_running:
                return
            time.sleep(.01)
        self.fail('Measurements did not finish')

    def test_segmentation_results_are_measured_automatically(self):
        image, masks = self.load_fixture()
        self.wait_measurements()
        rows = self.app.phenotypes.rows
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['area_px2'], masks[0]['area'])
        self.assertEqual(rows[0]['mean_G'], 145.)
        self.assertIn('caliper_length_px', rows[0])
        self.assertIn('mean_L_star', rows[0])

    def test_traits_tab_and_table_are_connected_to_mask_selection(self):
        self.load_fixture(); self.wait_measurements()
        panel = self.app.phenotypes
        panel.show_table(); self.root.update()
        self.assertEqual(len(panel.table.get_children()), 2)
        panel.table.selection_set('1')
        panel._table_select(None)
        self.root.update()
        self.assertEqual(self.app.lb.curselection(), (1,))
        self.assertEqual(str(self.app.workspace.inspector_tabs.select()), str(panel.host))
        self.assertGreater(len(panel.traits.get_children()), 40)

    def test_calibration_changes_physical_units_not_pixel_measurements(self):
        self.load_fixture(); self.wait_measurements()
        panel = self.app.phenotypes
        area = panel.rows[0]['area_px2']
        panel.scale_var.set('10'); panel.apply_calibration(); self.wait_measurements()
        self.assertEqual(panel.rows[0]['area_px2'], area)
        self.assertEqual(panel.rows[0]['area_mm2'], area / 100)
        panel.scale_var.set(''); panel.apply_calibration(); self.wait_measurements()
        self.assertNotIn('area_mm2', panel.rows[0])

    def test_calibration_does_not_leak_to_unrelated_images(self):
        self.load_fixture(); self.wait_measurements()
        panel = self.app.phenotypes
        panel.scale_var.set('5'); panel.apply_calibration()
        self.assertEqual(panel.scale_for(self.app.img_path), 5.)
        self.assertIsNone(panel.scale_for('/other/other.png'))
        panel.same_scale.set(True); panel.apply_calibration()
        self.assertEqual(panel.scale_for('/synthetic/another.png'), 5.)
        self.assertIsNone(panel.scale_for('/outside/another.png'))

    def test_invalid_scale_does_not_modify_existing_calibration(self):
        self.load_fixture(); panel = self.app.phenotypes
        panel.scale_var.set('10'); panel.apply_calibration()
        panel.scale_var.set('-2'); panel.apply_calibration()
        self.assertEqual(panel.scale_for(self.app.img_path), 10.)

    def test_existing_phenotype_csv_and_preview_use_identical_engine(self):
        self.load_fixture(); self.wait_measurements()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'individual.csv'
            self.app._write_individual_phenotypes([0, 1], self.app._phen_flags(), path)
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            live = self.app.phenotypes.rows[0]
            for key in ('area_px2', 'length_major_px', 'width_minor_px', 'perimeter_px', 'mean_R'):
                self.assertAlmostEqual(float(rows[0][key]), live[key])
            self.assertEqual(int(rows[0]['segment_idx']), 0)

    def test_delete_and_undo_refresh_measurement_rows(self):
        self.load_fixture(); self.wait_measurements()
        self.app.lb.selection_set(1)
        self.app.delete_selected_masks(); self.wait_measurements()
        self.assertEqual(len(self.app.phenotypes.rows), 1)
        self.app.undo(); self.wait_measurements()
        self.assertEqual(len(self.app.phenotypes.rows), 2)

    def test_mismatched_mask_reports_error_not_silent_resize(self):
        self.load_fixture()
        self.app.sr.masks[0]['segmentation'] = fixtures.np.ones((10, 10), dtype=bool)
        self.app._rebuild_mask_list(); self.wait_measurements()
        self.assertEqual(self.app.phenotypes.rows[0]['qc_flags'], 'measurement_error')
        self.assertIn('mismatch', self.app.phenotypes.rows[0]['measurement_error'])
        self.assertIn('area_px2', self.app.phenotypes.rows[1])

    def test_predicted_pixel_provenance_survives_mask_export_reload(self):
        image, masks = self.load_fixture()
        extension = masks[0]['segmentation'].copy()
        extension[:100] = False
        masks[0]['meta'] = dict(predicted=True, extended_bool=extension)
        before = self.app._measure_one_mask(0, self.app._phen_flags())
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(gui.filedialog, 'askdirectory', return_value=folder):
                self.app.save_all_masks()
            rgb, _, loaded, _ = self.app._load_masks_from_json(Path(folder) / 'leaf-demo' / 'leaf-demo.mask_bundle.json')
            import phenotype_measurements as pm
            after = pm.measure_record(rgb, loaded[0], 0)
            self.assertEqual(after['geometry_source'], 'estimated_or_completed')
            self.assertEqual(after['predicted_area_px2'], before['predicted_area_px2'])
            self.assertEqual(after['mean_G'], before['mean_G'])

    def test_binary_mask_exports_do_not_close_holes_or_erode_tissue(self):
        self.load_fixture()
        mask = self.app.sr.masks[0]['segmentation']
        ys, xs = fixtures.np.where(mask)
        mask[ys[len(ys) // 2], xs[len(xs) // 2]] = False
        self.app.s_close_iters.set(3)
        self.app.s_halo_erode.set(2)
        self.app.save_mask_full.set(True)
        with tempfile.TemporaryDirectory() as folder:
            rows = self.app._export_masks([0], Path(folder))
            with fixtures.Image.open(rows[0]['mask_png']) as image:
                exported = fixtures.np.array(image) > 0
            fixtures.np.testing.assert_array_equal(exported, mask)

    def test_folder_csv_includes_unvisited_lazy_loaded_bundles(self):
        self.load_fixture(); panel = self.app.phenotypes
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            keys = []
            for name in ('one', 'two'):
                out = root / name; out.mkdir()
                rows = self.app._export_masks([0, 1], out)
                bundle = self.app._save_mask_bundle_manifest(out, rows, name)
                key = str(out / f'{name}.image.png')
                self.app._batch_bundle_paths[key] = str(bundle)
                keys.append(key)
            self.app.batch_images = keys
            self.app._batch_mask_cache.clear()
            csv_path = root / 'folder.csv'
            with patch.object(phenotype_panel.filedialog, 'asksaveasfilename', return_value=str(csv_path)):
                panel.export_folder(); self.wait_measurements()
            with csv_path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertEqual(set(row['source_image'] for row in rows), set(keys))

    def test_image_csv_export_keeps_calibration_and_original_colors(self):
        self.load_fixture(); panel = self.app.phenotypes
        panel.scale_var.set('10'); panel.apply_calibration()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'traits.csv'
            with patch.object(phenotype_panel.filedialog, 'asksaveasfilename', return_value=str(path)):
                panel.export_image(); self.wait_measurements()
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertEqual(float(rows[0]['scale_px_per_mm']), 10.)
            self.assertEqual(float(rows[0]['mean_G']), 145.)
            self.assertIsNone(self.app._busy_win)


if __name__ == '__main__':
    unittest.main()
