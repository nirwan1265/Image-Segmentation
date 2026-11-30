"""Real Tk overlay lifecycle/export checks on synthetic masks, not inference."""

from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import test_workspace_ui as fixtures
import measurement_overlay as mo


class OverlayUITests(unittest.TestCase):
    setUpClass = classmethod(fixtures.WorkspaceTests.setUpClass.__func__)
    tearDownClass = classmethod(fixtures.WorkspaceTests.tearDownClass.__func__)
    load_fixture = fixtures.WorkspaceTests.load_fixture

    def setUp(self):
        self.app.measurement_overlay.enabled.set(False)
        self.app.scale_tool.cancel()
        fixtures.WorkspaceTests.setUp(self)
        panel = self.app.phenotypes
        panel._calibrations.clear(); panel._folder_scale = None
        panel._scale_path = None; panel.same_scale.set(False)
        overlay = self.app.measurement_overlay
        overlay.labels.set(True); overlay.scope.set('All regions')
        overlay.invalidate()
        self.app.batch_dir = None

    def tearDown(self):
        self.app.measurement_overlay.enabled.set(False)
        self.app.measurement_overlay.invalidate()
        fixtures.WorkspaceTests.tearDown(self)

    def wait(self):
        end = time.monotonic()+7
        overlay, panel = self.app.measurement_overlay, self.app.phenotypes
        while time.monotonic() < end:
            self.root.update()
            if not overlay._running and overlay._scheduled is None and not panel._jobs and panel._scheduled is None:
                return
            time.sleep(.01)
        self.fail('Background measurements did not complete')

    def enable(self):
        overlay = self.app.measurement_overlay
        overlay.enabled.set(True); overlay.toggle()
        self.wait()
        return overlay

    def test_enable_draw_and_hide_labels_without_hiding_axes(self):
        self.load_fixture()
        overlay = self.enable()
        self.assertTrue(self.app.canvas.find_withtag('measurement_overlay'))
        with patch.object(mo, 'overlay_layer', wraps=mo.overlay_layer) as render:
            overlay.labels.set(False); overlay.redraw()
            self.assertFalse(render.call_args.args[3])
        self.assertTrue(self.app.canvas.find_withtag('measurement_overlay'))
        overlay.enabled.set(False); overlay.toggle()
        self.assertFalse(self.app.canvas.find_withtag('measurement_overlay'))

    def test_mask_selection_stays_in_full_image_and_scope_filters(self):
        self.load_fixture(); overlay = self.enable()
        overlay.scope.set('Selected regions')
        self.app.lb.selection_set(1); self.app.on_select_mask(); self.root.update()
        self.assertIs(self.app._img_for_preview, self.app.sr.img_color)
        self.assertEqual([item.index for item in overlay.selected_annotations(overlay._annotations)], [1])
        self.app.lb.selection_clear(0, 'end'); overlay.redraw()
        self.assertFalse(self.app.canvas.find_withtag('measurement_overlay'))

    def test_wrong_preview_context_and_ruler_suppress_measurements(self):
        self.load_fixture(); overlay = self.enable()
        self.app.show_image(self.app.sr.img_color.copy())
        self.assertFalse(self.app.canvas.find_withtag('measurement_overlay'))
        self.app._workspace_view('regions')
        self.assertTrue(self.app.canvas.find_withtag('measurement_overlay'))
        self.app.scale_tool.activate(); self.root.update()
        self.assertFalse(self.app.canvas.find_withtag('measurement_overlay'))
        self.app.scale_tool.cancel(); overlay.redraw()
        self.assertTrue(self.app.canvas.find_withtag('measurement_overlay'))

    def test_ruler_cancel_restores_measurements_without_manual_redraw(self):
        self.load_fixture(); self.enable()
        self.app.scale_tool.activate()
        self.assertFalse(self.app.canvas.find_withtag('measurement_overlay'))
        self.app.scale_tool.cancel()
        self.assertTrue(self.app.canvas.find_withtag('measurement_overlay'))

    def test_zoom_pan_resize_use_actual_image_bounds(self):
        self.load_fixture(); overlay = self.enable()
        self.app._zoom_by(1.4); self.app._pan = [31, -19]
        self.root.geometry('1080x720'); self.root.update()
        with patch.object(mo, 'overlay_layer', wraps=mo.overlay_layer) as render:
            overlay.redraw()
            sx, sy, tx, ty = render.call_args.args[2]
            left, top, right, bottom = self.app.canvas.bbox(self.app._tk_img_id)
            self.assertEqual((tx, ty), (left, top))
            self.assertAlmostEqual(sx, (right-left)/320)
            self.assertAlmostEqual(sy, (bottom-top)/240)
        self.assertEqual(len(overlay._annotations), 2)

    def test_calibration_and_edits_recompute_without_stale_values(self):
        self.load_fixture(); overlay = self.enable()
        self.app.phenotypes.scale_var.set('10'); self.app.phenotypes.apply_calibration()
        self.wait()
        self.assertIn('mm^2', overlay._annotations[0].lines[3])
        self.app.lb.selection_set(1); self.app.delete_selected_masks(); self.wait()
        self.assertEqual(len(overlay._annotations), 1)
        self.app.undo(); self.wait()
        self.assertEqual(len(overlay._annotations), 2)

    def test_feature_flags_do_not_remove_overlay_dimensions(self):
        self.load_fixture()
        self.app.ph_none.set(True)
        overlay = self.enable()
        self.assertIn('PCA length:', overlay._annotations[0].lines[1])

    def test_export_uses_selected_scope_labels_and_original_not_preview(self):
        image, _ = self.load_fixture(); overlay = self.enable()
        overlay.scope.set('Selected regions'); overlay.labels.set(False)
        self.app.lb.selection_set(1)
        self.app.show_image(self.app.sr.img_color[30:100, 30:100].copy())
        original = self.app.sr.img_color.copy()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'report.png'
            with patch('measurement_overlay.filedialog.asksaveasfilename', return_value=str(path)), \
                    patch.object(mo, 'save_annotated', wraps=mo.save_annotated) as save:
                overlay.export(); self.wait()
                self.assertTrue(path.exists())
                self.assertEqual([item.index for item in save.call_args.args[2]], [1])
                self.assertFalse(save.call_args.args[3])
                fixtures.np.testing.assert_array_equal(save.call_args.args[1], original)
            with fixtures.Image.open(path) as report:
                self.assertEqual(report.size, (image.shape[1], image.shape[0]))
        fixtures.np.testing.assert_array_equal(self.app.sr.img_color, original)

    def test_export_cancel_missing_selection_and_missing_masks(self):
        overlay = self.app.measurement_overlay
        overlay.export()
        self.load_fixture()
        self.wait()
        with patch('measurement_overlay.filedialog.asksaveasfilename', return_value='') as ask:
            overlay.scope.set('Selected regions'); overlay.export(); ask.assert_not_called()
            overlay.scope.set('All regions'); overlay.export(); ask.assert_called_once()
        self.assertFalse(self.app.phenotypes._jobs)

    def test_invalid_mask_reports_error_no_misaligned_annotations(self):
        self.load_fixture()
        self.app.sr.masks[0]['segmentation'] = fixtures.np.ones((5, 5), bool)
        self.app._rebuild_mask_list()
        overlay = self.enable()
        self.assertIn('mismatch', overlay.status.get())
        self.assertFalse(self.app.canvas.find_withtag('measurement_overlay'))

    def test_stale_worker_result_is_discarded_after_recalibration(self):
        self.load_fixture(); self.wait()
        overlay = self.app.measurement_overlay
        overlay.enabled.set(True)
        self.app.show_image(self.app.sr.img_color)
        with patch.object(self.app.phenotypes, '_launch') as launch:
            overlay._calculate()
            work, done = launch.call_args.args
            old_annotations = work()
        panel = self.app.phenotypes
        panel.scale_var.set('10'); panel.apply_calibration()
        done(old_annotations, None)
        self.assertIsNone(overlay._key)
        self.assertEqual(overlay._annotations, [])
        self.wait()
        self.assertIn('mm^2', overlay._annotations[0].lines[3])

    def test_export_failure_is_visible_and_busy_window_closes(self):
        self.load_fixture(); self.wait()
        with tempfile.TemporaryDirectory() as folder:
            with patch('measurement_overlay.filedialog.asksaveasfilename', return_value=str(Path(folder)/'report.png')), \
                    patch.object(mo, 'save_annotated', side_effect=OSError('Disk full')):
                self.app.measurement_overlay.export(); self.wait()
                self.assertIn('Disk full', mo.messagebox.showerror.call_args.args[1])
                self.assertIsNone(self.app._busy_win)


if __name__ == '__main__':
    unittest.main()
