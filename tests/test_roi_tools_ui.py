"""Native canvas drawing/manager roundtrips on synthetic data, without models."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_workspace_ui as fixtures
import color_filter
import roi_geometry as rg


class ROIToolTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.WorkspaceTests.setUpClass.__func__)
    tearDownClass = classmethod(fixtures.WorkspaceTests.tearDownClass.__func__)
    load_fixture = fixtures.WorkspaceTests.load_fixture

    def setUp(self):
        self.app.roi_tools.cancel()
        self.app.scale_tool.cancel()
        self.app.measurement_overlay.enabled.set(False)
        fixtures.WorkspaceTests.setUp(self)
        roi = self.app.roi_tools
        roi._images.clear(); roi._history.clear(); roi._metrics.clear(); roi._paths.clear()
        roi._key = roi.signature = roi.source = None
        roi._fingerprints.clear(); roi._scale = None
        roi.visible.set(True); roi.labels.set(True); roi.name.set('')
        roi.table.delete(*roi.table.get_children())
        panel = self.app.phenotypes
        panel._calibrations.clear(); panel._folder_scale = None
        panel.same_scale.set(False)
        self.app.batch_dir = None

    def tearDown(self):
        self.app.roi_tools.cancel()
        self.app.scale_tool.cancel()
        fixtures.WorkspaceTests.tearDown(self)

    def event(self, point):
        x, y = self.app.roi_tools.transform().to_canvas(point)
        return SimpleNamespace(x=x, y=y, widget=self.app.canvas)

    def click(self, point):
        roi = self.app.roi_tools
        roi.press(self.event(point)); roi.release(self.event(point))

    def add_curve(self):
        roi = self.app.roi_tools
        roi.begin('curve'); self.root.update()
        for point in ((30, 30), (60, 70), (90, 70)):
            self.click(point)
        self.assertTrue(roi.finish())
        self.root.update()
        return roi.records[-1]

    def test_tools_require_image_but_not_masks(self):
        roi = self.app.roi_tools
        roi.begin('curve'); self.assertEqual(roi.mode, 'none')
        self.load_fixture(); self.app.sr = None
        record = self.add_curve()
        self.assertAlmostEqual(rg.measurements(record, self.app.img.shape)['path_length_px'], 80)
        self.assertTrue(self.app.canvas.find_withtag('named_roi'))

    def test_curve_clicks_zoom_pan_fit_calibration_and_labels(self):
        self.load_fixture()
        roi = self.app.roi_tools
        self.add_curve()
        self.app.phenotypes.scale_var.set('10'); self.app.phenotypes.apply_calibration()
        self.assertIn('8 mm', roi._description(roi.records[0]))
        self.app._zoom_by(1.5); self.app._pan = [35, -12]; self.app._render_preview()
        self.root.geometry('1080x720'); self.root.update(); self.app._zoom_fit()
        self.assertIn('8 mm', roi._description(roi.records[0]))
        roi.labels.set(False); roi.draw()
        self.assertFalse(any(self.app.canvas.type(i) == 'text' for i in self.app.canvas.find_withtag('named_roi')))
        roi.visible.set(False); roi.draw()
        self.assertFalse(self.app.canvas.find_withtag('named_roi'))

    def test_curve_freehand_drag_and_undo_point(self):
        self.load_fixture(); roi = self.app.roi_tools
        roi.begin('curve'); self.root.update()
        roi.press(self.event((30, 30)))
        for point in ((40, 40), (50, 50), (60, 50)):
            roi.drag(self.event(point))
        roi.release(self.event((70, 60)))
        self.assertGreaterEqual(len(roi.points), 4)
        count = len(roi.points); roi.undo_point(); self.assertEqual(len(roi.points), count-1)
        self.assertTrue(roi.finish())

    def test_angle_real_canvas_bindings_and_vertex_second(self):
        self.load_fixture(); roi = self.app.roi_tools
        roi.begin('angle'); self.root.update()
        for point in ((40, 80), (40, 40), (80, 40)):
            e = self.event(point)
            self.app.canvas.event_generate('<ButtonPress-1>', x=round(e.x), y=round(e.y))
            self.root.update()
        self.assertEqual(roi.mode, 'none')
        self.assertEqual(len(roi.records), 1)
        self.assertAlmostEqual(rg.measurements(roi.records[0], self.app.img.shape)['angle_deg'], 90)
        self.assertTrue(any(self.app.canvas.type(i) == 'arc' for i in self.app.canvas.find_withtag('named_roi')))

    def test_polygon_finishes_and_rejects_crossed_border(self):
        self.load_fixture(); roi = self.app.roi_tools
        roi.begin('polygon'); self.root.update()
        for point in ((20, 20), (40, 40), (20, 40), (40, 20)):
            self.click(point)
        self.assertFalse(roi.finish()); self.assertEqual(len(roi.records), 0)
        roi.cancel(); roi.begin('polygon')
        for point in ((20, 20), (40, 20), (40, 40), (20, 40)):
            self.click(point)
        self.assertTrue(roi.finish())
        self.assertEqual(rg.measurements(roi.records[0], self.app.img.shape)['area_px2'], 441)

    def test_names_unique_rename_delete_and_roi_undo_independent_of_masks(self):
        _, masks = self.load_fixture(); roi = self.app.roi_tools
        first = self.add_curve(); second = self.add_curve()
        roi.table.selection_set(second['id']); roi.name.set(first['name']); roi.rename()
        self.assertNotEqual(roi.records[1]['name'], first['name'])
        roi.name.set('Stalk trace'); roi.rename()
        self.assertEqual(roi.records[1]['name'], 'Stalk trace')
        roi.delete(); self.assertEqual(len(roi.records), 1)
        roi.undo_edit(); self.assertEqual(roi.records[1]['name'], 'Stalk trace')
        roi.undo_edit(); self.assertEqual(roi.records[1]['name'], second['name'])
        self.assertEqual(len(self.app.sr.masks), len(masks))

    def test_mask_rois_are_exact_snapshots_with_estimate_flag(self):
        _, masks = self.load_fixture(); roi = self.app.roi_tools
        self.app.sr.masks[1]['meta'] = {'predicted': True}
        self.app.lb.selection_set(1); roi.from_masks(); self.root.update()
        self.assertEqual(roi.records[0]['kind'], 'mask')
        self.assertTrue(roi.records[0]['estimated'])
        fixtures.np.testing.assert_array_equal(rg.decode_mask(roi.records[0]['runs'], self.app.img.shape),
                                               masks[1]['segmentation'])
        original = roi.records[0]['runs'].copy()
        self.app.lb.selection_set(1); self.app.delete_selected_masks()
        self.assertEqual(roi.records[0]['runs'], original)

    def test_frame_navigation_crop_rotation_and_equal_copy_safety(self):
        self.load_fixture(); roi = self.app.roi_tools
        self.add_curve(); original = self.app.img
        self.app.img = original.copy(); self.app.show_image(self.app.img)
        self.assertEqual(len(roi.records), 1)
        self.app.img = original[10:80, 20:100].copy(); self.app.show_image(self.app.img)
        self.assertEqual(len(roi.records), 0)
        self.app.img = fixtures.np.rot90(original).copy(); self.app.show_image(self.app.img)
        self.assertEqual(len(roi.records), 0)
        self.app.img = original; self.app.show_image(original)
        self.assertEqual(len(roi.records), 1)
        self.app.img_path = '/synthetic/different.png'; self.app.show_image(original)
        self.assertEqual(len(roi.records), 0)
        self.app.img_path = '/synthetic/leaf-demo.png'; self.app.show_image(original)
        self.assertEqual(len(roi.records), 1)

    def test_unknown_view_and_tool_switch_cancel_draft_not_saved_rois(self):
        self.load_fixture(); roi = self.app.roi_tools
        self.add_curve(); roi.begin('curve'); self.click((20, 20))
        self.app.show_image(self.app.img[10:100, 10:100].copy())
        self.assertEqual(roi.mode, 'none'); self.assertEqual(len(roi.records), 1)
        self.assertFalse(self.app.canvas.find_withtag('named_roi'))
        roi.begin('curve'); self.app.scale_tool.activate()
        self.assertEqual(roi.mode, 'none')
        roi.begin('angle'); self.assertIsNone(self.app.scale_tool.source)
        self.app._crop_mode.set(True); self.app._set_crop_mode(); self.assertEqual(roi.mode, 'none')
        roi.begin('polygon'); self.app._set_edit_mode('select'); self.assertEqual(roi.mode, 'none')
        roi.begin('curve'); color_filter._enter_pick_mode(self.app); self.assertEqual(roi.mode, 'none')

    def test_escape_and_invalid_points_leave_source_untouched(self):
        self.load_fixture(); roi = self.app.roi_tools
        before = self.app.img.copy()
        roi.begin('curve'); roi.press(SimpleNamespace(x=-100, y=-100))
        self.assertFalse(roi.points)
        self.click((30, 30)); self.assertFalse(roi.finish())
        self.assertEqual(roi._escape(None), 'break')
        self.assertEqual(len(roi.records), 0)
        fixtures.np.testing.assert_array_equal(before, self.app.img)

    def test_json_save_load_csv_and_cancel_preserve_applied_scale(self):
        self.load_fixture(); roi = self.app.roi_tools; self.add_curve()
        original = list(roi.records)
        self.app.phenotypes.scale_var.set('10'); self.app.phenotypes.apply_calibration()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'named.json'; csv = Path(folder)/'named.csv'
            with patch('roi_tools.filedialog.asksaveasfilename', return_value=str(path)):
                roi.save()
            self.assertTrue(path.exists())
            roi.table.selection_set(original[0]['id']); roi.delete()
            self.app.phenotypes.scale_var.set('5'); self.app.phenotypes.apply_calibration()
            with patch('roi_tools.filedialog.askopenfilename', return_value=str(path)):
                roi.load()
            self.assertEqual(roi.records, original)
            self.assertEqual(self.app.phenotypes.scale_for(self.app.img_path), 5)
            self.assertIn('16 mm', roi._description(roi.records[0]))
            with patch('roi_tools.filedialog.asksaveasfilename', return_value=str(csv)):
                roi.export_csv()
            self.assertIn('path_length_mm', csv.read_text())
            with patch('roi_tools.filedialog.askopenfilename', return_value=str(path)), \
                    patch('roi_tools.messagebox.askyesno', return_value=False):
                roi.load()
            self.assertEqual(roi.records, original)

    def test_malformed_or_wrong_frame_import_does_not_replace_records(self):
        self.load_fixture(); roi = self.app.roi_tools; self.add_curve()
        original = list(roi.records)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'bad.json'
            rg.save_rois(path, roi.signature, roi.records)
            payload = json.loads(path.read_text()); payload['image']['sha256'] = 'not-this-image'
            path.write_text(json.dumps(payload))
            with patch('roi_tools.filedialog.askopenfilename', return_value=str(path)):
                roi.load()
            self.assertEqual(roi.records, original)

    def test_small_window_all_manager_actions_are_scroll_accessible(self):
        self.root.geometry('1080x720')
        roi = self.app.roi_tools; roi.open_panel()
        self.root.update()
        self.root.after(120, self.root.quit); self.root.mainloop()
        self.assertGreaterEqual(self.app.canvas.winfo_height(), 300)
        region = roi.host
        region.canvas.yview_moveto(1); self.root.update()
        last = region.content.winfo_children()[-1]
        top = region.canvas.canvasy(0)
        self.assertLessEqual(last.winfo_y()+last.winfo_height()-top, region.canvas.winfo_height()+2)
        self.assertGreater(last.winfo_height(), 20)
        for row in region.content.winfo_children():
            if isinstance(row, fixtures.FlowRow):
                for child in row.winfo_children():
                    if child.winfo_manager() == 'place':
                        self.assertLessEqual(child.winfo_x()+child.winfo_width(), row.winfo_width()+2)

    def test_unsupported_manual_input_does_not_break_image_viewer(self):
        self.load_fixture(); roi = self.app.roi_tools
        self.add_curve(); roi._fingerprints.clear()
        with patch('roi_tools.rg.image_signature', side_effect=ValueError('Unsupported ROI image dimensions')):
            self.app.show_image(self.app.img)
            self.assertIn('unavailable', roi.status.get())
            self.assertEqual(roi.mode, 'none')
            self.assertIsNotNone(self.app._tk_img_id)
        self.app._render_preview()
        self.assertEqual(len(roi.records), 1)


if __name__ == '__main__':
    unittest.main()
