"""Ruler math and real Tk interactions; no model inference or user images."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_workspace_ui as fixtures
from scale_tool import ImageCanvasTransform, reference_scale
import color_filter


class ScaleMathTests(unittest.TestCase):
    def test_diagonal_reference(self):
        distance, scale = reference_scale((10, 20), (100, 140), 10)
        self.assertEqual(distance, 150)
        self.assertEqual(scale, 15)

    def test_invalid_lengths(self):
        for length in ('', 'abc', 0, -1, 'nan', 'inf', True, None, 5e-324):
            with self.subTest(length=length), self.assertRaises(ValueError):
                reference_scale((0, 0), (100, 0), length)

    def test_invalid_pixel_distances(self):
        for end in ((0, 0), (.1, .1), (math.inf, 0), (math.nan, 0)):
            with self.subTest(end=end), self.assertRaises(ValueError):
                reference_scale((0, 0), end, 10)

    def test_odd_resize_roundtrip_and_outside_rejection(self):
        transform = ImageCanvasTransform(1003, 777, -27, 13, 519, 401)
        point = (123.456, 456.789)
        actual = transform.to_image(*transform.to_canvas(point))
        for expected, result in zip(point, actual):
            self.assertAlmostEqual(expected, result)
        self.assertIsNone(transform.to_image(-28, 20))
        self.assertIsNone(transform.to_image(493, 20))
        self.assertIsNone(transform.to_image(0, 415))


class ScaleToolTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.WorkspaceTests.setUpClass.__func__)
    tearDownClass = classmethod(fixtures.WorkspaceTests.tearDownClass.__func__)
    load_fixture = fixtures.WorkspaceTests.load_fixture

    def setUp(self):
        self.app.scale_tool.cancel()
        fixtures.WorkspaceTests.setUp(self)
        panel = self.app.phenotypes
        panel._calibrations.clear()
        panel._folder_scale = None
        panel._scale_path = None
        panel.same_scale.set(False)
        panel.scale_var.set('')
        self.app.batch_dir = None

    def tearDown(self):
        self.app.scale_tool.cancel()
        fixtures.WorkspaceTests.tearDown(self)

    def begin(self):
        self.load_fixture()
        self.app.scale_tool.activate()
        self.root.update()
        return self.app.scale_tool

    def event(self, point):
        x, y = self.app.scale_tool.transform().to_canvas(point)
        return SimpleNamespace(x=x, y=y)

    def draw(self, start=(40, 50), end=(190, 50)):
        tool = self.app.scale_tool
        tool.press(self.event(start))
        tool.motion(self.event(end))
        tool.release(self.event(end))
        self.root.update()

    def test_requires_image_not_masks(self):
        tool = self.app.scale_tool
        tool.activate()
        self.assertFalse(self.app._scale_mode.get())
        self.load_fixture()
        self.app.sr = None
        tool.activate(); self.root.update()
        self.draw()
        tool.length_var.set('10')
        self.assertTrue(tool.apply())
        self.assertAlmostEqual(self.app.phenotypes.scale_for(self.app.img_path), 15)

    def test_drag_applies_scale_and_recalculates_traits(self):
        tool = self.begin()
        original = self.app.sr.img_color.copy()
        masks = [m['segmentation'].copy() for m in self.app.sr.masks]
        self.draw()
        self.assertIsNotNone(tool.dialog)
        self.assertEqual(str(tool.apply_button.cget('state')), 'disabled')
        tool.length_var.set('10')
        self.assertIn('15 px/mm', tool.result_var.get())
        self.assertTrue(tool.apply())
        self.assertAlmostEqual(self.app.phenotypes.scale_for(self.app.img_path), 15)
        self.assertIsNone(tool.dialog)
        fixtures.np.testing.assert_array_equal(self.app.sr.img_color, original)
        for actual, expected in zip(self.app.sr.masks, masks):
            fixtures.np.testing.assert_array_equal(actual['segmentation'], expected)
        import time
        deadline = time.monotonic() + 5
        while not self.app.phenotypes.rows and time.monotonic() < deadline:
            self.root.update(); time.sleep(.01)
        row = self.app.phenotypes.rows[0]
        self.assertAlmostEqual(row['area_mm2'], row['area_px2'] / 225)

    def test_two_clicks_with_real_canvas_bindings(self):
        tool = self.begin()
        for point in ((40, 50), (190, 50)):
            e = self.event(point)
            self.app.canvas.event_generate('<ButtonPress-1>', x=round(e.x), y=round(e.y))
            self.app.canvas.event_generate('<ButtonRelease-1>', x=round(e.x), y=round(e.y))
            self.root.update()
        self.assertIsNotNone(tool.dialog)
        self.assertAlmostEqual(math.dist(tool.start, tool.end), 150, delta=1)

    def test_zoom_pan_fit_resize_keep_source_distance(self):
        tool = self.begin()
        tool.press(self.event((40, 50)))
        tool.motion(self.event((190, 170)))
        expected = math.hypot(150, 120)
        for zoom in (1.37, .73):
            self.app._zoom_by(zoom)
            self.app._pan = [23, -17]
            self.app._render_preview()
            self.root.geometry('1080x720'); self.root.update()
            actual = tool.transform().to_image(*tool.transform().to_canvas(tool.end))
            self.assertAlmostEqual(actual[0], 190)
            self.assertAlmostEqual(math.dist(tool.start, tool.end), expected)
            self.assertTrue(self.app.canvas.find_withtag('scale_reference'))
        self.app._zoom_fit()
        self.assertAlmostEqual(math.dist(tool.start, tool.end), expected)

    def test_cancel_and_invalid_input_preserve_previous_calibration(self):
        tool = self.begin()
        panel = self.app.phenotypes
        panel.scale_var.set('7'); panel.apply_calibration()
        self.draw()
        for value in ('-2', 'NaN', '0', 'words'):
            tool.length_var.set(value)
            self.assertFalse(tool.apply())
            self.assertEqual(panel.scale_for(self.app.img_path), 7)
        tool.cancel()
        self.assertEqual(panel.scale_for(self.app.img_path), 7)
        self.assertEqual(panel.scale_var.get(), '7')
        self.assertFalse(self.app.canvas.find_withtag('scale_reference'))

    def test_declined_folder_confirmation_does_not_apply(self):
        tool = self.begin()
        panel = self.app.phenotypes
        panel.scale_var.set('7'); panel.apply_calibration()
        panel.same_scale.set(True)
        self.draw()
        tool.length_var.set('10')
        with patch('phenotype_panel.messagebox.askyesno', return_value=False):
            self.assertFalse(tool.apply())
        self.assertEqual(panel.scale_for(self.app.img_path), 7)
        self.assertEqual(panel.scale_var.get(), '7')
        self.assertIsNotNone(tool.dialog)
        self.assertIsNone(panel._folder_scale)

    def test_outside_and_zero_line_do_not_open_dialog(self):
        tool = self.begin()
        tool.press(SimpleNamespace(x=-1000, y=-1000))
        tool.release(SimpleNamespace(x=-1000, y=-1000))
        self.assertIsNone(tool.start)
        for _ in range(2):
            tool.press(self.event((50, 50)))
            tool.release(self.event((50, 50)))
        self.assertIsNone(tool.dialog)
        self.assertTrue(self.app._scale_mode.get())

    def test_modes_and_escape(self):
        tool = self.begin()
        self.app._crop_mode.set(True); self.app._set_crop_mode()
        self.assertIsNone(tool.source)
        tool.activate()
        self.assertFalse(self.app._crop_mode.get())
        self.app._set_edit_mode('select')
        self.assertIsNone(tool.source)
        tool.activate()
        self.assertEqual(self.app._edit_mode.get(), 'none')
        color_filter._enter_pick_mode(self.app)
        self.assertIsNone(tool.source)
        tool.activate()
        self.assertFalse(self.app._color_pick_active)
        self.assertEqual(tool._escape(None), 'break')
        self.assertFalse(self.app._scale_mode.get())

    def test_changed_source_or_crop_view_cancels_dialog(self):
        tool = self.begin()
        self.draw()
        self.app.show_image(self.app.sr.img_color[10:80, 10:80].copy())
        self.assertIsNone(tool.dialog)
        self.assertIsNone(tool.source)
        tool.activate(); self.root.update()
        self.draw()
        self.app.img_path = '/synthetic/another.png'
        self.app._render_preview()
        self.assertIsNone(tool.dialog)
        self.assertIsNone(self.app.phenotypes.scale_for(self.app.img_path))

    def test_redraw_and_switch_from_selected_crop(self):
        self.load_fixture()
        self.app.show_image(self.app.img[20:100, 30:130].copy())
        tool = self.app.scale_tool
        tool.activate(); self.root.update()
        self.assertIs(self.app._img_for_preview, self.app.sr.img_color)
        self.draw()
        tool.activate(); self.root.update()
        self.assertIsNone(tool.dialog)
        self.assertIsNone(tool.start)
        self.assertTrue(self.app._scale_mode.get())

    def test_before_masks_image_navigation_updates_calibration_display(self):
        self.load_fixture()
        self.app.sr = None
        panel = self.app.phenotypes
        panel.scale_var.set('12'); panel.apply_calibration()
        self.app.img_path = '/synthetic/new-unsegmented.png'
        self.app.show_image(self.app.img)
        self.assertEqual(panel.scale_var.get(), '')
        self.assertIsNone(panel.scale_for(self.app.img_path))

    def test_reference_replaced_during_drawing_cannot_be_applied(self):
        tool = self.begin()
        self.draw()
        self.app.img = self.app.img.copy()
        self.assertFalse(tool.apply())
        self.assertIsNone(tool.dialog)
        self.assertIsNone(self.app.phenotypes.scale_for(self.app.img_path))

    def test_toolbar_scale_visible_at_small_window(self):
        self.root.geometry('1080x720'); self.root.update()
        def descendants(widget):
            for child in widget.winfo_children():
                yield child
                yield from descendants(child)
        buttons = [w for w in descendants(self.app.root)
                   if isinstance(w, fixtures.tk.ttk.Checkbutton) and w.cget('text') == 'Scale']
        self.assertEqual(len(buttons), 1)
        button = buttons[0]
        self.assertGreater(button.winfo_width(), 20)
        self.assertLessEqual(button.winfo_x() + button.winfo_width(), button.master.winfo_width())


if __name__ == '__main__':
    unittest.main()
