"""Tk workspace regressions. Run with a GUI-capable Python environment.

These tests use synthetic images/masks, not model inference or user datasets.
No checkpoints are loaded, no training process runs, and exports go to tempdirs.
"""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

try:
    import tkinter as tk
    import numpy as np
    import cv2
    from PIL import Image
    from gui_app import LeafSegmenterGUI, SegResult
    from workspace_ui import FlowRow
except ImportError as exc:
    raise unittest.SkipTest(f'GUI dependencies unavailable: {exc}')


class WorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.root = tk.Tk()
        except tk.TclError as exc:
            raise unittest.SkipTest(f'Graphical Tk session unavailable: {exc}')
        cls.errors = []
        cls.root.report_callback_exception = lambda _type, value, _tb: cls.errors.append(str(value))
        cls.app = LeafSegmenterGUI(cls.root)
        cls.root.update()
        # Exercise the gallery/preview callbacks scheduled after construction.
        cls.root.after(160, cls.root.quit)
        cls.root.mainloop()

    @classmethod
    def tearDownClass(cls):
        cls.root.destroy()

    def setUp(self):
        self.dialogs = patch.multiple('gui_app.messagebox',
            showinfo=Mock(), showwarning=Mock(), showerror=Mock(), askyesno=Mock(return_value=True))
        self.dialogs.start()
        self.addCleanup(self.dialogs.stop)
        app = self.app
        if app.workspace._focus_mode:
            app.workspace.toggle_focus()
        self.root.geometry('1448x875')
        app.workspace.pages.select(0)
        app.workspace.settings_tabs.select(0)
        app.workspace.inspector_tabs.select(0)
        app.sr = None
        app.img = app.img_orig = app.img_preview = app._img_for_preview = None
        app.img_path = None
        app._picks.clear()
        app._undo_stack.clear()
        app._rebuild_mask_list()
        app._render_preview()
        self.root.update()

    def tearDown(self):
        self.root.update()
        self.assertEqual(self.errors, [], f'Tk callback errors: {self.errors}')

    def load_fixture(self):
        app = self.app
        image = np.full((240, 320, 3), (235, 239, 232), dtype=np.uint8)
        masks = []
        for center in ((90, 100), (225, 145)):
            binary = np.zeros(image.shape[:2], dtype=np.uint8)
            cv2.ellipse(binary, center, (42, 65), 20, 0, 360, 1, -1)
            image[binary > 0] = (88, 145, 52)
            masks.append(dict(segmentation=binary.astype(bool), area=int(binary.sum()),
                              bbox=list(cv2.boundingRect(binary))))
        app.img = image.copy()
        app.img_orig = image.copy()
        app.img_path = '/synthetic/leaf-demo.png'
        app.sr = SegResult(masks, image.copy(), image.copy(), False)
        app._rebuild_mask_list()
        app.show_image(image)
        self.root.update()
        return image, masks

    def test_all_four_workspaces_are_present(self):
        titles = [self.app.workspace.pages.tab(t, 'text') for t in self.app.workspace.pages.tabs()]
        self.assertEqual(len(titles), 4)
        for index in range(4):
            self.app.workspace.pages.select(index)
            self.root.update()
            self.assertGreater(self.root.nametowidget(self.app.workspace.pages.select()).winfo_height(), 500)
        action = Mock()
        self.app.workspace.in_segmentation(action)
        action.assert_called_once_with()
        self.assertEqual(self.app.workspace.pages.index('current'), 0)

    def test_empty_state_and_canvas_size(self):
        self.assertEqual(self.app.workspace.empty.winfo_manager(), 'place')
        self.assertGreater(self.app.canvas.winfo_width(), 600)
        self.assertGreater(self.app.canvas.winfo_height(), 400)

    def test_small_window_retains_workable_canvas(self):
        self.root.geometry('1080x720')
        self.root.update()
        self.assertGreaterEqual(self.app.canvas.winfo_width(), 450)
        self.assertGreaterEqual(self.app.canvas.winfo_height(), 300)

    def test_focus_mode_restores_all_panes(self):
        original_width = self.app.canvas.winfo_width()
        self.app.workspace.toggle_focus()
        self.root.update()
        self.assertEqual(len(self.app.workspace.columns.panes()), 1)
        self.assertGreater(self.app.canvas.winfo_width(), original_width)
        self.app.workspace.toggle_focus()
        self.root.update()
        self.assertEqual(len(self.app.workspace.columns.panes()), 3)

    def test_document_and_zoom_labels(self):
        self.load_fixture()
        self.assertEqual(self.app.workspace.empty.winfo_manager(), '')
        self.assertEqual(self.app.workspace.document_name.cget('text'), 'leaf-demo.png')
        self.assertEqual(self.app.workspace.image_info.cget('text'), '320 x 240 px')
        self.assertIn('FIT', self.app.workspace.zoom_info.cget('text'))
        self.app._zoom_by(1.25)
        self.assertNotIn('FIT', self.app.workspace.zoom_info.cget('text'))

    def test_inspector_shows_selected_region(self):
        _, masks = self.load_fixture()
        self.app.lb.selection_set(1)
        self.app.on_select_mask()
        self.app.workspace.refresh_regions()
        self.assertEqual(self.app.workspace.region_title.cget('text'), 'Region 001')
        self.assertIn(f'{masks[1]["area"]:,}', self.app.workspace.region_details.cget('text'))
        self.assertIn('2 regions', self.app.workspace.region_count.cget('text'))

    def test_selection_survives_changing_workspaces(self):
        self.load_fixture()
        self.app.lb.selection_set(1)
        self.app.workspace.pages.select(2)
        self.root.update()
        self.assertEqual(self.app.lb.curselection(), (1,))
        self.app._preview_leaf_completion()
        self.assertEqual(self.app._leaf_preview_idx, 1)
        self.assertEqual(self.app._leaf_preview_base.shape, self.app.sr.masks[1]['segmentation'].shape)
        canvas = self.app._leaf_comp_canvas
        item = canvas.find_all()[-1]
        self.assertEqual(canvas.coords(item), [canvas.winfo_width() // 2, canvas.winfo_height() // 2])

    def test_multi_selection_area_is_explicitly_summed(self):
        self.load_fixture()
        self.app.lb.selection_set(0, 1)
        self.app.workspace.refresh_regions()
        self.assertIn('2 regions selected', self.app.workspace.region_title.cget('text'))
        self.assertIn('twice', self.app.workspace.region_details.cget('text'))

    def test_original_and_overlay_views_do_not_mutate_source(self):
        image, masks = self.load_fixture()
        before = [m['segmentation'].copy() for m in masks]
        self.app._workspace_view('regions')
        self.app._workspace_view('original')
        np.testing.assert_array_equal(self.app._img_for_preview, image)
        for old, mask in zip(before, masks):
            np.testing.assert_array_equal(old, mask['segmentation'])

    def test_mask_export_preserves_full_canvas_and_matching_crops(self):
        image, masks = self.load_fixture()
        self.app.save_mask_full.set(True)
        self.app.save_mask_crop.set(True)
        with tempfile.TemporaryDirectory() as folder:
            rows = self.app._export_masks([1], Path(folder))
            self.assertEqual(len(rows), 1)
            with Image.open(rows[0]['mask_png']) as full, \
                 Image.open(rows[0]['mask_crop_png']) as cropped, \
                 Image.open(rows[0]['crop_png']) as rgba:
                self.assertEqual(full.size, (image.shape[1], image.shape[0]))
                self.assertEqual(cropped.size, tuple(rows[0]['crop_bbox'][2:]))
                self.assertGreater(cropped.width, masks[1]['bbox'][2])
                self.assertEqual(cropped.size, rgba.size)
                self.assertEqual(rgba.mode, 'RGBA')

    def test_delete_and_undo_still_restore_masks(self):
        self.load_fixture()
        self.app.lb.selection_set(1)
        self.app.delete_selected_masks()
        self.assertEqual(len(self.app.sr.masks), 1)
        self.app.undo()
        self.assertEqual(len(self.app.sr.masks), 2)

    def test_sidebar_rows_wrap_without_horizontal_clipping(self):
        self.root.geometry('1080x720')
        self.root.update()
        self.app._advanced_adjustments.opened = True
        self.app._advanced_adjustments._refresh()
        for index in range(3):
            self.app.workspace.settings_tabs.select(index)
            self.root.update()
            selected = self.root.nametowidget(self.app.workspace.settings_tabs.select())
            pending = [selected]
            while pending:
                widget = pending.pop()
                pending.extend(widget.winfo_children())
                if isinstance(widget, FlowRow) and widget.winfo_width() > 80:
                    for child in widget.winfo_children():
                        if child.winfo_manager() == 'place':
                            self.assertLessEqual(child.winfo_x() + child.winfo_width(),
                                                 widget.winfo_width() + 2,
                                                 f'{child} clipped in {widget}')

    def test_inference_disclosure_does_not_reset_values(self):
        threshold = self.app.target_tipseg_thresh.get()
        self.app._inference_settings.toggle()
        self.app._inference_settings.toggle()
        self.assertEqual(self.app.target_tipseg_thresh.get(), threshold)
        self.assertFalse(self.app.target_tipseg_keep_largest.get())

    def test_color_filter_controls_wrap_in_small_inspector(self):
        self.root.geometry('1080x720')
        self.app.workspace.inspector_tabs.select(1)
        self.root.update()
        pending = [self.app.workspace.filter_host]
        while pending:
            widget = pending.pop()
            pending.extend(widget.winfo_children())
            if isinstance(widget, FlowRow) and widget.winfo_width() > 80:
                for child in widget.winfo_children():
                    if child.winfo_manager() == 'place':
                        self.assertLessEqual(child.winfo_x() + child.winfo_width(),
                                             widget.winfo_width() + 2)

    def test_training_launcher_uses_modular_backend(self):
        with tempfile.TemporaryDirectory() as folder:
            images = Path(folder) / 'images'
            masks = Path(folder) / 'masks'
            images.mkdir()
            masks.mkdir()
            Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(images / 'sample.png')
            self.app.target_images_dir = images
            self.app.target_masks_dir = masks
            with patch.object(self.app, '_ensure_target_dirs', return_value=True), \
                 patch('gui_app.subprocess.Popen') as popen, \
                 patch('gui_app.threading.Thread'):
                self.app._launch_target_training()
                command = popen.call_args.args[0]
                expected = str(Path(__file__).resolve().parents[1] / 'app' / 'tip_segmenter_trainer.py')
                self.assertIn(expected, command)


if __name__ == '__main__':
    unittest.main()
