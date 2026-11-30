"""Three focused filename-search examples; inference is mocked."""

import unittest
from unittest.mock import patch

import test_folder_preview_dropdown_ui as fixtures
from test_folder_exports_ui import drain_folder


class FolderPreviewSearchUITests(unittest.TestCase):
    setUpClass = classmethod(fixtures.FolderPreviewDropdownUITests.setUpClass.__func__)
    tearDownClass = classmethod(fixtures.FolderPreviewDropdownUITests.tearDownClass.__func__)
    tearDown = fixtures.FolderPreviewDropdownUITests.tearDown
    setUp = fixtures.FolderPreviewDropdownUITests.setUp
    load_fixture = fixtures.FolderPreviewDropdownUITests.load_fixture
    inputs = fixtures.FolderPreviewDropdownUITests.inputs
    run_sam = fixtures.FolderPreviewDropdownUITests.run_sam
    wait_for = fixtures.FolderPreviewDropdownUITests.wait_for
    wait_loaded = fixtures.FolderPreviewDropdownUITests.wait_loaded
    held_batch = fixtures.FolderPreviewDropdownUITests.held_batch
    jump = fixtures.FolderPreviewDropdownUITests.jump
    choices = fixtures.FolderPreviewDropdownUITests.choices
    names = ('maize_A.png', 'maize_B.png', 'bean_C.png')

    def test_case_insensitive_substring_and_clear_preserve_preview(self):
        image, masks, _ = self.inputs(self.names)
        self.run_sam(image, masks)
        controller = self.app.folder_exports; view = controller.preview
        view.zoom(1.25); payload, zoom = view.payload, view._zoom
        with patch.object(self.app, '_segment_sync_for_array') as infer:
            view.search_var.set('  mAiZe  '); self.root.update()
            self.assertEqual(view._visible_indices, [0, 1])
            self.assertTrue(all('maize_' in label for label in self.choices(view)))
            self.assertIn('2 matches', view.position_text.get())
            self.assertEqual(view.image_picker.current(), -1)
            self.assertIn('not in filter', view.image_picker.get())
            view.clear_search_button.invoke(); self.root.update()
            self.assertEqual(view._visible_indices, [0, 1, 2])
            self.assertEqual(view.image_picker.current(), 2)
            self.assertIs(view.payload, payload); self.assertEqual(view._zoom, zoom)
            self.assertTrue(view.following)
            infer.assert_not_called()
        controller.window.geometry('740x560'); self.root.update()
        self.assertTrue(view.search_entry.winfo_ismapped())
        self.assertGreater(view.search_entry.winfo_width(), 50)
        self.assertTrue(view.clear_search_button.winfo_ismapped())

    def test_filtered_first_choice_maps_to_actual_third_image(self):
        image, masks, _ = self.inputs(self.names)
        output, _ = self.run_sam(image, masks); view = self.app.folder_exports.preview
        before = (output/'batch_results.json').read_bytes()
        view.previous(); self.wait_loaded(view)
        view.search_var.set('BEAN')
        self.assertEqual(view._visible_indices, [2])
        self.assertIn('0003 | bean_C.png', self.choices(view)[0])
        with patch.object(self.app, '_segment_sync_for_array') as infer:
            self.jump(view, 0); self.wait_loaded(view)
            self.assertEqual(view.history_index, 2)
            self.assertEqual(view.image_picker.current(), 0)
            self.assertIn('bean_C.png', view.title_text.get())
            self.assertFalse(view.following)
            view.previous(); self.wait_loaded(view)
            self.assertEqual(view.history_index, 1)
            self.assertEqual(view.image_picker.current(), -1)
            view.live(); self.wait_loaded(view)
            self.assertEqual(view.image_picker.current(), 0)
            self.assertTrue(view.following)
            infer.assert_not_called()
        self.assertEqual((output/'batch_results.json').read_bytes(), before)

    def test_no_match_then_incoming_match_without_pausing_batch(self):
        with self.held_batch(self.names) as (view, release, output, infer):
            view.search_var.set('bean')
            self.assertEqual(self.choices(view), ())
            self.assertTrue(view.image_picker.instate(['disabled']))
            self.assertIn('No matching', view.image_picker.get())
            self.assertIn('maize_B.png', view.title_text.get())
            self.assertTrue(view.following)
            release.set(); drain_folder(self.app)
            self.assertEqual(view._visible_indices, [2])
            self.assertEqual(view.image_picker.current(), 0)
            self.assertIn('bean_C.png', view.title_text.get())
            self.assertEqual(view.search_var.get(), 'bean')
            self.assertTrue(view.image_picker.instate(['readonly', '!disabled']))
            view.search_var.set('Saved')
            self.assertEqual(self.choices(view), ())  # Status text is not a filename.
            self.assertIsNotNone(view._photo)
            view.clear_search_button.invoke()
            self.assertEqual(len(self.choices(view)), 3)
            self.assertEqual(infer.call_count, 3)


if __name__ == '__main__':
    unittest.main()
