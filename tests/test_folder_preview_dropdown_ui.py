"""Direct jumps use the existing pinned, asynchronous history without inference."""

import json
import threading
import unittest
from unittest.mock import patch

from PIL import Image
import test_folder_preview_history_ui as fixtures
import folder_preview
from folder_preview import ReportPreview
from test_folder_exports_ui import drain_folder


class FolderPreviewDropdownUITests(unittest.TestCase):
    setUpClass = classmethod(fixtures.FolderPreviewHistoryUITests.setUpClass.__func__)
    tearDownClass = classmethod(fixtures.FolderPreviewHistoryUITests.tearDownClass.__func__)
    tearDown = fixtures.FolderPreviewHistoryUITests.tearDown
    setUp = fixtures.FolderPreviewHistoryUITests.setUp
    load_fixture = fixtures.FolderPreviewHistoryUITests.load_fixture
    inputs = fixtures.FolderPreviewHistoryUITests.inputs
    run_sam = fixtures.FolderPreviewHistoryUITests.run_sam
    wait_for = fixtures.FolderPreviewHistoryUITests.wait_for
    wait_loaded = fixtures.FolderPreviewHistoryUITests.wait_loaded
    held_batch = fixtures.FolderPreviewHistoryUITests.held_batch

    def jump(self, view, index):
        view.image_picker.current(index)
        view.image_picker.event_generate('<<ComboboxSelected>>')
        self.root.update()

    def choices(self, view):
        return tuple(view.image_picker['values'])

    def test_empty_disabled_and_first_result_readonly_without_disabling_live(self):
        with self.held_batch(('one.png',), hold_at=1) as (view, release, output, infer):
            self.assertTrue(view.image_picker.instate(['disabled']))
            self.assertEqual(self.choices(view), ())
            view._choose_image()
            self.assertEqual(view.history_index, -1)
            release.set(); drain_folder(self.app)
            self.assertTrue(view.image_picker.instate(['readonly', '!disabled']))
            self.assertEqual(len(self.choices(view)), 1)
            self.assertEqual(view.image_picker.current(), 0)
            self.assertTrue(view.following)
            self.jump(view, 0); self.wait_loaded(view)
            self.assertFalse(view.following)
            self.assertIn('one.png', view.title_text.get())

    def test_jump_during_inference_remains_pinned_as_new_choice_arrives(self):
        with self.held_batch() as (view, release, output, infer):
            current_sr, current_path = self.app.sr, self.app.img_path
            saved = (output/'one'/'one_annotated.png').read_bytes()
            self.jump(view, 0); self.wait_loaded(view)
            self.assertIn('one.png', view.title_text.get())
            self.assertIn('Reviewing', view.position_text.get())
            view.zoom(1.25); payload, zoom = view.payload, view._zoom
            self.assertIs(self.app.sr, current_sr); self.assertEqual(self.app.img_path, current_path)
            release.set(); drain_folder(self.app)
            self.assertEqual(len(self.choices(view)), 3)
            self.assertEqual(view.image_picker.current(), 0)
            self.assertIs(view.payload, payload); self.assertEqual(view._zoom, zoom)
            self.assertEqual(infer.call_count, 3)
            self.assertEqual(json.loads((output/'batch_results.json').read_text())['n_images'], 3)
            self.assertEqual((output/'one'/'one_annotated.png').read_bytes(), saved)

    def test_previous_next_live_and_direct_jumps_stay_synchronized(self):
        image, masks, _ = self.inputs(('one.png', 'two.png', 'three.png'))
        self.run_sam(image, masks); view = self.app.folder_exports.preview
        self.assertEqual(view.image_picker.current(), 2)
        view.previous_button.invoke(); self.wait_loaded(view)
        self.assertEqual(view.image_picker.current(), 1)
        self.jump(view, 0); self.wait_loaded(view)
        self.assertEqual(view.history_index, 0)
        self.assertTrue(view.previous_button.instate(['disabled']))
        view.next_button.invoke(); self.wait_loaded(view)
        self.assertEqual(view.image_picker.current(), 1)
        self.jump(view, 2); self.wait_loaded(view)
        self.assertFalse(view.following)
        view.live_button.invoke(); self.wait_loaded(view)
        self.assertEqual(view.image_picker.current(), 2)
        self.assertTrue(view.following)

    def test_equal_filenames_have_distinct_choices_and_load_correct_report(self):
        (self.root_dir/'a').mkdir(); (self.root_dir/'b').mkdir()
        image, masks, _ = self.inputs(('a/leaf.png', 'b/leaf.png'))
        self.run_sam(image, masks); view = self.app.folder_exports.preview
        choices = self.choices(view)
        self.assertEqual(len(set(choices)), 2)
        self.assertTrue(all('leaf.png' in value for value in choices))
        self.assertNotEqual(view.history[0].item['annotated_png'], view.history[1].item['annotated_png'])
        original = folder_preview.load_report
        with patch('folder_preview.load_report', wraps=original) as read:
            self.jump(view, 0); self.wait_loaded(view)
            self.assertEqual(read.call_args.args[1]['annotated_png'], view.history[0].item['annotated_png'])
            self.jump(view, 1); self.wait_loaded(view)
            self.assertEqual(read.call_args.args[1]['annotated_png'], view.history[1].item['annotated_png'])

    def test_reused_repaired_and_failed_choices_are_labeled_and_reviewable(self):
        image, masks, _ = self.inputs()
        output, _ = self.run_sam(image, masks)
        old_view = self.app.folder_exports.preview
        (output/'one'/'one_phenotypes.csv').unlink()
        _, infer = self.run_sam(image, masks); infer.assert_not_called()
        self.assertEqual(old_view._choice_labels, [])
        view = self.app.folder_exports.preview
        self.assertEqual(len(self.choices(view)), 2)
        self.assertTrue(any('Reused' in label for label in self.choices(view)))
        self.assertTrue(any('Rebuilt reports' in label for label in self.choices(view)))
        view.failed('broken.png', 'fixture failure')
        self.assertIn('Failed', self.choices(view)[2])
        self.jump(view, 2)
        self.assertTrue(view.payload.result_failed); self.assertIsNone(view._photo)
        self.jump(view, 0); self.wait_loaded(view)
        self.assertIsNotNone(view._photo)

    def test_rapid_dropdown_jumps_ignore_stale_read_and_do_not_run_model(self):
        image, masks, _ = self.inputs(('one.png', 'two.png', 'three.png'))
        self.run_sam(image, masks); view = self.app.folder_exports.preview
        started, release = threading.Event(), threading.Event(); calls = []
        self.addCleanup(release.set)
        def read(root, item):
            calls.append(item['annotated_png'])
            if len(calls)==1:
                started.set(); release.wait(5)
            color = (33, 0, 0) if item['annotated_png'].startswith('three/') else (11, 0, 0)
            return ReportPreview(Image.new('RGB', (20, 20), color), (20, 20))
        with patch('folder_preview.load_report', side_effect=read), \
                patch.object(self.app, '_segment_sync_for_array') as infer:
            self.jump(view, 0); self.wait_for(started.is_set)
            self.jump(view, 1); self.jump(view, 2)
            release.set(); self.wait_loaded(view)
            self.assertEqual(view.history_index, 2)
            self.assertEqual(view.image_picker.current(), 2)
            self.assertIn('three.png', view.title_text.get())
            self.assertEqual(view.payload.image.getpixel((0, 0)), (33, 0, 0))
            self.assertEqual(len(calls), 2)
            infer.assert_not_called()

    def test_missing_report_is_nonfatal_and_other_dropdown_choice_still_loads(self):
        image, masks, _ = self.inputs()
        output, _ = self.run_sam(image, masks); view = self.app.folder_exports.preview
        before = (output/'batch_results.json').read_bytes()
        (output/'one'/'one_annotated.png').unlink()
        self.jump(view, 0); self.wait_loaded(view)
        self.assertTrue(view.payload.error); self.assertIsNone(view._photo)
        self.jump(view, 1); self.wait_loaded(view)
        self.assertIsNotNone(view._photo)
        self.assertEqual((output/'batch_results.json').read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
