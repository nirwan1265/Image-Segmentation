"""Previous/Next review stays independent of the live folder inference worker."""

from contextlib import contextmanager
import json
import threading
import unittest
from unittest.mock import patch

from PIL import Image
import test_folder_preview_ui as fixtures
from test_folder_exports_ui import drain_folder
from folder_preview import ReportPreview


class FolderPreviewHistoryUITests(unittest.TestCase):
    setUpClass = classmethod(fixtures.FolderPreviewUITests.setUpClass.__func__)
    tearDownClass = classmethod(fixtures.FolderPreviewUITests.tearDownClass.__func__)
    tearDown = fixtures.FolderPreviewUITests.tearDown
    setUp = fixtures.FolderPreviewUITests.setUp
    load_fixture = fixtures.FolderPreviewUITests.load_fixture
    inputs = fixtures.FolderPreviewUITests.inputs
    run_sam = fixtures.FolderPreviewUITests.run_sam
    wait_for = fixtures.FolderPreviewUITests.wait_for

    @contextmanager
    def held_batch(self, names=('one.png', 'two.png', 'three.png'), hold_at=3, fail=False):
        image, masks, _ = self.inputs(names)
        started, release = threading.Event(), threading.Event()
        output = self.root_dir/'out'; calls = []
        def predict(*args, **kwargs):
            calls.append(1)
            if len(calls)==hold_at:
                started.set()
                if not release.wait(15):
                    raise RuntimeError('Test worker timeout')
                if fail:
                    raise RuntimeError('fixture inference failure')
            return masks, image, image
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch.object(self.app, '_segment_sync_for_array', side_effect=predict) as infer:
            try:
                self.app.segment_all_batch(); self.wait_for(started.is_set)
                yield self.app.folder_exports.preview, release, output, infer
            finally:
                release.set(); drain_folder(self.app)

    def wait_loaded(self, preview):
        self.wait_for(lambda: not preview.payload.loading)

    def test_previous_reviews_while_next_inference_runs_and_stays_pinned(self):
        with self.held_batch() as (view, release, output, infer):
            editing_sr, editing_path = self.app.sr, self.app.img_path
            self.assertEqual(view.history_index, 1)
            view.previous_button.invoke(); self.wait_loaded(view)
            self.assertIn('one.png', view.title_text.get())
            self.assertIn('1 / 2 | Reviewing', view.position_text.get())
            self.assertFalse(view.following)
            view.zoom(1.25); selected_payload, selected_zoom = view.payload, view._zoom
            heartbeat = []; self.root.after(1, lambda: heartbeat.append(True))
            self.wait_for(lambda: bool(heartbeat))
            self.assertEqual(infer.call_count, 3)
            self.assertIs(self.app.sr, editing_sr); self.assertEqual(self.app.img_path, editing_path)
            release.set(); drain_folder(self.app)
            self.assertEqual(len(view.history), 3)
            self.assertEqual(view.history_index, 0)
            self.assertIs(view.payload, selected_payload); self.assertEqual(view._zoom, selected_zoom)
            self.assertIn('1 / 3 | Reviewing', view.position_text.get())
            self.assertEqual(json.loads((output/'batch_results.json').read_text())['n_images'], 3)

    def test_next_at_newest_stays_pinned_until_live_is_selected(self):
        with self.held_batch() as (view, release, output, infer):
            view.previous_button.invoke(); self.wait_loaded(view)
            view.next_button.invoke(); self.wait_loaded(view)
            self.assertIn('two.png', view.title_text.get())
            self.assertFalse(view.following)
            self.assertTrue(view.next_button.instate(['disabled']))
            release.set(); drain_folder(self.app)
            self.assertIn('two.png', view.title_text.get())
            self.assertTrue(view.next_button.instate(['!disabled']))
            view.live_button.invoke(); self.wait_loaded(view)
            self.assertTrue(view.following)
            self.assertIn('three.png', view.title_text.get())
            self.assertIn('3 / 3 | Live', view.position_text.get())
            self.assertEqual(infer.call_count, 3)

    def test_live_returns_to_latest_and_follows_future_completions(self):
        with self.held_batch() as (view, release, output, infer):
            view.previous(); self.wait_loaded(view)
            view.live_button.invoke(); self.wait_loaded(view)
            self.assertIn('two.png', view.title_text.get())
            self.assertTrue(view.following)
            release.set(); drain_folder(self.app)
            self.assertIn('three.png', view.title_text.get())
            self.assertEqual(view.history_index, 2)
            self.assertTrue(view.live_button.instate(['disabled']))

    def test_empty_and_single_result_navigation_boundaries(self):
        with self.held_batch(('one.png',), hold_at=1) as (view, release, output, infer):
            self.assertEqual(view.history, [])
            for button in (view.previous_button, view.next_button, view.live_button):
                self.assertTrue(button.instate(['disabled']))
            view.previous(); view.next(); view.live()
            release.set(); drain_folder(self.app)
            self.assertEqual(len(view.history), 1)
            self.assertEqual(view.history_index, 0)
            self.assertTrue(view.previous_button.instate(['disabled']))
            self.assertTrue(view.next_button.instate(['disabled']))

    def test_failed_attempt_does_not_interrupt_review_and_has_its_own_error_card(self):
        with self.held_batch(fail=True) as (view, release, output, infer):
            view.previous(); self.wait_loaded(view)
            release.set(); drain_folder(self.app)
            self.assertIn('one.png', view.title_text.get())
            self.assertEqual(len(view.history), 3)
            view.next(); self.wait_loaded(view); view.next()
            self.assertIn('three.png', view.title_text.get())
            self.assertIsNone(view._photo)
            self.assertTrue(view.payload.result_failed)
            self.assertIn('fixture inference failure', view.payload.error)
            view.previous(); self.wait_loaded(view)
            self.assertIn('two.png', view.title_text.get())
            self.assertIsNotNone(view._photo)

    def test_missing_history_report_shows_error_and_next_still_works(self):
        image, masks, _ = self.inputs()
        output, _ = self.run_sam(image, masks)
        before = (output/'batch_results.json').read_bytes()
        (output/'one'/'one_annotated.png').unlink()
        view = self.app.folder_exports.preview
        view.previous(); self.wait_loaded(view)
        self.assertIn('one.png', view.title_text.get())
        self.assertIsNone(view._photo); self.assertTrue(view.payload.error)
        view.next(); self.wait_loaded(view)
        self.assertIn('two.png', view.title_text.get())
        self.assertIsNotNone(view._photo)
        self.assertEqual((output/'batch_results.json').read_bytes(), before)

    def test_resume_and_repair_history_resets_and_does_not_store_bitmaps(self):
        image, masks, _ = self.inputs()
        output, _ = self.run_sam(image, masks)
        old_view = self.app.folder_exports.preview
        (output/'one'/'one_phenotypes.csv').unlink()
        _, infer = self.run_sam(image, masks); infer.assert_not_called()
        view = self.app.folder_exports.preview
        self.assertTrue(old_view._closed); self.assertEqual(old_view.history, [])
        self.assertEqual(len(view.history), 2)
        self.assertEqual({entry.action for entry in view.history}, {'reused', 'repaired'})
        for entry in view.history:
            self.assertFalse(any(isinstance(value, Image.Image) for value in vars(entry).values()))
        view.previous(); self.wait_loaded(view)
        self.assertIsNotNone(view._photo)

    def test_rapid_navigation_discards_stale_read_and_never_runs_inference(self):
        image, masks, _ = self.inputs(('one.png', 'two.png', 'three.png'))
        self.run_sam(image, masks)
        view = self.app.folder_exports.preview
        started, release = threading.Event(), threading.Event(); calls = []
        self.addCleanup(release.set)
        def read(root, item):
            calls.append(item['annotated_png'])
            if len(calls)==1:
                started.set(); release.wait(5)
            color = (33, 0, 0) if item['annotated_png'].startswith('three/') else (22, 0, 0)
            return ReportPreview(Image.new('RGB', (20, 20), color), (20, 20))
        with patch('folder_preview.load_report', side_effect=read), \
                patch.object(self.app, '_segment_sync_for_array') as infer:
            view.previous(); self.wait_for(started.is_set)
            view.previous(); view.next(); view.next()
            self.assertIn('three.png', view.title_text.get())
            self.assertTrue(view.payload.loading)
            release.set(); self.wait_loaded(view)
            self.assertEqual(view.payload.image.getpixel((0, 0)), (33, 0, 0))
            self.assertEqual(len(calls), 2)
            infer.assert_not_called()

    def test_close_while_reading_drops_pending_callbacks_and_late_payload(self):
        image, masks, _ = self.inputs()
        output, _ = self.run_sam(image, masks)
        view = self.app.folder_exports.preview
        before = (output/'batch_results.json').read_bytes()
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        def read(*args):
            started.set(); release.wait(5)
            return ReportPreview(Image.new('RGB', (20, 20)), (20, 20))
        with patch('folder_preview.load_report', side_effect=read):
            view.previous(); self.wait_for(started.is_set)
            self.app.folder_exports.window.destroy(); release.set()
            self.wait_for(lambda: not view._loader._thread.is_alive())
        self.assertTrue(view._closed)
        self.assertIsNone(view._history_poll)
        self.assertTrue(view._loader.results.empty())
        self.assertEqual(view.history, [])
        self.assertEqual((output/'batch_results.json').read_bytes(), before)

    def test_slow_history_read_does_not_delay_safe_stop_or_current_image_save(self):
        with self.held_batch() as (view, release_inference, output, infer):
            started, release_read = threading.Event(), threading.Event()
            self.addCleanup(release_read.set)
            import folder_preview
            original = folder_preview.load_report
            def read(*args):
                started.set(); release_read.wait(5)
                return original(*args)
            with patch('folder_preview.load_report', side_effect=read):
                view.previous(); self.wait_for(started.is_set)
                self.app.folder_exports.request_stop()
                release_inference.set(); drain_folder(self.app)
                self.assertTrue(view.payload.loading)
                data = json.loads((output/'batch_results.json').read_text())
                self.assertEqual(data['status'], 'stopped')
                self.assertEqual(data['n_images'], 3)
                self.assertFalse((output/'.segment-folder.lock').exists())
                release_read.set(); self.wait_loaded(view)
                self.assertIn('one.png', view.title_text.get())
                self.assertEqual(infer.call_count, 3)


if __name__ == '__main__':
    unittest.main()
