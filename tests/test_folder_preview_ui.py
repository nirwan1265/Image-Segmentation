"""Live folder previews through real Tk commands and saved reports; no weights."""

import json
import threading
import unittest
from unittest.mock import patch

from PIL import Image
import numpy as np
import test_folder_exports_ui as fixtures
import test_folder_resume_ui as resume_fixtures
from test_folder_exports_ui import drain_folder
import folder_exports
from folder_preview import FolderPreview, DISPLAY_SIZE


class FolderPreviewUITests(unittest.TestCase):
    setUpClass = classmethod(fixtures.FolderExportUITests.setUpClass.__func__)
    tearDownClass = classmethod(fixtures.FolderExportUITests.tearDownClass.__func__)
    tearDown = fixtures.FolderExportUITests.tearDown
    load_fixture = fixtures.FolderExportUITests.load_fixture
    inputs = fixtures.FolderExportUITests.inputs
    run_sam = fixtures.FolderExportUITests.run_sam
    wait_for = resume_fixtures.FolderResumeUITests.wait_for

    def setUp(self):
        fixtures.FolderExportUITests.setUp(self)
        self.app.measurement_overlay.enabled.set(False)
        self.app.measurement_overlay.labels.set(True)

    def test_preview_published_before_next_image_finishes_and_uses_saved_report(self):
        image, masks, paths = self.inputs()
        self.app.phenotypes._calibrations[paths[0]] = 10
        original_sr, original_path = self.app.sr, self.app.img_path
        output = self.root_dir/'out'; started, release = threading.Event(), threading.Event()
        calls = []
        def predict(*args, **kwargs):
            calls.append(1)
            if len(calls)==2:
                started.set(); release.wait(15)
            return masks, image, image
        self.addCleanup(release.set)
        main_thread = threading.get_ident(); decoded_threads = []
        original_load = folder_exports.load_report
        def load(*args):
            decoded_threads.append(threading.get_ident())
            return original_load(*args)
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch.object(self.app, '_segment_sync_for_array', side_effect=predict), \
                patch('folder_exports.load_report', side_effect=load):
            self.app.segment_all_batch(); self.wait_for(started.is_set)
            preview = self.app.folder_exports.preview
            self.assertIn('one.png | 2 regions | Saved', preview.title_text.get())
            self.assertIsNotNone(preview._photo)
            self.assertIs(self.app.sr, original_sr)
            self.assertEqual(self.app.img_path, original_path)
            with Image.open(output/'one'/'one_annotated.png') as report:
                np.testing.assert_array_equal(np.asarray(preview.payload.image), np.asarray(report.convert('RGB')))
            index = json.loads((output/'batch_results.json').read_text())
            self.assertEqual(index['n_images'], 1)
            self.assertEqual(index['images'][0]['scale_px_per_mm'], 10)
            self.assertTrue(all(ident!=main_thread for ident in decoded_threads))
            self.app.folder_exports.request_stop(); release.set(); drain_folder(self.app)
        self.assertIn('two.png | 2 regions | Saved', preview.title_text.get())
        self.assertIsNotNone(preview._photo)

    def test_every_completed_and_reused_result_is_presented_without_new_inference(self):
        image, masks, _ = self.inputs()
        presented = []; original = FolderPreview.present
        def present(view, payload, name, action, count):
            presented.append((name, action, count))
            return original(view, payload, name, action, count)
        with patch.object(FolderPreview, 'present', autospec=True, side_effect=present):
            _, first = self.run_sam(image, masks)
            _, second = self.run_sam(image, masks)
        self.assertEqual(first.call_count, 2); second.assert_not_called()
        self.assertEqual(presented, [('one.png', 'segmented', 2), ('two.png', 'segmented', 2),
                                     ('one.png', 'reused', 2), ('two.png', 'reused', 2)])
        self.assertIn('Reused', self.app.folder_exports.preview.title_text.get())

    def test_failed_source_clears_last_preview_without_discarding_saved_results(self):
        image, masks, _ = self.inputs()
        output = self.root_dir/'out'
        with patch('folder_exports.filedialog.askdirectory', return_value=str(output)), \
                patch.object(self.app, '_segment_sync_for_array', side_effect=[(masks, image, image), RuntimeError('fixture failure')]):
            self.app.segment_all_batch(); drain_folder(self.app)
        preview = self.app.folder_exports.preview
        self.assertIn('two.png', preview.title_text.get())
        self.assertIn('Failed', preview.title_text.get())
        self.assertIsNone(preview._photo)
        self.assertTrue(preview.payload.result_failed)
        self.assertIn('fixture failure', preview.payload.error)
        self.assertTrue((output/'one'/'one_annotated.png').exists())

    def test_preview_only_error_does_not_mark_saved_images_failed_or_break_resume(self):
        image, masks, _ = self.inputs(('one.png',))
        with patch('folder_exports.load_report', side_effect=OSError('Preview fixture failure')):
            output, _ = self.run_sam(image, masks)
        preview = self.app.folder_exports.preview
        self.assertIn('Preview fixture failure', preview.payload.error)
        self.assertIsNone(preview._photo)
        index = json.loads((output/'batch_results.json').read_text())
        self.assertEqual(index['failures'], []); self.assertEqual(index['n_images'], 1)
        self.assertTrue((output/'one'/'one_phenotypes.csv').exists())
        _, predict = self.run_sam(image, masks)
        predict.assert_not_called()
        self.assertIsNotNone(self.app.folder_exports.preview._photo)

    def test_annotation_failure_has_explicit_unavailable_preview_but_keeps_masks(self):
        image, masks, _ = self.inputs(('one.png',))
        with patch('measurement_overlay.save_annotated', side_effect=OSError('Report fixture failure')):
            output, _ = self.run_sam(image, masks)
        preview = self.app.folder_exports.preview
        self.assertIsNone(preview._photo)
        self.assertFalse(preview.payload.result_failed)
        self.assertIn('Report fixture failure', preview.payload.error)
        index = json.loads((output/'batch_results.json').read_text())
        self.assertEqual(index['n_images'], 1); self.assertEqual(index['failures'], [])
        self.assertTrue((output/'one'/'one_0001.mask.png').exists())

    def test_labels_off_and_empty_detections_match_saved_image(self):
        image, _, _ = self.inputs(('one.png',))
        self.app.measurement_overlay.labels.set(False)
        output, _ = self.run_sam(image, [])
        preview = self.app.folder_exports.preview
        self.assertIn('0 regions | Saved', preview.title_text.get())
        self.assertEqual(preview.payload.original_size, (image.shape[1], image.shape[0]))
        with Image.open(output/'one'/'one_annotated.png') as saved:
            np.testing.assert_array_equal(np.asarray(preview.payload.image), np.asarray(saved))

    def test_zoom_fit_resize_and_close_preserve_files_and_stop_button(self):
        image, masks, _ = self.inputs(('one.png',))
        output, _ = self.run_sam(image, masks)
        controller = self.app.folder_exports; preview = controller.preview
        saved = (output/'one'/'one_annotated.png').read_bytes()
        for _ in range(20):
            preview.zoom(1.25)
        self.assertLessEqual(preview._photo.width(), DISPLAY_SIZE[0])
        self.assertLessEqual(preview._photo.height(), DISPLAY_SIZE[1])
        controller.window.geometry('740x560'); self.root.update()
        preview.fit(); self.root.update()
        self.assertGreater(preview.canvas.winfo_height(), 100)
        button = controller.stop_button; window = controller.window
        self.assertTrue(button.winfo_ismapped())
        self.assertLessEqual(button.winfo_rooty()+button.winfo_height(), window.winfo_rooty()+window.winfo_height())
        self.assertLessEqual(preview._photo.width(), preview.canvas.winfo_width())
        preview._resize(None); window.destroy(); self.root.update()
        self.assertTrue(preview._closed)
        self.assertIsNone(preview._photo); self.assertIsNone(preview._scheduled)
        self.assertEqual((output/'one'/'one_annotated.png').read_bytes(), saved)

    def test_repaired_report_is_previewed_without_model_call(self):
        image, masks, _ = self.inputs(('one.png',))
        output, _ = self.run_sam(image, masks)
        (output/'one'/'one_phenotypes.csv').unlink()
        _, predict = self.run_sam(image, masks)
        predict.assert_not_called()
        preview = self.app.folder_exports.preview
        self.assertIn('Rebuilt reports', preview.title_text.get())
        self.assertIsNotNone(preview._photo)


if __name__ == '__main__':
    unittest.main()
