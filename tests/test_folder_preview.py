"""Completed-report thumbnails are bounded, read-only, and fault tolerant."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
from PIL import Image
from folder_preview import load_report, THUMBNAIL_SIZE


class FolderPreviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_thumbnail_is_bounded_and_full_resolution_file_unchanged(self):
        path = self.root/'report.png'
        Image.new('RGB', (3000, 1800), (11, 53, 21)).save(path)
        original = path.read_bytes()
        payload = load_report(self.root, dict(annotated_png='report.png'))
        self.assertEqual(payload.original_size, (3000, 1800))
        self.assertEqual(payload.image.size, (1600, 960))
        self.assertLessEqual(payload.image.height, THUMBNAIL_SIZE[1])
        self.assertEqual(payload.image.getpixel((100, 100)), (11, 53, 21))
        self.assertEqual(path.read_bytes(), original)

    def test_small_saved_report_pixels_preserved_and_handle_closed(self):
        path = self.root/'report.png'
        Image.new('RGB', (120, 200), (100, 20, 5)).save(path)
        payload = load_report(self.root, dict(annotated_png='report.png'))
        path.unlink()
        self.assertEqual(payload.image.size, (120, 200))
        self.assertEqual(payload.image.getpixel((20, 40)), (100, 20, 5))

    def test_missing_corrupt_or_escaping_report_nonfatal(self):
        (self.root/'broken.png').write_bytes(b'not a png')
        for name in ('missing.png', 'broken.png', '../outside.png'):
            payload = load_report(self.root, dict(annotated_png=name))
            self.assertIsNone(payload.image)
            self.assertTrue(payload.error)

    def test_annotation_error_is_shown_not_replaced_by_stale_pixels(self):
        payload = load_report(self.root, dict(annotated_png='', annotation_error='PNG renderer failed'))
        self.assertIsNone(payload.image)
        self.assertEqual(payload.error, 'PNG renderer failed')


if __name__ == '__main__':
    unittest.main()
