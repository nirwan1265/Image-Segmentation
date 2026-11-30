"""Independent, bounded report reader; no Tk session or inference needed."""

from pathlib import Path
import queue
import sys
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
from folder_preview import ReportLoader, ReportPreview


class ReportLoaderTests(unittest.TestCase):
    def test_rapid_requests_keep_only_latest_pending_read(self):
        loader = ReportLoader(); self.addCleanup(loader.close)
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        calls = []; main = threading.get_ident()
        def load(root, item):
            self.assertNotEqual(threading.get_ident(), main)
            calls.append(item['name'])
            if len(calls)==1:
                started.set(); release.wait(5)
            return ReportPreview(error=item['name'])
        with patch('folder_preview.load_report', side_effect=load):
            loader.request(1, '/fixture', dict(name='one'))
            self.assertTrue(started.wait(3))
            loader.request(2, '/fixture', dict(name='two'))
            loader.request(3, '/fixture', dict(name='three'))
            release.set()
            until = time.monotonic()+3; result = None
            while time.monotonic()<until:
                try:
                    result = loader.results.get(timeout=.1)
                except queue.Empty:
                    continue
                if result[0]==3:
                    break
            self.assertEqual(result[0], 3)
            self.assertEqual(result[1].error, 'three')
            self.assertEqual(calls, ['one', 'three'])
            self.assertEqual(loader.results.maxsize, 1)

    def test_close_drops_pending_and_late_results(self):
        loader = ReportLoader(); self.addCleanup(loader.close)
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        def load(*args):
            started.set(); release.wait(5)
            return ReportPreview(error='late')
        with patch('folder_preview.load_report', side_effect=load) as read:
            loader.request(1, '/fixture', {})
            self.assertTrue(started.wait(3))
            loader.request(2, '/fixture', {})
            loader.close(); release.set(); loader._thread.join(3)
            self.assertFalse(loader._thread.is_alive())
            self.assertTrue(loader.results.empty())
            read.assert_called_once()

    def test_read_error_is_a_nonfatal_payload(self):
        loader = ReportLoader(); self.addCleanup(loader.close)
        with patch('folder_preview.load_report', side_effect=OSError('read failed')):
            loader.request(1, '/fixture', {})
            token, payload = loader.results.get(timeout=3)
        self.assertEqual(token, 1)
        self.assertIn('read failed', payload.error)
        self.assertIsNone(payload.image)


if __name__ == '__main__':
    unittest.main()
