"""Backend tests with synthetic predictions; no network or weights required."""

from pathlib import Path
from types import SimpleNamespace
import io
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
try:
    import numpy as np
    import yolo_segmentation as ys
except ImportError as exc:
    raise unittest.SkipTest(str(exc))


def prediction(data, shape, scores=None, classes=None):
    count = len(data)
    return SimpleNamespace(orig_shape=shape, masks=SimpleNamespace(data=data),
        boxes=SimpleNamespace(conf=np.asarray(scores if scores is not None else [.9] * count),
                              cls=np.asarray(classes if classes is not None else [0] * count)),
        names={0: 'leaf', 1: 'kernel'})


class YoloAdapterTests(unittest.TestCase):
    def test_class_filter_validation(self):
        self.assertIsNone(ys.parse_classes(' '))
        self.assertEqual(ys.parse_classes('0, 2,0'), (0, 2))
        for value in ('leaf', '-1', '0,,1', '1.5'):
            with self.assertRaises(ValueError):
                ys.parse_classes(value)

    def test_options_reject_invalid_values(self):
        for kw in ({'confidence': 0}, {'iou': 2}, {'image_size': 641},
                   {'max_detections': 0}, {'min_area': -1}, {'device': 'magic'}):
            with self.assertRaises(ValueError):
                ys.YoloOptions(**kw).validate()

    def test_old_optional_dependency_has_actionable_error(self):
        with patch.object(ys.metadata, 'version', return_value='8.0.122'):
            with self.assertRaisesRegex(RuntimeError, 'requirements-yolo.txt'):
                ys.require_ultralytics()

    def test_missing_optional_dependency_has_actionable_error(self):
        with patch.object(ys.metadata, 'version', side_effect=ys.metadata.PackageNotFoundError):
            with self.assertRaisesRegex(RuntimeError, 'optional'):
                ys.require_ultralytics()

    def test_loading_nonexistent_local_file_never_imports_or_downloads(self):
        with patch.object(ys, 'require_ultralytics') as required:
            with self.assertRaises(FileNotFoundError):
                ys.load_local_model('/missing/yolo11n-seg.pt')
            required.assert_not_called()

    def test_detection_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / 'detector.pt'
            file.touch()
            with patch.object(ys, 'require_ultralytics', return_value=Mock(return_value=SimpleNamespace(task='detect'))):
                with self.assertRaisesRegex(ValueError, 'not a YOLO instance'):
                    ys.load_local_model(file)

    def test_instances_preserve_first_mask_holes_and_disconnected_parts(self):
        data = np.zeros((2, 12, 16), dtype=np.uint8)
        data[0, 1:5, 1:5] = 1
        data[0, 2, 2] = 0
        data[0, 8:10, 8:10] = 1
        data[1, 6:9, 12:15] = 1
        result = prediction(data, (12, 16), classes=[0, 1])
        masks = ys.result_to_masks(result, (12, 16), model_name='custom.pt')
        self.assertEqual(len(masks), 2)
        np.testing.assert_array_equal(masks[0]['segmentation'], data[0].astype(bool))
        self.assertEqual(masks[0]['bbox'], [1, 1, 9, 9])
        self.assertEqual(masks[1]['meta']['class_name'], 'kernel')
        self.assertNotIn('predicted_iou', masks[0])

    def test_non_retina_letterbox_is_removed_before_resize(self):
        data = np.zeros((1, 8, 8), dtype=np.float32)
        data[:, 2:6, :4] = 1
        masks = ys.result_to_masks(prediction(data, (2, 4)), (2, 4))
        expected = np.zeros((2, 4), dtype=bool)
        expected[:, :2] = True
        np.testing.assert_array_equal(masks[0]['segmentation'], expected)

    def test_empty_and_tiny_predictions(self):
        empty = SimpleNamespace(orig_shape=(12, 16), masks=None)
        self.assertEqual(ys.result_to_masks(empty, (12, 16)), [])
        data = np.zeros((1, 12, 16)); data[0, 1, 1] = 1
        self.assertEqual(ys.result_to_masks(prediction(data, (12, 16)), (12, 16), min_area=2), [])

    def test_bad_result_canvas_or_counts_are_rejected(self):
        result = prediction(np.ones((1, 4, 4)), (4, 4))
        with self.assertRaises(ValueError):
            ys.result_to_masks(result, (8, 8))
        result.boxes.cls = np.array([])
        with self.assertRaises(ValueError):
            ys.result_to_masks(result, (4, 4))

    def test_rgb_is_converted_and_source_not_mutated(self):
        rgb = np.full((12, 16, 3), [10, 20, 30], dtype=np.uint8)
        before = rgb.copy()
        model = Mock()
        model.names = {0: 'leaf'}
        model.predict.return_value = [prediction(np.ones((1, 12, 16)), (12, 16))]
        masks = ys.predict_instances(model, rgb, ys.YoloOptions(classes=(0,)))
        np.testing.assert_array_equal(model.predict.call_args.kwargs['source'][0, 0], [30, 20, 10])
        np.testing.assert_array_equal(rgb, before)
        self.assertEqual(masks[0]['segmentation'].shape, rgb.shape[:2])
        self.assertFalse(model.predict.call_args.kwargs['save'])

    def test_invalid_model_class_filter_does_not_predict(self):
        model = Mock(); model.names = {0: 'leaf'}
        with self.assertRaises(ValueError):
            ys.predict_instances(model, np.zeros((4, 4, 3), dtype=np.uint8), ys.YoloOptions(classes=(9,)))
        model.predict.assert_not_called()

    def test_incompatible_torchvision_has_clear_error(self):
        model = Mock()
        model.predict.side_effect = RuntimeError('operator torchvision::nms does not exist')
        with self.assertRaisesRegex(RuntimeError, 'compatible PyTorch and Torchvision'):
            ys.predict_instances(model, np.zeros((4, 4, 3), dtype=np.uint8), ys.YoloOptions())

    def test_download_is_atomic_and_cache_is_reused(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, 'w') as archive:
            archive.writestr('model/data.pkl', b'test fixture only')
        blob = data.getvalue()
        response = io.BytesIO(blob)
        response.headers = {'Content-Length': str(len(blob))}
        with tempfile.TemporaryDirectory() as folder, patch.object(ys, 'urlopen', return_value=response) as network:
            path = ys.download_model('YOLO11 Nano', folder)
            self.assertEqual(path.read_bytes(), blob)
            self.assertEqual(ys.download_model('YOLO11 Nano', folder), path)
            self.assertEqual(network.call_count, 1)
            self.assertFalse(list(Path(folder).glob('*.part')))

    def test_cancelled_and_broken_downloads_leave_no_model(self):
        for cancel in (False, True):
            response = io.BytesIO(b'not a model')
            response.headers = {'Content-Length': '999'}
            event = threading.Event()
            if cancel:
                event.set()
            with tempfile.TemporaryDirectory() as folder, patch.object(ys, 'urlopen', return_value=response):
                with self.assertRaises((ys.DownloadCancelled, IOError)):
                    ys.download_model('YOLO11 Nano', folder, cancelled=event)
                self.assertFalse(list(Path(folder).iterdir()))


if __name__ == '__main__':
    unittest.main()
