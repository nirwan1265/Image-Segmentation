"""Worker protocol contracts without installing Paddle in the app/test environment."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import text_ocr_worker as worker


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.image = self.root/'image.png'; Image.new('RGB', (100, 80), 'white').save(self.image)

    def test_missing_models_never_silently_download_or_import_paddle(self):
        with patch.dict(sys.modules, {'paddleocr': None}):
            with self.assertRaisesRegex(FileNotFoundError, 'Download OCR models'):
                worker.pipeline(self.root, False)

    def test_cached_pipeline_uses_explicit_models_and_no_document_geometry_change(self):
        for model in worker.MODELS.values():
            folder = self.root/'paddlex/official_models'/model; folder.mkdir(parents=True)
            for name in ('inference.json', 'inference.pdiparams', 'inference.yml'): (folder/name).touch()
        factory = Mock()
        with patch.dict(sys.modules, {'paddleocr': SimpleNamespace(PaddleOCR=factory)}), patch.dict('os.environ', {}):
            worker.pipeline(self.root, False)
        values = factory.call_args.kwargs
        self.assertFalse(values['use_doc_unwarping']); self.assertFalse(values['use_doc_orientation_classify'])
        self.assertTrue(values['use_textline_orientation']); self.assertEqual(values['device'], 'cpu')
        self.assertEqual(values['text_rec_score_thresh'], 0.)
        self.assertEqual(values['text_recognition_model_name'], 'PP-OCRv6_medium_rec')
        self.assertIn('text_detection_model_dir', values)

    def test_detections_have_original_coordinates_and_are_never_approved(self):
        model = Mock(); model.predict.return_value = [dict(rec_texts=['A1'], rec_scores=[.99],
            rec_polys=[np.array([[-1, 10], [30, 10], [30, 30], [-1, 30]])])]
        result = worker.detect(self.image, model)
        self.assertEqual((result['width'], result['height']), (100, 80))
        label = result['labels'][0]
        self.assertEqual(label['mode'], 'ignore'); self.assertNotIn('confirmed', label)
        self.assertEqual(label['polygon'][0], [0., 10.]); self.assertEqual(label['text'], 'A1')

    def test_bad_result_lengths_are_not_accepted_as_no_text(self):
        model = Mock(); model.predict.return_value = [dict(rec_texts=['A1'], rec_scores=[], rec_polys=[])]
        with self.assertRaisesRegex(RuntimeError, 'Invalid'): worker.detect(self.image, model)

    def test_nonfinite_scores_are_rejected(self):
        model = Mock(); model.predict.return_value = [dict(rec_texts=['A1'], rec_scores=[float('nan')],
            rec_polys=[[[1, 1], [20, 1], [20, 20], [1, 20]]])]
        with self.assertRaisesRegex(RuntimeError, 'invalid text geometry or score'): worker.detect(self.image, model)
