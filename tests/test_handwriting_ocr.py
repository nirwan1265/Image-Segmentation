"""OCR pilot validation/reporting tests; no optional models or downloads."""

import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiments'))
import handwriting_ocr as ocr
from compare_handwriting_ocr import merge_reports


class HandwritingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        image = np.full((60, 100, 3), 255, np.uint8); image[20:40, 30:60] = 0
        Image.fromarray(image).save(self.root/'image.png')
        self.region = dict(id='sample', image='image.png', box_xyxy=[10, 10, 80, 50],
                           rotate_ccw=90, expected='A1')
        self.manifest = self.root/'regions.json'

    def manifest_for(self, regions=None):
        self.manifest.write_text(json.dumps(dict(regions=regions or [self.region])))
        return self.manifest

    def test_original_coordinate_crop_and_rotation(self):
        regions = ocr.load_regions(self.manifest_for())
        self.assertEqual(Path(regions[0]['image']), self.root/'image.png')
        self.assertEqual(ocr.crop_region(regions[0]).size, (40, 70))

    def test_outside_or_degenerate_boxes_are_rejected(self):
        for box in ([-1, 0, 10, 10], [0, 0, 101, 10], [20, 0, 10, 10], [0, 0, 0, 10], [True, 0, 10, 10]):
            self.region['box_xyxy'] = box
            with self.assertRaises(ValueError): ocr.load_regions(self.manifest_for())

    def test_bad_rotations_and_duplicate_ids_rejected(self):
        self.region['rotate_ccw'] = 45
        with self.assertRaises(ValueError): ocr.load_regions(self.manifest_for())
        self.region['rotate_ccw'] = 0
        with self.assertRaises(ValueError): ocr.load_regions(self.manifest_for([self.region, self.region]))

    def test_blank_control_is_distinct_from_missing_ground_truth(self):
        self.region['expected'] = ''
        self.assertEqual(ocr.load_regions(self.manifest_for())[0]['expected'], '')
        del self.region['expected']
        self.assertIsNone(ocr.load_regions(self.manifest_for())[0]['expected'])

    def test_tight_ink_crop_does_not_modify_source(self):
        with Image.open(self.root/'image.png') as source:
            before = np.asarray(source).copy()
            tight = ocr.tight_ink_crop(source)
            self.assertEqual(tight.size, (70, 60))
            np.testing.assert_array_equal(np.asarray(source), before)
        blank = Image.new('RGB', (100, 60), 'white')
        self.assertEqual(ocr.tight_ink_crop(blank).size, blank.size)

    def test_normalization_never_repairs_identifiers(self):
        self.assertEqual(ocr.normalize(' a 1\n'), 'a1')
        self.assertNotEqual(ocr.normalize('I1'), ocr.normalize('11'))
        self.assertNotEqual(ocr.normalize('O1'), ocr.normalize('01'))
        self.assertNotEqual(ocr.normalize('D.1'), ocr.normalize('D1'))

    def test_edit_distance(self):
        self.assertEqual(ocr.edit_distance('kitten', 'sitting'), 3)
        self.assertEqual(ocr.edit_distance('ABC', ''), 3)
        self.assertEqual(ocr.edit_distance('A1', 'A1'), 0)

    def test_scoring_errors_controls_and_case_are_separate(self):
        def row(expected, text, error=None):
            return dict(engine='mock', variant='raw', expected=expected, text=text, error=error)
        summary = ocr.summarize([row('A1', 'a 1'), row('B1', '', 'offline'), row('', 'oops'), row(None, 'unknown')])['mock/raw']
        self.assertEqual(summary['labeled_samples'], 2)
        self.assertEqual(summary['exact_matches'], 0)
        self.assertEqual(summary['case_space_matches'], 1)
        self.assertEqual(summary['blank_false_reads'], 1)
        self.assertEqual(summary['errors'], 1)
        self.assertIsNone(summary['raw_character_error_rate'])

    def test_predictions_preserved_html_escaped_and_csv_safe(self):
        predict = Mock(return_value=('=SUM(1,2)<script>', [.8]))
        with patch.object(ocr, 'make_reader', return_value=(predict, {'model': 'mock'})) as loader:
            result = ocr.run(self.manifest_for(), self.root/'output', ['easyocr'], ['raw'], cache=self.root/'cache')
        self.assertEqual(result['rows'][0]['text'], '=SUM(1,2)<script>')
        loader.assert_called_once_with('easyocr', self.root/'cache', False, None)
        self.assertIsInstance(predict.call_args.args[0], Image.Image)
        page = (self.root/'output/review.html').read_text()
        self.assertIn('&lt;script&gt;', page); self.assertNotIn('<script>', page)
        with (self.root/'output/predictions.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertTrue(rows[0]['text'].startswith("'="))
        self.assertEqual(json.loads((self.root/'output/report.json').read_text())['rows'][0]['text'], result['rows'][0]['text'])

    def test_engine_failure_is_recorded_not_faked_as_a_blank_read(self):
        with patch.object(ocr, 'make_reader', side_effect=RuntimeError('model not cached')):
            report = ocr.run(self.manifest_for(), self.root/'output', ['trocr'], ['raw'], cache=self.root/'cache')
        self.assertIn('model not cached', report['rows'][0]['error'])
        self.assertEqual(report['summary']['trocr/raw']['successful_reads'], 0)

    def test_existing_report_is_never_overwritten(self):
        output = self.root/'output'; output.mkdir(); (output/'review.html').write_text('keep')
        with self.assertRaisesRegex(ValueError, 'never overwritten'):
            ocr.run(self.manifest_for(), output, ['easyocr'], ['raw'], cache=self.root/'cache')
        self.assertEqual((output/'review.html').read_text(), 'keep')

    def test_cache_cannot_be_the_report_directory(self):
        with self.assertRaisesRegex(ValueError, 'separate'):
            ocr.run(self.manifest_for(), self.root/'output', ['easyocr'], ['raw'], cache=self.root/'output/cache')

    def test_paddle_cache_only_does_not_import_or_download_missing_models(self):
        with patch.dict(sys.modules, {'paddleocr': None}):
            with self.assertRaisesRegex(FileNotFoundError, 'download-models'):
                ocr.make_reader('paddle-v6', self.root/'cache', False)

    def test_paddle_uses_named_cached_cpu_model_and_bgr_pixels(self):
        directory = self.root/'cache/paddlex/official_models/PP-OCRv6_medium_rec'
        directory.mkdir(parents=True)
        for name in ('inference.json', 'inference.pdiparams', 'inference.yml'):
            (directory/name).touch()
        model = Mock(); model.predict.return_value = [{'rec_text': 'A1', 'rec_score': .9}]
        factory = Mock(return_value=model)
        with patch.dict(sys.modules, {'paddleocr': SimpleNamespace(TextRecognition=factory)}), \
             patch.dict('os.environ', {}), patch.object(ocr.metadata, 'version', return_value='test'):
            read, provenance = ocr.make_reader('paddle-v6', self.root/'cache', False)
            self.assertEqual(read(Image.new('RGB', (10, 8), (255, 0, 0))), ('A1', [.9]))
        factory.assert_called_once_with(model_name='PP-OCRv6_medium_rec', device='cpu',
            enable_mkldnn=False, cpu_threads=4, model_dir=str(directory))
        np.testing.assert_array_equal(model.predict.call_args.kwargs['input'][0, 0], [0, 0, 255])
        self.assertEqual(provenance['model'], 'PP-OCRv6_medium_rec')
        model.predict.return_value = []
        with self.assertRaisesRegex(RuntimeError, 'exactly one'):
            read(Image.new('RGB', (10, 8)))

    def test_lighton_missing_runtime_explains_separate_environment(self):
        with patch.dict(sys.modules, {'transformers': None}):
            with self.assertRaisesRegex(RuntimeError, 'separate environment'):
                ocr.make_reader('lighton', self.root/'cache', False)

    def reports(self):
        manifest = self.manifest_for()
        paths = []
        for engine in ('first', 'second'):
            with patch.object(ocr, 'make_reader', return_value=(lambda image: ('A1', []), {'model': engine})):
                ocr.run(manifest, self.root/engine, [engine], ['raw', 'tight'], cache=self.root/'cache')
            paths.append(self.root/engine/'report.json')
        return paths

    def test_comparison_verifies_same_crop_pixels_and_preserves_predictions(self):
        report = merge_reports(self.reports(), self.root/'comparison')
        self.assertTrue(report['input_pixels_and_references_verified'])
        self.assertEqual(len(report['rows']), 4)
        self.assertEqual(set(report['summary']), {'first/raw', 'first/tight', 'second/raw', 'second/tight'})
        self.assertTrue((self.root/'comparison/review.html').is_file())

    def test_comparison_rejects_changed_crop_pixels(self):
        paths = self.reports()
        data = json.loads(paths[1].read_text()); crop = paths[1].parent/data['rows'][0]['crop']
        Image.new('RGB', (40, 70), 'red').save(crop)
        with self.assertRaisesRegex(ValueError, 'crop pixels'):
            merge_reports(paths, self.root/'comparison')
        self.assertFalse((self.root/'comparison').exists())

    def test_comparison_rejects_changed_scoring_reference(self):
        paths = self.reports(); data = json.loads(paths[1].read_text())
        data['rows'][0]['expected'] = 'different'; paths[1].write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'scoring references'):
            merge_reports(paths, self.root/'comparison')

    def test_comparison_rejects_duplicate_predictions(self):
        paths = self.reports()
        with self.assertRaisesRegex(ValueError, 'Duplicate prediction'):
            merge_reports([paths[0], paths[0]], self.root/'comparison')

    def test_comparison_rejects_incomplete_variants(self):
        paths = self.reports(); data = json.loads(paths[1].read_text())
        data['rows'].pop(); paths[1].write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'same crop IDs'):
            merge_reports(paths, self.root/'comparison')

    def test_comparison_does_not_follow_crop_paths_outside_report(self):
        paths = self.reports(); data = json.loads(paths[1].read_text())
        data['rows'][0]['crop'] = '../image.png'; paths[1].write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'escapes'):
            merge_reports(paths, self.root/'comparison')

    def test_comparison_does_not_overwrite_existing_directory(self):
        paths = self.reports(); output = self.root/'comparison'; output.mkdir()
        (output/'keep.txt').write_text('keep')
        with self.assertRaisesRegex(ValueError, 'never overwritten'):
            merge_reports(paths, output)
        self.assertEqual((output/'keep.txt').read_text(), 'keep')
