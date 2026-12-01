"""Real Tk folder review gates, actual exports/resume, mocked model/OCR calls."""

import copy
import csv
import json
import time
import threading
from pathlib import Path
from unittest.mock import Mock, patch
import unittest
from PIL import Image

import test_folder_exports_ui as fixtures
from test_folder_exports_ui import drain_folder
from test_text_label_geometry import label, rectangle
from export_names import record_label


class FolderTextReviewTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.FolderExportUITests.setUpClass.__func__)
    tearDownClass = classmethod(fixtures.FolderExportUITests.tearDownClass.__func__)
    tearDown = fixtures.FolderExportUITests.tearDown
    load_fixture = fixtures.FolderExportUITests.load_fixture
    inputs = fixtures.FolderExportUITests.inputs

    def setUp(self):
        panel = self.app.text_labels
        panel.end_folder_review(); panel.states.clear(); panel._identity = panel.key = panel.state = None
        panel.enabled.set(False); panel.folder_enabled.set(False); panel.max_gap.set(10); panel.ambiguity.set(1.5)
        fixtures.FolderExportUITests.setUp(self)
        self.panel = panel
        self.ocr = patch.object(panel, 'start_job').start()
        self.addCleanup(patch.stopall)
        self.output = self.root_dir/'out'
        patch('folder_exports.filedialog.askdirectory', side_effect=lambda **kwargs: str(self.output)).start()

    def wait(self, condition):
        until = time.monotonic()+12
        while not condition() and time.monotonic()<until:
            self.root.update(); time.sleep(.005)
        self.assertTrue(condition(), 'Folder workflow timed out')

    def pending(self):
        self.wait(lambda: self.app.folder_exports.run is not None and
                  self.app.folder_exports.run.get('awaiting_review') is not None)
        return self.app.folder_exports.run['awaiting_review']

    def start(self, names=('one.png', 'two.png', 'three.png'), masks=None, mode='sam2'):
        image, original, paths = self.inputs(names)
        records = original if masks is None else masks
        self.panel.folder_enabled.set(True)
        def infer(*_args, **_kwargs): return copy.deepcopy(records), image.copy(), image.copy()
        if mode == 'sam2':
            self.predict = patch.object(self.app, '_segment_sync_for_array', side_effect=infer).start()
        elif mode == 'yolo':
            self.app.sam2_model = None; self.app.model_type_var.set('yolo')
            self.app.yolo.model = Mock(names={0:'leaf'}, task='segment')
            self.app.yolo.loaded_path = '/synthetic/best.pt'; self.app.yolo.path.set('/synthetic/best.pt')
            self.predict = patch('yolo_segmentation.predict_instances', side_effect=lambda *a, **k: copy.deepcopy(records)).start()
        else:
            self.app.sam2_model = None; self.app.tipseg_model = object(); self.app.model_type_var.set('tip')
            self.app.tipseg_use_tiles.set(True)
            self.predict = patch.object(self.app, '_tipseg_sliding_window', return_value=records[0]['segmentation']).start()
        self.app.segment_all_batch(); self.pending()
        return image, records, paths

    def correct(self, name, box=(5, 95, 25, 110)):
        candidate = label(text='bad OCR', box=box); candidate['reviewed'] = False
        self.panel.state.update(labels=[candidate], reviewed=False, has_text=True)
        self.panel._refresh(); self.panel.table.selection_set(candidate['id']); self.panel.select()
        self.panel.entry.set(name); self.panel.review_selected('name')

    def index(self): return json.loads((self.output/'batch_results.json').read_text())

    def test_three_images_pause_correct_and_save_one_at_a_time(self):
        _, records, paths = self.start()
        self.assertEqual(self.predict.call_count, 1)
        self.assertEqual(self.index()['n_images'], 0)
        self.assertFalse(list(self.output.glob('*/*.mask_bundle.json')))
        for index, name in enumerate(('A1', 'B2', 'C3')):
            pending = self.pending(); self.assertEqual(pending['path'], paths[index])
            self.correct(name); self.panel.finish_folder_review()
            if index < 2:
                self.wait(lambda: self.app.folder_exports.run.get('processed') == index+1)
                first = self.index()['images'][index]
                self.assertTrue((self.output/first['phenotypes_csv']).is_file())
                self.assertTrue((self.output/first['annotated_png']).is_file())
                self.pending()
            else: drain_folder(self.app)
        data = self.index(); self.assertEqual(data['n_images'], 3)
        self.assertEqual(self.predict.call_count, 3)
        for item, name in zip(data['images'], ('A1','B2','C3')):
            bundle = json.loads((self.output/item['bundle']).read_text())
            self.assertEqual(bundle['masks'][0]['meta']['text_label']['text'], name)
            self.assertNotIn('text_label', bundle['masks'][1]['meta'])
            self.assertEqual(bundle['text_review']['folder_approval'], 'reviewed')
            self.assertIn(name+'__0001', bundle['masks'][0]['mask_png'])
            self.assertTrue(self.app.folder_exports._review_verified(bundle))
        with (self.output/'phenotypes_combined.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3*len(records))
        self.assertEqual([r['segment_label'] for r in rows], ['A1','','B2','','C3',''])

    def test_unreviewed_text_never_saves_or_advances(self):
        self.start(('one.png',))
        candidate = label(); candidate['reviewed'] = False
        self.panel.state.update(labels=[candidate], reviewed=False)
        self.panel.finish_folder_review(); self.root.update()
        self.assertEqual(self.index()['n_images'], 0); self.assertIsNotNone(self.app.folder_exports.run['awaiting_review'])
        self.app.folder_exports.request_stop(); drain_folder(self.app)

    def test_stop_while_waiting_keeps_prior_save_and_resume_skips_it(self):
        _, _, paths = self.start(('one.png','two.png'))
        self.correct('A1'); self.panel.finish_folder_review(); self.pending()
        saved = self.output/self.index()['images'][0]['bundle']; content = saved.read_bytes()
        self.app.folder_exports.request_stop(); drain_folder(self.app)
        self.assertEqual(self.index()['progress']['pending'], [paths[1]])
        self.assertEqual(self.index()['status'], 'stopped'); self.assertFalse((self.output/'.segment-folder.lock').exists())
        self.app.segment_all_batch(); pending = self.pending(); self.assertEqual(pending['path'], paths[1])
        self.assertEqual(self.index()['progress']['reused'], 1)
        self.panel.finish_folder_review(defaults=True); drain_folder(self.app)
        self.assertEqual(saved.read_bytes(), content)
        self.assertEqual(self.index()['n_images'], 2)

    def test_complete_resume_needs_neither_ocr_nor_new_inference(self):
        self.start(('one.png',)); self.correct('A1'); self.panel.finish_folder_review(); drain_folder(self.app)
        self.predict.reset_mock(); self.ocr.reset_mock()
        self.app.segment_all_batch(); drain_folder(self.app)
        self.predict.assert_not_called(); self.ocr.assert_not_called()
        self.assertEqual(self.index()['progress']['reused'], 1)

    def test_explicit_defaults_never_accept_ocr_and_cancel_does_not_advance(self):
        self.start(('one.png',)); self.correct('A1')
        with patch('text_labels.messagebox.askyesno', return_value=False): self.panel.finish_folder_review(defaults=True)
        self.assertIsNotNone(self.app.folder_exports.run['awaiting_review'])
        self.panel.finish_folder_review(defaults=True); drain_folder(self.app)
        data = json.loads((self.output/self.index()['images'][0]['bundle']).read_text())
        self.assertEqual(data['text_review']['folder_approval'], 'defaults_confirmed')
        self.assertTrue(all('text_label' not in record['meta'] for record in data['masks']))
        self.assertEqual(data['masks'][0]['mask_png'], 'one_0001.mask.png')

    def test_missed_ocr_is_not_an_automatic_default_approval(self):
        self.start(('one.png',))
        self.panel.state.update(labels=[], reviewed=False)
        self.root.update(); self.assertEqual(self.index()['n_images'], 0)
        self.panel.finish_folder_review(defaults=True); drain_folder(self.app)

    def test_ambiguous_masks_keep_default_names(self):
        shape = (240,320)
        records = [rectangle((40,80,90,130),shape), rectangle((40,80,100,130),shape)]
        self.start(('one.png',), masks=records); self.correct('A1')
        self.panel.finish_folder_review(); drain_folder(self.app)
        bundle = json.loads((self.output/self.index()['images'][0]['bundle']).read_text())
        self.assertTrue(all('text_label' not in m['meta'] for m in bundle['masks']))

    def test_text_only_mask_is_removed_and_real_leaf_pixels_unchanged(self):
        image, records = self.load_fixture()
        original = records[0]['segmentation'].copy()
        records.append(rectangle((7,98,20,108),image.shape[:2]))
        self.start(('one.png',), masks=records); self.correct('A1')
        self.panel.finish_folder_review(); drain_folder(self.app)
        bundle_path = self.output/self.index()['images'][0]['bundle']
        result = self.app._load_bundle_as_segresult(bundle_path)
        self.assertEqual(len(result.masks), 2)
        import numpy as np
        np.testing.assert_array_equal(result.masks[0]['segmentation'], original)

    def test_source_change_during_review_is_not_saved(self):
        image, _, paths = self.start(('one.png',)); self.correct('A1')
        image[0,0] = 0; Image.fromarray(image).save(paths[0])
        self.panel.finish_folder_review(); drain_folder(self.app)
        self.assertEqual(self.index()['n_images'], 0)
        self.assertIn('Source image changed', self.index()['failures'][0]['error'])

    def test_switching_image_cannot_save_wrong_labels_and_return_restores_pending(self):
        self.start(('one.png',)); self.correct('A1')
        self.app.img_path = '/other.png'; self.app.img = self.app.img.copy(); self.app.img[0,0] = 0
        self.panel.sync(); self.panel.finish_folder_review()
        self.assertEqual(self.index()['n_images'], 0)
        self.app.folder_exports.resume_text_review()
        self.assertEqual(self.panel.state['labels'][0]['text'], 'A1')
        self.panel.finish_folder_review(); drain_folder(self.app)
        self.assertEqual(self.index()['n_images'], 1)

    def test_manual_pair_survives_save_without_automatic_rematch(self):
        self.start(('one.png',)); self.correct('A1'); self.panel.confirm()
        self.app.lb.selection_clear(0,'end'); self.app.lb.selection_set(0)
        self.panel.manual_match()
        self.assertEqual(record_label(self.app.sr.masks[0]), 'A1')
        self.panel.finish_folder_review(); drain_folder(self.app)
        data = json.loads((self.output/self.index()['images'][0]['bundle']).read_text())
        self.assertEqual(data['masks'][0]['meta']['text_label']['association'], 'manual_confirmed')

    def test_yolo_and_custom_review_do_not_require_sam(self):
        self.start(('one.png',),mode='yolo'); self.correct('A1'); self.panel.finish_folder_review(); drain_folder(self.app)
        self.assertEqual(self.index()['n_images'], 1)
        self.output = self.root_dir/'custom'
        self.start(('custom.png',),mode='tip'); self.panel.finish_folder_review(defaults=True); drain_folder(self.app)
        self.assertEqual(self.index()['n_images'], 1)

    def test_damaged_report_repaired_with_reviewed_names_without_new_review(self):
        self.start(('one.png',)); self.correct('A1'); self.panel.finish_folder_review(); drain_folder(self.app)
        (self.output/self.index()['images'][0]['annotated_png']).unlink()
        self.predict.reset_mock(); self.ocr.reset_mock()
        self.app.segment_all_batch(); drain_folder(self.app)
        self.predict.assert_not_called(); self.ocr.assert_not_called()
        self.assertEqual(self.index()['progress']['repaired'], 1)
        bundle = json.loads((self.output/self.index()['images'][0]['bundle']).read_text())
        self.assertEqual(bundle['masks'][0]['meta']['text_label']['text'], 'A1')

    def test_single_segment_cannot_run_over_pending_folder_review(self):
        self.start(('one.png',)); calls = self.predict.call_count
        self.app.segment(); self.assertEqual(self.predict.call_count, calls)
        self.app.folder_exports.request_stop(); drain_folder(self.app)

    def test_stop_during_inference_never_exports_unreviewed_image(self):
        image, records, paths = self.inputs(('one.png',))
        self.panel.folder_enabled.set(True)
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        def infer(*args, **kwargs):
            entered.set()
            if not release.wait(10): raise RuntimeError('Test worker timeout')
            return copy.deepcopy(records), image.copy(), image.copy()
        with patch.object(self.app, '_segment_sync_for_array', side_effect=infer):
            self.app.segment_all_batch(); self.wait(entered.is_set)
            self.app.folder_exports.request_stop(); release.set(); drain_folder(self.app)
        self.assertEqual(self.index()['n_images'], 0)
        self.assertEqual(self.index()['progress']['pending'], paths)
        self.ocr.assert_not_called()

    def test_stop_during_ocr_terminates_only_its_worker_and_leaves_image_pending(self):
        self.start(('one.png',))
        process = Mock(); process.poll.return_value = None
        key = self.panel.key
        self.panel._job = dict(kind='detect', process=process)
        self.app.folder_exports.request_stop(); drain_folder(self.app)
        process.terminate.assert_called()
        self.assertEqual(self.index()['n_images'], 0)
        self.panel._events.put(('detect', key, dict(error='terminated')))
        self.panel._poll(); self.assertIsNone(self.panel._job)

    def test_existing_plain_masks_gain_review_without_new_inference(self):
        image, masks, paths = self.inputs(('one.png',))
        with patch.object(self.app, '_segment_sync_for_array', side_effect=lambda *a,**k:
                (copy.deepcopy(masks),image.copy(),image.copy())) as predict:
            self.app.segment_all_batch(); drain_folder(self.app)
            predict.reset_mock(); self.panel.folder_enabled.set(True)
            self.app.segment_all_batch(); pending = self.pending()
            self.assertEqual(pending['completion_action'], 'repaired'); predict.assert_not_called()
            self.correct('A1'); self.panel.finish_folder_review(); drain_folder(self.app)
        data = json.loads((self.output/self.index()['images'][0]['bundle']).read_text())
        self.assertEqual(data['masks'][0]['meta']['text_label']['text'], 'A1')

    def test_changed_label_metadata_requires_review_and_cannot_leak_wrong_name(self):
        self.start(('one.png',)); self.correct('A1'); self.panel.finish_folder_review(); drain_folder(self.app)
        bundle = self.output/self.index()['images'][0]['bundle']
        data = json.loads(bundle.read_text()); data['masks'][0]['meta']['text_label']['text'] = 'WRONG'
        bundle.write_text(json.dumps(data)); self.predict.reset_mock()
        self.app.segment_all_batch(); self.pending(); self.predict.assert_not_called()
        self.panel.finish_folder_review(); drain_folder(self.app)
        repaired = json.loads((self.output/self.index()['images'][0]['bundle']).read_text())
        self.assertEqual(repaired['masks'][0]['meta']['text_label']['text'], 'A1')

    def test_sticky_save_buttons_remain_visible_in_small_review_window(self):
        self.start(('one.png',)); self.panel.window.geometry('720x560'); self.root.update()
        footer = self.panel.folder_actions; window = self.panel.window
        self.assertTrue(footer.winfo_ismapped())
        self.assertLessEqual(footer.winfo_rooty()+footer.winfo_height(), window.winfo_rooty()+window.winfo_height())
        self.app.folder_exports.request_stop(); drain_folder(self.app)


if __name__ == '__main__': unittest.main()
