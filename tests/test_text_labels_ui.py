"""Native OCR review controls; all model/process activity is mocked here."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import test_workspace_ui as fixtures
from test_text_label_geometry import label, rectangle
from export_names import record_label, segment_name
import text_label_geometry as geometry
import text_labels as panel_module
import mask_exports


class TextLabelsUITests(unittest.TestCase):
    setUpClass = classmethod(fixtures.WorkspaceTests.setUpClass.__func__)
    tearDownClass = classmethod(fixtures.WorkspaceTests.tearDownClass.__func__)
    tearDown = fixtures.WorkspaceTests.tearDown
    load_fixture = fixtures.WorkspaceTests.load_fixture

    def setUp(self):
        panel = self.app.text_labels
        panel.states.clear(); panel._identity = None; panel.key = None; panel.state = None
        panel.enabled.set(False); panel._job = None
        if panel.window is not None: panel.window.withdraw()
        fixtures.WorkspaceTests.setUp(self)
        self.panel = panel

    def prepare(self, text='A1', reviewed=True):
        image, masks = self.load_fixture()
        self.panel.open_review()
        candidate = label(text=text, box=(5, 95, 25, 110))
        candidate['reviewed'] = reviewed
        self.panel.state.update(labels=[candidate], reviewed=reviewed, has_text=True)
        self.panel._refresh(); self.root.update()
        return image, masks, candidate

    def test_checkbox_off_keeps_yolo_route_and_no_ocr_startup(self):
        self.load_fixture(); self.app.model_type_var.set('yolo')
        with patch.object(self.app.yolo, 'segment') as segment, patch('text_labels.subprocess.Popen') as worker:
            self.app.segment(); segment.assert_called_once(); worker.assert_not_called()
        self.assertFalse(self.panel.enabled.get())

    def test_checkbox_on_blocks_segmentation_until_all_text_is_reviewed(self):
        self.prepare(reviewed=False); self.app.model_type_var.set('yolo')
        with patch.object(self.app.yolo, 'segment') as segment:
            self.app.segment(); segment.assert_not_called()
        self.assertFalse(self.panel.confirm())

    def test_correction_must_be_explicitly_confirmed(self):
        _, _, candidate = self.prepare(text='AI', reviewed=False)
        self.panel.table.selection_set(candidate['id']); self.panel.select()
        self.panel.entry.set('A1'); self.panel.review_selected('name')
        self.assertFalse(self.panel.state['reviewed'])
        self.assertEqual(candidate['text'], 'A1')
        self.assertTrue(self.panel.confirm())
        self.assertTrue(self.panel.before_segment())

    def test_new_result_names_only_nearest_and_drops_text_mask(self):
        image, masks, candidate = self.prepare()
        before = masks[0]['segmentation'].copy()
        glyph = rectangle((7, 98, 20, 108), shape=image.shape[:2]); self.app.sr.masks.append(glyph)
        self.panel.segment_completed(self.app.sr); self.app._rebuild_mask_list()
        self.assertEqual(len(self.app.sr.masks), 2)
        self.assertEqual(record_label(self.app.sr.masks[0]), 'A1')
        self.assertEqual(record_label(self.app.sr.masks[1]), '')
        self.assertEqual(segment_name(self.app.img_path, 1, self.app.sr.masks[1]), 'leaf-demo_0002')
        np.testing.assert_array_equal(self.app.sr.masks[0]['segmentation'], before)
        self.assertIn('A1', self.app.lb.get(0))

    def test_never_approve_text_based_on_model_confidence(self):
        self.prepare(reviewed=False)
        self.panel.state['labels'][0]['score'] = 1.0
        self.assertFalse(self.panel.confirm())

    def test_new_pixels_invalidate_review_but_returning_to_image_restores_it(self):
        image, _, _ = self.prepare()
        old_key = self.panel.key
        self.app.img = image.copy(); self.app.img[0, 0] = (0, 0, 0); self.panel.sync()
        self.assertFalse(self.panel.enabled.get()); self.assertFalse(self.panel.state['reviewed'])
        self.app.img = image.copy(); self.panel.sync()
        self.assertEqual(self.panel.key, old_key); self.assertTrue(self.panel.state['reviewed'])

    def test_identical_pixel_copy_does_not_reset_unsaved_text_entry(self):
        image, _, _ = self.prepare()
        self.panel.entry.set('still typing')
        self.app.img = image.copy(); self.panel.sync()
        self.assertEqual(self.panel.entry.get(), 'still typing')

    def test_stale_worker_result_does_not_move_to_another_image(self):
        image, _, candidate = self.prepare()
        old_key = self.panel.key
        self.app.img = image.copy(); self.app.img[0, 0] = (1, 2, 3); self.panel.sync()
        self.panel._job = dict(kind='detect', process=Mock())
        self.panel._events.put(('detect', old_key, dict(labels=[candidate])))
        self.panel._poll()
        self.assertEqual(self.panel.state['labels'], [])
        self.assertIn('ignored', self.panel.status.get())

    def test_cancelled_worker_preserves_prior_review_without_error_dialog(self):
        _, _, candidate = self.prepare()
        self.panel._job = dict(kind='detect', process=Mock(), cancelled=True)
        self.panel._events.put(('detect', self.panel.key, dict(error='terminated')))
        with patch('text_labels.messagebox.showerror') as error:
            self.panel._poll(); error.assert_not_called()
        self.assertEqual(self.panel.state['labels'][0]['text'], candidate['text'])

    def test_wrong_worker_dimensions_preserve_existing_review(self):
        _, _, candidate = self.prepare()
        self.panel._job = dict(kind='detect', process=Mock())
        self.panel._events.put(('detect', self.panel.key, dict(width=1, height=1, labels=[])))
        with patch('text_labels.messagebox.showerror') as error:
            self.panel._poll(); error.assert_called_once()
        self.assertEqual(self.panel.state['labels'][0]['id'], candidate['id'])

    def test_worker_result_is_always_unreviewed_even_if_it_claims_approval(self):
        image, _, candidate = self.prepare()
        self.panel._job = dict(kind='detect', process=Mock())
        self.panel._events.put(('detect', self.panel.key,
            dict(width=image.shape[1], height=image.shape[0], labels=[candidate])))
        self.panel._poll()
        self.assertFalse(self.panel.state['reviewed'])
        self.assertFalse(self.panel.state['labels'][0]['reviewed'])

    def test_review_save_never_overwrites_source_image(self):
        self.prepare()
        with patch('text_labels.filedialog.asksaveasfilename', return_value=str(self.app.img_path)), \
             patch('text_labels.messagebox.showerror') as error, patch('text_labels.Path.write_text') as write:
            self.panel.save_review(); error.assert_called_once(); write.assert_not_called()

    def test_merge_split_characters_requires_review_again(self):
        _, _, candidate = self.prepare(text='D')
        other = label('digit', '1', (5, 112, 25, 125)); self.panel.state['labels'].append(other)
        self.panel._refresh(); self.panel.table.selection_set([candidate['id'], 'digit'])
        self.panel.merge_selected()
        self.assertEqual(len(self.panel.state['labels']), 1)
        self.assertEqual(self.panel.state['labels'][0]['text'], 'D 1')
        self.assertFalse(self.panel.state['labels'][0]['reviewed']); self.assertFalse(self.panel.state['reviewed'])

    def test_explicit_nearby_pair_can_resolve_ambiguity(self):
        _, _, candidate = self.prepare()
        self.panel.table.selection_set(candidate['id']); self.app.lb.selection_set(0)
        self.panel.manual_match()
        payload = self.app.sr.masks[0]['meta']['text_label']
        self.assertEqual(payload['text'], 'A1'); self.assertEqual(payload['association'], 'manual_confirmed')

    def test_manual_pair_does_not_revive_stale_assignments_after_reordering_masks(self):
        image, _, candidate = self.prepare()
        other = label('other', 'B1', (135, 140, 150, 160))
        self.panel.state['labels'].append(other)
        geometry.apply_matches(self.app.sr.masks, [candidate, other],
            [dict(label_id=other['id'], mask_index=1, status='Matched', distance_px=30.)], self.panel.key[1])
        self.panel.state['matches'] = [dict(label_id=other['id'], mask_index=1, status='Matched', distance_px=30.)]
        self.app.sr.masks.reverse(); self.app._rebuild_mask_list(); self.panel._refresh()
        self.panel.table.selection_set(candidate['id']); self.app.lb.selection_clear(0, 'end'); self.app.lb.selection_set(1)
        self.panel.manual_match()
        self.assertEqual(record_label(self.app.sr.masks[1]), 'A1')
        self.assertEqual(record_label(self.app.sr.masks[0]), '')

    def test_clear_names_also_clears_the_review_match_map(self):
        self.prepare(); self.panel.segment_completed(self.app.sr)
        self.assertTrue(self.panel.state.get('matches'))
        self.panel.clear_names()
        self.assertNotIn('matches', self.panel.state)
        self.assertNotIn('matches', self.app.sr.text_review)
        self.assertFalse(any(record_label(m) for m in self.app.sr.masks))

    def test_review_save_load_checks_image_and_requires_confirmation(self):
        self.prepare()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'review.json'
            with patch('text_labels.filedialog.asksaveasfilename', return_value=str(path)): self.panel.save_review()
            self.panel.state['labels'] = []
            with patch('text_labels.filedialog.askopenfilename', return_value=str(path)): self.panel.load_review()
            self.assertEqual(self.panel.state['labels'][0]['text'], 'A1'); self.assertFalse(self.panel.state['reviewed'])
            data = json.loads(path.read_text()); data['image_sha256'] = 'other'; path.write_text(json.dumps(data))
            with patch('text_labels.filedialog.askopenfilename', return_value=str(path)), patch('text_labels.messagebox.showerror') as error:
                self.panel.load_review(); error.assert_called_once()

    def test_bundle_and_csv_restore_corrected_names(self):
        self.prepare(); self.panel.segment_completed(self.app.sr)
        with tempfile.TemporaryDirectory() as directory:
            destination, bundle, _ = mask_exports.write_package(directory, self.app.img_path, self.app.sr)
            _, _, json_masks, _ = self.app._load_masks_from_json(bundle)
            _, _, csv_masks, _ = self.app._load_masks_from_csv(destination/'mask_manifest.csv')
            self.assertEqual(record_label(json_masks[0]), 'A1'); self.assertEqual(record_label(csv_masks[0]), 'A1')
            result = self.app._load_bundle_as_segresult(bundle)
            self.assertIsNotNone(result.text_review)

    def test_folder_processing_still_requires_input_folder(self):
        self.prepare()
        self.app.batch_images = []
        with patch('folder_exports.messagebox.showwarning') as warning, patch('folder_exports.filedialog.askdirectory') as dialog:
            self.app.folder_exports.segment(); warning.assert_called_once(); dialog.assert_not_called()

    def test_ocr_settings_restore_never_starts_a_worker(self):
        self.prepare()
        with patch('text_labels.subprocess.Popen') as worker:
            settings = self.app._get_all_settings(); self.app._apply_settings(settings)
            worker.assert_not_called()
