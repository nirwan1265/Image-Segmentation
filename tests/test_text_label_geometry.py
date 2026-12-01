"""Reviewed naming must never force far, tied, overlapping or duplicate matches."""

import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import text_label_geometry as geo
import export_names as names
import mask_exports
import phenotype_measurements as pm
from batch_phenotypes import measure_image


def label(identifier='text', text='A1', box=(10, 25, 20, 35), mode='name'):
    left, top, right, bottom = box
    return dict(id=identifier, text=text, raw_text='AI', model='PP-OCRv6_medium_rec', mode=mode,
                reviewed=True, polygon=[[left, top], [right, top], [right, bottom], [left, bottom]])


def rectangle(box, shape=(100, 200)):
    left, top, right, bottom = box
    mask = np.zeros(shape, bool); mask[top:bottom, left:right] = True
    return dict(segmentation=mask, area=int(mask.sum()), bbox=[left, top, right-left, bottom-top])


class TextGeometryTests(unittest.TestCase):
    def setUp(self):
        self.records = [rectangle((30, 20, 60, 45)), rectangle((150, 60, 180, 85))]
        self.labels = [label()]; self.shape = (100, 200)

    def matches(self, records=None, labels=None, **options):
        return geo.propose_matches(self.records if records is None else records,
            self.labels if labels is None else labels, self.shape, **options)

    def test_only_nearby_mask_is_named_other_keeps_exact_default(self):
        matches = self.matches()
        self.assertEqual(matches[0]['mask_index'], 0)
        geo.apply_matches(self.records, self.labels, matches, 'imagehash')
        self.assertEqual(names.record_label(self.records[0]), 'A1')
        self.assertEqual(names.segment_name('photo.png', 0, self.records[0]), 'A1__0001')
        self.assertEqual(names.segment_name('photo.png', 1, self.records[1]), 'photo_0002')

    def test_far_text_never_names_an_object(self):
        matches = self.matches(labels=[label(box=(80, 0, 90, 5))])
        self.assertIsNone(matches[0]['mask_index'])
        geo.apply_matches(self.records, [label(box=(80, 0, 90, 5))], matches, 'hash')
        self.assertEqual([names.record_label(item) for item in self.records], ['', ''])

    def test_two_equidistant_segments_stay_unnamed(self):
        records = [rectangle((20, 20, 40, 40)), rectangle((80, 20, 100, 40))]
        matches = self.matches(records, [label(box=(55, 25, 65, 35))], max_gap_fraction=.5)
        self.assertIn('Ambiguous', matches[0]['status']); self.assertIsNone(matches[0]['mask_index'])

    def test_label_nearest_segment_cannot_be_forced_to_second_choice(self):
        labels = [label('a', 'A1', (10, 25, 20, 35)), label('b', 'B1', (5, 55, 15, 65))]
        matches = self.matches(labels=labels, max_gap_fraction=.5)
        winners = [item for item in matches if item['status'] == 'Matched']
        self.assertEqual(len(winners), 1); self.assertEqual(winners[0]['mask_index'], 0)
        self.assertIsNone(matches[1]['mask_index'])

    def test_overlapping_paper_background_is_not_a_candidate(self):
        background = rectangle((0, 0, 200, 100))
        matches = self.matches([background, self.records[0]])
        self.assertEqual(matches[0]['mask_index'], 1)

    def test_drop_text_only_proposals_without_cutting_leaf_pixels(self):
        glyph = rectangle((11, 26, 19, 34))
        before = self.records[0]['segmentation'].copy()
        self.assertEqual(geo.text_only_indices([self.records[0], glyph], self.labels, self.shape), [1])
        np.testing.assert_array_equal(self.records[0]['segmentation'], before)

    def test_ignore_false_detection_never_removes_a_mask(self):
        glyph = rectangle((11, 26, 19, 34))
        self.assertEqual(geo.text_only_indices([glyph], [label(mode='ignore')], self.shape), [])
        self.assertEqual(self.matches(labels=[label(mode='exclude')]), [])

    def test_small_text_overlap_does_not_punch_holes_in_leaf(self):
        box = label(box=(35, 25, 40, 30))
        before = self.records[0]['segmentation'].copy()
        self.assertEqual(geo.text_only_indices(self.records, [box], self.shape), [])
        matches = self.matches(labels=[box])
        self.assertIsNone(matches[0]['mask_index'])
        np.testing.assert_array_equal(self.records[0]['segmentation'], before)

    def test_geometry_edit_invalidates_previously_confirmed_name(self):
        geo.apply_matches(self.records, self.labels, self.matches(), 'hash')
        self.records[0]['segmentation'][0, 0] = True
        self.assertEqual(names.record_label(self.records[0]), '')
        self.assertEqual(names.segment_name('photo.png', 0, self.records[0]), 'photo_0001')

    def test_duplicate_assignment_fails_without_partially_changing_names(self):
        geo.apply_matches(self.records, self.labels, self.matches(), 'hash')
        before = copy.deepcopy(self.records[0]['meta'])
        match = self.matches()[0]
        with self.assertRaises(ValueError): geo.apply_matches(self.records, self.labels, [match, match], 'hash')
        self.assertEqual(self.records[0]['meta'], before)

    def test_one_label_cannot_name_multiple_masks(self):
        matches = [dict(label_id=self.labels[0]['id'], mask_index=i, status='Matched', distance_px=10.) for i in (0, 1)]
        with self.assertRaisesRegex(ValueError, 'One text label'):
            geo.apply_matches(self.records, self.labels, matches, 'hash')
        self.assertTrue(all(not names.record_label(record) for record in self.records))

    def test_unreviewed_label_cannot_create_a_name(self):
        matches = self.matches(); self.labels[0]['reviewed'] = False
        with self.assertRaisesRegex(ValueError, 'explicitly reviewed'):
            geo.apply_matches(self.records, self.labels, matches, 'hash')
        self.assertTrue(all(not names.record_label(record) for record in self.records))

    def test_export_names_are_safe_unique_and_metadata_is_lossless(self):
        text = '=evil/CON:leaf'
        labels = [label(text=text)]
        geo.apply_matches(self.records, labels, self.matches(labels=labels), 'hash')
        name = names.segment_name('photo.png', 0, self.records[0])
        self.assertNotIn('/', name); self.assertNotIn(':', name)
        self.assertEqual(names.record_label(self.records[0]), text)
        self.assertEqual(json.loads(names.label_columns(self.records[0])['text_label_json'])['text'], text)

    def test_csv_safety_does_not_turn_numeric_trait_strings_into_text(self):
        for value in ('-12.5', '+3', '-1e-5'): self.assertEqual(names.csv_value(value), value)
        for value in ('=SUM(1,2)', '+cmd', '-1+2', '@cmd'): self.assertTrue(names.csv_value(value).startswith("'"))

    def test_export_package_phenotypes_and_annotation_keep_reviewed_name(self):
        geo.apply_matches(self.records, self.labels, self.matches(), 'hash')
        rgb = np.full((*self.shape, 3), 255, np.uint8)
        sr = SimpleNamespace(masks=self.records, img_color=rgb, img_seg=rgb, rotate_applied=False, source_name=None,
                             text_review={'labels': self.labels})
        rows = measure_image(sr, 'photo.png', {'area': True})
        self.assertEqual(rows[0]['segment_label'], 'A1'); self.assertEqual(rows[1]['Segment'], 'photo_0002')
        from measurement_overlay import build_annotations
        self.assertIn('A1', build_annotations(rgb.shape, self.records)[0].lines[0])
        with tempfile.TemporaryDirectory() as directory:
            destination, bundle, _ = mask_exports.write_package(directory, 'photo.png', sr, phenotype_rows=rows)
            self.assertTrue((destination/'A1__0001.mask.png').is_file())
            data = json.loads(bundle.read_text()); self.assertEqual(data['masks'][0]['meta']['text_label']['text'], 'A1')
            with (destination/'mask_manifest.csv').open(newline='') as stream:
                manifest = list(csv.DictReader(stream))
            self.assertEqual(manifest[0]['segment_label'], 'A1'); self.assertEqual(manifest[1]['segment_label'], '')

    def test_invalid_geometry_and_names_are_rejected(self):
        for text in ('', 'a\nb', '\x00bad', 'a'*101):
            with self.assertRaises(ValueError): geo.clean_text(text)
        for box in ((-1, 0, 10, 10), (0, 0, 0, 0), (195, 0, 205, 10)):
            with self.assertRaises(ValueError): geo.validate_label(label(box=box), self.shape)
        with self.assertRaises(ValueError): self.matches(max_gap_fraction=float('nan'))
