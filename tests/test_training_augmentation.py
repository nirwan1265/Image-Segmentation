"""Synthetic paired augmentations; no pretrained weights or user-data writes."""

from dataclasses import replace
from pathlib import Path
import json
import random
import subprocess
import sys
import tempfile
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/'app'), str(Path(__file__).parent)]
import cv2
import numpy as np
import torch
from PIL import Image

from training_augmentation import as_dict, augment_pair, options, resize_field, width_warp, zoom_scale, _hole_count
from root_trainer import RootPatches
from root_hpc import export_job
from root_dataset import atomic_json, digest
from test_root_training import fixtures, approve_all


def phantom():
    mask = np.zeros((80, 80), bool); mask[10:70, 35:44] = True
    rgb = np.full((80, 80, 3), 240, np.uint8); rgb[mask] = 30
    return rgb, mask


def disabled(**changes):
    return options(dict(horizontal_flip=False, vertical_flip=False, quarter_turns=False,
                        brightness_contrast=False, **changes))


class AugmentationTests(unittest.TestCase):
    def test_legacy_defaults_and_strict_validation(self):
        self.assertTrue(options().horizontal_flip); self.assertFalse(options().width)
        self.assertFalse(options().zoom); self.assertFalse(options().quarter_turns)
        for change in ({'zoom_min': 1.2, 'zoom_max': .9}, {'zoom_probability': 2},
                       {'width_pixels': 3}, {'width_pixels': True}, {'width_direction': 'unknown'},
                       {'zoom_min': float('nan')}, {'width': 'false'}, {'typo': 1}, {'version': 2}):
            with self.subTest(change=change), self.assertRaises(ValueError): options(change)

    def test_all_off_is_identity_and_inputs_are_immutable(self):
        rgb, mask = phantom(); before = rgb.copy(), mask.copy()
        x, y = augment_pair(rgb, mask, random.Random(3), disabled())
        np.testing.assert_array_equal(x, rgb); np.testing.assert_array_equal(y, mask)
        np.testing.assert_array_equal(rgb, before[0]); np.testing.assert_array_equal(mask, before[1])

    def test_legacy_flip_and_jitter_rng_are_exactly_preserved(self):
        rgb, mask = phantom()
        for seed in range(12):
            rng = random.Random(seed); x, y = rgb.copy(), mask.copy()
            if rng.random() < .5:x, y = x[:, ::-1], y[:, ::-1]
            if rng.random() < .5:x, y = x[::-1], y[::-1]
            x = np.clip(x.astype(np.float32)*rng.uniform(.9, 1.1)+rng.uniform(-8, 8), 0, 255)
            actual = augment_pair(rgb, mask, random.Random(seed), options())
            np.testing.assert_array_equal(actual[0], x); np.testing.assert_array_equal(actual[1], y)
            rng = random.Random(seed); state = rng.getstate()
            self.assertEqual(zoom_scale(rng, options()), 1.); self.assertEqual(rng.getstate(), state)

    def test_flips_and_quarter_turns_keep_image_mask_alignment(self):
        rgb, mask = phantom(); mask[4:10, 9:12] = True; rgb[mask] = 30
        settings = options(dict(brightness_contrast=False, quarter_turns=True))
        rotations = set()
        for seed in range(20):
            report = {}; x, y = augment_pair(rgb, mask, random.Random(seed), settings, report)
            np.testing.assert_array_equal(x[:, :, 0] < 135, y)
            self.assertTrue(x.flags.c_contiguous); self.assertTrue(y.flags.c_contiguous)
            rotations.add(report['rotation_degrees'])
        self.assertEqual(rotations, {0, 90, 180, 270})

    def test_zoom_range_probability_and_binary_resize(self):
        settings = options(dict(zoom=True, zoom_min=.9, zoom_max=1.1, zoom_probability=1))
        self.assertTrue(all(.9 <= zoom_scale(random.Random(i), settings) <= 1.1 for i in range(20)))
        self.assertEqual(zoom_scale(random.Random(0), replace(settings, zoom_probability=0)), 1.)
        rgb, mask = phantom()
        x, y = resize_field(rgb, mask, 64)
        self.assertEqual(x.shape, (64, 64, 3)); self.assertEqual(y.dtype, bool)
        self.assertGreater(y.sum(), 0)

    def test_width_warp_changes_image_and_mask_together_in_both_directions(self):
        rgb, mask = phantom(); before = rgb.copy(), mask.copy()
        for delta, comparison in ((-1, self.assertLess), (1, self.assertGreater)):
            x, y = width_warp(rgb, mask, delta)
            comparison(int(y.sum()), int(mask.sum()))
            self.assertTrue(np.any(x != rgb))
            np.testing.assert_array_equal(x[:, :, 0] < 135, y)
        np.testing.assert_array_equal(rgb, before[0]); np.testing.assert_array_equal(mask, before[1])

    def test_width_guards_keep_components_holes_and_empty_masks(self):
        for kind in ('empty', 'full', 'fine', 'parallel', 'ring'):
            mask = np.zeros((80, 80), np.uint8)
            if kind == 'full':mask[:] = 1
            if kind == 'fine':mask[10:70, 40] = 1
            if kind == 'parallel':mask[10:70, 30:33] = 1; mask[10:70, 34:37] = 1
            if kind == 'ring':cv2.circle(mask, (40, 40), 20, 1, 3)
            rgb = np.full((80, 80, 3), 240, np.uint8); rgb[mask > 0] = 30
            for delta in (-2, -1, 1, 2):
                x, y = width_warp(rgb, mask > 0, delta)
                self.assertEqual(x.shape, rgb.shape)
                self.assertEqual(cv2.connectedComponents(mask, connectivity=8)[0],
                                 cv2.connectedComponents(y.astype(np.uint8), connectivity=8)[0])
                self.assertEqual(_hole_count(mask), _hole_count(y))

    def test_direction_controls_and_preview_reports(self):
        rgb, mask = phantom()
        for direction, sign in (('thicker', '+'), ('thinner', '-')):
            settings = disabled(width=True, width_probability=1., width_direction=direction)
            report = {}; _, y = augment_pair(rgb, mask, random.Random(2), settings, report)
            self.assertTrue(report['thickness'].startswith(sign)); self.assertTrue(np.any(y != mask))
        report = {}
        augment_pair(rgb, np.zeros_like(mask), random.Random(2), disabled(width=True, width_probability=1.), report)
        self.assertIn('skipped', report['thickness'])

    def test_fragile_component_does_not_cancel_safe_width_changes_elsewhere(self):
        mask = np.zeros((256, 256), np.uint8)
        for points, width in [([(28, 20), (35, 75), (62, 140), (42, 235)], 7),
                              ([(130, 15), (115, 70), (148, 160), (132, 235)], 3),
                              ([(220, 15), (200, 80), (220, 165), (202, 235)], 1)]:
            cv2.polylines(mask, [np.array(points, np.int32)], False, 1, width)
        rgb = np.full((256, 256, 3), 240, np.uint8); rgb[mask > 0] = 30
        for delta, comparison in ((-1, self.assertLess), (1, self.assertGreater)):
            x, y = width_warp(rgb, mask > 0, delta)
            comparison(int(y.sum()), int(mask.sum()))
            np.testing.assert_array_equal(y[:, 190:], mask[:, 190:] > 0)
            np.testing.assert_array_equal(x[:, 190:], rgb[:, 190:])
            self.assertEqual(cv2.connectedComponents(y.astype(np.uint8), connectivity=8)[0], 4)

    def test_deterministic_native_samples_and_validation_never_augments(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, work, data = fixtures(Path(tmp))
            paths = list(source.glob('*.png')) + list((work/'masks').rglob('*.png'))
            before = {p: digest(p) for p in paths}
            settings = dict(zoom=True, zoom_probability=1., quarter_turns=True, width=True, width_probability=1.)
            patches = RootPatches(work, data, data['entries'], 64, source, 7, True, settings)
            for i in range(6):
                x, y, _, report = patches.sample(i, with_metadata=True)
                self.assertEqual(tuple(x.shape), (3, 64, 64)); self.assertEqual(tuple(y.shape), (1, 64, 64))
                self.assertEqual(y.dtype, torch.float32)
                self.assertTrue(torch.equal(x, patches.sample(i)[0])); self.assertTrue(torch.equal(y, patches.sample(i)[1]))
                self.assertIn('thickness', report)
            plain = RootPatches(work, data, data['entries'], 64, source, 7, False)
            heldout = RootPatches(work, data, data['entries'], 64, source, 7, False, settings)
            for i in range(3):
                self.assertTrue(torch.equal(plain.sample(i)[0], heldout.sample(i)[0]))
                self.assertTrue(torch.equal(plain.sample(i)[1], heldout.sample(i)[1]))
            self.assertEqual(before, {p: digest(p) for p in paths})

    def test_hpc_roundtrip_and_invalid_settings_write_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source, work, data = fixtures(root); approve_all(work, data, source)
            settings = as_dict(dict(zoom=True, width=True, quarter_turns=True))
            export_job(root/'kit', work=work, source_root=source, augmentations=settings)
            saved = json.loads((root/'kit/root_train.json').read_text())
            self.assertEqual(saved['augmentations'], settings); self.assertEqual(saved['device'], 'cuda:0')
            subprocess.run(['bash', '-n', str(root/'kit/train_roots.slurm')], check=True)
            with self.assertRaises(ValueError):export_job(root/'bad', work=work, augmentations=dict(width_pixels=8))
            self.assertFalse((root/'bad').exists())

    def test_independent_job_kits_use_their_own_remote_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source, work, data = fixtures(root); approve_all(work, data, source)
            remote = '/share/maize/ntanduk/plantsegmenter/hpc_job_all_aug/root_train.json'
            export_job(root/'kit', work=work, source_root=source, remote_config=remote)
            script = (root/'kit/train_roots.slurm').read_text()
            self.assertIn('--config '+remote, script)
            self.assertNotIn('--config /share/maize/ntanduk/plantsegmenter/hpc_job/root_train.json', script)
            self.assertIn(remote, (root/'kit/README.txt').read_text())
            subprocess.run(['bash', '-n', str(root/'kit/train_roots.slurm')], check=True)
            for bad in ('/tmp/../bad/root_train.json', '/tmp/kit/other.json', '/tmp/kit\necho/root_train.json'):
                with self.assertRaises(ValueError):
                    export_job(root/'bad', work=work, source_root=source, remote_config=bad)
                self.assertFalse((root/'bad').exists())

    def test_headless_training_saves_options_resumes_and_rejects_changed_augmentation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source, work, data = fixtures(root); approve_all(work, data, source)
            config = dict(work=str(work), source_root=str(source), run_dir=str(root/'run'), steps=1, tile=64,
                          batch=1, preview_every=1, preview_count=1, arch='unet_small', device='cpu',
                          connectivity_weight=0., augmentations=as_dict(dict(zoom=True, width=True, quarter_turns=True)))
            path = root/'config.json'
            def launch(resume=False):
                atomic_json(path, config)
                args = [sys.executable, str(Path(__file__).resolve().parents[1]/'app/root_trainer.py'), '--config', str(path)]
                if resume:args.append('--resume')
                return subprocess.run(args, capture_output=True, text=True, timeout=90)
            result = launch(); self.assertEqual(result.returncode, 0, result.stderr)
            checkpoint = torch.load(root/'run/last.pth', weights_only=True)
            self.assertEqual(checkpoint['contract']['augmentations'], config['augmentations'])
            config['steps'] = 2; result = launch(True); self.assertEqual(result.returncode, 0, result.stderr)
            config['steps'] = 3; config['augmentations']['width'] = False
            result = launch(True); self.assertNotEqual(result.returncode, 0); self.assertIn('augmentation', result.stderr)
            self.assertEqual(json.loads((root/'run/status.json').read_text())['step'], 2)

    def test_old_checkpoint_without_options_can_resume_with_legacy_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source, work, data = fixtures(root); approve_all(work, data, source)
            config = dict(work=str(work), source_root=str(source), run_dir=str(root/'run'), steps=1, tile=64,
                          batch=1, preview_every=1, preview_count=1, arch='unet_small', device='cpu', connectivity_weight=0.)
            path = root/'config.json'; atomic_json(path, config)
            args = [sys.executable, str(Path(__file__).resolve().parents[1]/'app/root_trainer.py'), '--config', str(path)]
            result = subprocess.run(args, capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stderr)
            checkpoint = torch.load(root/'run/last.pth', weights_only=True)
            checkpoint['contract'].pop('augmentations'); torch.save(checkpoint, root/'run/last.pth')
            config['steps'] = 2; atomic_json(path, config)
            result = subprocess.run([*args, '--resume'], capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':unittest.main()
