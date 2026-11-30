"""Resume identity, output-lock, and manifest integrity checks (no model download)."""

import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import torch
import batch_resume as resume
from batch_inference import ModelIdentities


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bundle = self.root/'leaf.mask_bundle.json'
        self.data = dict(image_png='leaf.image.png', masks=[dict(mask_png='leaf.mask.png')],
                         phenotypes_csv='leaf.csv', annotated_png='leaf.png')
        for name in ('leaf.image.png', 'leaf.mask.png', 'leaf.csv', 'leaf.png'):
            (self.root/name).write_bytes(b'fixture')
        self.bundle.write_text(json.dumps(self.data))
        resume.seal(self.bundle, dict(source_image='/fixture/leaf.png', source_sha256='source',
                                     inference_hash='model', export_hash='export'))
        self.data = json.loads(self.bundle.read_text())

    def verify(self, **changes):
        values = dict(source_hash='source', inference_hash='model', export_hash='export'); values.update(changes)
        return resume.verify(self.bundle, self.data, **values)

    def test_complete_inventory_reused(self):
        self.assertEqual(self.verify(), 'reused')

    def test_changed_source_or_model_requires_inference(self):
        self.assertIsNone(self.verify(source_hash='changed'))
        self.assertIsNone(self.verify(inference_hash='changed'))

    def test_changed_export_only_repairs(self):
        self.assertEqual(self.verify(export_hash='changed'), 'repaired')

    def test_missing_or_corrupt_derived_artifact_repairs(self):
        (self.root/'leaf.csv').unlink()
        self.assertEqual(self.verify(), 'repaired')
        (self.root/'leaf.png').write_bytes(b'changed')
        self.assertEqual(self.verify(), 'repaired')

    def test_corrupt_core_mask_requires_inference_even_same_size(self):
        (self.root/'leaf.mask.png').write_bytes(b'changed')
        self.assertIsNone(self.verify())

    def test_annotation_failure_not_considered_complete(self):
        self.data['annotation_error'] = 'fixture failure'
        self.assertEqual(self.verify(), 'repaired')

    def test_escaping_and_absolute_paths_rejected(self):
        for path in ('../outside.png', '/outside.png', ''):
            with self.assertRaises(ValueError):
                resume.safe_path(self.root, path)

    def test_live_output_lock_refuses_second_run(self):
        lock = resume.OutputLock(self.root); lock.acquire(); self.addCleanup(lock.release)
        with self.assertRaises(ValueError):
            resume.OutputLock(self.root).acquire()
        lock.release()
        second = resume.OutputLock(self.root); second.acquire(); second.release()
        self.assertFalse(second.path.exists())

    def test_dead_pid_lock_recovered(self):
        lock = resume.OutputLock(self.root)
        lock.path.write_text(json.dumps(dict(pid=999999, host=socket.gethostname())))
        with patch.object(resume.os, 'kill', side_effect=ProcessLookupError):
            lock.acquire()
        self.assertEqual(json.loads(lock.path.read_text())['pid'], os.getpid())
        lock.release()

    def test_other_host_lock_not_removed(self):
        lock = resume.OutputLock(self.root)
        lock.path.write_text(json.dumps(dict(pid=1, host='other-computer')))
        with self.assertRaises(ValueError):
            lock.acquire()
        self.assertTrue(lock.path.exists())

    def test_actual_model_weights_match_across_reload_and_detect_change(self):
        first = torch.nn.Linear(3, 2); second = torch.nn.Linear(3, 2)
        second.load_state_dict(first.state_dict())
        identities = ModelIdentities()
        original = identities.fingerprint(first)
        self.assertEqual(original, ModelIdentities().fingerprint(second))
        with torch.no_grad():
            first.weight.add_(1)
        self.assertNotEqual(original, identities.fingerprint(first))

    def test_yolo_load_identity_survives_runtime_fusion(self):
        model = SimpleNamespace(model=torch.nn.Linear(3, 2), _plant_segmenter_checkpoint_sha256='checkpoint')
        identities = ModelIdentities(); before = identities.fingerprint(model)
        model.model = torch.nn.Linear(5, 3)
        self.assertEqual(before, identities.fingerprint(model))
        model._plant_segmenter_checkpoint_sha256 = 'different-checkpoint'
        self.assertNotEqual(before, identities.fingerprint(model))

    def test_staging_folders_ignored_and_published_orphans_found(self):
        for name in ('.mask-export-incomplete', 'leaf'):
            directory = self.root/name; directory.mkdir()
            (directory/self.bundle.name).write_text(self.bundle.read_text())
        candidates = resume.candidates(self.root)['/fixture/leaf.png']
        self.assertEqual([path.parent.name for path, _ in candidates], ['leaf'])


if __name__ == '__main__':
    unittest.main()
