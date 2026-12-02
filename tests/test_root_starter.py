"""Portable starter installation never approves labels or overwrites working data."""

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from test_root_training import fixtures
from root_dataset import atomic_json, digest, load_manifest, reviewed_entries
from root_hpc import DEFAULT_ENV, export_job

REPO=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('root_starter_installer',REPO/'hpc/install_root_pilot.py')
installer=importlib.util.module_from_spec(spec);spec.loader.exec_module(installer)


def starter_fixture(root):
    source,original,data=fixtures(root)
    starter=root/'starter';shutil.copytree(original,starter)
    (starter/'NOTICE.md').write_text('Synthetic test masks only.\n')
    for e in data['entries']:
        e['proposal_image_sha256']=digest(source/e['image'])
        e['proposal_mask_sha256']=digest(starter/e['mask'])
    data['source_root']='.';atomic_json(starter/'manifest.json',data)
    (root/'app').mkdir();(root/'app/root_trainer.py').touch()
    return source,starter,data


class RootStarterTests(unittest.TestCase):
    def test_install_creates_three_missing_paths_without_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source,starter,data=starter_fixture(root)
            before=digest(starter/'manifest.json')
            report=installer.install_pilot(root,source_root=source,starter=starter)
            self.assertEqual(report['approved'],0);self.assertFalse(report['submitted'])
            for relative in ('root_dataset/manifest.json','hpc_job/root_train.json','hpc_job/train_roots.slurm'):
                self.assertTrue((root/relative).is_file())
            installed=load_manifest(root/'root_dataset')
            self.assertEqual(installed['source_root'],str(source.resolve()))
            self.assertTrue(all(e['review']=='unreviewed' and not e['image_sha256'] for e in installed['entries']))
            with self.assertRaisesRegex(ValueError,'Approve'):reviewed_entries(root/'root_dataset')
            with self.assertRaisesRegex(ValueError,'Approve'):export_job(root/'other-kit',work=root/'root_dataset')
            config=json.loads((root/'hpc_job/root_train.json').read_text())
            self.assertEqual(config['work'],str(root.resolve()/'root_dataset'))
            self.assertEqual(config['environment_prefix'],DEFAULT_ENV)
            self.assertEqual(digest(starter/'manifest.json'),before)
            subprocess.run(['bash','-n',str(root/'hpc_job/train_roots.slurm')],check=True)

    def test_existing_workspace_is_never_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source,starter,data=starter_fixture(root)
            (root/'root_dataset').mkdir();(root/'root_dataset/my-corrections.txt').write_text('keep')
            with self.assertRaisesRegex(ValueError,'already exists'):
                installer.install_pilot(root,source_root=source,starter=starter)
            self.assertEqual((root/'root_dataset/my-corrections.txt').read_text(),'keep')
            self.assertFalse((root/'hpc_job').exists())

    def test_existing_job_settings_block_install_before_writing_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source,starter,data=starter_fixture(root)
            (root/'hpc_job').mkdir();(root/'hpc_job/my-settings.txt').write_text('keep')
            with self.assertRaisesRegex(ValueError,'already exists'):
                installer.install_pilot(root,source_root=source,starter=starter)
            self.assertFalse((root/'root_dataset').exists())

    def test_missing_or_mismatched_source_creates_no_partial_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source,starter,data=starter_fixture(root)
            (source/data['entries'][0]['image']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'does not match'):
                installer.install_pilot(root,source_root=source,starter=starter)
            self.assertFalse((root/'root_dataset').exists());self.assertFalse((root/'hpc_job').exists())
            (source/data['entries'][0]['image']).unlink()
            with self.assertRaisesRegex(ValueError,'Missing'):
                installer.install_pilot(root,source_root=source,starter=starter)

    def test_starter_cannot_claim_review_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source,starter,data=starter_fixture(root)
            data['entries'][0]['review']='approved';atomic_json(starter/'manifest.json',data)
            with self.assertRaisesRegex(ValueError,'unreviewed'):
                installer.install_pilot(root,source_root=source,starter=starter)

    def test_published_starter_has_48_small_masks_and_attribution(self):
        starter=REPO/'examples/root_pilot';data=load_manifest(starter)
        self.assertEqual(len(data['entries']),48)
        self.assertIn('creativecommons.org/licenses/by/4.0',(starter/'NOTICE.md').read_text())
        for e in data['entries']:
            self.assertEqual(e['review'],'unreviewed');self.assertEqual(len(e['proposal_image_sha256']),64)
            p=starter/e['mask'];self.assertEqual(digest(p),e['proposal_mask_sha256'])
            self.assertLess(p.stat().st_size,25_000_000)


if __name__=='__main__':unittest.main()
