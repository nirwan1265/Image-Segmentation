"""Validate the Linux GPU manifest without creating/changing an environment."""

from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'app'))


class RootEnvironmentYamlTests(unittest.TestCase):
    def setUp(self):
        self.data = yaml.safe_load((ROOT/'environment-root-hpc.yml').read_text())

    def test_prefix_is_selected_by_the_command_not_hardcoded_in_yaml(self):
        self.assertNotIn('name', self.data)
        self.assertNotIn('prefix', self.data)
        self.assertIn('python=3.11', self.data['dependencies'])
        self.assertEqual(self.data['variables']['PYTHONNOUSERSITE'], '1')
        self.assertEqual(self.data['channels'], ['conda-forge', 'nodefaults'])

    def test_cuda_builds_are_exact_and_requirements_file_exists(self):
        pip = next(item['pip'] for item in self.data['dependencies'] if isinstance(item, dict))
        self.assertIn('--extra-index-url https://download.pytorch.org/whl/cu128', pip)
        self.assertIn('torch==2.11.0+cu128', pip)
        self.assertIn('torchvision==0.26.0+cu128', pip)
        self.assertIn('-r requirements-root-hpc.txt', pip)
        self.assertTrue((ROOT/'requirements-root-hpc.txt').is_file())
        self.assertFalse(any('sam2.git' in item or 'ultralytics' in item for item in pip))

    def test_server_recipe_uses_prefix_and_all_shell_blocks_parse(self):
        text = (ROOT/'docs/HPC_ALL_AUGMENTATIONS.md').read_text()
        self.assertIn('conda env create -p "$ENV_PREFIX" -f environment-root-hpc.yml', text)
        for block in re.findall(r'```bash\n(.*?)```', text, re.S):
            result = subprocess.run(['bash', '-n'], input=block, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_exported_kit_explains_the_direct_yaml_command(self):
        from root_hpc import write_job_template
        with tempfile.TemporaryDirectory() as tmp:
            kit = Path(tmp)/'kit'; write_job_template(kit)
            text = (kit/'README.txt').read_text()
            self.assertIn('conda env create -p /usr/local/usrapps/maize/ntanduk/plantsegmenter-gpu -f environment-root-hpc.yml', text)
            self.assertIn('already exists, skip creation', text)


if __name__ == '__main__':unittest.main()
