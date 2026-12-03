"""Native controls and job/config routing; no trained model is loaded."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import test_workspace_ui as fixtures
from test_root_training import fixtures as data_fixtures, approve_all
from root_dataset import digest
import root_training_panel as panel_module
from training_augmentation import as_dict


class AugmentationUITests(unittest.TestCase):
    setUpClass = classmethod(fixtures.WorkspaceTests.setUpClass.__func__)
    tearDownClass = classmethod(fixtures.WorkspaceTests.tearDownClass.__func__)
    tearDown = fixtures.WorkspaceTests.tearDown

    def setUp(self):
        fixtures.WorkspaceTests.setUp(self)
        self.panel = self.app.root_training; self.panel.busy = False; self.panel.process = None
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.source, self.work, self.data = data_fixtures(self.folder)
        self.panel.work.set(str(self.work)); self.panel.source.set(str(self.source)); self.panel.reload()
        self.panel.run.set(str(self.folder/'run')); self.panel.tile.set(64); self.panel.device.set('cpu')
        self.controls = self.panel.augmentation_controls
        for key, variable in self.controls.variables.items():variable.set(as_dict()[key])
        self.app.workspace.pages.select(1)
        self.app.training_workflow.kind.set(self.app.training_workflow.BINARY)
        self.app.training_workflow.show_kind(); self.app.training_workflow.pages.select(1)
        self.root.update()

    def test_defaults_and_checkbox_parameter_states(self):
        self.assertEqual(self.controls.settings(), as_dict())
        for key in ('zoom', 'width'):
            self.assertTrue(all(str(w.cget('state')) == 'disabled' for w in self.controls.groups[key]))
            self.controls.variables[key].set(True)
            self.assertTrue(all(str(w.cget('state')) in ('normal', 'readonly') for w in self.controls.groups[key]))

    def test_selected_options_survive_format_and_step_switches_without_unloading_models(self):
        sam, yolo, custom = object(), object(), object()
        self.app.sam2_model = sam; self.app.yolo.model = yolo; self.app.tipseg_model = custom
        self.controls.variables['width'].set(True); self.controls.variables['quarter_turns'].set(True)
        self.controls.variables['width_direction'].set('thinner')
        workflow = self.app.training_workflow
        workflow.kind.set(workflow.OBJECTS); workflow.show_kind(); workflow.pages.select(2)
        workflow.kind.set(workflow.BINARY); workflow.show_kind(); workflow.pages.select(1)
        self.assertTrue(self.controls.settings()['width']); self.assertEqual(self.controls.settings()['width_direction'], 'thinner')
        self.assertIs(self.app.sam2_model, sam); self.assertIs(self.app.yolo.model, yolo); self.assertIs(self.app.tipseg_model, custom)

    def test_slurm_export_carries_settings_without_submitting(self):
        approve_all(self.work, self.data, self.source)
        self.controls.variables['zoom'].set(True); self.controls.variables['width'].set(True)
        destination = self.folder/'kit'
        with patch.object(panel_module.filedialog, 'askdirectory', return_value=str(destination)), \
             patch.object(self.panel, 'launch') as launch, patch.object(panel_module.subprocess, 'Popen') as process:
            self.panel.export(); launch.assert_called_once()
            launch.call_args.args[0]()
            process.assert_not_called()
        config = json.loads((destination/'root_train.json').read_text())
        self.assertEqual(config['augmentations'], self.controls.settings())
        self.assertEqual(config['device'], 'cuda:0')

    def test_local_launch_uses_identical_options_without_running_training(self):
        approve_all(self.work, self.data, self.source)
        self.controls.variables['zoom'].set(True); self.controls.variables['width'].set(True)
        process = Mock(); process.poll.return_value = None
        with patch.object(panel_module.subprocess, 'Popen', return_value=process) as launch, \
             patch.object(panel_module.threading, 'Thread'):
            self.panel.start_local()
        command = launch.call_args.args[0]; path = Path(command[command.index('--config')+1])
        try:
            config = json.loads(path.read_text())
            self.assertEqual(config['augmentations'], self.controls.settings())
            self.assertEqual(config['device'], 'cpu')
        finally:
            path.unlink(); self.panel.process = None; self.panel.busy = False

    def test_invalid_range_blocks_export_and_local_launch(self):
        self.controls.variables['zoom_min'].set(1.4); self.controls.variables['zoom_max'].set(.8)
        with patch.object(panel_module.subprocess, 'Popen') as process, patch.object(panel_module.messagebox, 'showerror') as error:
            self.panel.start_local(); process.assert_not_called(); error.assert_called_once()
        self.assertFalse((self.folder/'run').exists())

    def test_preview_has_paired_labels_and_does_not_save_or_train(self):
        self.controls.variables['quarter_turns'].set(True)
        self.controls.variables['zoom'].set(True); self.controls.variables['zoom_probability'].set(1.)
        paths = list(self.source.glob('*.png')) + list(self.work.rglob('*.png')) + [self.work/'manifest.json']
        before = {p: digest(p) for p in paths}
        with patch.object(self.panel, 'launch') as launch, patch.object(panel_module.subprocess, 'Popen') as process:
            self.panel.preview_augmentations(); launch.assert_called_once()
            self.assertEqual(launch.call_args.args[1], 'augmentation_preview')
            value = launch.call_args.args[0](); self.assertEqual(value[0].size, (512, 564))
            self.panel.show_augmentation_preview(value); self.root.update()
            self.addCleanup(self.panel.augmentation_window.destroy)
            self.assertIn('thickness', value[2]); process.assert_not_called()
        self.assertEqual(before, {p: digest(p) for p in paths})
        self.assertFalse((self.folder/'run').exists())

    def test_preview_requires_finishing_unsaved_label_review(self):
        self.panel.review(); review = self.panel.reviewer
        self.addCleanup(review.window.destroy)
        with patch.object(self.panel, 'launch') as launch, patch.object(panel_module.messagebox, 'showerror') as error:
            self.panel.preview_augmentations(); launch.assert_not_called(); error.assert_called_once()
            self.assertIn('saved labels', error.call_args.args[1])

    def test_controls_fit_1080_window(self):
        self.root.geometry('1080x720'); self.root.update()
        for row in self.controls.winfo_children():
            if hasattr(row, '_reflow'):row._reflow()
        self.root.update()
        self.assertLessEqual(self.controls.winfo_x()+self.controls.winfo_width(), self.controls.master.winfo_width()+2)
        for row in self.controls.winfo_children():
            for widget in row.winfo_children():
                if widget.winfo_ismapped():self.assertLessEqual(widget.winfo_x()+widget.winfo_width(), row.winfo_width()+2)


if __name__ == '__main__':unittest.main()
