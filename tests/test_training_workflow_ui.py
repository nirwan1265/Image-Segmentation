"""Three-step workflow tests: synthetic labels, mocked launches, no training."""

from pathlib import Path
import shlex
import tempfile
import unittest
from unittest.mock import Mock,patch

import numpy as np
import test_workspace_ui as fixtures
from test_target_label_review import dataset,approve
import target_label_review as labels
import root_training_panel


class WorkflowUITests(unittest.TestCase):
    setUpClass=classmethod(fixtures.WorkspaceTests.setUpClass.__func__)
    tearDownClass=classmethod(fixtures.WorkspaceTests.tearDownClass.__func__)
    tearDown=fixtures.WorkspaceTests.tearDown

    def setUp(self):
        fixtures.WorkspaceTests.setUp(self)
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);dataset(self.folder)
        self.app.target_root_var.set(str(self.folder));self.app.target_root=str(self.folder)
        self.app._ensure_target_dirs();self.app.target_review.reload()
        self.app._train_proc=None;self.app.yolo_training._active=False
        self.app.yolo_training._download_busy=False
        self.app.target_device_var.set('cpu');self.app.target_resume_var.set(False)
        self.app.target_initial_weights.set('');self.app.target_pretrained_var.set(False)
        self.app.target_allow_empty_var.set(True)
        self.app.target_out_var.set(str(self.folder/'result.pth'))
        self.app.training_backend_var.set('U-Net');self.app._training_backend_changed()
        self.workflow=self.app.training_workflow
        self.app.workspace.pages.select(1)

    def test_three_steps_and_format_switch_preserve_models_and_settings(self):
        self.assertEqual([self.workflow.pages.tab(t,'text') for t in self.workflow.pages.tabs()],
            ['1  Dataset & Label Review','2  Train','3  Evaluate & Use'])
        sam,custom,yolo=object(),object(),object()
        self.app.sam2_model=sam;self.app.tipseg_model=custom;self.app.yolo.model=yolo
        self.app.target_steps_var.set(1234)
        for kind in (self.workflow.OBJECTS,self.workflow.BINARY,self.workflow.OBJECTS):
            self.workflow.kind.set(kind);self.workflow.show_kind();self.root.update()
            self.assertEqual(bool(self.workflow.binary[0].winfo_manager()),kind==self.workflow.BINARY)
            self.assertEqual(bool(self.workflow.objects[0].winfo_manager()),kind==self.workflow.OBJECTS)
        self.assertEqual(self.app.target_steps_var.get(),1234)
        self.assertIs(self.app.sam2_model,sam);self.assertIs(self.app.tipseg_model,custom)
        self.assertIs(self.app.yolo.model,yolo)

    def test_navigation_changes_only_the_step(self):
        self.workflow.pages.select(0)
        with patch('gui_app.subprocess.Popen') as process:
            for delta,expected in ((-1,0),(1,1),(1,2),(1,2),(-1,1)):
                self.workflow.move(delta);self.assertEqual(self.workflow.pages.index('current'),expected)
            process.assert_not_called()

    def test_training_controls_fit_small_window_in_both_formats(self):
        self.root.geometry('1080x720')
        for kind,frame in ((self.workflow.OBJECTS,self.workflow.objects[1]),
                           (self.workflow.BINARY,self.workflow.binary[1])):
            self.workflow.kind.set(kind);self.workflow.show_kind();self.workflow.pages.select(1)
            self.root.update()
            def check(parent):
                for child in parent.winfo_children():
                    if child.winfo_ismapped() and child.winfo_manager()=='grid':
                        self.assertLessEqual(child.winfo_x()+child.winfo_width(),parent.winfo_width()+2)
                    check(child)
            check(frame)

    def test_object_editor_preserves_color_context_and_individual_files(self):
        panel=self.app.target_review
        entry=next(e for e in panel.data['entries'] if not e['negative'])
        panel.tree.selection_set(entry['id']);panel.review();reviewer=panel.reviewer;self.root.update()
        self.addCleanup(lambda:reviewer.window.destroy() if reviewer.window.winfo_exists() else None)
        self.assertEqual(reviewer.image.mode,'RGB')
        self.assertEqual(reviewer.image.getpixel((0,0)),(40,130,60))
        self.assertTrue(reviewer.context_mask.any())
        self.assertFalse(np.any(reviewer.mask & reviewer.context_mask))
        old_other=(self.folder/entry['context_masks'][0]).read_bytes()
        reviewer.confirm.set(True);reviewer.approve()
        self.assertEqual((self.folder/entry['context_masks'][0]).read_bytes(),old_other)
        self.assertEqual(sum(e['review']=='approved' for e in panel.data['entries']),1)

    def test_negative_editor_starts_empty_and_can_be_approved(self):
        panel=self.app.target_review
        entry=next(e for e in panel.data['entries'] if e['negative'])
        panel.tree.selection_set(entry['id']);panel.review();reviewer=panel.reviewer
        self.addCleanup(lambda:reviewer.window.destroy() if reviewer.window.winfo_exists() else None)
        self.assertFalse(reviewer.mask.any())
        reviewer.confirm.set(True);reviewer.approve()
        self.assertEqual(next(e for e in panel.data['entries'] if e['negative'])['review'],'approved')

    def test_unreviewed_blocks_both_backends_without_models_or_jobs(self):
        with patch('gui_app.subprocess.Popen') as process,patch('yolo_segmentation.require_ultralytics') as yolo:
            self.app._launch_target_training();self.app.yolo_training.start()
            process.assert_not_called();yolo.assert_not_called()

    def test_classic_launch_uses_explicit_matching_weights_and_review_flag(self):
        approve(self.folder)
        checkpoint=self.folder/'starting model.pth';checkpoint.touch()
        self.app.target_resume_var.set(True);self.app.target_initial_weights.set(str(checkpoint))
        process=Mock();process.poll.return_value=None
        with patch('gui_app.subprocess.Popen',return_value=process) as popen,patch('gui_app.threading.Thread'):
            self.app._launch_target_training()
        command=shlex.split(popen.call_args.args[0])
        self.assertIn('--require-reviewed',command)
        self.assertEqual(command[command.index('--resume')+1],str(checkpoint))
        self.assertNotIn('--pretrained',command)
        self.app._train_proc=None

    def test_missing_start_weights_block_instead_of_silently_training_from_scratch(self):
        approve(self.folder);self.app.target_resume_var.set(True)
        self.app.target_initial_weights.set(str(self.folder/'absent.pth'))
        with patch('gui_app.subprocess.Popen') as popen:self.app._launch_target_training();popen.assert_not_called()

    def test_failed_refresh_cannot_verify_previous_dataset(self):
        approve(self.folder);self.app.target_review.reload()
        self.app.target_root_var.set(str(self.folder/'missing'))
        with patch('target_review_panel.labels.require_reviewed') as verify:
            self.app.target_review.verify();verify.assert_not_called()

    def test_new_binary_runs_default_to_general_not_connectivity_prior(self):
        self.assertEqual(self.app.root_training.foreground_name,'foreground')
        self.assertEqual(self.app.root_training.connectivity.get(),0.)
        with patch.object(root_training_panel,'prepare_dataset') as prepare:
            self.workflow.kind.set(self.workflow.BINARY);self.workflow.show_kind()
            self.workflow.pages.select(0);self.root.update()
            prepare.assert_not_called()


if __name__=='__main__':unittest.main()
