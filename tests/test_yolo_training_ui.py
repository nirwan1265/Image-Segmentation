"""Native training/device routing; synthetic masks and mocked subprocesses."""
from pathlib import Path
from types import SimpleNamespace
import io
import json
import tempfile
import unittest
from unittest.mock import Mock,patch

import test_workspace_ui as fixtures
import yolo_training_panel as panel
from device_widgets import DeviceDropdown


class TrainingUITests(unittest.TestCase):
    setUpClass=classmethod(fixtures.WorkspaceTests.setUpClass.__func__)
    tearDownClass=classmethod(fixtures.WorkspaceTests.tearDownClass.__func__)
    tearDown=fixtures.WorkspaceTests.tearDown
    load_fixture=fixtures.WorkspaceTests.load_fixture

    def setUp(self):
        fixtures.WorkspaceTests.setUp(self)
        self.app._train_proc=None
        self.app.target_root=None;self.app.target_root_var.set('')
        workflow=self.app.training_workflow
        workflow.kind.set(workflow.OBJECTS);workflow.show_kind();workflow.pages.select(1)
        trainer=self.app.yolo_training
        trainer._active=False;trainer._download_busy=False;trainer.close_when_finished=False
        trainer._process=None;trainer.run_dir=None;trainer.last_checkpoint=None
        self.app.training_backend_var.set('U-Net');self.app._training_backend_changed()

    def test_dropdowns_are_readonly_and_canonical(self):
        for widget in (self.app.e_dev,self.app.e_tip_dev,self.app.unet_device_widget,
                       self.app.yolo.device_widget,self.app.yolo_training.device_widget):
            self.assertIsInstance(widget,DeviceDropdown)
            self.assertEqual(str(widget.cget('state')),'readonly')
            widget.set('cpu');self.assertEqual(widget.get(),'cpu')
            widget.set('auto');self.assertEqual(widget.get(),'auto')
        # Preserve Entry-compatible callers and settings.
        self.app.e_dev.delete(0,'end');self.app.e_dev.insert(0,'cpu')
        self.assertEqual(self.app.e_dev.get(),'cpu')

    def test_backend_controls_and_train_dispatch_are_independent(self):
        sam,custom=object(),object();self.app.sam2_model=sam;self.app.tipseg_model=custom
        self.app.target_steps_var.set(777)
        with patch.object(self.app,'_launch_target_training') as unet,patch.object(self.app.yolo_training,'start') as yolo:
            for backend in ('YOLO','U-Net'):
                self.app.training_backend_var.set(backend);self.app._training_backend_changed()
                self.assertEqual(bool(self.app.yolo_training.frame.winfo_manager()),backend=='YOLO')
                self.app.train_model_button.invoke()
            unet.assert_called_once();yolo.assert_called_once()
        self.assertEqual(self.app.target_steps_var.get(),777)
        self.assertIs(self.app.sam2_model,sam);self.assertIs(self.app.tipseg_model,custom)

    def test_yolo_fields_fit_training_workspace(self):
        self.root.geometry('1080x720');self.app.workspace.pages.select(1)
        self.app.training_backend_var.set('YOLO');self.app._training_backend_changed();self.root.update()
        frame=self.app.yolo_training.frame
        for child in frame.winfo_children():
            if child.winfo_manager()=='grid':
                self.assertLessEqual(child.winfo_x()+child.winfo_width(),frame.winfo_width()+2)
        self.assertLessEqual(frame.winfo_x()+frame.winfo_width(),frame.master.winfo_width()+2)

    def test_corrected_mask_capture_preserves_history_and_full_canvas(self):
        image,masks=self.load_fixture()
        with tempfile.TemporaryDirectory() as folder:
            self.app.target_root=folder;self.app._ensure_target_dirs()
            original={'image':'old.png','masks':['old_inst01.png'],'source_image':'old-source'}
            manifest=Path(folder)/'manifest.json';manifest.write_text(json.dumps({'examples':[original],'note':'keep me'}))
            masks[0]['segmentation'][0:10,0:10]=True
            self.app.lb.selection_set(0);self.app._add_current_to_target()
            saved=json.loads(manifest.read_text());self.assertEqual(saved['examples'][0],original)
            self.assertEqual(saved['note'],'keep me');self.assertEqual(len(saved['examples']),2)
            latest=saved['examples'][-1]
            self.assertEqual(latest['source_image'],str(Path(self.app.img_path).resolve()))
            from PIL import Image
            import numpy as np
            with Image.open(latest['masks'][0]) as saved_mask:
                np.testing.assert_array_equal(np.asarray(saved_mask)>0,masks[0]['segmentation'])
            with Image.open(latest['image']) as saved_image:
                self.assertEqual(saved_image.size,(image.shape[1],image.shape[0]))

    def test_negative_capture_does_not_require_sam_or_segmentation(self):
        self.load_fixture();self.app.sr=None
        with tempfile.TemporaryDirectory() as folder:
            self.app.target_root=folder;self.app._add_negative_target()
            saved=json.loads((Path(folder)/'manifest.json').read_text())['examples']
            self.assertTrue(saved[-1]['no_target'])
            self.assertEqual(len(list((Path(folder)/'masks').glob('*_nomask.txt'))),1)

    def test_yolo_launches_real_cli_without_shell_or_unet_changes(self):
        trainer=self.app.yolo_training
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.app.target_root=str(root/'dataset');self.app._ensure_target_dirs()
            from PIL import Image
            import numpy as np
            import target_label_review as labels
            Image.new('RGB',(64,64),'white').save(root/'dataset/images/test.png')
            mask=np.zeros((64,64),np.uint8);mask[10:40,10:40]=255
            Image.fromarray(mask).save(root/'dataset/masks/test_inst01.png')
            entry=labels.scan(root/'dataset')['entries'][0]
            labels.save_annotation(root/'dataset',entry,mask)
            weights=root/'base.pt';weights.touch();trainer.weights.set(str(weights));trainer.output.set(str(root/'runs'))
            trainer.device.set('cpu');trainer.epochs.set(1);trainer.size.set(64)
            process=Mock(stdout=io.BytesIO(b''));process.poll.return_value=None
            with patch.object(panel.backend,'require_ultralytics'),patch.object(panel.subprocess,'Popen',return_value=process) as popen,patch.object(panel.threading,'Thread'):
                trainer.start()
            command=popen.call_args.args[0]
            self.assertIn(str(Path(panel.__file__).with_name('yolo_trainer.py')),command)
            self.assertNotIn('shell',popen.call_args.kwargs)
            self.assertIn('--class-name',command);self.assertIn('--device',command)
            trainer.stop();self.assertTrue((trainer.run_dir/'stop.requested').exists())
            trainer._active=False;trainer._process=None;self.app._train_proc=None

    def test_poll_waits_for_reader_final_event_after_process_exit(self):
        trainer=self.app.yolo_training;trainer._active=True
        trainer._process=Mock();trainer._process.poll.return_value=0
        with patch.object(trainer,'_schedule') as schedule:trainer._poll();schedule.assert_called_once()
        with tempfile.TemporaryDirectory() as folder:
            trainer.run_dir=Path(folder);checkpoint=Path(folder)/'best.pt';checkpoint.touch()
            (Path(folder)/'training_summary.json').write_text(json.dumps(dict(status='completed',best=str(checkpoint))))
            trainer._events.put(('finished',0));trainer._poll()
            self.assertFalse(trainer._active);self.assertEqual(trainer.last_checkpoint,str(checkpoint))

    def test_unet_blocked_during_yolo_run(self):
        self.app.yolo_training._active=True
        with patch('gui_app.subprocess.Popen') as popen:
            self.app._launch_target_training();popen.assert_not_called()
        self.app.yolo_training._active=False

    def test_load_trained_routes_only_yolo(self):
        trainer=self.app.yolo_training
        with tempfile.TemporaryDirectory() as folder:
            checkpoint=Path(folder)/'best.pt';checkpoint.touch();trainer.last_checkpoint=str(checkpoint)
            sam,custom=object(),object();self.app.sam2_model=sam;self.app.tipseg_model=custom
            with patch.object(self.app.yolo,'load') as load:
                trainer.load_trained();load.assert_called_once()
            self.assertEqual(self.app.model_type_var.get(),'yolo');self.assertEqual(self.app.yolo.path.get(),str(checkpoint))
            self.assertIs(self.app.sam2_model,sam);self.assertIs(self.app.tipseg_model,custom)
