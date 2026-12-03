"""Native root workflow integration using synthetic images and mocked jobs."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import test_workspace_ui as fixtures
from test_root_training import fixtures as root_fixtures, approve_all
import root_training_panel as panel


class RootTrainingUITests(unittest.TestCase):
    setUpClass=classmethod(fixtures.WorkspaceTests.setUpClass.__func__)
    tearDownClass=classmethod(fixtures.WorkspaceTests.tearDownClass.__func__)
    tearDown=fixtures.WorkspaceTests.tearDown
    load_fixture=fixtures.WorkspaceTests.load_fixture

    def setUp(self):
        fixtures.WorkspaceTests.setUp(self)
        self.panel=self.app.root_training
        self.panel.busy=False;self.panel.data=None;self.panel.process=None
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.source,self.work,self.data=root_fixtures(Path(self.tmp.name))
        self.panel.source.set(str(self.source));self.panel.work.set(str(self.work))
        self.panel.run.set(str(Path(self.tmp.name)/'run'));self.panel.reload()

    def test_roots_are_independent_of_existing_models(self):
        sam,unet,yolo=object(),object(),object()
        self.app.sam2_model=sam;self.app.tipseg_model=unet;self.app.yolo.model=yolo
        self.app.workspace.pages.select(1)
        workflow=self.app.training_workflow
        workflow.kind.set(workflow.BINARY);workflow.show_kind()
        workflow.pages.select(0);self.root.update()
        self.assertIn('Dataset & Label Review',workflow.pages.tab(workflow.pages.select(),'text'))
        self.assertIs(self.app.sam2_model,sam);self.assertIs(self.app.tipseg_model,unet)
        self.assertIs(self.app.yolo.model,yolo)
        self.assertEqual(len(self.panel.tree.get_children()),9)

    def test_review_requires_confirmation_and_preserves_dimensions(self):
        self.panel.review();review=self.panel.reviewer;self.root.update()
        self.addCleanup(lambda:review.window.destroy() if review.window.winfo_exists() else None)
        with patch.object(panel.messagebox,'showwarning') as warning:
            review.approve();warning.assert_called_once()
        self.assertEqual(review.mask.shape,(96,128))
        review.confirm.set(True);review.approve()
        self.assertEqual(self.panel.data['entries'][0]['review'],'approved')

    def test_label_paint_coordinates_do_not_depend_on_zoom(self):
        from types import SimpleNamespace
        self.panel.review();review=self.panel.reviewer;self.root.update()
        self.addCleanup(review.window.destroy)
        review.mode.set('Erase');review.radius.set(2)
        review.scale=2.;review.offset=[10.,20.]
        p=SimpleNamespace(x=10+22*2,y=20+40*2)
        review.paint(p,p)
        self.assertFalse(review.mask[40,22]);self.assertFalse(review.confirm.get())
        review.mode.set('Add root');review.paint(p,p)
        self.assertTrue(review.mask[40,22])

    def test_source_change_during_review_requires_reopening(self):
        from PIL import Image
        self.panel.review();review=self.panel.reviewer;self.root.update()
        self.addCleanup(review.window.destroy)
        Image.new('L',(128,96),20).save(review.image_path)
        review.confirm.set(True)
        with patch.object(panel.messagebox,'showerror') as error:
            review.approve();error.assert_called_once()
        from root_dataset import load_manifest
        self.assertEqual(load_manifest(self.work)['entries'][0]['review'],'unreviewed')

    def test_review_fit_tracks_canvas_resize_until_manual_zoom(self):
        self.panel.review();review=self.panel.reviewer;self.root.update()
        self.addCleanup(review.window.destroy)
        review.fit();before=review.scale
        review.window.geometry('750x600');self.root.update()
        expected=min(review.canvas.winfo_width()/review.image.width,review.canvas.winfo_height()/review.image.height)
        self.assertAlmostEqual(review.scale,expected)
        review.zoom(2);scale=review.scale;self.assertFalse(review.fitting)
        review.window.geometry('900x700');self.root.update();self.assertEqual(review.scale,scale)

    def test_job_export_only_queues_file_generation(self):
        with patch.object(panel.filedialog,'askdirectory',return_value=str(Path(self.tmp.name)/'kit')),patch.object(self.panel,'launch') as launch:
            self.panel.export();launch.assert_called_once()
            self.assertEqual(launch.call_args.args[1],'exported')
        self.assertFalse((Path(self.tmp.name)/'kit').exists())

    def test_no_local_process_without_reviewed_labels(self):
        with patch.object(panel.subprocess,'Popen') as popen,patch.object(panel.messagebox,'showerror') as error:
            self.panel.start_local();popen.assert_not_called();error.assert_called_once()

    def test_refresh_preview_and_status_from_returned_run(self):
        from PIL import Image
        import json
        run=Path(self.panel.run.get());run.mkdir()
        (run/'status.json').write_text(json.dumps(dict(status='completed',step=100,target_steps=100,val_crop_iou=.7)))
        Image.new('RGB',(128,100),'white').save(run/'preview.png');(run/'best.pth').touch()
        self.panel.refresh_run();self.root.update()
        self.assertIn('100/100',self.panel.status.get());self.assertIsNotNone(self.panel.photo)
        self.assertEqual(self.panel.checkpoint.get(),str(run/'best.pth'))

    def test_stale_root_prediction_is_discarded(self):
        import numpy as np
        original,_=self.load_fixture();old=self.app.img
        self.app.img=self.app.img.copy()
        self.panel.apply_prediction((old,self.app.img_path,original,np.ones(original.shape[:2],bool),'model.pth',self.panel.document_token(),False))
        self.assertIn('stale',self.panel.status.get())
        self.assertEqual(len(self.app.sr.masks),2)

    def test_edited_regions_reject_prediction_and_apply_is_undoable(self):
        import numpy as np
        original,_=self.load_fixture();token=self.panel.document_token()
        result=(self.app.img,self.app.img_path,original,np.ones(original.shape[:2],bool),'model.pth',token,False)
        self.app.sr.masks[0]['segmentation'][0,0]=True
        self.panel.apply_prediction(result)
        self.assertIn('stale',self.panel.status.get())
        result=(*result[:5],self.panel.document_token(),False)
        self.panel.apply_prediction(result);self.assertEqual(len(self.app.sr.masks),1)
        self.app.undo();self.assertEqual(len(self.app.sr.masks),2)


if __name__=='__main__':unittest.main()
