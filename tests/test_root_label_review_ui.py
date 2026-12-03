"""Only the root label editor: tiny synthetic fixtures, no full app or model calls."""

from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import tkinter as tk
import numpy as np
from PIL import Image

from app_visuals import apply_theme
from root_dataset import SCHEMA,atomic_json,digest,load_manifest
from root_training_panel import RootLabelReview


class RootLabelReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:cls.root=tk.Tk()
        except tk.TclError as exc:raise unittest.SkipTest(str(exc))
        cls.root.withdraw();apply_theme(cls.root)
        cls.errors=[];cls.root.report_callback_exception=lambda t,e,tb:cls.errors.append(str(e))

    @classmethod
    def tearDownClass(cls):cls.root.destroy()

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name);source=root/'images';work=root/'labels'
        source.mkdir();(work/'masks').mkdir(parents=True)
        self.original=np.full((120,160),245,np.uint8)
        mask=np.zeros((120,160),bool);mask[10:100,30:34]=True;mask[40:70,90:94]=True
        mask[15:17,140:142]=True;mask[80,145]=True
        self.original[mask]=30
        Image.fromarray(self.original).save(source/'roots.png')
        Image.fromarray(mask.astype(np.uint8)*255).save(work/'masks/roots.png')
        entry=dict(id='root',image='roots.png',mask='masks/roots.png',width=160,height=120,
                   group='plant1',collection='roots',split='train',review='unreviewed',image_sha256='',mask_sha256='')
        data=dict(schema=SCHEMA,source_root=str(source),entries=[entry])
        atomic_json(work/'manifest.json',data)
        self.panel=SimpleNamespace(app=SimpleNamespace(root=self.root),work=tk.StringVar(value=str(work)),
                                   source=tk.StringVar(value=str(source)),data=data,reload=Mock())
        self.review=RootLabelReview(self.panel,entry);self.root.update()
        self.initial_mask=mask.copy();self.initial_image_hash=digest(source/'roots.png')
        self.initial_mask_hash=digest(work/'masks/roots.png')
        self.review.scale=2.;self.review.offset=[10.,20.];self.review.fitting=False;self.review.render()

    def tearDown(self):
        if self.review.window.winfo_exists():self.review.window.destroy()
        self.root.update();self.assertEqual(self.errors,[])

    def event(self,x,y):return SimpleNamespace(x=x*self.review.scale+self.review.offset[0],
                                              y=y*self.review.scale+self.review.offset[1])

    def wait_filter(self):
        deadline=time.monotonic()+3
        while self.review.filter_busy and time.monotonic()<deadline:
            self.root.update();time.sleep(.01)
        self.assertFalse(self.review.filter_busy)

    def test_rectangle_preview_does_not_erase_until_release_and_undo_restores(self):
        r=self.review;r.mode.set('Erase rectangle');r.confirm.set(True)
        r.press(self.event(150,90));r.drag(self.event(135,10))
        np.testing.assert_array_equal(r.mask,self.initial_mask)
        self.assertTrue(r.canvas.find_withtag('erase-box'))
        r.release(self.event(135,10))
        expected=self.initial_mask.copy();expected[10:90,135:150]=False
        np.testing.assert_array_equal(r.mask,expected);self.assertFalse(r.confirm.get())
        self.assertTrue(r.mask[20,31]);r.undo_edit();np.testing.assert_array_equal(r.mask,self.initial_mask)

    def test_rectangle_uses_actual_canvas_bindings(self):
        r=self.review;r.mode.set('Erase rectangle')
        a,b=self.event(138,10),self.event(150,90)
        r.canvas.event_generate('<ButtonPress-1>',x=int(a.x),y=int(a.y))
        r.canvas.event_generate('<B1-Motion>',x=int(b.x),y=int(b.y))
        r.canvas.event_generate('<ButtonRelease-1>',x=int(b.x),y=int(b.y));self.root.update()
        self.assertFalse(r.mask[15,140]);self.assertFalse(r.mask[80,145]);self.assertTrue(r.mask[20,31])

    def test_escape_cancels_rectangle_without_changes(self):
        r=self.review;r.mode.set('Erase rectangle');r.press(self.event(0,0));r.drag(self.event(160,120))
        r.cancel_gesture();r.release(self.event(160,120))
        np.testing.assert_array_equal(r.mask,self.initial_mask)

    def test_square_brush_cursor_and_stroke_undo(self):
        r=self.review;r.mode.set('Erase');r.brush_shape.set('Square');r.radius.set(3)
        r.hover(self.event(31,30));self.assertEqual(r.canvas.type(r.canvas.find_withtag('brush-cursor')[0]),'rectangle')
        r.press(self.event(31,25));r.drag(self.event(31,35));r.release(self.event(31,35))
        self.assertFalse(r.mask[30,31]);r.undo_edit();np.testing.assert_array_equal(r.mask,self.initial_mask)
        r.brush_shape.set('Round');r.hover(self.event(31,30))
        self.assertEqual(r.canvas.type(r.canvas.find_withtag('brush-cursor')[0]),'oval')

    def test_filter_preview_apply_undo_and_approval_gate(self):
        r=self.review;r.min_area.set(10);r.preview_filter();self.wait_filter()
        np.testing.assert_array_equal(r.mask,self.initial_mask)
        self.assertEqual(r.filter_preview['removed_pixels'],5)
        self.assertEqual(r.filter_preview['removed_components'],2)
        r.confirm.set(True)
        with patch('root_training_panel.messagebox.showwarning') as warning:r.approve();warning.assert_called_once()
        r.apply_filter();self.assertIsNone(r.filter_preview);self.assertFalse(r.confirm.get())
        self.assertEqual(int(r.mask.sum()),int(self.initial_mask.sum())-5)
        self.assertTrue(r.mask[20,31]);self.assertTrue(r.mask[50,91])
        r.undo_edit();np.testing.assert_array_equal(r.mask,self.initial_mask)

    def test_discard_and_size_change_do_not_modify_mask(self):
        r=self.review;r.min_area.set(10);r.preview_filter();self.wait_filter();r.discard_filter()
        np.testing.assert_array_equal(r.mask,self.initial_mask);self.assertIsNone(r.filter_preview)
        r.preview_filter();self.wait_filter();r.min_area.set(100)
        self.assertIsNone(r.filter_preview);np.testing.assert_array_equal(r.mask,self.initial_mask)

    def test_edit_during_filter_discards_stale_result(self):
        r=self.review;r.min_area.set(10)
        r.preview_filter();r.mode.set('Erase');r.paint(self.event(31,30),self.event(31,30))
        changed=r.mask.copy();self.wait_filter()
        self.assertIsNone(r.filter_preview);np.testing.assert_array_equal(r.mask,changed)

    def test_files_are_unchanged_until_explicit_approval(self):
        r=self.review;r.mode.set('Erase rectangle')
        r.press(self.event(138,10));r.release(self.event(150,90))
        self.assertEqual(digest(r.image_path),self.initial_image_hash)
        self.assertEqual(digest(r.mask_path),self.initial_mask_hash)
        r.confirm.set(True);r.approve()
        self.assertEqual(digest(r.image_path),self.initial_image_hash)
        data=load_manifest(self.panel.work.get());self.assertEqual(data['entries'][0]['review'],'approved')
        with Image.open(r.mask_path) as im:self.assertEqual(im.size,(160,120));self.assertFalse(np.asarray(im)[15,140])

    def test_close_with_filter_worker_has_no_late_tk_callbacks(self):
        r=self.review;r.preview_filter();r.window.destroy()
        for _ in range(10):self.root.update();time.sleep(.01)
        self.assertTrue(r.closed)


if __name__=='__main__':unittest.main()
