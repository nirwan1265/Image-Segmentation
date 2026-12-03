"""Small synthetic masks only: no app, inference, training, or real-image edits."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import numpy as np
from root_label_tools import MaskEditHistory, brush_patch, rectangle_bounds, small_components


class RootLabelToolsTests(unittest.TestCase):
    def test_rectangle_reverse_clip_and_zero_area(self):
        self.assertEqual(rectangle_bounds((12.2,9.7),(-5,2.1),(10,10)),(0,2,10,10))
        self.assertIsNone(rectangle_bounds((5,5),(5,8),(10,10)))
        self.assertIsNone(rectangle_bounds((-5,-5),(-1,-1),(10,10)))
        with self.assertRaises(ValueError):rectangle_bounds((float('nan'),0),(2,3),(10,10))

    def test_round_and_square_brush_have_different_corners(self):
        mask=np.ones((20,20),bool)
        for shape,corner in (('Round',True),('Square',False)):
            box,patch=brush_patch(mask,(10,10),(10,10),2,shape)
            x0,y0,x1,y1=box;result=mask.copy();result[y0:y1,x0:x1]=patch
            self.assertEqual(bool(result[8,8]),corner)
            self.assertFalse(result[10,10]);self.assertFalse(result[10,12])
            self.assertTrue(result[10,13])
        self.assertTrue(mask.all())

    def test_square_stroke_is_continuous_including_diagonal(self):
        mask=np.zeros((30,30),bool)
        box,patch=brush_patch(mask,(3,3),(24,24),2,'Square',add=True)
        x0,y0,x1,y1=box;mask[y0:y1,x0:x1]=patch
        self.assertTrue(all(mask[i,i] for i in range(3,25)))
        self.assertTrue(mask[1,1]);self.assertTrue(mask[26,26])
        self.assertFalse(mask[1,25])

    def test_brush_clips_at_image_edges_and_validates_size(self):
        mask=np.ones((10,10),bool)
        box,patch=brush_patch(mask,(-1,0),(1,0),3,'Square')
        self.assertEqual(box[:2],(0,0));self.assertLessEqual(box[2],10)
        self.assertFalse(patch[0,0])
        self.assertEqual(brush_patch(mask,(-100,-100),(-90,-90),2),(None,None))
        for radius in (0,1001,1.5):
            with self.assertRaises(ValueError):brush_patch(mask,(1,1),(2,2),radius)

    def test_filter_preserves_all_large_components_and_connected_fine_tip(self):
        mask=np.zeros((30,40),bool)
        mask[3:20,4:6]=True;mask[19,6:16]=True
        mask[3:12,28:31]=True;mask[25,20]=True;mask[25:27,35:37]=True
        before=mask.copy();result=small_components(mask,10)
        self.assertEqual(result['components'],4);self.assertEqual(result['removed_components'],2)
        self.assertEqual(result['removed_pixels'],5)
        filtered=mask & ~result['removed']
        self.assertTrue(filtered[19,15]);self.assertTrue(filtered[5,29])
        np.testing.assert_array_equal(mask,before)

    def test_filter_inclusive_area_cutoff_diagonals_and_empty_mask(self):
        mask=np.zeros((10,10),bool);mask[1,1]=True;mask[2,2]=True
        self.assertEqual(small_components(mask,2)['removed_pixels'],0)
        self.assertEqual(small_components(mask,3)['removed_pixels'],2)
        self.assertEqual(small_components(mask,0)['removed_pixels'],0)
        self.assertEqual(small_components(np.zeros((2,2),bool),10)['components'],0)
        with self.assertRaises(ValueError):small_components(mask,-1)

    def test_one_undo_restores_whole_stroke_with_overlapping_patches(self):
        mask=np.ones((30,30),bool);before=mask.copy();history=MaskEditHistory()
        history.begin()
        for a,b in (((5,5),(10,5)),((10,5),(15,8))):
            box,patch=brush_patch(mask,a,b,2);history.capture(mask,box)
            x0,y0,x1,y1=box;mask[y0:y1,x0:x1]=patch
        history.end();self.assertFalse(np.array_equal(mask,before))
        self.assertTrue(history.undo(mask));np.testing.assert_array_equal(mask,before)
        self.assertFalse(history.undo(mask))

    def test_undo_memory_and_step_limits(self):
        mask=np.ones((10,10),bool);history=MaskEditHistory(max_bytes=40,max_steps=2)
        for i in range(5):
            history.begin();history.capture(mask,(0,0,10,10));mask[i]=False;history.end()
        self.assertLessEqual(history.bytes,40);self.assertEqual(len(history.edits),2)
        self.assertTrue(history.undo(mask));self.assertTrue(history.undo(mask))
        self.assertFalse(history.undo(mask))


if __name__=='__main__':unittest.main()
