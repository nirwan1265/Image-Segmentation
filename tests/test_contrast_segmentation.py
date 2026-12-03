"""Contrast-only synthetic checks. No checkpoints, training or model inference."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import numpy as np
from PIL import Image
from contrast_segmentation import ContrastOptions,predict_masks


class ContrastSegmentationTests(unittest.TestCase):
    def rgb(self,gray):return np.repeat(np.asarray(gray,dtype=np.uint8)[:,:,None],3,axis=2)

    def test_default_exactly_matches_root_proposal_threshold(self):
        rng=np.random.default_rng(4);rgb=rng.integers(0,256,(45,70,3),dtype=np.uint8);before=rgb.copy()
        masks=predict_masks(rgb)
        expected=np.asarray(Image.fromarray(rgb).convert('L'))<205
        np.testing.assert_array_equal(masks[0]['segmentation'],expected)
        np.testing.assert_array_equal(rgb,before)
        self.assertEqual(masks[0]['meta']['source'],'contrast')
        self.assertNotIn('confidence',masks[0]['meta']);self.assertNotIn('model',masks[0]['meta'])

    def test_dark_and_light_modes_use_strict_cutoff(self):
        rgb=self.rgb([[0,49,50,51,204,205,206,255]])
        dark=predict_masks(rgb,ContrastOptions(threshold=205))[0]['segmentation']
        light=predict_masks(rgb,ContrastOptions(threshold=50,polarity='light'))[0]['segmentation']
        np.testing.assert_array_equal(dark,[[True,True,True,True,True,False,False,False]])
        np.testing.assert_array_equal(light,[[False,False,False,True,True,True,True,True]])

    def test_default_combines_disconnected_fragments_without_dropping_tips(self):
        gray=np.full((50,80),255,np.uint8);gray[3:35,10]=0;gray[20:25,55:59]=0;gray[45,70]=0
        masks=predict_masks(self.rgb(gray));self.assertEqual(len(masks),1)
        self.assertEqual(masks[0]['area'],53);self.assertEqual(masks[0]['bbox'],[10,3,61,43])

    def test_optional_area_filter_keeps_all_regions_at_cutoff(self):
        gray=np.full((30,50),255,np.uint8);gray[2:7,3:5]=0;gray[15:20,30:32]=0;gray[25,45]=0
        masks=predict_masks(self.rgb(gray),ContrastOptions(min_area=10,split_components=True))
        self.assertEqual(len(masks),2);self.assertEqual([m['area'] for m in masks],[10,10])
        combined=predict_masks(self.rgb(gray),ContrastOptions(min_area=10))
        self.assertEqual(len(combined),1);self.assertEqual(combined[0]['area'],20)

    def test_empty_full_and_thin_diagonal_foreground(self):
        self.assertEqual(predict_masks(self.rgb(np.full((5,5),255))),[])
        full=predict_masks(self.rgb(np.zeros((5,5))))[0]
        self.assertEqual(full['area'],25);self.assertEqual(full['bbox'],[0,0,5,5])
        gray=np.full((10,10),255,np.uint8);np.fill_diagonal(gray,0)
        self.assertEqual(len(predict_masks(self.rgb(gray),ContrastOptions(split_components=True))),1)

    def test_split_noise_guard_does_not_silently_drop_regions(self):
        gray=np.full((90,90),255,np.uint8);gray[::3,::3]=0
        with self.assertRaisesRegex(ValueError,'too much mask memory'):
            predict_masks(self.rgb(gray),ContrastOptions(split_components=True))
        self.assertEqual(predict_masks(self.rgb(gray))[0]['area'],900)

    def test_invalid_settings_and_images(self):
        for options in (ContrastOptions(threshold=-1),ContrastOptions(threshold=256),ContrastOptions(polarity='auto'),
                        ContrastOptions(min_area=-1),ContrastOptions(threshold=True),ContrastOptions(split_components=1)):
            with self.assertRaises(ValueError):options.validate()
        for rgb in (np.zeros((3,3)),np.zeros((3,3,4),np.uint8),np.zeros((0,3,3),np.uint8)):
            with self.assertRaises(ValueError):predict_masks(rgb)


if __name__=='__main__':unittest.main()
