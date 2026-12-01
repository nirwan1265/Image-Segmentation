"""Template registration regressions, not a biological validation benchmark."""

import copy
import json
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import leaf_shape_fitting as fitting


def ellipse(angle=27):
    result=np.zeros((240,300),np.uint8)
    cv2.ellipse(result,(150,120),(82,49),angle,0,360,1,-1)
    return result.astype(bool)


def legacy_ellipse(base):
    """The previous centroid/PCA placement, retained only as a baseline."""
    ys,xs=np.nonzero(base); pts=np.column_stack((xs,ys)).astype(np.float32)
    centered=pts-pts.mean(axis=0); _,vectors=np.linalg.eigh(np.cov(centered.T))
    major=vectors[:,-1]; minor=np.array([-major[1],major[0]])
    hm=np.ptp(centered@major)/2; hn=np.ptp(centered@minor)/2
    angle=np.degrees(np.arctan2(major[0],major[1]))
    candidate=np.zeros(base.shape,np.uint8)
    cv2.ellipse(candidate,(round(float(xs.mean())),round(float(ys.mean()))),
                (max(3,int(hn)),max(3,int(hm))),float(angle),0,360,1,-1)
    return base|candidate.astype(bool)


class LeafShapeTests(unittest.TestCase):
    def test_every_gallery_name_has_a_nonempty_shared_template(self):
        for name in (*fitting.LEAF_SHAPES,*fitting.CROP_SHAPES):
            with self.subTest(name=name):
                template=fitting.template_mask(name)
                self.assertEqual(template.shape,(256,256)); self.assertGreater(template.sum(),10)
                self.assertEqual(cv2.connectedComponents(template,connectivity=8)[0],2)

    def test_crop_species_are_distinct_and_never_plain_ellipse(self):
        masks=[fitting.template_mask(name).tobytes() for name in fitting.CROP_SHAPES]
        self.assertEqual(len(set(masks)),len(masks))
        self.assertNotIn(fitting.template_mask('Ellipse').tobytes(),masks)

    def test_unknown_names_are_errors_not_ellipse_fallbacks(self):
        with self.assertRaisesRegex(ValueError,'Unknown leaf shape'): fitting.template_mask('TypoSpecies')

    def test_aliases_are_consistent(self):
        for alias,name in [('corn','Maize'),('Elliptical','Ellipse'),('bean','CommonBean'),('sword','Ensiform')]:
            np.testing.assert_array_equal(fitting.template_mask(alias),fitting.template_mask(name))

    def test_cached_template_cannot_be_mutated(self):
        with self.assertRaises(ValueError): fitting.template_mask('Maize')[100,100]=0

    def test_rotated_and_occluded_ellipses_improve_over_previous_placement(self):
        old_scores=[]; new_scores=[]
        for angle in (0,27,68,110):
            for side in ('top','left','notch'):
                truth=ellipse(angle); base=truth.copy()
                if side=='top': base[:96]=False
                if side=='left': base[:,:110]=False
                if side=='notch': base[70:135,150:]=False
                result=fitting.fit_shape(base,'Ellipse').complete(base)
                old=legacy_ellipse(base)
                iou=lambda mask: np.count_nonzero(mask&truth)/np.count_nonzero(mask|truth)
                old_scores.append(iou(old)); new_scores.append(iou(result))
                self.assertTrue(np.all(result[base]))
                self.assertLessEqual(np.count_nonzero(result&~base),int(.5*base.sum()))
        self.assertGreater(np.mean(new_scores),np.mean(old_scores)+.08)
        self.assertGreater(np.mean(new_scores),.86)

    def test_complete_leaf_does_not_get_large_unnecessary_growth(self):
        base=ellipse()
        result=fitting.fit_shape(base,'Ellipse').complete(base)
        self.assertLess(np.count_nonzero(result&~base)/base.sum(),.035)

    def test_hard_growth_limits_are_obeyed_at_native_resolution(self):
        for shape in ((240,300),(960,1200)):
            base=cv2.resize(ellipse().astype(np.uint8),(shape[1],shape[0]),interpolation=cv2.INTER_NEAREST).astype(bool)
            base[:shape[0]//2]=False
            for limit in (0,.05,.15):
                with self.subTest(shape=shape,limit=limit):
                    fit=fitting.fit_shape(base,'Ellipse',max_added_fraction=limit)
                    result=fit.complete(base) if fit else base
                    self.assertTrue(np.all(result[base]))
                    self.assertLessEqual(np.count_nonzero(result&~base),int(limit*base.sum()))

    def test_higher_cost_discourages_extra_area(self):
        base=ellipse(); base[70:135,150:]=False
        low=fitting.fit_shape(base,'Ellipse',area_penalty=.15).complete(base)
        high=fitting.fit_shape(base,'Ellipse',area_penalty=3).complete(base)
        self.assertLessEqual(np.count_nonzero(high&~base),np.count_nonzero(low&~base))

    def test_inputs_and_original_outlier_pixels_are_not_changed(self):
        base=ellipse(); base[:96]=False; base[5,5]=True
        original=base.copy()
        result=fitting.fit_shape(base,'Ovate').complete(base)
        np.testing.assert_array_equal(base,original)
        self.assertTrue(result[5,5]); self.assertTrue(np.all(result[base]))

    def test_no_new_floating_components(self):
        base=ellipse(); base[:96]=False
        candidate=np.ones_like(base); candidate[:20,:20]=False
        result=fitting.preserve_and_limit(base,candidate,.03)
        count,labels=cv2.connectedComponents(result.astype(np.uint8))
        self.assertTrue(all(base[labels==i].any() for i in range(1,count)))
        distant=np.zeros_like(base); distant[1:10,1:10]=True
        np.testing.assert_array_equal(fitting.preserve_and_limit(base,distant),base)

    def test_native_frame_and_border_leaf_are_preserved(self):
        base=ellipse(); base=np.roll(base,-125,axis=1); base[:,150:]=False
        fit=fitting.fit_shape(base,'Ovate'); result=fit.complete(base) if fit else base
        self.assertEqual(result.shape,base.shape); self.assertTrue(np.all(result[base]))

    def test_all_crop_templates_fit_without_losing_observations(self):
        base=ellipse(); base[:96]=False
        for name in fitting.CROP_SHAPES:
            with self.subTest(name=name):
                fit=fitting.fit_shape(base,name)
                self.assertIsNotNone(fit)
                result=fit.complete(base)
                self.assertTrue(np.all(result[base])); self.assertLessEqual((result&~base).sum(),int(base.sum()*.5))

    def test_manual_transform_preserves_originals_and_is_explicit_growth_override(self):
        base=ellipse(); fit=fitting.fit_shape(base,'Ellipse',max_added_fraction=.05)
        result=fit.complete(base,scale=1.4,offset=(5,3),rotation=12)
        self.assertTrue(np.all(result[base])); self.assertGreater((result&~base).sum(),int(.05*base.sum()))
        with self.assertRaises(ValueError): fit.complete(base,scale=float('nan'))

    def test_empty_tiny_invalid_masks_and_invalid_settings(self):
        self.assertIsNone(fitting.fit_shape(np.zeros((10,10),bool),'Ellipse'))
        with self.assertRaises(ValueError): fitting.fit_shape(np.zeros((10,10,3)),'Ellipse')
        for cost,limit in [(0,.5),(.6,-1),(.6,2.1),(float('nan'),.5)]:
            with self.assertRaises(ValueError): fitting.fit_shape(ellipse(),'Ellipse',cost,limit)

    def test_deterministic_registration(self):
        base=ellipse(); base[:96]=False
        a=fitting.fit_shape(base,'Arabidopsis'); b=fitting.fit_shape(base,'Arabidopsis')
        self.assertEqual(a,b)

    def test_record_application_preserves_pixels_and_marks_estimated_geometry(self):
        base=ellipse(); candidate=base.copy(); candidate[80:130,210:240]=True
        record=dict(segmentation=base,area=int(base.sum()),bbox=[0,0,1,1],meta={'source':'sam2'})
        before=copy.deepcopy(record)
        result=fitting.completed_record(record,base,candidate,{'template':'Ovate'})
        self.assertTrue(np.all(result['segmentation'][base]))
        self.assertEqual(result['meta']['geometry_source'],'estimated_or_completed')
        self.assertEqual(result['bbox'],list(cv2.boundingRect(result['segmentation'].astype(np.uint8))))
        self.assertEqual(result['area'],int(result['segmentation'].sum()))
        np.testing.assert_array_equal(result['meta']['extended_bool'],result['segmentation']&~base)
        self.assertEqual(record['meta'],before['meta']); np.testing.assert_array_equal(record['segmentation'],before['segmentation'])

    def test_stale_previews_rejected_and_previous_inferred_pixels_retained(self):
        base=ellipse(); changed=base.copy(); changed[1,1]=True
        with self.assertRaisesRegex(ValueError,'changed after preview'):
            fitting.completed_record({'segmentation':changed},base,base)
        previous=base.copy(); previous[:120]=False
        result=fitting.completed_record({'segmentation':base,'meta':{'extended_bool':previous}},base,base)
        np.testing.assert_array_equal(result['meta']['extended_bool'],previous)


if __name__=='__main__': unittest.main()
