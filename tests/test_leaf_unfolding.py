"""Synthetic geometry tests; these do not validate biological fold detection."""

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import leaf_unfolding as unfolding


def parts():
    static=np.zeros((160,200),bool); static[30:130,20:100]=True
    flap=np.zeros_like(static); flap[50:110,70:100]=True
    rgb=np.full((*static.shape,3),230,np.uint8);rgb[static]=(30,120,50);rgb[flap]=(140,190,70)
    return static,flap,rgb


class UnfoldingTests(unittest.TestCase):
    def test_auto_finds_outer_crease_for_whole_leaf_and_flap_subset(self):
        static,flap,_=parts(); estimate=unfolding.estimate_crease(static,flap)
        self.assertAlmostEqual(estimate.pivot[0],99.5,delta=.6)
        self.assertGreater(abs(estimate.direction[1]),.99);self.assertFalse(estimate.warnings)

    def test_auto_selects_smaller_supported_flap_regardless_of_order(self):
        static,flap,_=parts()
        self.assertEqual(unfolding.suggest_flap([static,flap])[0],1)
        self.assertEqual(unfolding.suggest_flap([flap,static])[0],0)

    def test_reflection_of_known_vertical_crease_matches_expected_pixels(self):
        static,flap,rgb=parts(); crease=unfolding.manual_crease((99.5,30),(99.5,130))
        result=unfolding.unfold(static,flap,rgb,crease)
        expected=np.zeros_like(flap);expected[50:110,100:130]=True
        np.testing.assert_array_equal(result['mirrored_mask'],expected)
        self.assertEqual(result['mask'].sum(),static.sum()+flap.sum())
        np.testing.assert_array_equal(result['image'][static],rgb[static])
        self.assertFalse(result['warnings'])

    def test_horizontal_and_diagonal_reflection_are_actual_mirrors_not_rotations(self):
        for a,b in [((20.,80.),(170.,80.)),((0.,0.),(150.,150.))]:
            crease=unfolding.manual_crease(a,b); matrix=unfolding.reflection_matrix(crease)
            self.assertAlmostEqual(np.linalg.det(matrix[:,:2]),-1.,places=7)
            point=np.array([25.,45.]); mapped=matrix[:,:2]@point+matrix[:,2]
            restored=matrix[:,:2]@mapped+matrix[:,2]
            np.testing.assert_allclose(point,restored,atol=1e-8)

    def test_bad_shared_boundary_is_flagged_not_trusted_as_true_crease(self):
        static,flap,_=parts(); static&=~flap
        estimate=unfolding.estimate_crease(static,flap)
        self.assertTrue(estimate.warnings)

    def test_distant_parts_have_no_silent_flap_axis_fallback(self):
        static,flap,_=parts();flap[:]=False;flap[20:40,170:195]=True
        with self.assertRaisesRegex(ValueError,'far apart'):unfolding.estimate_crease(static,flap)

    def test_nested_flap_with_no_exposed_shared_outline_is_uncertain(self):
        static,flap,_=parts(); flap[:]=False;flap[60:95,40:65]=True
        with self.assertRaises(ValueError):unfolding.estimate_crease(static,flap)

    def test_out_of_frame_pixels_are_dropped_not_clamped_into_border_stripes(self):
        _,flap,rgb=parts(); crease=unfolding.manual_crease((180,10),(180,140))
        moved,_,clipped=unfolding.warp_flap(flap,rgb,unfolding.reflection_matrix(crease))
        self.assertEqual(clipped,1.); self.assertFalse(moved.any());self.assertFalse(moved[:,-1].any())

    def test_oblique_warp_has_colors_for_every_mask_pixel_without_black_hole_fill(self):
        _,flap,rgb=parts();rgb[:]=(100,160,60)
        crease=unfolding.manual_crease((100,10),(130,140))
        moved,colors,_=unfolding.warp_flap(flap,rgb,unfolding.reflection_matrix(crease))
        self.assertTrue(moved.any())
        np.testing.assert_array_equal(colors[moved],np.tile([100,160,60],(int(moved.sum()),1)))

    def test_background_colors_do_not_bleed_into_reflected_tissue(self):
        _,flap,rgb=parts();rgb[:]=(255,0,255);rgb[flap]=(40,140,60)
        crease=unfolding.manual_crease((100,10),(130,140))
        moved,colors,_=unfolding.warp_flap(flap,rgb,unfolding.reflection_matrix(crease))
        np.testing.assert_array_equal(colors[moved],np.tile([40,140,60],(int(moved.sum()),1)))

    def test_stationary_pixels_and_inputs_are_unchanged_even_with_reflection_overlap(self):
        static,flap,rgb=parts();before=rgb.copy();original=flap.copy()
        result=unfolding.unfold(static,flap,rgb,unfolding.manual_crease((80,0),(80,159)))
        np.testing.assert_array_equal(result['image'][static],before[static])
        np.testing.assert_array_equal(rgb,before);np.testing.assert_array_equal(flap,original)
        self.assertTrue(np.all(result['mask'][static]));self.assertTrue(result['warnings'])

    def test_disjoint_flap_is_relocated_not_automatically_duplicated_under_itself(self):
        static,flap,rgb=parts();static&=~flap
        result=unfolding.unfold(static,flap,rgb,unfolding.manual_crease((99.5,0),(99.5,159)))
        self.assertFalse(result['mask'][flap].any())

    def test_invalid_points_arrays_and_alignment_are_rejected(self):
        with self.assertRaises(ValueError):unfolding.manual_crease((1,1),(1,1))
        with self.assertRaises(ValueError):unfolding.manual_crease((float('nan'),1),(30,30))
        static,flap,rgb=parts();crease=unfolding.manual_crease((10,10),(10,100))
        with self.assertRaises(ValueError):unfolding.unfold(static,flap[:50],rgb,crease)
        with self.assertRaises(ValueError):unfolding.warp_flap(flap,rgb[:50],unfolding.reflection_matrix(crease))
        with self.assertRaises(ValueError):unfolding.suggest_flap([static])
        with self.assertRaises(ValueError):unfolding.estimate_crease(np.zeros_like(static),flap)

    def test_estimation_is_deterministic(self):
        static,flap,_=parts()
        self.assertEqual(unfolding.estimate_crease(static,flap),unfolding.estimate_crease(static,flap))

    def test_image_edge_shared_outline_is_not_lost_to_morphology_border_defaults(self):
        static,flap,_=parts();static=static[:,20:100];flap=flap[:,20:100]
        crease=unfolding.estimate_crease(static,flap)
        self.assertAlmostEqual(crease.pivot[0],79.5,delta=.6)

    def test_angle_tweak_and_translation_are_finite_and_explicit(self):
        c=unfolding.manual_crease((99.5,0),(99.5,100))
        a=unfolding.reflection_matrix(c);b=unfolding.reflection_matrix(c,offset=(5,3))
        np.testing.assert_allclose(b[:,2]-a[:,2],[5,3])
        with self.assertRaises(ValueError):unfolding.reflection_matrix(c,rotation=float('nan'))

    def test_rotated_shared_outlines_recover_crease_direction(self):
        static,flap,_=parts()
        for angle in (15,35,70):
            with self.subTest(angle=angle):
                matrix=cv2.getRotationMatrix2D((100,80),angle,1.)
                matrix[:,2]+=100
                a=cv2.warpAffine(static.astype(np.uint8),matrix,(400,400),flags=cv2.INTER_NEAREST).astype(bool)
                b=cv2.warpAffine(flap.astype(np.uint8),matrix,(400,400),flags=cv2.INTER_NEAREST).astype(bool)
                crease=unfolding.estimate_crease(a,b)
                expected=matrix[:,:2]@np.array([0.,1.])
                self.assertGreater(abs(np.dot(crease.direction,expected)),.97)


if __name__=='__main__':unittest.main()
