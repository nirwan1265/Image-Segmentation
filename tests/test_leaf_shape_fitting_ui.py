"""Native completion controls and pixel-preserving application/undo/export."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import test_workspace_ui as fixtures
import leaf_shape_fitting as fitting
import mask_exports
import phenotype_measurements as measurements


class LeafShapeUITests(unittest.TestCase):
    setUpClass=classmethod(fixtures.WorkspaceTests.setUpClass.__func__)
    tearDownClass=classmethod(fixtures.WorkspaceTests.tearDownClass.__func__)
    tearDown=fixtures.WorkspaceTests.tearDown
    load_fixture=fixtures.WorkspaceTests.load_fixture

    def setUp(self):
        fixtures.WorkspaceTests.setUp(self)
        self.app.leaf_fit_area_cost.set(.6); self.app.leaf_fit_growth_limit.set(50.)
        self.app.shape_extend_var.set('Ellipse'); self.app._leaf_fit_cache={}
        self.app._pending_leaf_completion=None
        image,masks=self.load_fixture()
        masks[0]['segmentation'][:85]=False
        masks[0]['area']=int(masks[0]['segmentation'].sum())
        self.app.lb.selection_clear(0,'end'); self.app.lb.selection_set(0)
        self.app.workspace.pages.select(2); self.root.update()
        self.base=masks[0]['segmentation'].copy()

    def test_preview_uses_search_and_growth_controls_without_mutating_masks(self):
        self.app.leaf_fit_growth_limit.set(10.)
        self.app._preview_leaf_completion()
        result=self.app._pending_leaf_completion['completed']
        self.assertLessEqual((result&~self.base).sum(),int(self.base.sum()*.1))
        self.assertTrue(np.all(result[self.base]))
        np.testing.assert_array_equal(self.app.sr.masks[0]['segmentation'],self.base)
        self.assertGreater(self.app._leaf_fit_info['evaluations'],36)

    def test_drag_rotate_resize_reuses_cached_registration_and_retains_transforms(self):
        self.app._preview_leaf_completion()
        self.app._leaf_shape_offset=[6,4]; self.app._leaf_rotation_offset=10
        self.app._leaf_scale_factor=1.10
        with patch('leaf_shape_fitting.fit_shape',side_effect=AssertionError('Search repeated on manual transform')):
            self.app._update_scaled_preview()
        expected=self.app._fit_shape_to_mask(self.base,'Ellipse',1.10,(6,4),10)
        np.testing.assert_array_equal(self.app._pending_leaf_completion['completed'],expected)
        self.assertIn('overrides',self.app._leaf_fit_status.get())

    def test_different_shape_or_cost_recomputes_fit(self):
        self.app._preview_leaf_completion()
        self.app.shape_extend_var.set('Maize')
        with patch('leaf_shape_fitting.fit_shape',wraps=fitting.fit_shape) as search:
            self.app._preview_leaf_completion(); search.assert_called_once()
        self.app.leaf_fit_area_cost.set(1.2)
        with patch('leaf_shape_fitting.fit_shape',wraps=fitting.fit_shape) as search:
            self.app._preview_leaf_completion(); search.assert_called_once()

    def test_crop_species_small_icons_and_gallery_draw_real_template(self):
        for name in fitting.CROP_SHAPES:
            self.app.shape_extend_var.set(name); self.app._update_leaf_shape_preview()
            self.assertTrue(self.app._leaf_shape_canvas.find_all(),name)
            self.assertTrue(self.app._leaf_shape_canvases[name].find_all(),name)

    def test_apply_recomputes_area_bbox_and_marks_inferred_pixels_then_undo_restores(self):
        before=copy.deepcopy(self.app.sr.masks[0])
        self.app._preview_leaf_completion(); self.app._apply_leaf_completion()
        record=self.app.sr.masks[0]
        self.assertTrue(np.all(record['segmentation'][self.base]))
        self.assertEqual(record['area'],int(record['segmentation'].sum()))
        self.assertEqual(record['meta']['geometry_source'],'estimated_or_completed')
        np.testing.assert_array_equal(record['meta']['extended_bool'],record['segmentation']&~self.base)
        self.app.undo()
        np.testing.assert_array_equal(self.app.sr.masks[0]['segmentation'],before['segmentation'])
        self.assertEqual(self.app.sr.masks[0].get('meta'),before.get('meta'))

    def test_stale_pending_mask_never_overwrites_new_segmentation(self):
        self.app._preview_leaf_completion()
        changed=self.app.sr.masks[0]['segmentation']; changed[2,2]=True
        self.app._apply_leaf_completion()
        self.assertTrue(self.app.sr.masks[0]['segmentation'][2,2])
        self.assertEqual(len(self.app._undo_stack),0)

    def test_same_geometry_in_another_result_still_requires_a_new_preview(self):
        self.app._preview_leaf_completion()
        self.app.sr=copy.deepcopy(self.app.sr)
        self.app._apply_leaf_completion()
        np.testing.assert_array_equal(self.app.sr.masks[0]['segmentation'],self.base)
        self.assertEqual(len(self.app._undo_stack),0)

    def test_manual_contour_edit_cannot_remove_original_pixels(self):
        self.app._preview_leaf_completion(); self.app._edit_leaf_shape()
        self.app._leaf_edit_points=[[80,100],[90,100],[90,110],[80,110]]
        self.app._leaf_edit_apply()
        self.assertTrue(np.all(self.app._pending_leaf_completion['completed'][self.base]))

    def test_export_reload_preserves_predicted_pixel_provenance_and_observed_colors(self):
        self.app._preview_leaf_completion(); self.app._apply_leaf_completion()
        record=self.app.sr.masks[0]
        row=measurements.measure_record(self.app.sr.img_color,record,0)
        self.assertEqual(row['geometry_source'],'estimated_or_completed')
        with tempfile.TemporaryDirectory() as directory:
            destination,bundle,_=mask_exports.write_package(directory,self.app.img_path,self.app.sr)
            data=json.loads(bundle.read_text())
            self.assertTrue(data['masks'][0]['predicted_mask_png'])
            reloaded=self.app._load_bundle_as_segresult(bundle)
            np.testing.assert_array_equal(reloaded.masks[0]['meta']['extended_bool'],record['meta']['extended_bool'])

    def test_invalid_cost_is_a_warning_not_a_tk_callback_crash(self):
        self.app.leaf_fit_area_cost.set('not a number')
        self.app._preview_leaf_completion()
        self.assertIsNone(self.app._pending_leaf_completion)

    def test_zero_growth_keeps_the_original_without_a_pending_addition(self):
        self.app.leaf_fit_growth_limit.set(0)
        self.app._preview_leaf_completion()
        self.assertIsNone(self.app._pending_leaf_completion)
        np.testing.assert_array_equal(self.app.sr.masks[0]['segmentation'],self.base)

    def test_preview_and_update_remain_pinned_when_options_scroll(self):
        self.root.geometry('1080x700'); self.root.update()
        for button in (self.app._leaf_preview_btn,self.app._leaf_update_btn):
            self.assertTrue(button.winfo_ismapped())
            self.assertLessEqual(button.winfo_rooty()+button.winfo_height(),self.root.winfo_rooty()+self.root.winfo_height())


if __name__=='__main__': unittest.main()
