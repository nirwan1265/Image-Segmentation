"""Synthetic label review and weight initialization only; no model training."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock,patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import numpy as np
from PIL import Image
import target_label_review as review


def dataset(root):
    (root/'images').mkdir();(root/'masks').mkdir()
    for name in ('leaf','empty'):
        Image.new('RGB',(80,60),(40,130,60)).save(root/'images'/f'{name}.png')
    for i,x in ((1,10),(2,50)):
        mask=np.zeros((60,80),np.uint8);mask[10:40,x:x+5]=255
        Image.fromarray(mask).save(root/'masks'/f'leaf_inst{i:02d}.png')
    (root/'masks/empty_nomask.txt').write_text('no target')
    return review.scan(root)


def approve(root):
    for e in review.scan(root)['entries']:
        mask=np.zeros((e['height'],e['width']),bool) if e['negative'] else np.asarray(Image.open(root/e['mask']))>0
        review.save_annotation(root,e,mask)


class TargetLabelReviewTests(unittest.TestCase):
    def test_malformed_instance_name_cannot_bypass_review_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset(root);approve(root)
            Image.new('L',(80,60),255).save(root/'masks/leaf_inst-unreviewed.png')
            with self.assertRaisesRegex(ValueError,'expected an object mask'):review.require_reviewed(root)

    def test_each_instance_and_negative_requires_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=dataset(root);self.assertEqual(len(data['entries']),3)
            with self.assertRaisesRegex(ValueError,'3 label'):review.require_reviewed(root)
            approve(root);entries=review.require_reviewed(root)
            self.assertEqual(len(entries),3);self.assertEqual(len(review.require_reviewed(root,allow_empty=False)),2)
            self.assertTrue((root/'masks/leaf_inst01.png').exists());self.assertTrue((root/'masks/leaf_inst02.png').exists())

    def test_modified_pixels_or_annotation_list_invalidate_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset(root);approve(root)
            mask=np.zeros((60,80),np.uint8);mask[1:3,1:3]=255
            Image.fromarray(mask).save(root/'masks/leaf_inst03.png')
            with self.assertRaisesRegex(ValueError,'1 label'):review.require_reviewed(root)
            Image.new('RGB',(80,60),'red').save(root/'images/leaf.png')
            self.assertEqual(sum(e['review']=='unreviewed' for e in review.scan(root)['entries']),3)

    def test_dimension_mismatch_and_conflicting_negative_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset(root)
            Image.new('L',(10,10),255).save(root/'masks/leaf_inst01.png')
            with self.assertRaisesRegex(ValueError,'same-size'):review.scan(root)
            (root/'masks/leaf_nomask.txt').write_text('no')
            with self.assertRaisesRegex(ValueError,'conflicting'):review.scan(root)

    def test_remove_preserves_backup_and_last_removal_needs_negative_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset(root);approve(root)
            for _ in range(2):
                e=next(e for e in review.scan(root)['entries'] if not e['negative'])
                review.remove_instance(root,e)
            self.assertEqual(len(list((root/'label_review_backups').glob('*.png'))),2)
            self.assertTrue((root/'masks/leaf_nomask.txt').exists())
            with self.assertRaisesRegex(ValueError,'1 label'):review.require_reviewed(root)
            approve(root);self.assertEqual(len(review.require_reviewed(root)),2)

    def test_negative_can_be_corrected_to_positive_without_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=dataset(root);e=next(e for e in data['entries'] if e['negative'])
            mask=np.zeros((60,80),bool);mask[10:30,20:40]=True
            review.save_annotation(root,e,mask)
            self.assertFalse((root/'masks/empty_nomask.txt').exists());self.assertTrue((root/'masks/empty_inst01.png').exists())
            updated=next(e for e in review.scan(root)['entries'] if e['image']=='empty.png')
            self.assertFalse(updated['negative']);self.assertEqual(updated['review'],'approved')

    def test_empty_instance_is_not_silently_turned_into_a_negative(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);e=next(e for e in dataset(root)['entries'] if not e['negative'])
            with self.assertRaisesRegex(ValueError,'empty'):review.save_annotation(root,e,np.zeros((60,80)))
            self.assertTrue((root/e['mask']).exists())

    def test_preflight_blocks_trainers_before_any_model_is_built(self):
        import tip_segmenter_trainer as unet
        import yolo_trainer as yolo
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset(root)
            with patch.object(unet,'build_tipseg_model') as build:
                with self.assertRaisesRegex(ValueError,'need review'):
                    unet.train(str(root/'images'),str(root/'masks'),str(root/'out.pth'),require_review=True)
                build.assert_not_called()
            with patch.object(yolo,'load_local_model') as load:
                with self.assertRaisesRegex(ValueError,'need review'):
                    yolo.train(images=root/'images',masks=root/'masks',run_dir=root/'run',weights=root/'base.pt',require_reviewed=True)
                load.assert_not_called()

    def test_classic_weight_start_is_strict_and_not_optimizer_resume(self):
        from tip_segmenter_trainer import load_initial_weights
        model=Mock()
        with patch('tip_segmenter_trainer.torch.load',return_value=dict(arch='unet_small',state_dict={'fake':'weights'})):
            load_initial_weights(model,'/not-read.pth','unet_small')
            model.load_state_dict.assert_called_once_with({'fake':'weights'},strict=True)
        with patch('tip_segmenter_trainer.torch.load',return_value=dict(format='root-segmentation-v1',arch='unet_small',state_dict={})):
            with self.assertRaisesRegex(ValueError,'matching classic'):load_initial_weights(model,'/not-read.pth','unet_small')


if __name__=='__main__':unittest.main()
