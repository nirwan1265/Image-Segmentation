"""Synthetic corrected-mask export checks; no weights or network needed."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import yolo_training_data as data


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.images=self.root/'source/images';self.masks=self.root/'source/masks'
        self.images.mkdir(parents=True);self.masks.mkdir()

    def sample(self,name,value=30,instances=1,negative=False):
        rgb=np.full((64,80,3),value,np.uint8)
        Image.fromarray(rgb).save(self.images/(name+'.png'))
        for index in range(instances):
            mask=np.zeros((64,80),np.uint8)
            cv2.ellipse(mask,(25+index*20,30),(15,20),0,0,360,255,-1)
            Image.fromarray(mask).save(self.masks/f'{name}_inst{index+1:02d}.png')
        if negative:(self.masks/f'{name}_nomask.txt').write_text('no target')

    def export(self,**kwargs):
        return data.export_dataset(self.images,self.masks,self.root/'export',**kwargs)

    def test_separate_overlapping_instances_and_negatives(self):
        self.sample('a',instances=2);self.sample('b',value=80);self.sample('negative',value=0,instances=0,negative=True)
        self.sample('unlabeled',value=20,instances=0)
        before={p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        report=self.export(class_name='leaf')
        config=yaml.safe_load((self.root/'export/dataset.yaml').read_text())
        self.assertEqual(config['names'],{0:'leaf'})
        self.assertEqual(report['train_images']+report['val_images'],3)
        self.assertEqual(report['skipped_unlabeled'],['unlabeled.png'])
        for record in report['images']:
            lines=(self.root/'export'/record['label']).read_text().splitlines()
            self.assertEqual(len(lines),record['instances'])
            for line in lines:
                fields=line.split();self.assertEqual(fields[0],'0')
                self.assertGreaterEqual(len(fields),7)
                self.assertTrue(all(0<=float(value)<=1 for value in fields[1:]))
        for path,content in before.items():self.assertEqual(path.read_bytes(),content)

    def test_misalignment_never_resized(self):
        self.sample('a');self.sample('b',value=80)
        Image.fromarray(np.ones((8,8),np.uint8)*255).save(self.masks/'a_inst01.png')
        with self.assertRaisesRegex(ValueError,'dimensions differ'):self.export()
        self.assertFalse((self.root/'export').exists())

    def test_colored_and_nonbinary_masks_are_rejected(self):
        self.sample('a');self.sample('b',value=80)
        for array in (np.full((64,80),120,np.uint8),np.full((64,80,3),[0,255,0],np.uint8)):
            Image.fromarray(array).save(self.masks/'a_inst01.png')
            with self.assertRaises(ValueError):self.export()

    def test_holes_and_fragments_require_explicit_approximation(self):
        binary=np.zeros((64,80),np.uint8);binary[5:35,5:35]=1;binary[10:15,10:15]=0;binary[45:60,50:70]=1
        with self.assertRaisesRegex(ValueError,'topology'):data.polygon_label(binary,'leaf')
        label,info=data.polygon_label(binary,'leaf',True)
        self.assertEqual(info['outer_components'],2);self.assertEqual(info['holes'],1)
        self.assertTrue(info['approximate']);self.assertTrue(label.startswith('0 '))
        self.assertNotIn('\n',label)

    def test_empty_or_degenerate_instances_rejected(self):
        for binary in (np.zeros((32,32),np.uint8),np.eye(32,dtype=np.uint8)):
            with self.assertRaises(ValueError):data.polygon_label(binary,'leaf',True)

    def test_identical_images_conflicting_annotations_rejected(self):
        self.sample('a',instances=2);self.sample('b',instances=1)
        with self.assertRaisesRegex(ValueError,'different annotation sets'):self.export()

    def test_identical_capture_deduplicated(self):
        self.sample('a');self.sample('duplicate');self.sample('b',value=70)
        report=self.export()
        self.assertEqual(report['skipped_identical_duplicates'],['duplicate.png'])
        self.assertEqual(len(report['images']),2)

    def test_duplicate_instance_rejected(self):
        self.sample('a');self.sample('b',value=80)
        (self.masks/'a_inst02.png').write_bytes((self.masks/'a_inst01.png').read_bytes())
        with self.assertRaisesRegex(ValueError,'duplicate instance'):self.export()

    def test_positive_negative_conflict_rejected(self):
        self.sample('a',negative=True)
        with self.assertRaisesRegex(ValueError,'conflicting labels'):self.export()

    def test_single_source_cannot_leak_into_validation(self):
        self.sample('a');self.sample('b',value=80)
        manifest={'examples':[{'image':str(self.images/(name+'.png')),'source_image':'same-plant'} for name in ('a','b')]}
        (self.images.parent/'manifest.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,'two distinct positive'):self.export()

    def test_source_derivatives_stay_in_same_split(self):
        for index in range(5):self.sample(str(index),value=20+index)
        manifest={'examples':[{'image':str(self.images/f'{i}.png'),'source_image':f'plant-{i//2}'} for i in range(5)]}
        (self.images.parent/'manifest.json').write_text(json.dumps(manifest))
        samples,_=data.inspect_dataset(self.images,self.masks)
        split=data.split_samples(samples,.4,17)
        self.assertEqual(split,data.split_samples(samples,.4,17))
        self.assertEqual(split[0],split[1]);self.assertEqual(split[2],split[3])
        self.assertEqual(set(split.values()),{'train','val'})

    def test_export_does_not_overwrite_or_write_into_source(self):
        self.sample('a');self.sample('b',value=80);self.export()
        with self.assertRaisesRegex(ValueError,'never overwritten'):self.export()
        with self.assertRaises(ValueError):data.export_dataset(self.images,self.masks,self.images/'export')

    def test_mid_export_failure_cleans_staging(self):
        self.sample('a');self.sample('b',value=80)
        with patch.object(data.Image.Image,'save',side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError,'disk full'):self.export()
        self.assertFalse((self.root/'export').exists())
        self.assertEqual(list(self.root.glob('.yolo-dataset-*')),[])
