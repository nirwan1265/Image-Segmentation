"""Hardware-independent coverage of explicit/automatic device resolution."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import compute_devices as devices


class DeviceTests(unittest.TestCase):
    def hardware(self,cuda=False,count=0,mps=False):
        self.addCleanup(patch.stopall)
        patch.object(devices.torch.cuda,'is_available',return_value=cuda).start()
        patch.object(devices.torch.cuda,'device_count',return_value=count).start()
        patch.object(devices.torch.backends.mps,'is_available',return_value=mps).start()

    def test_cpu_auto_and_aliases(self):
        self.hardware()
        self.assertEqual(devices.resolve_device('auto'),'cpu')
        self.assertEqual(devices.resolve_device('cpu'),'cpu')
        self.assertEqual(devices.canonical_device('GPU'),'cuda:0')
        self.assertEqual(devices.canonical_device('2'),'cuda:2')
        with self.assertRaises(ValueError):devices.resolve_device('banana')

    def test_auto_prefers_visible_cuda_zero(self):
        self.hardware(cuda=True,count=2,mps=True)
        self.assertEqual(devices.resolve_device('auto'),'cuda:0')
        self.assertEqual(devices.resolve_device('cuda:1'),'cuda:1')
        self.assertEqual(devices.yolo_device('cuda:1'),'1')
        with self.assertRaisesRegex(ValueError,'unavailable'):devices.resolve_device('cuda:2')

    def test_mps_is_second_choice(self):
        self.hardware(mps=True)
        self.assertEqual(devices.resolve_device('auto'),'mps')
        self.assertEqual(devices.yolo_device('apple'),'mps')

    def test_explicit_unavailable_device_does_not_fall_back(self):
        self.hardware()
        for value in ('mps','cuda','cuda:5'):
            with self.assertRaisesRegex(ValueError,'unavailable'):devices.resolve_device(value)

    def test_dropdown_inventory_lists_each_visible_gpu(self):
        self.hardware(cuda=True,count=2)
        with patch.object(devices.torch.cuda,'get_device_name',side_effect=lambda index:f'Card {index}'):
            choices=dict(devices.available_devices())
        self.assertIn('Card 1',choices['cuda:1'])
        self.assertIn('unavailable',choices['mps'])
