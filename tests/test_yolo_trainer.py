"""Training orchestration and stop/failure contract; model API mocked here."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import tempfile
import unittest
from unittest.mock import Mock,patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import yolo_trainer as trainer


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.run=Path(self.temp.name)/'run';self.callbacks={}
        self.model=Mock()
        self.model.add_callback.side_effect=lambda name,fn:self.callbacks.update({name:fn})
        self.model.train.side_effect=self.train_model
        patcher=patch.object(trainer,'load_local_model',return_value=self.model);patcher.start();self.addCleanup(patcher.stop)
        patcher=patch.object(trainer,'export_dataset',return_value=dict(train_images=2,val_images=1,approximated_instances=0,skipped_unlabeled=[]))
        self.export=patcher.start();self.addCleanup(patcher.stop)

    def train_model(self,**kwargs):
        weights=self.run/'training/weights';weights.mkdir(parents=True)
        for name in ('best','last'):(weights/(name+'.pt')).write_bytes(b'test')
        self.model.trainer=SimpleNamespace(epoch=0,stop=False,best=weights/'best.pt',last=weights/'last.pt')
        self.callbacks['on_train_epoch_end'](self.model.trainer)
        if 'on_fit_epoch_end' in self.callbacks:self.callbacks['on_fit_epoch_end'](self.model.trainer)

    def train(self,**kwargs):
        return trainer.train(images='images',masks='masks',run_dir=self.run,weights='trusted.pt',epochs=1,size=64,device='cpu',**kwargs)

    def test_segmentation_arguments_and_checkpoint_summary(self):
        result=self.train()
        options=self.model.train.call_args.kwargs
        self.assertEqual(options['workers'],0);self.assertFalse(options['amp'])
        self.assertTrue(options['save']);self.assertEqual(options['device'],'cpu')
        self.assertEqual(options['epochs'],1);self.assertEqual(options['imgsz'],64)
        self.assertEqual(options['optimizer'],'AdamW')
        self.assertEqual(result['status'],'completed');self.assertEqual(result['epochs_completed'],1)
        self.assertTrue(Path(result['best']).exists())
        self.assertEqual(json.loads((self.run/'training_summary.json').read_text())['status'],'completed')

    def test_pretraining_stop(self):
        self.run.mkdir();(self.run/'stop.requested').touch()
        result=self.train();self.assertEqual(result['status'],'stopped');self.model.train.assert_not_called()

    def test_epoch_stop_retains_checkpoint(self):
        original=self.model.train.side_effect
        def stop_during(**kwargs):
            (self.run/'stop.requested').touch();original(**kwargs)
        self.model.train.side_effect=stop_during
        result=self.train();self.assertTrue(self.model.trainer.stop)
        self.assertEqual(result['status'],'stopped');self.assertTrue(Path(result['last']).exists())

    def test_failure_persists_diagnostic(self):
        self.export.side_effect=ValueError('misaligned mask')
        with self.assertRaisesRegex(ValueError,'misaligned'):self.train()
        result=json.loads((self.run/'training_summary.json').read_text())
        self.assertEqual(result['status'],'failed');self.assertIn('misaligned mask',result['error'])
        self.model.train.assert_not_called()

    def test_existing_run_not_overwritten(self):
        self.train()
        with self.assertRaisesRegex(ValueError,'never overwritten'):self.train()

    def test_missing_checkpoint_fails(self):
        def no_checkpoint(**kwargs):self.model.trainer=SimpleNamespace()
        self.model.train.side_effect=no_checkpoint
        with self.assertRaisesRegex(RuntimeError,'without a saved'):self.train()

    def test_cli_run_cannot_modify_source_folders(self):
        source=Path(self.temp.name)/'annotations';source.mkdir()
        with self.assertRaisesRegex(ValueError,'outside the source'):
            trainer.train(images=source/'images',masks=source/'masks',run_dir=source,weights='base.pt')
        self.assertEqual(list(source.iterdir()),[])
