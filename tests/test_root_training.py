"""Synthetic root data only. No downloads, Slurm submission or user-image writes."""

from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))

import numpy as np
from PIL import Image
import torch

from root_dataset import (atomic_json, child, collection_and_group, load_manifest,
                          prepare_dataset, reviewed_entries, save_review)
from root_hpc import DEFAULT_ENV, export_job
from root_model import build_model, load_model, predict_tiled, segmentation_loss, starts
from root_trainer import RootPatches, train


def fixtures(root, n=9):
    source=root/'images';work=root/'labels'
    source.mkdir()
    for i in range(n):
        a=np.full((96,128),240,np.uint8);a[10:90,20+i*7:23+i*7]=30
        Image.fromarray(a).save(source/f'plant{i}_1.png')
    data=prepare_dataset(source,work,limit=n)
    return source,work,data


def approve_all(work,data,source):
    for e in data['entries']:save_review(work,e['id'],source_root=source)


class RootDataTests(unittest.TestCase):
    def test_prepare_is_balanced_and_groups_stay_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'images'
            for collection in ('Soybean_RVC_RootCrowns','Wheat_RVC_RootCrowns'):
                (source/collection).mkdir(parents=True)
                for plant in range(6):
                    for view in range(2):
                        Image.new('L',(64,80),245).save(source/collection/f'I_{plant}_{view}_1.png')
            data=prepare_dataset(source,root/'labels',limit=12)
            self.assertEqual(Counter(e['collection'] for e in data['entries']),dict(Soybean_RVC_RootCrowns=6,Wheat_RVC_RootCrowns=6))
            self.assertEqual(set(e['split'] for e in data['entries']),{'train','val','test'})
            for e in data['entries']:self.assertEqual(e['review'],'unreviewed')
            with self.assertRaisesRegex(ValueError,'Approve'):reviewed_entries(root/'labels')

    def test_palette_images_are_thresholded_by_intensity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'images';source.mkdir()
            for i in range(3):
                im=Image.fromarray(np.array([[0,1],[1,0]],np.uint8),'P')
                im.putpalette([255,255,255,0,0,0]+[0]*762);im.save(source/f'p{i}.png')
            data=prepare_dataset(source,root/'labels',limit=3)
            with Image.open(root/'labels'/data['entries'][0]['mask']) as mask:
                np.testing.assert_array_equal(np.asarray(mask),[[0,255],[255,0]])

    def test_never_overwrites_sources_or_existing_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source,work,data=fixtures(root)
            with self.assertRaisesRegex(ValueError,'separate'):prepare_dataset(source,source/'labels')
            with self.assertRaisesRegex(ValueError,'empty'):prepare_dataset(source,work)
            self.assertEqual(len(list(source.iterdir())),9)

    def test_review_hashes_and_exact_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,work,data=fixtures(Path(tmp));e=data['entries'][0]
            with self.assertRaisesRegex(ValueError,'dimensions'):save_review(work,e['id'],mask=np.zeros((10,10)))
            approve_all(work,data,source);_,entries=reviewed_entries(work)
            self.assertEqual(len(entries),9)
            Image.new('L',(128,96),0).save(work/e['mask'])
            with self.assertRaisesRegex(ValueError,'Mask changed'):reviewed_entries(work)

    def test_modified_source_requires_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,work,data=fixtures(Path(tmp));approve_all(work,data,source)
            Image.new('L',(128,96),0).save(source/data['entries'][0]['image'])
            with self.assertRaisesRegex(ValueError,'Source changed'):reviewed_entries(work)

    def test_rebase_source_for_server(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            source,work,data=fixtures(Path(tmp));approve_all(work,data,source)
            remote=Path(tmp)/'remote_images';shutil.copytree(source,remote)
            _,entries=reviewed_entries(work,source_root=remote);self.assertEqual(len(entries),9)

    def test_reject_and_binary_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,work,data=fixtures(Path(tmp));e=data['entries'][0]
            Image.new('L',(128,96),125).save(work/e['mask'])
            with self.assertRaisesRegex(ValueError,'binary'):save_review(work,e['id'])
            save_review(work,e['id'],mask=np.zeros((96,128)),approved=False)
            self.assertEqual(load_manifest(work)['entries'][0]['review'],'rejected')

    def test_escape_and_group_leakage_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,work,data=fixtures(Path(tmp))
            with self.assertRaises(ValueError):child(work,'../bad.png')
            a,b=data['entries'][:2];b['group']=a['group'];b['split']='val' if a['split']!='val' else 'train'
            atomic_json(work/'manifest.json',data)
            with self.assertRaisesRegex(ValueError,'cross'):load_manifest(work)

    def test_crop_does_not_resize_and_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,work,data=fixtures(Path(tmp))
            ds=RootPatches(work,data,data['entries'],64,source,augment=False)
            x,y,name=ds.sample(3);xx,yy,_=ds.sample(3)
            self.assertEqual(tuple(x.shape),(3,64,64));self.assertEqual(tuple(y.shape),(1,64,64))
            self.assertTrue(torch.equal(x,xx));self.assertTrue(torch.equal(y,yy))
            self.assertTrue(set((x*255).round().int().unique().tolist())<={30,240,255})


class RootModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_losses_have_finite_gradients(self):
        for empty in (True,False):
            x=torch.zeros((1,1,32,32),requires_grad=True);y=torch.zeros_like(x)
            if not empty:y[:,:,4:28,15:17]=1
            loss=segmentation_loss(x,y);loss.backward()
            self.assertTrue(torch.isfinite(loss));self.assertTrue(torch.isfinite(x.grad).all())

    def test_tiled_native_dimensions_and_edge_coverage(self):
        class Dark(torch.nn.Module):
            def forward(self,x):return (0.5-x[:,:1])*20
        image=np.full((77,113,3),255,np.uint8);image[5:75,111:113]=0
        result=predict_tiled(Dark(),image,tile=64,overlap=16)
        np.testing.assert_array_equal(result,image[:,:,0]<128)
        small=predict_tiled(Dark(),image[:7,:9],tile=64,overlap=16)
        self.assertEqual(small.shape,(7,9))
        self.assertEqual(starts(113,64,48),[0,48,49])

    def test_trainer_smoke_resume_and_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source,work,data=fixtures(root);approve_all(work,data,source)
            config=dict(work=str(work),source_root=str(source),run_dir=str(root/'run'),steps=2,tile=64,
                        batch=1,preview_every=1,preview_count=1,arch='unet_small',device='cpu',
                        connectivity_weight=0,seed=1)
            def launch():
                cp=root/'job.json';atomic_json(cp,config)
                # Match the app: actual training is isolated from Tk/OpenCV's
                # process-wide native thread pools in a headless subprocess.
                return subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'app/root_trainer.py'),
                                       '--config',str(cp)],capture_output=True,text=True,timeout=90)
            result=launch();self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads((root/'run/status.json').read_text())['status'],'completed')
            self.assertTrue((root/'run/preview.png').is_file())
            model,ckpt=load_model(root/'run/best.pth');self.assertEqual(ckpt['format'],'root-segmentation-v1')
            self.assertEqual(ckpt['tile'],64);self.assertFalse(json.loads((root/'run/status.json').read_text())['test_used'])
            result=launch();self.assertNotEqual(result.returncode,0);self.assertIn('new run',result.stderr)
            config.update(resume=True,steps=3)
            result=launch();self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads((root/'run/status.json').read_text())['step'],3)
            config.update(steps=4,batch=2)
            result=launch();self.assertNotEqual(result.returncode,0);self.assertIn('differ',result.stderr)

    def test_unreviewed_training_is_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,work,data=fixtures(Path(tmp))
            with self.assertRaisesRegex(ValueError,'Approve'):
                train(dict(work=str(work),run_dir=str(Path(tmp)/'run'),device='cpu'))

    def test_signal_stop_saves_a_resumable_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source,work,data=fixtures(root);approve_all(work,data,source)
            config=dict(work=str(work),source_root=str(source),run_dir=str(root/'run'),steps=1000,
                        tile=64,batch=1,preview_every=100,preview_count=1,arch='unet_small',
                        device='cpu',connectivity_weight=0)
            cp=root/'job.json';atomic_json(cp,config)
            process=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve().parents[1]/'app/root_trainer.py'),
                                      '--config',str(cp)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            try:
                for line in process.stdout:
                    if 'Root U-Net:' in line:break
                process.terminate();output=process.communicate(timeout=60)[0]
                self.assertEqual(process.returncode,0,output)
                status=json.loads((root/'run/status.json').read_text())
                self.assertEqual(status['status'],'stopped');self.assertLess(status['step'],1000)
                _,checkpoint=load_model(root/'run/last.pth')
                self.assertEqual(checkpoint['step'],status['step'])
            finally:
                if process.poll() is None:process.kill();process.wait()

    def test_wrong_checkpoint_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'bad.pth';torch.save({'state_dict':{}},p)
            with self.assertRaisesRegex(ValueError,'root training'):load_model(p)


class RootHPCTests(unittest.TestCase):
    def test_export_is_explicit_and_rebased(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source,work,data=fixtures(root);approve_all(work,data,source)
            kit=root/'kit';c=export_job(kit,work=work,source_root=source)
            self.assertEqual(c['device'],'cuda:0');self.assertEqual(c['source_root'],'/share/maize/ntanduk/plantsegmenter/root_images')
            self.assertNotIn(str(root),json.dumps(c))
            script=(kit/'train_roots.slurm').read_text()
            self.assertIn('#SBATCH --gres=gpu:rtx_6000_pro:1',script)
            self.assertIn(DEFAULT_ENV,script)
            self.assertEqual(c['environment_prefix'],DEFAULT_ENV)
            self.assertNotIn('$PROJECT/conda-env',script)
            self.assertIn('srun --kill-on-bad-exit=1',script)
            self.assertIn('--signal=USR1@120',script)
            self.assertNotIn('biodes-gpu',script)
            subprocess.run(['bash','-n',str(kit/'train_roots.slurm')],check=True)
            with self.assertRaisesRegex(ValueError,'empty'):export_job(kit,work=work)

    def test_export_rejects_shell_injection_and_unreviewed_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source,work,data=fixtures(root)
            with self.assertRaisesRegex(ValueError,'Approve'):export_job(root/'kit',work=work)
            approve_all(work,data,source)
            for options in ({'gres':'gpu:1\necho bad'},{'remote_root':'/tmp/../bad'},
                            {'remote_env':'/tmp/env\necho bad'},{'time_limit':'2; echo bad'}):
                with self.assertRaises(ValueError):export_job(root/'kit',work=work,**options)

    def test_custom_environment_is_separate_from_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source,work,data=fixtures(root);approve_all(work,data,source)
            c=export_job(root/'kit',work=work,remote_env='/usr/local/usrapps/maize/ntanduk/custom-root-env')
            script=(root/'kit/train_roots.slurm').read_text()
            self.assertIn('ENV_PREFIX="${PLANTSEG_ENV:-/usr/local/usrapps/maize/ntanduk/custom-root-env}"',script)
            self.assertEqual(c['environment_prefix'],'/usr/local/usrapps/maize/ntanduk/custom-root-env')
            self.assertIn(c['environment_prefix'],(root/'kit/README.txt').read_text())
            subprocess.run(['bash','-n',str(root/'kit/train_roots.slurm')],check=True)

    def test_setup_honors_separate_prefix_without_real_installation(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);project=root/'shared-project';project.mkdir()
            (project/'requirements-root-hpc.txt').write_text('# mocked setup\n')
            prefix=root/'usrapps'/'root-gpu';bin_dir=root/'mock-bin';bin_dir.mkdir()
            conda=bin_dir/'conda'
            conda.write_text(f'#!{sys.executable}\nimport os,sys\nfrom pathlib import Path\n'
                             'prefix=Path(sys.argv[sys.argv.index("--prefix")+1]);(prefix/"bin").mkdir(parents=True)\n'
                             'p=prefix/"bin/python"\n'
                             'p.write_text("#!/bin/sh\\nprintf \'%s\\\\n\' \\"$*\\" >> \\"$SETUP_LOG\\"\\n")\n'
                             'p.chmod(0o755)\n')
            conda.chmod(0o755)
            env=dict(os.environ,PATH=str(bin_dir)+os.pathsep+os.environ['PATH'],SETUP_LOG=str(root/'pip.log'))
            script=Path(__file__).resolve().parents[1]/'hpc/setup_root_env.sh'
            result=subprocess.run(['bash',str(script),str(project),str(prefix)],env=env,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertTrue((prefix/'bin/python').is_file());self.assertFalse((project/'conda-env').exists())
            self.assertIn(str(prefix),result.stdout)
            self.assertIn('torch==2.11.0',(root/'pip.log').read_text())
            again=subprocess.run(['bash',str(script),str(project),str(prefix)],env=env,capture_output=True,text=True)
            self.assertNotEqual(again.returncode,0);self.assertIn('Refusing to overwrite',again.stderr)


if __name__=='__main__':unittest.main()
