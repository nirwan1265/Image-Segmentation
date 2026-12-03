"""Headless reviewed-label root training for local use or Slurm GPU jobs."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import time
import traceback

import numpy as np
from PIL import Image, ImageDraw
import torch

from compute_devices import resolve_device
from root_dataset import atomic_json, entry_paths, reviewed_entries
from root_model import build_model, segmentation_loss
from training_augmentation import as_dict, augment_pair, options as augmentation_options, resize_field, zoom_scale


class RootPatches:
    """Deterministic native-resolution crops; keep original files immutable."""

    def __init__(self, work, data, entries, tile, source_root=None, seed=0, augment=True, augmentations=None):
        self.work, self.data, self.entries = Path(work), data, entries
        self.tile, self.source_root, self.seed, self.augment = tile, source_root, seed, augment
        self.centres = {}
        self.augmentations = augmentation_options(augmentations)

    def sample(self, index, with_metadata=False):
        rng = random.Random(self.seed + int(index) * 7919)
        e = self.entries[rng.randrange(len(self.entries))]
        ip, mp = entry_paths(self.work, self.data, e, self.source_root)
        w, h, tile = e['width'], e['height'], self.tile
        scale = zoom_scale(rng, self.augmentations) if self.augment else 1.
        field = max(1, round(tile / scale))
        left, top = rng.randrange(max(1, w-field+1)), rng.randrange(max(1, h-field+1))
        if rng.random() < .75:
            if e['id'] not in self.centres:
                with Image.open(mp) as mask:
                    mask.thumbnail((256, 256), Image.Resampling.BOX)
                    yy, xx = np.where(np.asarray(mask) > 0)
                    self.centres[e['id']] = (xx, yy, mask.size)
            xx, yy, (sw, sh) = self.centres[e['id']]
            if len(xx):
                k = rng.randrange(len(xx))
                left = max(0, min(max(0, w-field), int((xx[k]+.5)*w/sw)-field//2))
                top = max(0, min(max(0, h-field), int((yy[k]+.5)*h/sh)-field//2))
        box = (left, top, min(w, left+field), min(h, top+field))
        with Image.open(ip) as im:
            crop = np.asarray(im.crop(box).convert('RGB')).copy()
        with Image.open(mp) as im:
            mask = np.asarray(im.crop(box).convert('L')) > 0
        x = np.full((field, field, 3), 255, np.uint8); y = np.zeros((field, field), np.float32)
        x[:crop.shape[0], :crop.shape[1]] = crop
        y[:mask.shape[0], :mask.shape[1]] = mask
        metadata = dict(zoom_scale=scale, field_pixels=field) if with_metadata else None
        if self.augment:
            x, y = resize_field(x, y, tile)
            x, y = augment_pair(x, y, rng, self.augmentations, report=metadata)
        result = (torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float()/255,
                  torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))[None], e['image'])
        return (*result, metadata) if with_metadata else result


def preview(model, patches, device, path, count=3):
    """Fixed validation crops only; never use the held-out test split for tuning."""
    model.eval()
    size = 256
    sheet = Image.new('RGB', (3*size, count*(size+30)), '#f0f0eb')
    draw = ImageDraw.Draw(sheet)
    intersection = union = truth = predicted = 0
    with torch.inference_mode():
        for i in range(count):
            x, y, name = patches.sample(i)
            prob = model(x[None].to(device)).float().sigmoid()[0, 0].cpu().numpy()
            p, t = prob >= .5, y[0].numpy() > .5
            intersection += int((p & t).sum()); union += int((p | t).sum())
            truth += int(t.sum()); predicted += int(p.sum())
            rgb = (x.permute(1, 2, 0).numpy()*255).astype(np.uint8)
            for j, (label, overlay) in enumerate((('Input', None), ('Reviewed label', t), ('Prediction', p))):
                panel = rgb.copy()
                if overlay is not None:
                    panel[overlay] = (.4*panel[overlay]+.6*np.array([215, 55, 145])).astype(np.uint8)
                sheet.paste(Image.fromarray(panel).resize((size, size)), (j*size, i*(size+30)+30))
                draw.text((j*size+4, i*(size+30)+6), label, fill='#183c32')
    tmp = Path(path).with_suffix('.tmp.png'); sheet.save(tmp); tmp.replace(path)
    return dict(val_crop_iou=intersection/max(1, union),
                val_crop_dice=2*intersection/max(1, truth+predicted),
                val_crop_count=count, scope='fixed validation crops, not full-image biological validation')


def train(config):
    c = dict(config)
    work, run = Path(c['work']).resolve(), Path(c['run_dir']).resolve()
    source = Path(c['source_root']).resolve() if c.get('source_root') else None
    for protected in (work, source):
        if protected and (run == protected or run in protected.parents or protected in run.parents):
            raise ValueError('Run output must be separate from source images and reviewed labels.')
    steps, tile, batch = int(c.get('steps', 1000)), int(c.get('tile', 512)), int(c.get('batch', 2))
    every, count = int(c.get('preview_every', 100)), int(c.get('preview_count', 3))
    lr, connectivity = float(c.get('lr', .0001)), float(c.get('connectivity_weight', .2))
    arch, seed = c.get('arch', 'unet_resnet34'), int(c.get('seed', 0))
    augmentations = as_dict(c.get('augmentations'))
    if steps < 1 or not 64 <= tile <= 2048 or tile % 32 or batch < 1 or every < 1 or not 1 <= count <= 12:
        raise ValueError('Invalid steps/tile/batch/preview settings. Tile: 64-2048, multiples of 32.')
    if not 0 < lr < 1 or not 0 <= connectivity <= 1 or seed < 0:
        raise ValueError('Invalid learning rate, connectivity weight, or seed.')
    device = resolve_device(c.get('device', 'cuda:0'))
    data, approved = reviewed_entries(work, source_root=source)
    fingerprint = hashlib.sha256(json.dumps(approved, sort_keys=True).encode()).hexdigest()
    contract = dict(arch=arch, tile=tile, batch=batch, seed=seed, lr=lr,
                    connectivity_weight=connectivity, dataset_fingerprint=fingerprint, augmentations=augmentations)
    resume = bool(c.get('resume', False))
    if not resume and run.exists() and any(run.iterdir()):
        raise ValueError('Use a new run directory or explicitly enable Resume.')
    if resume and not (run/'last.pth').is_file():
        raise ValueError('Resume requires this run directory\'s last.pth.')
    run.mkdir(parents=True, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    threads = max(1, min(8, int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))))
    torch.set_num_threads(threads)
    model = build_model(arch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    amp = str(device).startswith('cuda') and bool(c.get('amp', True))
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    start, best = 0, -1.
    if resume:
        ckpt = torch.load(run/'last.pth', map_location='cpu', weights_only=True)
        saved_contract = dict(ckpt.get('contract', {}))
        saved_contract.setdefault('augmentations', as_dict())
        if saved_contract != contract:
            raise ValueError('Resume dataset/model/crop/batch/seed/loss/augmentation settings differ from the saved run.')
        model.load_state_dict(ckpt['state_dict']); optimizer.load_state_dict(ckpt['optimizer'])
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor): state[k] = v.to(device)
        if ckpt['scaler']: scaler.load_state_dict(ckpt['scaler'])
        torch.set_rng_state(ckpt['torch_rng'])
        if str(device).startswith('cuda') and ckpt.get('cuda_rng'):
            torch.cuda.set_rng_state_all(ckpt['cuda_rng'])
        start, best = ckpt['step'], ckpt['best_iou']
        if steps <= start:
            raise ValueError(f'Steps must exceed the saved step ({start}).')
    c['augmentations'] = augmentations
    atomic_json(run/'config.json', c)
    atomic_json(run/'dataset_snapshot.json', data)
    train_data = RootPatches(work, data, [e for e in approved if e['split']=='train'], tile, source, seed,
                             augmentations=augmentations)
    val_data = RootPatches(work, data, [e for e in approved if e['split']=='val'], tile, source, seed+100000, False)
    status = dict(status='training', step=start, target_steps=steps, device=device, arch=arch,
                  best_iou=best, counts=dict(Counter(e['split'] for e in approved)),
                  test_used=False, validation_scope='fixed validation crops only', error='')
    atomic_json(run/'status.json', status)
    stop = [False]
    previous = {}
    def request_stop(_signum, _frame): stop[0] = True
    for sig in (signal.SIGTERM, signal.SIGINT, getattr(signal, 'SIGUSR1', signal.SIGTERM)):
        try:
            previous[sig] = signal.signal(sig, request_stop)
        except ValueError:
            pass  # Tests may invoke train in a worker thread.
    def checkpoint(name, step):
        payload = dict(format='root-segmentation-v1', arch=arch, tile=tile, threshold=.5,
                       state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                       scaler=scaler.state_dict(), step=step, best_iou=best,
                       contract=contract, torch_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else [])
        temp = run/(name+'.tmp'); torch.save(payload, temp); temp.replace(run/name)
    step = start
    print(f'Root U-Net: {arch}; device={device}; native tiles={tile}; no pretrained downloads.', flush=True)
    print('Approved labels:', status['counts'], 'Test images are not used for fitting or model selection.', flush=True)
    print('Training-only augmentations:', json.dumps(augmentations, sort_keys=True), flush=True)
    try:
        for step in range(start+1, steps+1):
            if (run/'stop.requested').exists() or stop[0]:
                step -= 1; break
            samples = [train_data.sample((step-1)*batch+i) for i in range(batch)]
            x = torch.stack([s[0] for s in samples]).to(device)
            y = torch.stack([s[1] for s in samples]).to(device)
            model.train(); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', enabled=amp):
                logits = model(x)
            loss = segmentation_loss(logits, y, connectivity)
            if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss.')
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            status.update(step=step, loss=float(loss.detach().cpu()))
            if step == 1 or step % 10 == 0:
                print(f'Step {step}/{steps}: loss={status["loss"]:.5f}', flush=True)
            if step % every == 0 or step == steps:
                metrics = preview(model, val_data, device, run/'preview.png', count)
                status.update(metrics)
                improved = metrics['val_crop_iou'] > best
                if improved: best = metrics['val_crop_iou']; checkpoint('best.pth', step)
                status['best_iou'] = best
                with (run/'metrics.csv').open('a', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=['step','loss','val_crop_iou','val_crop_dice'])
                    if f.tell() == 0: writer.writeheader()
                    writer.writerow({k: status[k] for k in writer.fieldnames})
                checkpoint('last.pth', step)
                print(f'Validation crop IoU={metrics["val_crop_iou"]:.4f}; preview saved.', flush=True)
            elif step % min(every, 50) == 0:
                checkpoint('last.pth', step)
            atomic_json(run/'status.json', status)
        checkpoint('last.pth', step)
        status.update(step=step, status='completed' if step >= steps else 'stopped')
        atomic_json(run/'status.json', status)
        return status
    except BaseException as exc:
        status.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        atomic_json(run/'status.json', status)
        raise
    finally:
        for sig, handler in previous.items(): signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--run-dir', help='Override output directory, e.g. a unique Slurm job-ID run')
    args = parser.parse_args()
    c = json.loads(Path(args.config).read_text())
    if args.run_dir: c['run_dir'] = args.run_dir
    if args.resume: c['resume'] = True
    try: train(c)
    except Exception: traceback.print_exc(); raise SystemExit(1)


if __name__ == '__main__':
    main()
