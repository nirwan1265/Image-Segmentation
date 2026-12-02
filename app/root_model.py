"""Independent root U-Net, topology-aware loss, and native-resolution inference."""

import numpy as np
import torch
import torch.nn.functional as F


def build_model(arch='unet_resnet34'):
    if arch == 'unet_small':
        from tip_segmenter_model import UNetSmall
        return UNetSmall(base_ch=16)
    if arch != 'unet_resnet34':
        raise ValueError(f'Unknown root architecture: {arch}')
    import segmentation_models_pytorch as smp
    # Explicitly offline: no encoder/model weights are downloaded in compute jobs.
    return smp.Unet(encoder_name='resnet34', encoder_weights=None, in_channels=3, classes=1)


def _erode(x):
    return torch.minimum(-F.max_pool2d(-x, (3, 1), 1, (1, 0)),
                         -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def soft_skeleton(x, iterations=20):
    opened = F.max_pool2d(_erode(x), 3, 1, 1)
    skeleton = F.relu(x - opened)
    for _ in range(iterations):
        x = _erode(x)
        delta = F.relu(x - F.max_pool2d(_erode(x), 3, 1, 1))
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


def segmentation_loss(logits, target, connectivity_weight=.2):
    """BCE + Dice + approximate soft-clDice; not a topology guarantee."""
    logits, target = logits.float(), target.float()
    p = logits.sigmoid()
    dims = (1, 2, 3)
    dice = 1 - ((2 * (p * target).sum(dims) + 1) /
                (p.sum(dims) + target.sum(dims) + 1)).mean()
    bce = F.binary_cross_entropy_with_logits(logits, target)
    if not connectivity_weight:
        return bce + dice
    sp, st = soft_skeleton(p), soft_skeleton(target)
    precision = ((sp * target).sum(dims) + 1e-5) / (sp.sum(dims) + 1e-5)
    recall = ((st * p).sum(dims) + 1e-5) / (st.sum(dims) + 1e-5)
    topology = 1 - (2 * precision * recall / (precision + recall + 1e-5)).mean()
    # Empty-label patches still need BCE/Dice; no meaningful root skeleton exists.
    topology = topology if target.sum() > 0 else logits.sum() * 0
    return bce + dice + connectivity_weight * topology


def starts(length, tile, stride):
    if tile < 32 or not 0 < stride <= tile:
        raise ValueError('Use tile >= 32 and 0 < stride <= tile.')
    positions = list(range(0, max(1, length - tile + 1), stride))
    final = max(0, length - tile)
    if positions[-1] != final:
        positions.append(final)
    return positions


def load_model(path, device='cpu'):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if ckpt.get('format') != 'root-segmentation-v1':
        raise ValueError('Choose a root training best.pth/last.pth, not SAM2/YOLO/completion weights.')
    model = build_model(ckpt['arch'])
    model.load_state_dict(ckpt['state_dict'], strict=True)
    return model.to(device).eval(), ckpt


@torch.inference_mode()
def predict_tiled(model, image, *, device='cpu', tile=512, overlap=128,
                  threshold=.5, progress=None):
    """Overlap-average probabilities without resizing the original image."""
    from PIL import Image
    if tile % 32 or not 0 <= overlap < tile or not 0 < threshold < 1:
        raise ValueError('Tile must be a multiple of 32; overlap < tile; threshold between 0 and 1.')
    im = image if isinstance(image, Image.Image) else Image.fromarray(image)
    w, h = im.size
    xs, ys = starts(w, tile, tile - overlap), starts(h, tile, tile - overlap)
    total = np.zeros((h, w), np.float32)
    weight = np.zeros((h, w), np.uint16)
    model.eval()
    for i, (y, x) in enumerate((y, x) for y in ys for x in xs):
        crop = np.asarray(im.crop((x, y, min(x+tile, w), min(y+tile, h))).convert('RGB')).copy()
        hh, ww = crop.shape[:2]
        padded = np.full((tile, tile, 3), 255, np.uint8); padded[:hh, :ww] = crop
        tensor = torch.from_numpy(padded).permute(2, 0, 1)[None].float().to(device) / 255
        probability = model(tensor).float().sigmoid()[0, 0, :hh, :ww].cpu().numpy()
        total[y:y+hh, x:x+ww] += probability
        weight[y:y+hh, x:x+ww] += 1
        if progress:
            progress(i+1, len(xs)*len(ys))
    return total / np.maximum(weight, 1) >= threshold
