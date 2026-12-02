"""Run inside a Slurm GPU allocation: test real CUDA kernels, not availability alone."""

import json
import os
import sys

import torch
import torchvision


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU visible. Run this inside a GPU allocation, not the login node.')
    device = 'cuda:0'  # Slurm maps the allocated visible GPU to logical index 0.
    x = torch.randn(1, 3, 64, 64, device=device)
    net = torch.nn.Conv2d(3, 4, 3, padding=1).to(device)
    net(x).square().mean().backward()
    boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]], device=device)
    torchvision.ops.nms(boxes, torch.tensor([.9, .8], device=device), .5)
    sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]/'app'))
    from root_model import build_model
    root = build_model('unet_resnet34').to(device)
    root(x).mean().backward()
    torch.cuda.synchronize()
    print(json.dumps(dict(python=sys.executable, torch=torch.__version__, torchvision=torchvision.__version__,
                         cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                         visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                         memory_gib=round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1),
                         gpu_kernels_and_root_model='passed'), indent=2))


if __name__ == '__main__':
    main()
