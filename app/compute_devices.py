"""GUI-free device selection for training and inference."""

import re
import torch


def canonical_device(value):
    value = str(value or 'auto').strip().lower()
    aliases = {'gpu': 'cuda:0', 'cuda': 'cuda:0', 'apple': 'mps'}
    value = aliases.get(value, value)
    if value.isdigit():
        value = 'cuda:'+value
    if value not in ('auto', 'cpu', 'mps') and not re.fullmatch(r'cuda:\d+', value):
        raise ValueError('Choose Auto, CPU, an NVIDIA GPU (CUDA), or Apple GPU (MPS).')
    return value


def available_devices():
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    mps = bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available())
    devices = [('auto', 'Auto (available accelerator)'), ('cpu', 'CPU')]
    for index in range(count):
        devices.append((f'cuda:{index}', f'NVIDIA GPU {index}: {torch.cuda.get_device_name(index)}'))
    if not count:
        devices.append(('cuda:0', 'NVIDIA GPU (CUDA) - unavailable'))
    devices.append(('mps', 'Apple GPU (MPS)'+('' if mps else ' - unavailable')))
    return devices


def resolve_device(value):
    """Auto chooses one visible CUDA GPU, then MPS, then CPU; explicit choices fail closed."""
    device = canonical_device(value)
    if device == 'auto':
        if torch.cuda.is_available() and torch.cuda.device_count():
            return 'cuda:0'
        if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
            return 'mps'
        return 'cpu'
    if device.startswith('cuda:'):
        if not torch.cuda.is_available() or int(device.split(':')[1]) >= torch.cuda.device_count():
            raise ValueError(f'{device} is unavailable. Choose Auto or CPU, or install a compatible CUDA build of PyTorch.')
    if device == 'mps' and not (getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available()):
        raise ValueError('Apple MPS is unavailable. Choose Auto or CPU, or use a supported Apple/PyTorch setup.')
    return device


def yolo_device(value):
    device = resolve_device(value)
    return device.split(':')[1] if device.startswith('cuda:') else device
