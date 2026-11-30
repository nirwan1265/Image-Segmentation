"""Portable, consistent export names independent of a selected subset."""

import hashlib
from pathlib import Path
import re
import unicodedata


def image_name(source):
    stem = unicodedata.normalize('NFC', Path(source).stem) if source else 'Image'
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', stem).strip(' .')[:100] or 'Image'
    if re.fullmatch(r'(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])', stem.split('.')[0]):
        stem = 'image_' + stem
    return stem


def segment_name(source, index):
    return f'{image_name(source)}_{int(index)+1:04d}'


def folder_names(paths, logical_sources=None):
    logical_sources = logical_sources or {}
    result = {}
    groups = {}
    variants = {}
    for path in paths:
        source = logical_sources.get(path) or path
        key = image_name(source).casefold()
        groups.setdefault(key, []).append(path)
        variant = (key, Path(source).suffix.lower())
        variants[variant] = variants.get(variant, 0)+1
    used = set()
    for path in paths:
        source = logical_sources.get(path) or path
        name = image_name(source)
        if len(groups[name.casefold()]) > 1:
            name += '__' + (Path(source).suffix.lstrip('.').lower() or 'image')
        if variants[(image_name(source).casefold(), Path(source).suffix.lower())] > 1:
            name += '__' + hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()[:10]
        if name.casefold() in used:
            name += '__' + hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()[:10]
        while name.casefold() in used:
            name += '_2'
        used.add(name.casefold())
        result[path] = name
    return result


def unused_directory(root, name):
    root = Path(root)
    used = {unicodedata.normalize('NFC', p.name).casefold() for p in root.iterdir()} if root.exists() else set()
    candidate, index = name, 2
    while candidate.casefold() in used:
        candidate = f'{name}__{index:03d}'
        index += 1
    return root / candidate
