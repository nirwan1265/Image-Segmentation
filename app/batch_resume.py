"""Content-verified completion records; no inference or GUI dependencies."""

import hashlib
import json
import os
from pathlib import Path
import socket

import numpy as np

SCHEMA = 1


def digest_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_value(value):
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise ValueError(f'Cannot fingerprint unsupported setting type: {type(value).__name__}')


def digest(value):
    return hashlib.sha256(json.dumps(json_value(value), sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()


def safe_path(root, relative):
    if not relative or Path(relative).is_absolute():
        raise ValueError('Expected a relative export path.')
    path = (Path(root)/relative).resolve()
    path.relative_to(Path(root).resolve())
    return path


def seal(bundle, proof):
    bundle = Path(bundle)
    data = json.loads(bundle.read_text(encoding='utf-8'))
    inventory = {}
    for path in bundle.parent.iterdir():
        if path.is_file() and path != bundle:
            inventory[path.name] = dict(size=path.stat().st_size, sha256=digest_file(path))
    data['resume'] = dict(proof, schema=SCHEMA, artifacts=inventory)
    bundle.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def candidates(root):
    result = {}
    for path in sorted(Path(root).glob('*/*.mask_bundle.json')):
        if path.parent.name.startswith('.'):
            continue
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            source = (data.get('resume') or {}).get('source_image') or data.get('source_image')
            if source:
                result.setdefault(str(Path(source).resolve()), []).append((path, data))
        except (OSError, ValueError, TypeError):
            continue
    return result


def verify(bundle, data, source_hash, inference_hash, export_hash):
    proof = data.get('resume') or {}
    if (proof.get('schema') != SCHEMA or proof.get('source_sha256') != source_hash
            or proof.get('inference_hash') != inference_hash):
        return None
    inventory = proof.get('artifacts')
    if not isinstance(inventory, dict):
        return None
    essential = {data.get('image_png')}
    for record in data.get('masks', []):
        essential.add(record.get('mask_png'))
        if record.get('predicted_mask_png'):
            essential.add(record['predicted_mask_png'])
        if record.get('unfolded_image_png'):
            essential.add(record['unfolded_image_png'])
    valid = set()
    for name, info in inventory.items():
        try:
            path = safe_path(Path(bundle).parent, name)
            if path.is_file() and path.stat().st_size == info['size'] and digest_file(path) == info['sha256']:
                valid.add(name)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if None in essential or not essential.issubset(valid):
        return None
    complete = (proof.get('export_hash') == export_hash and valid == set(inventory)
                and not data.get('annotation_error') and data.get('phenotypes_csv') in valid
                and data.get('annotated_png') in valid)
    return 'reused' if complete else 'repaired'


class OutputLock:
    def __init__(self, root):
        self.path = Path(root)/'.segment-folder.lock'
        self.owned = False

    def acquire(self):
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            try:
                old = json.loads(self.path.read_text())
                if old['host'] != socket.gethostname():
                    raise ValueError('This output is locked by another host. Check that run before removing its lock.')
                try:
                    os.kill(int(old['pid']), 0)
                except ProcessLookupError:
                    self.path.unlink()
                    return self.acquire()
            except (OSError, KeyError, TypeError):
                pass
            raise ValueError('This output folder is in use (or has an unreadable lock). Stop that run first.')
        with os.fdopen(fd, 'w') as stream:
            json.dump(dict(pid=os.getpid(), host=socket.gethostname()), stream)
        self.owned = True

    def release(self):
        if self.owned:
            self.path.unlink(missing_ok=True)
            self.owned = False
