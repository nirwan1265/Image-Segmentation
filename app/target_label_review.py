"""Reviewed instance/negative labels, without merging objects or changing formats."""

import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image

from root_dataset import atomic_json, child, digest

SCHEMA='plant-segmenter-target-review-v1'
EXTENSIONS={'.png','.jpg','.jpeg','.tif','.tiff','.bmp'}


def review_records(root):
    path=Path(root)/'label_review.json'
    if not path.exists():return dict(schema=SCHEMA,annotations={})
    data=json.loads(path.read_text())
    if data.get('schema')!=SCHEMA or not isinstance(data.get('annotations'),dict):
        raise ValueError('Invalid label_review.json. Preserve it and inspect before continuing.')
    return data


def scan(root):
    root=Path(root).resolve();images=root/'images';masks=root/'masks'
    if not images.is_dir() or not masks.is_dir():
        raise ValueError('Choose a dataset containing images/ and masks/ first.')
    saved=review_records(root)['annotations'];entries=[];seen_stems=set()
    for image in sorted(images.iterdir()):
        if not image.is_file() or image.suffix.lower() not in EXTENSIONS:continue
        if image.stem in seen_stems:
            raise ValueError(f'{image.name}: image stems must be unique to match object-mask filenames.')
        seen_stems.add(image.stem)
        with Image.open(image) as im:w,h=im.size
        positive=sorted(masks.glob(image.stem+'_inst*.png'))
        for p in positive:
            if not p.is_file() or not re.fullmatch(re.escape(image.stem)+r'_inst\d+\.png',p.name):
                raise ValueError(f'{p.name}: expected an object mask named <image>_instNN.png.')
        negative=masks/(image.stem+'_nomask.txt')
        if positive and negative.exists():
            raise ValueError(f'{image.name}: conflicting object masks and NO-target marker.')
        annotations=positive or ([negative] if negative.exists() else [])
        ih=digest(image) if annotations else ''
        for annotation in annotations:
            is_negative=annotation==negative
            if not is_negative:
                with Image.open(annotation) as im:
                    if im.size!=(w,h) or im.mode not in ('1','L'):
                        raise ValueError(f'{annotation.name}: use an aligned same-size binary mask; no resizing.')
                    values=set(np.unique(np.asarray(im)).tolist())
                    if not values<={0,1,255,False,True}:
                        raise ValueError(f'{annotation.name}: expected binary values 0/1 or 0/255.')
            relative=annotation.relative_to(root).as_posix();mh=digest(annotation)
            record=saved.get(relative,{})
            approved=(record.get('image')==image.name and record.get('image_sha256')==ih
                      and record.get('mask_sha256')==mh and record.get('approved') is True)
            entries.append(dict(id=hashlib.sha256(relative.encode()).hexdigest()[:20],image=image.name,
                mask=relative,width=w,height=h,negative=is_negative,review='approved' if approved else 'unreviewed',
                annotation_count=len(annotations),context_masks=[p.relative_to(root).as_posix() for p in positive if p!=annotation],
                image_sha256=ih,mask_sha256=mh))
    return dict(source_root=str(images),entries=entries)


def require_reviewed(root, *, allow_empty=True):
    data=scan(root)
    entries=[e for e in data['entries'] if allow_empty or not e['negative']]
    if not entries:raise ValueError('No labelled examples found. Save target masks or explicit NO-target examples first.')
    pending=[e for e in entries if e['review']!='approved']
    if pending:
        raise ValueError(f'{len(pending)} label(s) need review. Open Dataset & Label Review; inspect each object/NO-target example. '
                         f'First pending: {pending[0]["image"]} / {Path(pending[0]["mask"]).name}')
    return entries


def save_annotation(root,entry,mask):
    root=Path(root).resolve();image=child(root/'images',entry['image']);old=child(root,entry['mask'])
    if digest(image)!=entry['image_sha256'] or digest(old)!=entry['mask_sha256']:
        raise ValueError('Image or label changed during review. Reopen it before approval.')
    mask=np.asarray(mask)>0
    if mask.shape!=(entry['height'],entry['width']):raise ValueError('Mask dimensions must match exactly.')
    if not entry['negative'] and not mask.any():
        raise ValueError('This object mask is empty. Cancel and use Remove selected object mask; '
                         'removing the final object creates an UNREVIEWED NO-target example.')
    target=old
    if entry['negative'] and mask.any():
        # The reviewer explicitly added a target to an originally empty example.
        target=root/'masks'/(Path(entry['image']).stem+'_inst01.png')
        if target.exists():raise ValueError('An object mask appeared during review; rescan the dataset.')
    if mask.any():
        temp=target.with_suffix('.review-tmp.png')
        Image.fromarray(mask.astype(np.uint8)*255).save(temp);temp.replace(target)
        if entry['negative']:old.unlink()
    records=review_records(root)
    records['annotations'].pop(entry['mask'],None)
    records['annotations'][target.relative_to(root).as_posix()]=dict(image=entry['image'],
        image_sha256=digest(image),mask_sha256=digest(target),approved=True)
    atomic_json(root/'label_review.json',records)


def remove_instance(root,entry):
    if entry['negative']:raise ValueError('This is already a NO-target example.')
    root=Path(root).resolve();p=child(root,entry['mask'])
    if digest(p)!=entry['mask_sha256']:raise ValueError('Label changed; rescan before removing it.')
    backup=root/'label_review_backups'/(p.stem+'-'+digest(p)[:16]+'.png')
    backup.parent.mkdir(exist_ok=True)
    if not backup.exists():shutil.copyfile(p,backup)
    p.unlink()
    stem=Path(entry['image']).stem
    if not list((root/'masks').glob(stem+'_inst*.png')):
        (root/'masks'/(stem+'_nomask.txt')).write_text('no target - requires explicit review\n')
    records=review_records(root);records['annotations'].pop(entry['mask'],None)
    atomic_json(root/'label_review.json',records)
