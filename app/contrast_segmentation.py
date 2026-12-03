"""Deterministic grayscale thresholding, not a trained model. No downloads."""

from dataclasses import dataclass, asdict

import cv2
import numpy as np
from PIL import Image

ALGORITHM_VERSION = 1


@dataclass(frozen=True)
class ContrastOptions:
    threshold: int = 205
    polarity: str = 'dark'
    min_area: int = 0
    split_components: bool = False

    def validate(self):
        if isinstance(self.threshold, bool) or int(self.threshold) != self.threshold or not 0 <= self.threshold <= 255:
            raise ValueError('Threshold must be an integer from 0 to 255.')
        if self.polarity not in ('dark', 'light'):
            raise ValueError('Choose dark objects on light background, or light objects on dark background.')
        if isinstance(self.min_area, bool) or int(self.min_area) != self.min_area or self.min_area < 0:
            raise ValueError('Minimum connected-region area must be a nonnegative integer.')
        if not isinstance(self.split_components, bool):
            raise ValueError('Separate connected regions must be on or off.')
        return self


def predict_masks(rgb, options=ContrastOptions()):
    options.validate()
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise ValueError('Contrast expects a nonempty uint8 RGB image.')
    # Match the root-label proposal method exactly, including RGB-to-L rounding.
    gray = np.asarray(Image.fromarray(rgb).convert('L'))
    mask = gray < options.threshold if options.polarity == 'dark' else gray > options.threshold
    if not mask.any():
        return []
    meta = dict(source='contrast', method='grayscale_threshold', algorithm_version=ALGORITHM_VERSION,
                class_name='foreground', **asdict(options))
    def record(binary):
        return dict(segmentation=binary, area=int(binary.sum()),
                    bbox=list(cv2.boundingRect(binary.astype(np.uint8))), meta=meta.copy())
    if not options.split_components and options.min_area <= 1:
        return [record(mask)]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= max(1, options.min_area)
    keep[0] = False
    ids = np.flatnonzero(keep)
    if not len(ids):
        return []
    if not options.split_components:
        return [record(keep[labels])]
    # One full-resolution boolean array per region can otherwise exhaust RAM on
    # noisy 50-megapixel scans. Fail explicitly; never silently discard regions.
    if len(ids) > 500 or len(ids)*mask.size > 256_000_000:
        raise ValueError(f'{len(ids):,} regions require too much mask memory. Increase Min region area, '
                         'crop the image, or turn off Separate connected regions to keep one combined mask.')
    records = []
    for i in ids:
        x,y,w,h,area = map(int,stats[i])
        records.append(dict(segmentation=labels==i,area=area,bbox=[x,y,w,h],meta=meta.copy()))
    return records
