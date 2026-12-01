"""Non-destructive measurement illustrations and original-resolution reports."""

from dataclasses import dataclass
import math
import os
from pathlib import Path
import tempfile
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

import phenotype_measurements as pm
from workspace_ui import FlowRow
from export_names import record_label

LENGTH_COLOR = '#75d5b5'
WIDTH_COLOR = '#84bfff'
OUTLINE_COLOR = '#eac17a'
CARD_COLOR = '#17262e'
TEXT_COLOR = '#f2f6f4'


@dataclass(frozen=True)
class Annotation:
    index: int
    bbox: tuple
    contours: tuple
    axes: tuple
    center: tuple
    lines: tuple
    estimated: bool


def build_annotations(shape, records, pixels_per_mm=None, *, indices=None):
    """Always calculate geometry, independently of CSV feature checkboxes."""
    scale = pm.validate_scale(pixels_per_mm)
    annotations = []
    selected = set(indices) if indices is not None else None
    for index, record in enumerate(records):
        if selected is not None and index not in selected:
            continue
        binary = pm.mask_2d(record['segmentation'])
        if binary.shape != tuple(shape[:2]):
            raise ValueError(f'Region {index:03d}: image/mask mismatch; do not resize masks to force alignment.')
        geom, qc = pm.geometry(binary, include_axes=True)
        if not geom['area_px2']:
            continue
        meta = record.get('meta') or {}
        estimated = bool(meta.get('predicted') or meta.get('extended_bool') is not None
                         or meta.get('unfolded_image') is not None
                         or meta.get('geometry_source') == 'estimated_or_completed')
        contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        unit = 'mm' if scale else 'px'
        factor = scale or 1.
        ambiguous = ' (ambiguous)' if 'orientation_ambiguous' in qc else ''
        name = record_label(record)
        lines = (f'Region {index:03d}' + (' | '+name if name else '') + (' | ESTIMATED' if estimated else ''),
                 f'PCA length: {geom["length_major_px"] / factor:.4g} {unit}',
                 f'PCA width: {geom["width_minor_px"] / factor:.4g} {unit}',
                 f'Area: {geom["area_px2"] / factor ** 2:.4g} {unit}^2',
                 f'Orientation: {geom["orientation_deg"]:.4g} deg{ambiguous}')
        annotations.append(Annotation(index,
            (geom['bbox_x_px'], geom['bbox_y_px'], geom['bbox_width_px'], geom['bbox_height_px']),
            tuple(contour.reshape(-1, 2) for contour in contours), geom['_axes'],
            (geom['centroid_x_px'], geom['centroid_y_px']), lines, estimated))
    return annotations


def _font(size):
    for name in ('/System/Library/Fonts/Supplemental/Arial.ttf', 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _card_size(lines, font):
    boxes = [font.getbbox(line) for line in lines]
    step = max(box[3] - min(0, box[1]) for box in boxes) + 4
    return max(box[2] - min(0, box[0]) for box in boxes) + 20, step * len(lines) + 16, step


def _card(draw, position, lines, font):
    x, y = position
    width, height, step = _card_size(lines, font)
    draw.rounded_rectangle((x, y, x + width, y + height), radius=6,
                           fill=CARD_COLOR, outline=LENGTH_COLOR, width=1)
    for i, line in enumerate(lines):
        draw.text((x+10, y+7+i*step), line, font=font,
                  fill=LENGTH_COLOR if i == 0 else TEXT_COLOR)


def overlay_layer(size, annotations, transform=(1., 1., 0., 0.), labels=True, font_size=12):
    """Transparent canvas layer. Coordinates are pixel centers, not crop bounds."""
    layer = Image.new('RGBA', size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    sx, sy, tx, ty = transform
    def point(p):
        return ((p[0] + .5) * sx + tx - .5, (p[1] + .5) * sy + ty - .5)
    font = _font(font_size)
    occupied = []
    for item in annotations:
        for contour in item.contours:
            points = [point(p) for p in contour]
            if len(points) == 1:
                x, y = points[0]
                draw.ellipse((x-2, y-2, x+2, y+2), outline=OUTLINE_COLOR)
            else:
                draw.line(points + points[:1], fill=OUTLINE_COLOR, width=2)
        for (a, b), color in zip((item.axes[:2], item.axes[2:]), (LENGTH_COLOR, WIDTH_COLOR)):
            a, b = point(a), point(b)
            draw.line((a, b), fill='#102028', width=5)
            draw.line((a, b), fill=color, width=2)
            dx, dy = b[0]-a[0], b[1]-a[1]
            distance = max(math.hypot(dx, dy), 1e-9)
            px, py = -dy/distance*4, dx/distance*4
            for x, y in (a, b):
                draw.line((x-px, y-py, x+px, y+py), fill=color, width=2)
        if not labels:
            continue
        x, y, w, h = item.bbox
        left, top = point((x-.5, y-.5))
        right, bottom = point((x+w-.5, y+h-.5))
        if right < 0 or bottom < 0 or left > size[0] or top > size[1]:
            continue
        cw, ch, _ = _card_size(item.lines, font)
        candidates = ((right+10, top), (left-cw-10, top), (left, top-ch-10), (left, bottom+10))
        candidates = [(max(0, min(cx, size[0]-cw)), max(0, min(cy, size[1]-ch))) for cx, cy in candidates]
        def overlap(candidate):
            x, y = candidate
            return sum(max(0, min(x+cw, r)-max(x, l)) * max(0, min(y+ch, b)-max(y, t))
                       for l, t, r, b in occupied)
        cx, cy = min(candidates, key=overlap)
        occupied.append((cx, cy, cx+cw, cy+ch))
        draw.line((point(item.center), (cx+cw/2, cy+ch/2)), fill=LENGTH_COLOR, width=1)
        _card(draw, (cx, cy), item.lines, font)
    return layer


def annotated_image(rgb, annotations, labels=True, pixels_per_mm=None):
    """Keep source at its native resolution; put readable labels in a side rail."""
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError('Annotated export requires an original uint8 RGB image.')
    if image.shape[0]*image.shape[1] > 100_000_000:
        raise ValueError('Annotated source image exceeds the 100-million-pixel report limit.')
    scale = pm.validate_scale(pixels_per_mm)
    source = Image.fromarray(image).convert('RGBA')
    source = Image.alpha_composite(source, overlay_layer(source.size, annotations, labels=False))
    if not labels:
        return source.convert('RGB')
    font = _font(13)
    footer = ('MEASURED PHENOTYPES', 'Green: PCA length | Blue: PCA width',
              'Orientation: 0 = right; positive = clockwise.',
              f'Scale: {scale:.6g} px/mm' if scale else 'Uncalibrated: pixels / pixels squared',
              f'Method {pm.VERSION} | 2D projections, not 3D size.',
              'ESTIMATED = completed / inferred geometry.')
    if not annotations:
        footer += ('No regions detected.',)
    cards = [_card_size(item.lines, font) for item in annotations]
    fw, fh, _ = _card_size(footer, font)
    rail = max([fw] + [card[0] for card in cards]) + 24
    height = max(source.height, fh + 24 + sum(card[1] + 10 for card in cards))
    if (source.width + rail) * height > 100_000_000:
        raise ValueError('Annotated report is too large. Export fewer selected regions.')
    report = Image.new('RGB', (source.width + rail, height), '#10191f')
    report.paste(source.convert('RGB'), (0, 0))
    draw = ImageDraw.Draw(report)
    _card(draw, (source.width+12, 12), footer, font)
    y = fh + 24
    for item, (_, ch, _) in zip(annotations, cards):
        _card(draw, (source.width+12, y), item.lines, font)
        x, cy = item.center
        text = f'{item.index:03d}'
        box = draw.textbbox((0, 0), text, font=font)
        x = max(0, min(x, source.width-(box[2]+8)))
        cy = max(0, min(cy, source.height-22))
        draw.rectangle((x, cy, x+box[2]+8, cy+22), fill=CARD_COLOR, outline=LENGTH_COLOR)
        draw.text((x+4, cy+2), text, font=font, fill=TEXT_COLOR)
        y += ch + 10
    return report


def save_annotated(path, rgb, annotations, labels=True, pixels_per_mm=None, source_path=None):
    path = Path(path)
    same_source = bool(source_path and path.resolve() == Path(source_path).resolve())
    if source_path and path.exists() and Path(source_path).exists():
        same_source = same_source or os.path.samefile(path, source_path)
    if same_source:
        raise ValueError('Choose a different filename; annotated export must not overwrite the source image.')
    fmt = {'.png': 'PNG', '.jpg': 'JPEG', '.jpeg': 'JPEG'}.get(path.suffix.lower())
    if fmt is None:
        raise ValueError('Use a .png, .jpg, or .jpeg filename for annotated export.')
    result = annotated_image(rgb, annotations, labels, pixels_per_mm)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(fd)
    try:
        result.save(temporary, format=fmt, **({'quality': 95} if fmt == 'JPEG' else {}))
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return result.size


class MeasurementOverlay:
    def __init__(self, app):
        self.app = app
        self.enabled = tk.BooleanVar(value=False)
        self.labels = tk.BooleanVar(value=True)
        self.scope = tk.StringVar(value='All regions')
        self.status = tk.StringVar(value='PCA spans, not curved leaf length. Enable to view.')
        self._key = self._failed_key = None
        self._annotations = []
        self._running = False
        self._scheduled = None
        self._photo = None
        self._build_controls(app._measurement_controls)
        quick = FlowRow(app.phenotypes.host)
        quick.pack(fill='x', before=app.phenotypes.traits.master, pady=(0, 6))
        ttk.Checkbutton(quick, text='Measurements', variable=self.enabled, command=self.toggle).pack(side='left')
        ttk.Checkbutton(quick, text='Labels', variable=self.labels, command=self.redraw).pack(side='left')
        app.root.bind('<Destroy>', self._destroy, add='+')

    def _build_controls(self, parent):
        frame = ttk.LabelFrame(parent, text='Measurement overlays', padding=8)
        frame.pack(fill='x', pady=8)
        ttk.Checkbutton(frame, text='Show measurement overlays', variable=self.enabled, command=self.toggle).pack(anchor='w')
        ttk.Checkbutton(frame, text='Show labels', variable=self.labels, command=self.redraw).pack(anchor='w')
        combo = ttk.Combobox(frame, textvariable=self.scope, values=('All regions', 'Selected regions'),
                             state='readonly', width=18)
        combo.pack(fill='x', pady=4)
        combo.bind('<<ComboboxSelected>>', lambda _e: self.redraw())
        ttk.Button(frame, text='Export annotated image...', command=self.export).pack(fill='x', pady=4)
        label = ttk.Label(frame, textvariable=self.status, style='Muted.TLabel', wraplength=220)
        label.pack(fill='x')
        label.bind('<Configure>', lambda e: label.configure(wraplength=max(100, e.width)))

    def _destroy(self, event):
        if event.widget is self.app.root and self._scheduled is not None:
            self.app.root.after_cancel(self._scheduled)
            self._scheduled = None

    def key(self):
        return (self.app.phenotypes.generation, id(self.app.sr), str(self.app.img_path or ''),
                self.app.phenotypes.scale_for(self.app.img_path))

    def invalidate(self):
        self._key = self._failed_key = None
        self._annotations = []
        self.app.canvas.delete('measurement_overlay')
        self._photo = None
        if self.enabled.get() and self.app.sr is not None:
            self._request()

    def toggle(self):
        if self.enabled.get() and self.app.sr is not None:
            if hasattr(self.app, 'roi_tools'):
                self.app.roi_tools.cancel()
            if hasattr(self.app, 'scale_tool'):
                self.app.scale_tool.cancel()
            self.app.workspace.pages.select(self.app.workspace.segment_page)
            self.app.show_image(self.app.sr.img_color)
        else:
            self.redraw()

    def redraw(self):
        self.app._render_preview()

    def _request(self):
        if self._scheduled is None and not self._running and self._failed_key != self.key():
            self._scheduled = self.app.root.after(100, self._calculate)

    def _calculate(self):
        self._scheduled = None
        if self.app.sr is None or not self.enabled.get():
            return
        key = self.key()
        snapshot = self.app.phenotypes._snapshot(self.app.sr)
        scale = key[-1]
        self._running = True
        self.status.set('Preparing measurement overlays...')
        def done(annotations, error):
            self._running = False
            if key != self.key():
                self.redraw()
                return
            if error:
                self._failed_key = key
                self.status.set('Overlay unavailable: ' + error)
            else:
                self._key, self._annotations = key, annotations
                self.status.set(f'{len(annotations)} regions. Green = PCA length; blue = PCA width. '
                                'Orientation is clockwise from image-right; near-round shapes are ambiguous.')
            self.redraw()
        self.app.phenotypes._launch(lambda: build_annotations(snapshot.img_color.shape, snapshot.masks, scale), done)

    def selected_annotations(self, annotations):
        if self.scope.get() == 'Selected regions':
            selection = set(self.app.lb.curselection())
            return [item for item in annotations if item.index in selection]
        return annotations

    def draw(self):
        canvas = self.app.canvas
        canvas.delete('measurement_overlay')
        self._photo = None
        if not self.enabled.get() or self.app.sr is None:
            return
        if self._key != self.key():
            self._request()
            return
        if not getattr(self.app, '_measurement_context', False):
            return
        if getattr(self.app, 'scale_tool', None) and self.app.scale_tool.source is not None:
            return
        box = canvas.bbox(self.app._tk_img_id)
        if box is None:
            return
        h, w = self.app.sr.img_color.shape[:2]
        if self.app._img_for_preview.shape[:2] != (h, w):
            return
        left, top, right, bottom = box
        items = self.selected_annotations(self._annotations)
        if not items:
            return
        layer = overlay_layer((canvas.winfo_width(), canvas.winfo_height()), items,
                              ((right-left)/w, (bottom-top)/h, left, top), self.labels.get())
        self._photo = ImageTk.PhotoImage(layer)
        canvas.create_image(0, 0, image=self._photo, anchor='nw', tags='measurement_overlay')

    def export(self):
        if self.app.sr is None or not self.app.sr.masks:
            messagebox.showwarning('Annotated image', 'Segment an image or load masks first.', parent=self.app.root)
            return
        indices = tuple(self.app.lb.curselection()) if self.scope.get() == 'Selected regions' else None
        if indices is not None and not indices:
            messagebox.showwarning('Annotated image', 'Select regions or change overlay scope to All regions.', parent=self.app.root)
            return
        source_path = str(self.app.img_path or '')
        path = filedialog.asksaveasfilename(parent=self.app.root, title='Export annotated phenotype image',
            initialfile=f'{Path(source_path).stem or "image"}_annotated.png', defaultextension='.png',
            filetypes=[('PNG image', '*.png'), ('JPEG image', '*.jpg *.jpeg')])
        if not path:
            return
        snapshot = self.app.phenotypes._snapshot(self.app.sr)
        scale = self.app.phenotypes.scale_for(source_path)
        labels = self.labels.get()
        self.app._show_busy('Exporting annotated image...')
        def work():
            annotations = build_annotations(snapshot.img_color.shape, snapshot.masks, scale)
            if indices is not None:
                annotations = [item for item in annotations if item.index in indices]
            if not annotations:
                raise ValueError('No nonempty mask regions to annotate.')
            return save_annotated(path, snapshot.img_color, annotations, labels, scale, source_path)
        def done(size, error):
            self.app._hide_busy()
            if error:
                messagebox.showerror('Annotated image', error, parent=self.app.root)
            else:
                messagebox.showinfo('Annotated image exported', f'Saved {size[0]} x {size[1]} pixels to:\n{path}\n'
                    'Source image and masks were not modified.', parent=self.app.root)
        self.app.phenotypes._launch(work, done)
