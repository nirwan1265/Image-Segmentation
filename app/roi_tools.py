"""Native curved ruler, three-point angle, and named per-image ROI manager."""

from pathlib import Path
import math
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2

from app_visuals import FONTS
from scale_tool import ImageCanvasTransform
from workspace_ui import FlowRow, ScrollRegion
import roi_geometry as rg

COLORS = dict(curve='#75d5b5', angle='#84bfff', polygon='#eac17a', mask='#eac17a')


class NativeROITools:
    def __init__(self, app):
        self.app = app
        self.mode = 'none'
        self.points = []
        self.hover = None
        self._press = False
        self._key = None
        self.signature = None
        self.source = None
        self._fingerprints = []
        self._images = {}
        self._history = {}
        self._metrics = {}
        self._paths = {}
        self._scale = None
        self.visible = tk.BooleanVar(value=True)
        self.labels = tk.BooleanVar(value=True)
        self.name = tk.StringVar(value='')
        self.status = tk.StringVar(value='Open an image. No model is needed for manual measurements.')
        self._build_panel()
        self._build_toolbar()
        app.root.bind('<Escape>', self._escape, add='+')
        app.root.bind('<Return>', self._enter, add='+')

    @property
    def records(self):
        return self._images.get(self._key, [])

    def _build_toolbar(self):
        bar = FlowRow(self.app._manual_tools_host)
        bar.pack(fill='x', padx=10, pady=2)
        for text, command in (('Curved ruler', lambda: self.begin('curve')),
                              ('Angle', lambda: self.begin('angle')), ('Named ROIs', self.open_panel)):
            ttk.Button(bar, text=text, style='Secondary.TButton', command=command).pack(side='left')
        ttk.Button(self.app._measurement_controls, text='Manual tools / Named ROIs',
                   command=self.open_panel).pack(fill='x', pady=3)

    def _build_panel(self):
        self.host = ScrollRegion(self.app.workspace.inspector_tabs, padding=8)
        self.app.workspace.inspector_tabs.add(self.host, text='ROIs')
        body = self.host.content
        ttk.Label(body, text='NATIVE MEASUREMENT TOOLS', style='Heading.TLabel',
                  wraplength=220).pack(anchor='w', pady=(4, 6))
        tools = FlowRow(body)
        tools.pack(fill='x')
        for text, command in (('Curve', lambda: self.begin('curve')), ('Angle', lambda: self.begin('angle')),
                              ('Polygon', lambda: self.begin('polygon')), ('From masks', self.from_masks)):
            ttk.Button(tools, text=text, style='Compact.TButton', command=command).pack(side='left')
        actions = FlowRow(body)
        actions.pack(fill='x', pady=5)
        for text, command in (('Finish', self.finish), ('Undo point', self.undo_point), ('Cancel', self.cancel)):
            ttk.Button(actions, text=text, style='Compact.TButton', command=command).pack(side='left')
        status = ttk.Label(body, textvariable=self.status, style='Muted.TLabel', wraplength=220)
        status.pack(fill='x', pady=5)
        status.bind('<Configure>', lambda e: status.configure(wraplength=max(100, e.width)))
        wrap = ttk.Frame(body)
        wrap.pack(fill='both', expand=True)
        self.table = ttk.Treeview(wrap, columns=('kind', 'value'), show='tree headings', height=5,
                                  selectmode='extended')
        for key, title, width in (('#0', 'ROI name', 130), ('kind', 'Type', 65), ('value', 'Measure', 110)):
            self.table.heading(key, text=title)
            self.table.column(key, width=width, minwidth=45)
        scroll = ttk.Scrollbar(wrap, command=self.table.yview)
        scroll.pack(side='right', fill='y')
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(fill='both', expand=True)
        horizontal = ttk.Scrollbar(body, orient='horizontal', command=self.table.xview)
        horizontal.pack(fill='x')
        self.table.configure(xscrollcommand=horizontal.set)
        self.table.bind('<<TreeviewSelect>>', self._selected)
        ttk.Label(body, text='ROI name (new or selected)').pack(anchor='w', pady=(6, 0))
        self.entry = ttk.Entry(body, textvariable=self.name)
        self.entry.pack(fill='x', pady=3)
        self.entry.bind('<Return>', lambda _e: (self.finish() if self.mode != 'none' else self.rename(), 'break')[-1])
        actions = FlowRow(body)
        actions.pack(fill='x')
        for text, command in (('Rename', self.rename), ('Delete', self.delete), ('Undo ROI edit', self.undo_edit)):
            ttk.Button(actions, text=text, style='Compact.TButton', command=command).pack(side='left')
        actions = FlowRow(body)
        actions.pack(fill='x', pady=4)
        ttk.Checkbutton(actions, text='Show ROIs', variable=self.visible, command=self.draw).pack(side='left')
        ttk.Checkbutton(actions, text='Labels', variable=self.labels, command=self.draw).pack(side='left')
        actions = FlowRow(body)
        actions.pack(fill='x')
        for text, command in (('Save JSON', self.save), ('Load JSON', self.load), ('Export ROI CSV', self.export_csv)):
            ttk.Button(actions, text=text, style='Compact.TButton', command=command).pack(side='left')

    def _fingerprint(self, image):
        for cached, signature in self._fingerprints:
            if cached is image:
                return signature
        signature = rg.image_signature(image)
        self._fingerprints = [(image, signature)] + self._fingerprints[:1]
        return signature

    def sync(self):
        source = self.app.img if self.app.img is not None else (
            self.app.sr.img_color if self.app.sr is not None else None)
        try:
            signature = self._fingerprint(source) if source is not None else None
        except ValueError as exc:
            # Unsupported manual-ROI input must not break the main image viewer.
            self.cancel()
            self._key = self.signature = self.source = None
            self._metrics.clear()
            self._paths.clear()
            self._refresh_table()
            self.status.set('Manual ROIs unavailable: ' + str(exc))
            return
        key = (str(self.app.img_path or ''), signature['width'], signature['height'], signature['sha256']) if signature else None
        if key != self._key:
            self.cancel()
            self._key, self.signature, self.source = key, signature, source
            self._metrics.clear()
            self._paths.clear()
            self.name.set('')
            self._refresh_table()
        else:
            self.source = source
        scale = self.app.phenotypes.scale_for(self.app.img_path)
        if scale != self._scale:
            self._scale = scale
            self._metrics.clear()
            self._refresh_table()
        if self.mode != 'none' and self.app._img_for_preview is not self.source:
            self.cancel()

    def _full_view(self):
        if self.source is None or self.app._img_for_preview is None:
            return False
        if self.app._img_for_preview is self.source:
            return True
        sr = self.app.sr
        return bool(sr is not None and getattr(self.app, '_measurement_context', False)
                    and self.app._img_for_preview.shape[:2] == self.source.shape[:2]
                    and self._fingerprint(sr.img_color) == self.signature)

    def transform(self):
        if not self._full_view():
            return None
        box = self.app.canvas.bbox(self.app._tk_img_id)
        if not box:
            return None
        left, top, right, bottom = box
        h, w = self.source.shape[:2]
        return ImageCanvasTransform(w, h, left, top, right-left, bottom-top)

    def open_panel(self):
        self.sync()
        self.app.workspace.pages.select(self.app.workspace.segment_page)
        self.app.workspace.inspector_tabs.select(self.host)
        if self.source is not None:
            self.app.show_image(self.source)

    def begin(self, kind):
        self.sync()
        if self.source is None:
            messagebox.showwarning('Manual tools', 'Open an image first. No model or masks are required.', parent=self.app.root)
            return
        if kind not in ('curve', 'angle', 'polygon'):
            raise ValueError('Unknown drawing tool.')
        self.app.scale_tool.cancel()
        self.cancel()
        self.app._crop_mode.set(False)
        self.app._clear_crop_overlay()
        self.app._update_crop_buttons()
        self.app._edit_mode.set('none')
        self.app._pick_mode.set(False)
        self.app._color_pick_active = False
        self.app._drag_start = None
        self.visible.set(True)
        self.name.set('')
        self.table.selection_remove(self.table.selection())
        self.open_panel()
        self.host.canvas.yview_moveto(0)
        self.mode = kind
        self.app._bind_canvas_events()
        self.app.canvas.focus_set()
        self._instructions()

    def _instructions(self):
        text = {'curve': 'Click along a curve or drag freehand. Finish / Enter saves. Undo point removes the last vertex.',
                'angle': 'Click endpoint, VERTEX, endpoint. The second point is the angle corner (0-180 deg).',
                'polygon': 'Click around a region border. Finish / Enter closes it; borders must not cross.'}.get(self.mode)
        if text:
            self.status.set(text + ' Esc cancels.')
            self.app.workspace.canvas_hint.configure(text=f'{self.mode.title()}: Finish / Enter to save; Esc to cancel.')

    def bind_canvas(self):
        canvas = self.app.canvas
        canvas.configure(cursor='tcross')
        canvas.bind('<ButtonPress-1>', self.press)
        canvas.bind('<B1-Motion>', self.drag)
        canvas.bind('<Motion>', self.motion)
        canvas.bind('<ButtonRelease-1>', self.release)
        canvas.bind('<MouseWheel>', self.app._on_wheel)
        canvas.bind('<Button-4>', lambda e: self.app._on_wheel(e, 120))
        canvas.bind('<Button-5>', lambda e: self.app._on_wheel(e, -120))

    def _point(self, event):
        transform = self.transform()
        return transform.to_image(event.x, event.y) if transform else None

    def press(self, event):
        point = self._point(event)
        self._press = point is not None
        if point is None:
            self.status.set('Choose points inside the full image, not the canvas margin.')
            return 'break'
        limit = {'polygon': 1000, 'angle': 3}.get(self.mode, rg.MAX_POINTS)
        if len(self.points) >= limit:
            self.status.set('Point limit reached. Finish or undo the trace.')
            return 'break'
        if not self.points or math.dist(point, self.points[-1]) > 1e-6:
            self.points.append(point)
        self.hover = None
        if self.mode == 'angle' and len(self.points) == 3:
            self.finish()
        self.draw()
        return 'break'

    def drag(self, event):
        point = self._point(event)
        if self._press and self.mode == 'curve' and point is not None and len(self.points) < rg.MAX_POINTS:
            transform = self.transform()
            a, b = transform.to_canvas(self.points[-1]), transform.to_canvas(point)
            if math.dist(a, b) >= 2:
                self.points.append(point)
                self.hover = None
        self.draw()
        return 'break'

    def release(self, event):
        point = self._point(event)
        if self._press and self.mode == 'curve' and point is not None and self.points:
            if len(self.points) < rg.MAX_POINTS and math.dist(point, self.points[-1]) > 1e-6:
                self.points.append(point)
        self._press = False
        self.draw()
        return 'break'

    def motion(self, event):
        self.hover = self._point(event)
        self.draw()
        return 'break'

    def undo_point(self):
        if self.mode != 'none' and self.points:
            self.points.pop()
            self.hover = None
            self.draw()

    def _default_name(self, prefix, extra=()):
        used = {r['name'].casefold() for r in self.records} | {n.casefold() for n in extra}
        index = 1
        while f'{prefix} {index:03d}'.casefold() in used:
            index += 1
        return f'{prefix} {index:03d}'

    def _check_name(self, name, excluding=None):
        name = rg.valid_name(name)
        if any(r['name'].casefold() == name.casefold() and r['id'] != excluding for r in self.records):
            raise ValueError('Use a unique name for each ROI in this image.')
        return name

    def _replace(self, records):
        if len(records) > 1000:
            raise ValueError('At most 1000 ROIs can be stored per image.')
        history = self._history.setdefault(self._key, [])
        history.append(list(self.records))
        del history[:-20]
        self._images[self._key] = records
        self._metrics.clear()
        self._paths.clear()
        self._refresh_table()

    def finish(self):
        if self.mode == 'none':
            return False
        try:
            name = self._check_name(self.name.get().strip() or self._default_name(self.mode.title()))
            record = rg.new_roi(name, self.mode, self.source.shape, points=list(self.points))
            self._replace(self.records + [record])
        except ValueError as exc:
            self.status.set(str(exc))
            return False
        self.cancel()
        self.table.selection_set(record['id'])
        self.table.see(record['id'])
        self._selected()
        self.status.set(f'Added {name}. ' + self._description(record) + ' Save JSON to keep it between sessions.')
        self.draw()
        return True

    def cancel(self):
        self.mode = 'none'
        self.points = []
        self.hover = None
        self._press = False
        self.app.canvas.delete('roi_draft')
        self.app._bind_canvas_events()
        self.app.workspace.canvas_hint.configure(text='Drag to pan  /  Scroll to zoom')

    def _escape(self, _event):
        if self.mode != 'none':
            self.cancel()
            self.status.set('Draft canceled. Existing ROIs are unchanged.')
            self.draw()
            return 'break'

    def _enter(self, event):
        if self.mode != 'none' and event.widget is not self.entry:
            self.finish()
            return 'break'

    def _measurement(self, record):
        if record['id'] not in self._metrics:
            self._metrics[record['id']] = rg.measurements(record, self.source.shape, self._scale)
        return self._metrics[record['id']]

    def _description(self, record):
        row = self._measurement(record)
        for key, unit in (('path_length_mm', 'mm'), ('path_length_px', 'px'), ('angle_deg', 'deg'),
                          ('area_mm2', 'mm^2'), ('area_px2', 'px^2')):
            if key in row:
                return f'{row[key]:.5g} {unit}' + (' | ESTIMATED' if record.get('estimated') else '')

    def _refresh_table(self):
        selected = self.table.selection()
        self.table.delete(*self.table.get_children())
        for record in self.records:
            self.table.insert('', 'end', iid=record['id'], text=record['name'],
                              values=(record['kind'], self._description(record)))
        self.table.selection_set([key for key in selected if self.table.exists(key)])
        if self.mode == 'none':
            self.status.set(f'{len(self.records)} named ROIs in this image frame. Save JSON to keep them between sessions.')

    def _selected(self, _event=None):
        selected = self.table.selection()
        if len(selected) == 1 and self.mode == 'none':
            record = next(r for r in self.records if r['id'] == selected[0])
            self.name.set(record['name'])
            if not self._full_view():
                self.app.show_image(self.source)
        self.draw()

    def rename(self):
        if self.mode != 'none':
            self.status.set('Finish or cancel the drawing before renaming an existing ROI.')
            return
        selected = self.table.selection()
        if len(selected) != 1:
            self.status.set('Select exactly one ROI to rename.')
            return
        try:
            name = self._check_name(self.name.get(), selected[0])
            self._replace([dict(r, name=name) if r['id'] == selected[0] else r for r in self.records])
        except ValueError as exc:
            self.status.set(str(exc))
        self.draw()

    def delete(self):
        selected = set(self.table.selection())
        if selected:
            self._replace([r for r in self.records if r['id'] not in selected])
            self.name.set('')
            self.draw()

    def undo_edit(self):
        history = self._history.get(self._key, [])
        if history:
            self._images[self._key] = history.pop()
            self._metrics.clear()
            self._paths.clear()
            self._refresh_table()
            self.draw()

    def from_masks(self):
        self.sync()
        selected = self.app.lb.curselection()
        sr = self.app.sr
        if self.source is None or sr is None or not selected:
            messagebox.showwarning('Named ROIs', 'Select segmented masks in Regions first.', parent=self.app.root)
            return
        if self._fingerprint(sr.img_color) != self.signature:
            messagebox.showerror('Named ROIs', 'Masks do not match the current working image frame.', parent=self.app.root)
            return
        try:
            additions = []
            for index in selected:
                record = sr.masks[index]
                meta = record.get('meta') or {}
                estimated = bool(meta.get('predicted') or meta.get('extended_bool') is not None
                                 or meta.get('unfolded_image') is not None
                                 or meta.get('geometry_source') == 'estimated_or_completed')
                name = self._default_name('Region', [r['name'] for r in additions])
                additions.append(rg.new_roi(name, 'mask', self.source.shape,
                                            mask=record['segmentation'], estimated=estimated))
            self._replace(self.records + additions)
        except ValueError as exc:
            messagebox.showerror('Named ROIs', str(exc), parent=self.app.root)
            return
        self.cancel()
        self.open_panel()
        self.table.selection_set([r['id'] for r in additions])
        self.draw()

    def draw(self):
        canvas = self.app.canvas
        canvas.delete('named_roi', 'roi_draft')
        transform = self.transform()
        if transform is None or self.app.scale_tool.source is not None:
            return
        selected = set(self.table.selection())
        if self.visible.get():
            for record in self.records:
                color = COLORS[record['kind']]
                width = 3 if record['id'] in selected else 2
                if record['kind'] == 'mask':
                    if record['id'] not in self._paths:
                        mask = rg.decode_mask(record['runs'], self.source.shape)
                        contours, _ = cv2.findContours(mask.astype('uint8'), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                        self._paths[record['id']] = [(c.reshape(-1, 2)+.5).tolist() for c in contours]
                    paths = self._paths[record['id']]
                    closed = True
                else:
                    paths = [record['points']]
                    closed = record['kind'] == 'polygon'
                for path in paths:
                    self._draw_path(path, transform, color, width, 'named_roi', closed)
                if record['kind'] == 'angle':
                    self._draw_angle(record['points'], transform, color, 'named_roi')
                if self.labels.get() and paths and paths[0]:
                    text = record['name'] + ' | ' + self._description(record)
                    self._label(text, transform.to_canvas(paths[0][0]), color, 'named_roi')
        if self.mode != 'none' and self.points:
            path = self.points + ([self.hover] if self.hover is not None else [])
            self._draw_path(path, transform, COLORS[self.mode], 2, 'roi_draft', self.mode == 'polygon')
            stride = max(1, len(self.points)//100)
            for i, point in enumerate(self.points):
                if i % stride and i != len(self.points)-1:
                    continue
                x, y = transform.to_canvas(point)
                canvas.create_oval(x-3, y-3, x+3, y+3, fill=COLORS[self.mode], outline='#102028', tags='roi_draft')
            if self.mode == 'curve':
                length = rg.polyline_length(self.points)
                text = f'Trace: {length/(self._scale or 1):.5g} ' + ('mm' if self._scale else 'px')
                self._label(text, transform.to_canvas(self.points[-1]), COLORS[self.mode], 'roi_draft')
            elif self.mode == 'angle' and len(path) == 3:
                self._draw_angle(path, transform, COLORS['angle'], 'roi_draft')

    def _draw_angle(self, points, transform, color, tag):
        a, vertex, b = [transform.to_canvas(point) for point in points]
        radius = min(25, math.dist(a, vertex)*.3, math.dist(b, vertex)*.3)
        if radius < 2:
            return
        start = math.degrees(math.atan2(vertex[1]-a[1], a[0]-vertex[0]))
        end = math.degrees(math.atan2(vertex[1]-b[1], b[0]-vertex[0]))
        extent = (end-start+180) % 360-180
        x, y = vertex
        self.app.canvas.create_arc(x-radius, y-radius, x+radius, y+radius, start=start,
                                   extent=extent, style='arc', outline=color, width=2, tags=tag)

    def _draw_path(self, path, transform, color, width, tag, closed):
        if not path:
            return
        points = [transform.to_canvas(point) for point in path]
        if closed:
            points += points[:1]
        if len(points) == 1:
            x, y = points[0]
            self.app.canvas.create_oval(x-2, y-2, x+2, y+2, outline=color, tags=tag)
        else:
            coordinates = [value for point in points for value in point]
            self.app.canvas.create_line(*coordinates, fill='#102028', width=width+2, tags=tag)
            self.app.canvas.create_line(*coordinates, fill=color, width=width, tags=tag)
        if tag == 'named_roi' and not closed:
            for x, y in points:
                # Curves can contain thousands of freehand vertices; show only angle markers.
                if len(points) == 3:
                    self.app.canvas.create_oval(x-3, y-3, x+3, y+3, fill=color, tags=tag)

    def _label(self, text, point, color, tag):
        canvas = self.app.canvas
        label = canvas.create_text(*point, text=text, anchor='sw', fill=color, font=FONTS['small'],
                                   width=max(100, canvas.winfo_width()-12), tags=tag)
        box = canvas.bbox(label)
        dx = max(6-box[0], min(0, canvas.winfo_width()-6-box[2]))
        dy = max(6-box[1], min(0, canvas.winfo_height()-6-box[3]))
        canvas.move(label, dx, dy)
        box = canvas.bbox(label)
        background = canvas.create_rectangle(box[0]-4, box[1]-3, box[2]+4, box[3]+3,
                                             fill='#17262e', outline='', tags=tag)
        canvas.tag_lower(background, label)

    def _file_context(self):
        self.sync()
        if self.source is None:
            messagebox.showwarning('Named ROIs', 'Open an image first.', parent=self.app.root)
            return False
        return True

    def save(self):
        if not self._file_context():
            return
        path = filedialog.asksaveasfilename(parent=self.app.root, title='Save named ROIs', defaultextension='.json',
            initialfile=f'{Path(self.app.img_path or "image").stem}.rois.json', filetypes=[('ROI JSON', '*.json')])
        if path:
            try:
                rg.save_rois(path, self.signature, self.records, self.app.img_path or '', self._scale)
                self.status.set('Saved ROIs to ' + str(path))
            except (ValueError, OSError) as exc:
                messagebox.showerror('Save ROIs', str(exc), parent=self.app.root)

    def load(self):
        if not self._file_context():
            return
        path = filedialog.askopenfilename(parent=self.app.root, title='Load named ROIs', filetypes=[('ROI JSON', '*.json')])
        if not path:
            return
        try:
            records = rg.load_rois(path, self.signature)
            if self.records and not messagebox.askyesno('Replace ROIs?',
                    'Replace ROIs for this image? You can Undo ROI edit afterwards.', parent=self.app.root):
                return
            self.cancel()
            self._replace(records)
            self.open_panel()
            self.status.set('Loaded ROIs. Measurements use the CURRENT applied scale; saved calibration is not applied.')
        except (ValueError, OSError, TypeError, KeyError) as exc:
            messagebox.showerror('Load ROIs', str(exc), parent=self.app.root)

    def export_csv(self):
        if not self._file_context():
            return
        if not self.records:
            messagebox.showwarning('ROI CSV', 'Create ROIs first.', parent=self.app.root)
            return
        path = filedialog.asksaveasfilename(parent=self.app.root, title='Export manual ROI measurements',
            defaultextension='.csv', initialfile=f'{Path(self.app.img_path or "image").stem}.rois.csv',
            filetypes=[('CSV', '*.csv')])
        if path:
            try:
                rg.write_csv(path, self.signature, self.records, self._scale, self.app.img_path or '')
                self.status.set('Saved ROI measurements to ' + str(path))
            except (ValueError, OSError) as exc:
                messagebox.showerror('ROI CSV', str(exc), parent=self.app.root)
