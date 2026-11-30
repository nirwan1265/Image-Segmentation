"""Live phenotype inspection, calibration, and CSV tables for all backends."""

from pathlib import Path
from types import SimpleNamespace
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np

from workspace_ui import FlowRow
import phenotype_measurements as pm
from batch_phenotypes import measure_image


class PhenotypePanel:
    def __init__(self, app):
        self.app = app
        self.rows = []
        self.summary = {}
        self.generation = 0
        self._seen_sr = None
        self._auto_running = False
        self._scheduled = None
        self._poll_id = None
        self._closed = False
        self._events = queue.Queue()
        self._jobs = {}
        self._job_id = 0
        self._selection = ()
        self._calibrations = {}
        self._folder_scale = None
        self._scale_path = None
        self.scale_var = tk.StringVar(value='')
        self.same_scale = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value='Segment an image to calculate its phenotypes.')
        self.scale_status = tk.StringVar(value='Pixels only. Draw a ruler line or enter px/mm for physical units.')
        self._build_traits()
        self._build_controls(app._measurement_controls)
        for name in ('ph_all', 'ph_none', 'ph_area', 'ph_len', 'ph_wid', 'ph_shape',
                     'ph_comp', 'ph_color', 'ph_hsv', 'ph_veg', 'ph_hsvvar'):
            getattr(app, name).trace_add('write', lambda *_: self.invalidate())
        app.root.bind('<Destroy>', self._on_destroy, add='+')

    def _on_destroy(self, event):
        if event.widget is self.app.root:
            self._closed = True
            for job in (self._scheduled, self._poll_id):
                if job is not None:
                    try:
                        self.app.root.after_cancel(job)
                    except tk.TclError:
                        pass

    def _build_traits(self):
        self.host = ttk.Frame(self.app.workspace.inspector_tabs, padding=8)
        self.app.workspace.inspector_tabs.add(self.host, text='Traits')
        ttk.Label(self.host, text='SELECTED REGION PHENOTYPES', style='Heading.TLabel',
                  wraplength=220).pack(anchor='w', pady=(4, 8))
        wrap = ttk.Frame(self.host)
        wrap.pack(fill='both', expand=True)
        self.traits = ttk.Treeview(wrap, columns=('value', 'unit'), show='tree headings', height=8)
        self.traits.heading('#0', text='Trait')
        self.traits.heading('value', text='Value')
        self.traits.heading('unit', text='Unit')
        self.traits.column('#0', width=140, minwidth=80)
        self.traits.column('value', width=90, minwidth=60, anchor='e')
        self.traits.column('unit', width=70, minwidth=50)
        scrollbar = ttk.Scrollbar(wrap, command=self.traits.yview)
        self.traits.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.traits.pack(fill='both', expand=True)
        horizontal = ttk.Scrollbar(self.host, orient='horizontal', command=self.traits.xview)
        self.traits.configure(xscrollcommand=horizontal.set)
        horizontal.pack(fill='x')
        ttk.Button(self.host, text='All-region table', command=self.show_table).pack(fill='x', pady=(8, 4))
        status = ttk.Label(self.host, textvariable=self.status, style='Muted.TLabel', wraplength=200)
        status.pack(fill='x', pady=4)
        status.bind('<Configure>', lambda e: status.configure(wraplength=max(80, e.width)))

    def _build_controls(self, parent):
        ttk.Separator(parent).pack(fill='x', pady=(10, 8))
        row = FlowRow(parent)
        self.scale_row = row
        row.pack(fill='x', pady=3)
        ttk.Label(row, text='Scale (px/mm)').pack(side='left')
        ttk.Entry(row, textvariable=self.scale_var, width=8).pack(side='left')
        ttk.Button(row, text='Apply', command=self.apply_calibration).pack(side='left')
        ttk.Checkbutton(parent, text='Use scale for this folder', variable=self.same_scale,
                        command=self._folder_toggle).pack(anchor='w')
        label = ttk.Label(parent, textvariable=self.scale_status, style='Muted.TLabel', wraplength=260)
        label.pack(fill='x', pady=(4, 8))
        label.bind('<Configure>', lambda e: label.configure(wraplength=max(100, e.width)))
        for text, command in (('Open phenotype table', self.show_table),
                              ('Export image phenotypes CSV', self.export_image),
                              ('Export cached folder phenotypes CSV', self.export_folder)):
            ttk.Button(parent, text=text, command=command).pack(fill='x', pady=3)

    def _folder_toggle(self):
        if not self.same_scale.get():
            self._folder_scale = None
            self.invalidate()

    def scale_for(self, path):
        key = str(path or '')
        if key in self._calibrations:
            return self._calibrations[key]
        if self._folder_scale and path:
            folder, scale = self._folder_scale
            try:
                Path(path).resolve().relative_to(Path(folder).resolve())
                return scale
            except ValueError:
                pass
        return None

    def apply_calibration(self):
        if self.app.sr is None and self.app.img is None:
            messagebox.showwarning('Calibration', 'Open an image first. Masks are not required.', parent=self.app.root)
            return False
        try:
            scale = pm.validate_scale(self.scale_var.get().strip())
        except ValueError as exc:
            messagebox.showerror('Calibration', str(exc), parent=self.app.root)
            return False
        key = str(self.app.img_path or '')
        if self.same_scale.get() and scale is not None:
            if not messagebox.askyesno('Shared scale', 'Apply this scale to this image folder?\n'
                'Only continue if all images have the same pixel scale, camera setup, and specimen plane. '
                'Resizing or perspective differences invalidate this assumption.', parent=self.app.root):
                return False
            folder = str(Path(key).parent)
            if self.app.batch_dir:
                try:
                    Path(key).resolve().relative_to(Path(self.app.batch_dir).resolve())
                    folder = self.app.batch_dir
                except ValueError:
                    pass
            self._folder_scale = (folder, scale)
        elif self.same_scale.get():
            self._folder_scale = None
        self._calibrations[key] = scale
        self.scale_status.set(f'Applied: {scale:g} px/mm. Verify the reference plane.' if scale else 'Pixels only. No physical scale applied.')
        self.invalidate()
        return True

    def observe_result(self):
        if self._seen_sr != id(self.app.sr) or str(self.app.img_path or '') != self._scale_path:
            self.invalidate()

    def invalidate(self):
        if self._closed:
            return
        self._seen_sr = id(self.app.sr)
        path = str(self.app.img_path or '')
        if path != self._scale_path:
            self._scale_path = path
            scale = self.scale_for(path)
            self.scale_var.set('' if scale is None else f'{scale:g}')
            self.scale_status.set('Pixels only.' if scale is None else f'Applied: {scale:g} px/mm.')
        self.generation += 1
        if hasattr(self.app, 'measurement_overlay'):
            self.app.measurement_overlay.invalidate()
        if hasattr(self.app, 'roi_tools'):
            self.app.roi_tools.sync()
        self.rows = []
        self.summary = {}
        self.status.set('Measuring regions...' if self.app.sr is not None else 'Segment an image to calculate its phenotypes.')
        if self._scheduled is not None:
            self.app.root.after_cancel(self._scheduled)
        self._scheduled = self.app.root.after(100, self._measure_current)

    @staticmethod
    def _snapshot(sr):
        # GUI edits replace segmentation arrays. Snapshot their records/list,
        # retaining read-only source arrays instead of copying an entire scan
        # once for every region. Revisions invalidate older background results.
        return SimpleNamespace(img_color=sr.img_color, source_name=getattr(sr, 'source_name', None), masks=[
            dict(record, meta=dict(record.get('meta') or {})) for record in sr.masks])

    @staticmethod
    def _records(sr, filename, flags, scale):
        return measure_image(sr, filename, flags, scale)

    def _launch(self, work, done):
        self._job_id += 1
        job_id = self._job_id
        self._jobs[job_id] = done
        def worker():
            try:
                self._events.put((job_id, work(), None))
            except Exception as exc:
                self._events.put((job_id, None, str(exc)))
        threading.Thread(target=worker, daemon=True).start()
        if self._poll_id is None:
            self._poll_id = self.app.root.after(60, self._poll)

    def _poll(self):
        self._poll_id = None
        if self._closed:
            return
        while True:
            try:
                job_id, result, error = self._events.get_nowait()
            except queue.Empty:
                break
            done = self._jobs.pop(job_id)
            done(result, error)
        if self._jobs and self._poll_id is None:
            self._poll_id = self.app.root.after(60, self._poll)

    def _measure_current(self):
        self._scheduled = None
        if self._auto_running:
            return
        sr = self.app.sr
        if sr is None or not sr.masks:
            self.rows, self.summary = [], {}
            self._render()
            return
        sr = self._snapshot(sr)
        generation = self.generation
        flags = self.app._phen_flags()
        filename = str(self.app.img_path or '')
        scale = self.scale_for(filename)
        self._auto_running = True
        def work():
            rows = self._records(sr, filename, flags, scale)
            valid = [row for row in rows if row.get('qc_flags') != 'measurement_error']
            summary = pm.summarize_rows(valid, [sr.masks[row['segment_idx']]['segmentation'] for row in valid])
            return rows, summary
        def done(payload, error):
            self._auto_running = False
            if generation != self.generation:
                self._measure_current()
                return
            if error:
                self.status.set('Measurements failed: ' + error)
                return
            rows, summary = payload
            self.rows = rows
            valid = [row for row in rows if row.get('qc_flags') != 'measurement_error']
            self.summary = summary
            self.status.set(f'{len(valid)} / {len(rows)} mask regions measured. Units: ' + ('mm / mm^2' if scale else 'pixels') + '.')
            self._render()
        self._launch(work, done)

    def selection_changed(self, indices):
        indices = tuple(indices)
        if indices != self._selection:
            self._selection = indices
            self._render_traits()
            if hasattr(self.app, 'measurement_overlay'):
                self.app.measurement_overlay.draw()

    @staticmethod
    def _format(value):
        if value is None or value == '':
            return '--'
        if isinstance(value, float):
            return f'{value:,.4g}'
        return str(value)

    @staticmethod
    def _unit(key):
        if key.endswith('_mm2'):
            return 'mm^2'
        if key.endswith('_mm'):
            return 'mm'
        if key.endswith('_px2'):
            return 'px^2'
        if key.endswith('_px'):
            return 'px'
        if key.endswith('_deg'):
            return 'degrees'
        if key.startswith(('mean_', 'std_', 'median_')) and key[-1:] in 'RGB':
            return '0-255'
        return ''

    def _render_traits(self):
        self.traits.delete(*self.traits.get_children())
        if len(self._selection) != 1:
            self.traits.insert('', 'end', text='Select one region', values=('See all-region table', ''))
            return
        row = next((row for row in self.rows if row.get('segment_idx') == self._selection[0]), None)
        if row is None:
            self.traits.insert('', 'end', text='Waiting for measurements', values=('', ''))
            return
        for key, value in row.items():
            if key in ('FileName', 'Segment', 'source_image', 'segment_idx'):
                continue
            self.traits.insert('', 'end', text=key.replace('_', ' '), values=(self._format(value), self._unit(key)))

    def show_selected(self):
        self.app.workspace.inspector_tabs.select(self.host)
        self.selection_changed(self.app.lb.curselection())

    def show_table(self):
        if getattr(self, 'window', None) is not None and self.window.winfo_exists():
            self.window.lift()
            return
        window = self.window = tk.Toplevel(self.app.root)
        window.title('Plant Segmenter | Phenotype table')
        window.geometry('1080x600')
        frame = ttk.Frame(window, padding=18)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='IMAGE-DERIVED PHENOTYPES', style='Heading.TLabel').pack(anchor='w')
        ttk.Label(frame, text='One row per mask, not automatically one biological organ. Review masks, overlap and QC.',
                  style='Muted.TLabel').pack(anchor='w', pady=(6, 10))
        self.table_document = ttk.Label(frame, text='', style='Heading.TLabel')
        self.table_document.pack(anchor='w', pady=(0, 6))
        ttk.Label(frame, textvariable=self.status).pack(anchor='w', pady=(0, 8))
        actions = FlowRow(frame)
        actions.pack(fill='x', pady=(0, 12))
        ttk.Button(actions, text='Recalculate', command=self.invalidate).pack(side='left')
        ttk.Button(actions, text='Export this image CSV', command=self.export_image).pack(side='left')
        ttk.Button(actions, text='Export cached folder CSV', command=self.export_folder).pack(side='left')
        columns = ('region', 'class_name', 'area_px2', 'length_major_px', 'width_minor_px',
                   'bbox_height_px', 'solidity', 'mean_G', 'qc_flags')
        wrap = ttk.Frame(frame)
        wrap.pack(fill='both', expand=True)
        self.table = ttk.Treeview(wrap, columns=columns, show='headings', selectmode='browse')
        titles = ('Region', 'Class', 'Area (px^2)', 'PCA length (px)', 'PCA breadth (px)',
                  'BBox height (px)', 'Solidity', 'Mean G', 'QC')
        for key, title in zip(columns, titles):
            self.table.heading(key, text=title)
            self.table.column(key, width=130 if key == 'qc_flags' else 105, minwidth=70)
        vertical = ttk.Scrollbar(wrap, command=self.table.yview)
        vertical.pack(side='right', fill='y')
        self.table.configure(yscrollcommand=vertical.set)
        self.table.pack(fill='both', expand=True)
        horizontal = ttk.Scrollbar(frame, orient='horizontal', command=self.table.xview)
        horizontal.pack(fill='x')
        self.table.configure(xscrollcommand=horizontal.set)
        self.table.bind('<<TreeviewSelect>>', self._table_select)
        ttk.Label(frame, text='Select a row to inspect every trait in the main window\'s Traits tab. '
                  'Physical-unit columns are included in CSV/Traits only after calibration.',
                  style='Muted.TLabel', wraplength=950).pack(anchor='w', pady=(10, 0))
        self._render()

    def _table_select(self, _event):
        selected = self.table.selection()
        if selected:
            index = int(selected[0])
            self.app.lb.selection_clear(0, 'end')
            self.app.lb.selection_set(index)
            row = next((row for row in self.rows if row.get('segment_idx') == index), {})
            if row.get('qc_flags') != 'measurement_error':
                self.app.on_select_mask()
            self.app.workspace.refresh_regions()
            self.show_selected()

    def _render(self):
        self._render_traits()
        if getattr(self, 'table', None) is None or not self.table.winfo_exists():
            return
        self.table_document.configure(text=Path(self.app.img_path).name if self.app.img_path else 'No image loaded')
        self.table.delete(*self.table.get_children())
        for row in self.rows:
            index = row['segment_idx']
            values = [index] + [row.get(key) for key in self.table['columns'][1:]]
            self.table.insert('', 'end', iid=str(index), values=[self._format(value) for value in values])

    def _export(self, tasks):
        path = filedialog.asksaveasfilename(parent=self.app.root, title='Export image-derived phenotypes',
                                          defaultextension='.csv', filetypes=[('CSV', '*.csv')])
        if not path:
            return
        flags = self.app._phen_flags()
        snapshot = [(sr if isinstance(sr, Path) else self._snapshot(sr), filename, self.scale_for(filename))
                    for sr, filename in tasks]
        self.app._show_busy('Measuring and exporting phenotypes...')
        def work():
            rows = []
            for sr, filename, scale in snapshot:
                try:
                    if isinstance(sr, Path):
                        sr = self.app._load_bundle_as_segresult(sr)
                    rows.extend(self._records(sr, filename, flags, scale))
                except Exception as exc:
                    rows.append(dict(source_image=filename, qc_flags='measurement_error', measurement_error=str(exc)))
            pm.write_rows(rows, path)
            return rows
        def done(rows, error):
            self.app._hide_busy()
            if error:
                messagebox.showerror('Phenotypes', error, parent=self.app.root)
            else:
                failed = sum(row.get('qc_flags') == 'measurement_error' for row in rows)
                messagebox.showinfo('Phenotypes exported', f'Saved {len(rows)} mask rows to:\n{path}\n'
                    f'Measurement errors: {failed}. Review QC before analysis.', parent=self.app.root)
        self._launch(work, done)

    def export_image(self):
        if self.app.sr is None or not self.app.sr.masks:
            messagebox.showwarning('Phenotypes', 'Segment an image or load masks first.', parent=self.app.root)
            return
        self._export([(self.app.sr, str(self.app.img_path or ''))])

    def export_folder(self):
        cache = dict(self.app._batch_mask_cache)
        if self.app.sr is not None and self.app.img_path:
            cache[self.app.img_path] = self.app.sr
        order = self.app.batch_images or list(cache)
        bundles = getattr(self.app, '_batch_bundle_paths', {}) or {}
        tasks = []
        for path in order:
            if path in cache and cache[path].masks:
                tasks.append((cache[path], path))
            elif path in bundles:
                tasks.append((Path(bundles[path]), path))
        if not tasks:
            messagebox.showwarning('Phenotypes', 'Run folder segmentation or load batch results first.', parent=self.app.root)
            return
        self._export(tasks)
