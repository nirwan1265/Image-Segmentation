"""YOLO controls and queued background work; never loads or mutates SAM2."""

from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image

from app_visuals import ToolTip
from image_processing import ensure_uint8_rgb
from workspace_ui import FlowRow
from compute_devices import resolve_device
from device_widgets import DeviceDropdown
import yolo_segmentation as backend


class YoloPanel:
    DEFAULTS = dict(confidence=.25, iou=.7, image_size=640, max_detections=100,
                    min_area=20, device='cpu', classes='', retina_masks=True, enhance=False)

    def __init__(self, app, result_factory):
        self.app = app
        self.result_factory = result_factory
        self.model = None
        self.loaded_path = None
        self.busy = False
        self._queue = queue.Queue()
        self._cancel = threading.Event()
        self.path = tk.StringVar(value='')
        self.directory = tk.StringVar(value=str(backend.DEFAULT_CACHE))
        self.preset = tk.StringVar(value=next(iter(backend.MODEL_CATALOG)))
        self.status = tk.StringVar(value='No YOLO model loaded')
        self.vars = {}
        for name, value in self.DEFAULTS.items():
            cls = tk.BooleanVar if isinstance(value, bool) else tk.IntVar if isinstance(value, int) else \
                tk.DoubleVar if isinstance(value, float) else tk.StringVar
            self.vars[name] = cls(value=value)
        self._buttons = []

    @staticmethod
    def _hint(parent, text='', variable=None):
        label = ttk.Label(parent, text=text, textvariable=variable,
                          style='Muted.TLabel', wraplength=240)
        label.pack(fill='x', pady=(3, 6))
        label.bind('<Configure>', lambda e: label.configure(wraplength=max(80, e.width)))
        return label

    def build_model_controls(self, parent):
        self.frame = ttk.Frame(parent)
        row = FlowRow(self.frame)
        row.pack(fill='x', pady=4)
        ttk.Label(row, text='Weights:').pack(side='left')
        ttk.Entry(row, textvariable=self.path, width=18).pack(side='left', fill='x', expand=True)
        button = ttk.Button(row, text='Browse', command=self._browse)
        button.pack(side='left')
        self._buttons.append(button)
        self._hint(self.frame, 'Load only trusted segmentation .pt checkpoints.')

        row = FlowRow(self.frame)
        row.pack(fill='x', pady=(10, 4))
        ttk.Label(row, text='Preset:').pack(side='left')
        ttk.Combobox(row, textvariable=self.preset, values=list(backend.MODEL_CATALOG),
                     state='readonly', width=18).pack(side='left')
        row = FlowRow(self.frame)
        row.pack(fill='x', pady=4)
        ttk.Label(row, text='Save in:').pack(side='left')
        ttk.Entry(row, textvariable=self.directory, width=18).pack(side='left', fill='x', expand=True)
        button = ttk.Button(row, text='Folder', command=self._browse_directory)
        button.pack(side='left')
        self._buttons.append(button)
        row = FlowRow(self.frame)
        row.pack(fill='x', pady=(6, 4))
        for label, command in (('Download', self.download), ('Load model', self.load), ('Classes', self.show_classes)):
            button = ttk.Button(row, text=label, command=command)
            button.pack(side='left', padx=(0, 4))
            self._buttons.append(button)
        self.progress = ttk.Progressbar(self.frame, mode='determinate', maximum=100)
        self.progress.pack(fill='x', pady=(6, 3))
        self.cancel_button = ttk.Button(self.frame, text='Cancel download', command=self._cancel.set,
                                        style='Secondary.TButton')
        self._hint(self.frame, variable=self.status)
        self._hint(self.frame, 'Downloads contact GitHub only when requested. '
                   'COCO presets are not trained for individual leaves or kernels.')

    def build_parameters(self, parent):
        self.parameters = ttk.LabelFrame(parent, text=' YOLO segmentation settings ', padding=10)
        for label, name, from_, to, step, tip in (
            ('Confidence', 'confidence', .01, 1., .01, 'Higher keeps fewer, more confident objects.'),
            ('NMS IoU', 'iou', .01, 1., .05, 'Overlap threshold for NMS-based models such as YOLO11. Not a mask quality score.'),
            ('Image size', 'image_size', 32, 4096, 32, 'Inference resolution, a multiple of 32. Larger may help small objects but uses more memory.'),
            ('Max objects', 'max_detections', 1, 1000, 10, 'Maximum detected instances per image.'),
            ('Min area (px)', 'min_area', 0, 10000000, 10, 'Discard predicted masks smaller than this original-image pixel area.'),
        ):
            row = FlowRow(self.parameters)
            row.pack(fill='x', pady=3)
            ttk.Label(row, text=label, width=13).pack(side='left')
            widget = ttk.Spinbox(row, textvariable=self.vars[name], from_=from_, to=to,
                                 increment=step, width=8)
            widget.pack(side='left')
            ToolTip(widget, tip)
        row = FlowRow(self.parameters)
        row.pack(fill='x', pady=3)
        ttk.Label(row, text='Device', width=13).pack(side='left')
        self.device_widget=DeviceDropdown(row,self.vars['device'],width=29)
        self.device_widget.pack(side='left')
        row = FlowRow(self.parameters)
        row.pack(fill='x', pady=3)
        ttk.Label(row, text='Class IDs', width=13).pack(side='left')
        entry = ttk.Entry(row, textvariable=self.vars['classes'], width=12)
        entry.pack(side='left')
        ToolTip(entry, 'Leave blank for all classes. Otherwise use IDs such as 0,2. See Classes after loading.')
        ttk.Checkbutton(self.parameters, text='High-resolution masks',
                        variable=self.vars['retina_masks']).pack(anchor='w', pady=4)
        enhancement = ttk.Checkbutton(self.parameters, text='Use image adjustments', variable=self.vars['enhance'])
        enhancement.pack(anchor='w', pady=4)
        ToolTip(enhancement, 'Apply the Adjust panel settings to the YOLO input. Off by default.')
        self._hint(self.parameters, 'YOLO settings are separate from SAM2 and custom-model cleanup.')

    def settings(self):
        return dict(path=self.path.get(), directory=self.directory.get(), preset=self.preset.get(),
                    **{name: variable.get() for name, variable in self.vars.items()})

    def apply_settings(self, settings):
        # Restoring settings does not download or execute a checkpoint.
        for key, variable in dict(path=self.path, directory=self.directory, preset=self.preset, **self.vars).items():
            if key in settings:
                variable.set(settings[key])

    def options(self):
        values = {name: var.get() for name, var in self.vars.items()}
        values['classes'] = backend.parse_classes(values['classes'])
        values['device'] = resolve_device(values['device'])
        return backend.YoloOptions(**values).validate()

    def _browse(self):
        file = filedialog.askopenfilename(parent=self.app.root, title='Select trusted YOLO segmentation weights',
                                         filetypes=[('PyTorch checkpoint', '*.pt')])
        if file:
            self.path.set(file)

    def _browse_directory(self):
        directory = filedialog.askdirectory(parent=self.app.root, title='YOLO download folder')
        if directory:
            self.directory.set(directory)

    def _begin(self, work, done, label, downloading=False, failed=None):
        if self.busy:
            self.app.set_status('YOLO is already working. Wait for it to finish.', 'warning')
            return False
        self.busy = True
        self._cancel.clear()
        self._done, self._failed = done, failed
        self.status.set(label)
        for button in self._buttons:
            button.configure(state='disabled')
        self.progress.configure(mode='indeterminate' if not downloading else 'determinate', value=0)
        if downloading:
            self.cancel_button.pack(fill='x')
        else:
            self.progress.start(15)

        def worker():
            try:
                self._queue.put(('done', work()))
            except Exception as exc:
                # Capture the message now; Python clears exception variables after except.
                self._queue.put(('error', str(exc)))
        threading.Thread(target=worker, daemon=True).start()
        self.app.root.after(60, self._poll)
        return True

    def _poll(self):
        while True:
            try:
                kind, payload = self._queue.get_nowait()
            except queue.Empty:
                break
            if kind == 'progress':
                count, total = payload
                percent = count / total * 100 if total else 0
                self.progress.configure(value=percent)
                self.status.set(f'Downloading: {count / 1048576:.1f} MiB' +
                                (f' / {total / 1048576:.1f} MiB' if total else ''))
                continue
            self.busy = False
            self.progress.stop()
            self.cancel_button.pack_forget()
            for button in self._buttons:
                button.configure(state='normal')
            if kind == 'done':
                self.progress.configure(mode='determinate', value=100)
                self._done(payload)
            else:
                self.progress.configure(mode='determinate', value=0)
                self.status.set(payload)
                if self._failed:
                    self._failed(payload)
                elif 'cancelled' not in payload.lower():
                    messagebox.showerror('YOLO', payload, parent=self.app.root)
            return
        if self.busy:
            self.app.root.after(60, self._poll)

    def download(self):
        preset, folder = self.preset.get(), self.directory.get().strip()
        if not folder:
            messagebox.showwarning('YOLO', 'Choose a download folder first.', parent=self.app.root)
            return

        def work():
            return backend.download_model(preset, folder,
                progress=lambda done, total: self._queue.put(('progress', (done, total))),
                cancelled=self._cancel)

        def done(path):
            self.path.set(str(path))
            self.status.set(f'Downloaded {path.name}. Click Load model to use it.')
        self._begin(work, done, 'Connecting to official model download...', downloading=True)

    def load(self):
        path = self.path.get().strip()

        def done(model):
            self.model = model
            self.loaded_path = str(Path(path).expanduser().resolve())
            self.status.set(f'Loaded {Path(path).name} / {len(model.names)} classes')
            self.app._refresh_weights_badge()
        self._begin(lambda: backend.load_local_model(path), done, 'Loading YOLO segmentation checkpoint...')

    def show_classes(self):
        if self.model is None:
            messagebox.showinfo('YOLO classes', 'Load a YOLO segmentation model first.', parent=self.app.root)
            return
        window = tk.Toplevel(self.app.root)
        window.title('Classes in the loaded YOLO model')
        window.geometry('420x480')
        text = tk.Text(window, wrap='word', bg=self.app.colors['bg_pale'],
                       fg=self.app.colors['text_light'], padx=14, pady=14, bd=0)
        scrollbar = ttk.Scrollbar(window, command=text.yview)
        text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        text.pack(fill='both', expand=True)
        names = self.model.names
        pairs = names.items() if isinstance(names, dict) else enumerate(names)
        text.insert('end', '\n'.join(f'{key:>3}   {name}' for key, name in pairs))
        text.configure(state='disabled')

    def ready(self):
        if self.busy:
            messagebox.showwarning('YOLO', 'Wait for the active YOLO operation to finish.', parent=self.app.root)
            return False
        if self.model is None:
            messagebox.showwarning('YOLO', 'Load a YOLO segmentation model in Setup first. '
                                   'SAM2 is not required.', parent=self.app.root)
            return False
        if str(Path(self.path.get()).expanduser().resolve()) != self.loaded_path:
            messagebox.showwarning('YOLO', 'The weights path changed. Click Load model before predicting.', parent=self.app.root)
            return False
        return True

    def _make_input(self, rgb, options):
        return self.app._apply_enhance_pipeline(rgb.copy()) if options.enhance else rgb.copy()

    def _publish(self, masks, rgb, inference_rgb, path, rotated):
        result = self.result_factory(masks=masks, img_color=rgb, img_seg=inference_rgb,
                                     rotate_applied=rotated, source_name=getattr(self.app.sr, 'source_name', None))
        if path:
            self.app._batch_mask_cache[path] = result
        self.app.sr = result
        if hasattr(self.app, 'text_labels'):
            self.app.text_labels.segment_completed(result)
        self.app._picks.clear()
        self.app._rebuild_mask_list()
        self.app.show_image(self.app._overlay_all_masks_colored(rgb) if masks else rgb)

    def segment(self):
        if not self.ready():
            return
        try:
            options = self.options()
            rgb = self.app.img.copy()
            source = self._make_input(rgb, options)
        except Exception as exc:
            messagebox.showerror('YOLO settings', str(exc), parent=self.app.root)
            return
        path, rotated = self.app.img_path, self.app.chk_rotate.get()
        model, name = self.model, Path(self.loaded_path).name
        self.app._show_busy('Running YOLO segmentation...')

        def done(masks):
            self.app._hide_busy()
            self._publish(masks, rgb, source, path, rotated)
            self.status.set(f'{len(masks)} instance(s) found with {name}')
            self.app.set_status(self.status.get(), 'success')

        def failed(error):
            self.app._hide_busy()
            self.app.set_status('YOLO segmentation failed', 'error')
            messagebox.showerror('YOLO segmentation', error, parent=self.app.root)
        self._begin(lambda: backend.predict_instances(model, source, options, name), done,
                    'Segmenting image...', failed=failed)

    def segment_batch(self, on_finished=None):
        if not self.ready():
            return False
        try:
            options = self.options()
            angle = float(self.app.rot_angle.get()) if self.app.chk_rotate.get() else 0.
        except Exception as exc:
            messagebox.showerror('YOLO settings', str(exc), parent=self.app.root)
            return False
        paths = list(self.app.batch_images)
        if not messagebox.askyesno('YOLO folder segmentation',
            f'Run YOLO on {len(paths)} images?\n' +
            ('Each image will be saved automatically to its own folder.' if on_finished else
             'Results will be cached; use Export > Batch results to save them.'),
            parent=self.app.root):
            return False
        model, name = self.model, Path(self.loaded_path).name
        failures, counts = [], []
        selected_path = self.app.img_path
        rotated = bool(abs(angle) > 1e-6)
        self.app._show_busy(f'YOLO folder: 0 / {len(paths)}')

        def next_image(index):
            if index >= len(paths):
                self.app._hide_busy()
                cached = self.app._batch_mask_cache.get(selected_path)
                if cached is not None:
                    self.app.sr = cached
                    self.app._picks.clear()
                    self.app._rebuild_mask_list()
                    self.app.show_image(self.app._overlay_all_masks_colored(cached.img_color)
                                        if cached.masks else cached.img_color)
                summary = f'YOLO: {len(counts)} / {len(paths)} images processed; {sum(counts)} instances.'
                self.status.set(summary)
                self.app.set_status(summary, 'warning' if failures else 'success')
                if on_finished is not None:
                    on_finished()
                    return
                messagebox.showinfo('YOLO batch finished', summary +
                    ('\n\nFailed images:\n' + '\n'.join(failures[:8]) +
                     '\nPrevious cached results for failed images were retained. '
                     'Review them before exporting; they are not new YOLO predictions.' if failures else '') +
                    '\n\nUse Export > Batch results to save.', parent=self.app.root)
                return
            path = paths[index]
            self.app.set_status(f'YOLO folder: {index + 1} / {len(paths)} / {Path(path).name}', 'processing')
            try:
                with Image.open(path) as file:
                    rgb = ensure_uint8_rgb(file)
                if abs(angle) > 1e-6:
                    rgb = self.app._rotate_any(rgb, angle)
                # GUI-dependent enhancement settings are read only on the Tk thread.
                source = self._make_input(rgb, options)
            except Exception as exc:
                failures.append(f'{Path(path).name}: {exc}')
                self.app.folder_exports.record_failure(path, exc)
                self.app.root.after_idle(lambda: next_image(index + 1))
                return

            def done(masks):
                self.app._batch_mask_cache[path] = self.result_factory(
                    masks=masks, img_color=rgb, img_seg=source, rotate_applied=rotated)
                self.app.folder_exports.record_result(path, self.app._batch_mask_cache[path])
                counts.append(len(masks))
                next_image(index + 1)

            def failed(error):
                failures.append(f'{Path(path).name}: {error}')
                self.app.folder_exports.record_failure(path, error)
                next_image(index + 1)
            self._begin(lambda: backend.predict_instances(model, source, options, name), done,
                        f'YOLO folder: {index + 1} / {len(paths)}', failed=failed)
        next_image(0)
        return True
