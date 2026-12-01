"""Optional reviewed OCR labels. Paddle runs only in an independent subprocess."""

import copy
import json
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import uuid

import numpy as np
from PIL import Image, ImageTk

from workspace_ui import FlowRow, ScrollRegion
from scale_tool import ImageCanvasTransform
import text_label_geometry as geometry


class TextLabels:
    def __init__(self, app):
        self.app = app
        executable = 'python.exe' if sys.platform == 'win32' else 'bin/python'
        self.python = tk.StringVar(value=str(Path(sys.prefix).parent/'plant-segmenter-ocr'/executable))
        self.cache = tk.StringVar(value=str(Path.home()/'.cache/plant-segmenter/ocr'))
        self.enabled = tk.BooleanVar(value=False)
        self.folder_enabled = tk.BooleanVar(value=False)
        self.visible = tk.BooleanVar(value=True)
        self.max_gap = tk.DoubleVar(value=10.)
        self.ambiguity = tk.DoubleVar(value=1.5)
        self.status = tk.StringVar(value='Optional: review text first; only nearby segments receive confirmed names.')
        self.entry = tk.StringVar(value='')
        self.states = {}; self.key = None; self._identity = None; self.state = None
        self.window = None; self.table = None; self._photo = None
        self.mode = False; self.start = self.end = None
        self._events = queue.Queue(); self._job = None; self._poll_id = None
        self._closed = threading.Event()
        self._folder_review = None
        self._build_controls()
        app.root.bind('<Escape>', lambda e: self.cancel_box(), add='+')
        app.root.bind('<Destroy>', self._destroy, add='+')

    def _build_controls(self):
        parent = self.app.workspace.setup
        first = parent.winfo_children()[0] if parent.winfo_children() else None
        frame = ttk.LabelFrame(parent, text='Text labels (optional)', padding=8)
        frame.pack(fill='x', padx=10, pady=8, **({'before': first} if first else {}))
        ttk.Checkbutton(frame, text='Image has text labels', variable=self.enabled, command=self.toggle).pack(anchor='w')
        ttk.Checkbutton(frame, text='Review text during Segment folder', variable=self.folder_enabled).pack(anchor='w')
        row = FlowRow(frame); row.pack(fill='x', pady=5)
        ttk.Button(row, text='1  Review text', command=self.open_review).pack(side='left')
        ttk.Button(row, text='Apply nearby names', command=self.apply_current).pack(side='left', padx=4)
        hint = ttk.Label(frame, textvariable=self.status, wraplength=270, style='Muted.TLabel')
        hint.pack(fill='x'); hint.bind('<Configure>', lambda e: hint.configure(wraplength=max(100, e.width)))

    def image(self):
        return self.app.img if self.app.img is not None else (self.app.sr.img_color if self.app.sr is not None else None)

    def sync(self):
        image = self.image()
        identity = (str(self.app.img_path or ''), id(image), image.shape if image is not None else None)
        if identity == self._identity:
            return
        self._identity = identity
        key = (identity[0], geometry.pixel_hash(image)) if image is not None else None
        if key == self.key and self.state is not None:
            return
        self.mode = False; self.start = self.end = None
        if image is None:
            self.key = None; self.state = None; self.enabled.set(False)
        else:
            self.key = key
            stored = getattr(self.app.sr, 'text_review', None) if self.app.sr else None
            if self.key not in self.states and isinstance(stored, dict) and stored.get('image_sha256') == self.key[1]:
                try:
                    labels = [geometry.validate_label(label, image.shape) for label in stored['labels']]
                    if len(labels) > 2000 or len({item['id'] for item in labels}) != len(labels): raise ValueError('Invalid saved review.')
                    self.states[self.key] = dict(labels=labels,
                        reviewed=stored.get('reviewed') is True and all(item.get('reviewed') is True for item in labels),
                        has_text=bool(stored.get('has_text')), image_sha256=self.key[1], shape=list(image.shape[:2]))
                except (ValueError, KeyError, TypeError): pass
            self.state = self.states.setdefault(self.key, dict(labels=[], reviewed=False, has_text=False,
                image_sha256=self.key[1], shape=list(image.shape[:2])))
            self.enabled.set(self.state['has_text'])
        self.entry.set('')
        if self.window is not None and self.window.winfo_exists():
            self.crop_view.configure(image=''); self._photo = None
        self._refresh()

    def toggle(self):
        desired = self.enabled.get()
        self.sync()
        if self.state is None:
            self.enabled.set(False); return
        self.enabled.set(desired); self.state['has_text'] = desired
        if self.enabled.get(): self.open_review()
        else:
            if self._job and self._job['kind'] == 'detect': self.cancel_job()
            self.cancel_box(); self.status.set('Text mode off. Normal segmentation is unchanged; existing saved names are kept.')
            self.app._render_preview()

    def open_review(self):
        self.sync()
        if self.state is None:
            messagebox.showwarning('Text labels', 'Open an image first.', parent=self.app.root); return
        self.enabled.set(True); self.state['has_text'] = True
        if self.window is not None and self.window.winfo_exists():
            self.window.deiconify(); self.window.lift(); self._refresh(); return
        window = self.window = tk.Toplevel(self.app.root)
        window.title('Review text labels | PP-OCRv6'); window.geometry('960x730'); window.minsize(720, 560)
        region = ScrollRegion(window, padding=14); region.pack(fill='both', expand=True)
        self.review_region = region
        body = region.content
        ttk.Label(body, text='REVIEW TEXT BEFORE SEGMENTING', style='Heading.TLabel').pack(anchor='w')
        ttk.Label(body, text='Nothing is approved by its score. Correct each label, exclude text-only regions, or ignore false detections.',
                  wraplength=860).pack(fill='x', pady=6)
        runtime = ttk.Frame(body); runtime.pack(fill='x', pady=4)
        ttk.Label(runtime, text='OCR Python').pack(side='left')
        ttk.Entry(runtime, textvariable=self.python).pack(side='left', fill='x', expand=True, padx=6)
        ttk.Button(runtime, text='Browse', command=self.browse_python).pack(side='left')
        buttons = FlowRow(body); buttons.pack(fill='x', pady=6)
        for text, command in (('Download OCR models', lambda: self.start_job('prepare')),
            ('Detect + read text', lambda: self.start_job('detect')), ('Cancel OCR', self.cancel_job),
            ('Draw missed label', self.begin_box), ('Save review', self.save_review), ('Load review', self.load_review)):
            ttk.Button(buttons, text=text, command=command).pack(side='left', padx=3)
        self.progress = ttk.Progressbar(body, mode='indeterminate')
        self.progress.pack(fill='x', pady=3)
        table_frame = ttk.Frame(body); table_frame.pack(fill='x')
        self.table = ttk.Treeview(table_frame, columns=('text', 'action', 'score', 'match'), show='headings', height=5, selectmode='extended')
        for column, title, width in (('text', 'Corrected text', 180), ('action', 'Review action', 150),
                                      ('score', 'OCR score', 80), ('match', 'Nearest segment', 280)):
            self.table.heading(column, text=title); self.table.column(column, width=width, minwidth=65)
        vertical = ttk.Scrollbar(table_frame, orient='vertical', command=self.table.yview)
        horizontal = ttk.Scrollbar(table_frame, orient='horizontal', command=self.table.xview)
        self.table.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.table.grid(row=0, column=0, sticky='nsew'); vertical.grid(row=0, column=1, sticky='ns')
        horizontal.grid(row=1, column=0, sticky='ew')
        table_frame.rowconfigure(0, weight=1); table_frame.columnconfigure(0, weight=1)
        self.table.bind('<<TreeviewSelect>>', self.select)
        editor = ttk.Frame(body); editor.pack(fill='x', pady=8)
        self.crop_view = ttk.Label(editor); self.crop_view.pack(side='right', padx=8)
        controls = ttk.Frame(editor); controls.pack(side='left', fill='x', expand=True)
        ttk.Label(controls, text='Selected text (edit spelling here)').pack(anchor='w')
        ttk.Entry(controls, textvariable=self.entry, width=35).pack(fill='x', pady=4)
        actions = FlowRow(controls); actions.pack(fill='x')
        for text, command in (('Use corrected name', lambda: self.review_selected('name')),
             ('Exclude text only', lambda: self.review_selected('exclude')),
             ('Ignore false detection', lambda: self.review_selected('ignore'))):
            ttk.Button(actions, text=text, command=command).pack(side='left', padx=2)
        ttk.Button(controls, text='Ignore all remaining unreviewed detections', command=self.ignore_remaining).pack(anchor='w', pady=5)
        extra = FlowRow(controls); extra.pack(fill='x')
        ttk.Button(extra, text='Merge selected text pieces', command=self.merge_selected).pack(side='left')
        ttk.Button(extra, text='Confirm selected text / mask pair', command=self.manual_match).pack(side='left', padx=4)
        settings = FlowRow(body); settings.pack(fill='x', pady=5)
        ttk.Label(settings, text='Max nearby gap (% image diagonal)').pack(side='left')
        ttk.Spinbox(settings, textvariable=self.max_gap, from_=1, to=50, width=5).pack(side='left')
        ttk.Label(settings, text='Ambiguity margin (%)').pack(side='left', padx=6)
        ttk.Spinbox(settings, textvariable=self.ambiguity, from_=0, to=20, increment=.5, width=5).pack(side='left')
        ttk.Checkbutton(settings, text='Show text boxes', variable=self.visible, command=self.app._render_preview).pack(side='left', padx=6)
        bottom = FlowRow(body); bottom.pack(fill='x', pady=6)
        for text, command in (('2  Confirm text list', self.confirm), ('3  Segment with reviewed labels', self.confirm_and_segment),
                              ('Reapply nearest names', self.apply_current), ('Clear assigned names', self.clear_names)):
            button = ttk.Button(bottom, text=text, command=command)
            button.pack(side='left', padx=3)
            if command == self.confirm_and_segment: self.segment_button = button
        self.folder_actions = ttk.LabelFrame(window, text='Folder review: save only after your approval', padding=6)
        actions = FlowRow(self.folder_actions); actions.pack(fill='x')
        for text, command in (('Save reviewed image & next', self.finish_folder_review),
                              ('Use default names & next', lambda: self.finish_folder_review(defaults=True)),
                              ('Stop folder; leave this pending', self.stop_folder_review)):
            ttk.Button(actions, text=text, command=command).pack(side='left', padx=3)
        ttk.Label(body, textvariable=self.status, wraplength=860).pack(fill='x', pady=4)
        ttk.Label(body, text='Nearby naming is one-to-one and distance-limited. Ties/conflicts stay default. '
            'Text-only masks are removed; real leaf masks are not cut or filled. After editing mask geometry, reapply names.',
            wraplength=860, style='Muted.TLabel').pack(fill='x')
        for widget in body.winfo_children():
            if isinstance(widget, ttk.Label):
                widget.bind('<Configure>', lambda event: event.widget.configure(wraplength=max(100, event.width)))
        window.protocol('WM_DELETE_WINDOW', window.withdraw)
        self._refresh()

    def begin_folder_review(self, on_save, on_stop):
        """Called on Tk's thread with the pending image/masks already displayed."""
        self.sync()
        self._folder_review = dict(key=self.key, sr=self.app.sr, on_save=on_save, on_stop=on_stop)
        self.open_review()
        self.folder_actions.pack(side='bottom', fill='x', padx=14, pady=8, before=self.review_region)
        self.segment_button.configure(text='3  Apply reviewed names')
        self.window.title('Folder text review | '+Path(self.app.img_path).name)
        self.status.set('Folder paused: review/correct labels, apply nearby names, then Save reviewed image & next. '
                        'Nothing from this image has been saved yet.')
        if self._job is None and not self.state['labels'] and not self.state['reviewed']:
            self.start_job('detect')

    def end_folder_review(self):
        self._folder_review = None
        self.cancel_box()
        if self.window is not None and self.window.winfo_exists():
            self.folder_actions.pack_forget()
            self.segment_button.configure(text='3  Segment with reviewed labels')
            self.window.title('Review text labels | PP-OCRv6')
            self.window.withdraw()

    def stop_folder_review(self):
        if self._folder_review:
            self._folder_review['on_stop']()

    def finish_folder_review(self, defaults=False):
        context = self._folder_review
        if context is None or not self._editable(): return
        if self.key != context['key'] or self.app.sr is not context['sr']:
            messagebox.showwarning('Pending folder image', 'Return to the pending image using Resume text review '
                'in the folder progress window before saving.', parent=self.window); return
        if defaults:
            if not messagebox.askyesno('Use default names?', 'Save this image without text-based names? '
                'Its segments keep their default names; no OCR suggestion is accepted.', parent=self.window): return
            for label in self.state['labels']: label.update(mode='ignore', reviewed=True)
            self.state.update(reviewed=True, has_text=False)
            self.state.pop('match_signature', None)
        elif not self.confirm(): return
        try:
            if defaults or self.state.get('match_signature') != self._match_signature(context['sr']):
                self._match(context['sr'], remove_text=True)
            self.state['folder_approval'] = 'defaults_confirmed' if defaults else 'reviewed'
            context['sr'].text_review = copy.deepcopy(self.state)
            self.app._rebuild_mask_list(); self.app._render_preview()
            context['on_save'](context['sr'])
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror('Folder text review', str(exc), parent=self.window)

    def _match_signature(self, sr):
        from batch_resume import digest
        from export_names import text_label_payload
        return digest(dict(labels=self.state['labels'], masks=[dict(sha=geometry.mask_hash(m['segmentation']),
                           label=text_label_payload(m)) for m in sr.masks],
                           gap=float(self.max_gap.get()), ambiguity=float(self.ambiguity.get())))

    def browse_python(self):
        path = filedialog.askopenfilename(title='Select Python in plant-segmenter-ocr (not the main app Python)', parent=self.window)
        if path: self.python.set(path)

    def _editable(self):
        if self._job is not None:
            messagebox.showwarning('OCR busy', 'Wait for OCR to finish or cancel it first.', parent=self.app.root); return False
        self.sync()
        return self.state is not None

    def _changed(self):
        self.state['reviewed'] = False; self.state.pop('matches', None)
        self.state.pop('match_signature', None)
        self.status.set('Text review changed. Confirm the list before segmentation/naming.')
        self._refresh(); self.app._render_preview()

    def selected(self):
        selection = self.table.selection() if self.table is not None else ()
        return next((label for label in self.state['labels'] if label['id'] in selection), None) if self.state else None

    def select(self, _event=None):
        label = self.selected()
        if label is None: return
        self.entry.set(label.get('text', ''))
        points = np.asarray(label['polygon']); left, top = points.min(axis=0); right, bottom = points.max(axis=0)
        crop = Image.fromarray(self.image()).crop((int(left), int(top), int(right)+1, int(bottom)+1))
        if crop.height > crop.width: crop = crop.rotate(90, expand=True)
        crop.thumbnail((240, 110)); self._photo = ImageTk.PhotoImage(crop, master=self.window)
        self.crop_view.configure(image=self._photo)
        self.app._render_preview()

    def review_selected(self, mode):
        if not self._editable(): return
        if len(self.table.selection()) != 1:
            messagebox.showwarning('Select one text', 'Select one text row to edit, or merge several pieces first.', parent=self.window); return
        label = self.selected()
        if label is None: return
        try:
            text = geometry.clean_text(self.entry.get()) if mode == 'name' else self.entry.get().strip()
            label.update(text=text, mode=mode, reviewed=True)
            geometry.validate_label(label, self.image().shape)
        except ValueError as exc:
            messagebox.showerror('Text label', str(exc), parent=self.window); return
        self._changed()

    def merge_selected(self):
        if not self._editable(): return
        selection = set(self.table.selection())
        labels = [label for label in self.state['labels'] if label['id'] in selection]
        if len(labels) < 2: return
        points = np.concatenate([label['polygon'] for label in labels]); left, top = points.min(axis=0); right, bottom = points.max(axis=0)
        merged = dict(id=uuid.uuid4().hex, text=' '.join(label.get('text', '') for label in labels),
            raw_text=' '.join(label.get('raw_text', '') for label in labels), score=None, model='manual merge of PP-OCRv6 pieces',
            reviewed=False, mode='ignore', polygon=[[left, top], [right, top], [right, bottom], [left, bottom]])
        self.state['labels'] = [label for label in self.state['labels'] if label['id'] not in selection]+[merged]
        self._changed(); self.table.selection_set(merged['id']); self.select()

    def manual_match(self):
        if not self._editable() or not self.state['reviewed'] or self.app.sr is None: return
        label = self.selected(); indices = list(self.app.lb.curselection())
        if label is None or len(self.table.selection()) != 1 or label.get('mode') != 'name' or len(indices) != 1:
            messagebox.showwarning('Select a pair', 'Select one confirmed text row and one mask in the main Regions list.', parent=self.window); return
        try:
            sr = self.app.sr
            if geometry.pixel_hash(sr.img_color) != self.key[1]: raise ValueError('Review and masks use different image coordinates.')
            index = indices[0]
            proposal = geometry.propose_matches([sr.masks[index]], [label], sr.img_color.shape,
                float(self.max_gap.get())/100., 0)[0]
            if proposal['status'] != 'Matched': raise ValueError('The selected mask overlaps the text or is outside the nearby distance limit.')
            from export_names import text_label_payload
            matches = copy.deepcopy(self.state.get('matches', []))
            # Editing/deleting/reordering masks must not revive an old index-based assignment.
            for item in matches:
                previous = item.get('mask_index')
                payload = text_label_payload(sr.masks[previous]) if type(previous) is int and 0 <= previous < len(sr.masks) else None
                if payload is None or payload.get('label_id') != item['label_id']:
                    item.update(mask_index=None, status='Needs rematching')
            for item in matches:
                if item.get('mask_index') == index: item.update(mask_index=None, status='Replaced by a reviewed pair')
            matches = [item for item in matches if item['label_id'] != label['id']]
            matches.append(dict(proposal, mask_index=index, association='manual_confirmed'))
            self.app._push_undo('Confirm reviewed text/mask pair')
            geometry.apply_matches(sr.masks, self.state['labels'], matches, self.key[1])
            self.state['matches'] = matches
            self.state['match_signature'] = self._match_signature(sr)
            sr.text_review = copy.deepcopy(self.state)
            self.status.set('Selected nearby pair confirmed. Other unmatched segments keep default names.')
            self._refresh(); self.app._rebuild_mask_list(); self.app._render_preview()
        except (ValueError, tk.TclError) as exc: messagebox.showerror('Reviewed pair', str(exc), parent=self.window)

    def ignore_remaining(self):
        if not self._editable(): return
        for label in self.state['labels']:
            if not label.get('reviewed'): label.update(mode='ignore', reviewed=True)
        self._changed()

    def confirm(self):
        if not self._editable(): return False
        if any(not label.get('reviewed') for label in self.state['labels']):
            messagebox.showwarning('Review required', 'Review every detection or explicitly ignore the remaining detections.', parent=self.window); return False
        try:
            for label in self.state['labels']: geometry.validate_label(label, self.image().shape)
        except ValueError as exc:
            messagebox.showerror('Text labels', str(exc), parent=self.window); return False
        self.state['reviewed'] = True
        self.status.set('Text list confirmed. Segment, or reapply nearby names to existing masks. Unmatched masks keep defaults.')
        self._refresh(); return True

    def confirm_and_segment(self):
        if self.confirm():
            if self._folder_review:
                self.apply_current()
            else:
                self.window.withdraw(); self.app.segment()

    def before_segment(self):
        self.sync()
        if not self.enabled.get(): return True
        if self._job is not None or not self.state['reviewed']:
            self.open_review()
            messagebox.showwarning('Review text first', 'Review/correct the text and confirm the list before segmenting. '
                'Or turn off Image has text labels for normal segmentation.', parent=self.window)
            return False
        return True

    def _match(self, sr, remove_text=False):
        if not self.state or not self.state['reviewed'] or geometry.pixel_hash(sr.img_color) != self.state['image_sha256']:
            raise ValueError('Text review belongs to a different image/rotation/crop. Review this image first.')
        removed = geometry.text_only_indices(sr.masks, self.state['labels'], sr.img_color.shape) if remove_text else []
        kept = [mask for i, mask in enumerate(sr.masks) if i not in removed]
        matches = geometry.propose_matches(kept, self.state['labels'], sr.img_color.shape,
            float(self.max_gap.get())/100., float(self.ambiguity.get())/100.)
        geometry.apply_matches(kept, self.state['labels'], matches, self.state['image_sha256'])
        sr.masks[:] = kept
        self.state['matches'] = matches
        self.state['match_signature'] = self._match_signature(sr)
        sr.text_review = copy.deepcopy(self.state)
        count = sum(match['status'] == 'Matched' for match in matches)
        self.status.set(f'{count} nearby segment(s) named; {len(matches)-count} unmatched/ambiguous; '
                        f'{len(removed)} text-only proposal(s) removed. Other names stay default.')
        self._refresh()

    def segment_completed(self, sr):
        self.sync()
        if not self.enabled.get(): return
        try: self._match(sr, remove_text=True)
        except (ValueError, tk.TclError) as exc:
            self.status.set('Names not applied: '+str(exc))

    def apply_current(self):
        if not self.before_segment() or not self.enabled.get(): return
        if self.app.sr is None: return
        try:
            self.app._push_undo('Apply reviewed text names')
            self._match(self.app.sr, remove_text=bool(self._folder_review))
            self.app._rebuild_mask_list(); self.app._render_preview()
        except ValueError as exc: messagebox.showerror('Nearby names', str(exc), parent=self.app.root)

    def clear_names(self):
        if self.app.sr is None: return
        self.app._push_undo('Clear reviewed names')
        for record in self.app.sr.masks:
            (record.get('meta') or {}).pop('text_label', None)
        if self.state:
            self.state.pop('matches', None)
            self.state.pop('match_signature', None)
            self.app.sr.text_review = copy.deepcopy(self.state)
        self._refresh()
        self.app._rebuild_mask_list(); self.app._render_preview()
        self.status.set('Assigned text names cleared. Masks and reviewed text boxes are unchanged.')

    def _refresh(self):
        if self.table is None or not self.table.winfo_exists(): return
        selected = self.table.selection(); self.table.delete(*self.table.get_children())
        if self.state:
            matches = {item['label_id']: item for item in self.state.get('matches', [])}
            for label in self.state['labels']:
                match = matches.get(label['id'], {})
                action = {'name': 'Use name', 'exclude': 'Exclude text only', 'ignore': 'Ignore'}.get(label['mode'], '')
                if not label.get('reviewed'): action = 'Needs review'
                score = label.get('score'); location = match.get('status', '')
                if match.get('mask_index') is not None: location += f' -> Region {match["mask_index"]:03d}'
                self.table.insert('', 'end', iid=label['id'], values=(label.get('text', ''), action,
                    f'{score:.3f}' if isinstance(score, (int, float)) else '-', location))
        if selected: self.table.selection_set([item for item in selected if self.table.exists(item)])

    def start_job(self, kind):
        if not self._editable(): return
        python = Path(self.python.get()).expanduser()
        if not python.is_file():
            messagebox.showerror('Independent OCR environment', 'Create the separate environment once:\n'
                'conda env create -f environment-ocr.yml\nThen choose its Python here. Do not install Paddle into the SAM2/YOLO environment.', parent=self.window); return
        if python.resolve() == Path(sys.executable).resolve():
            messagebox.showerror('OCR isolation', 'Choose the independent OCR environment Python, not the app Python.', parent=self.window); return
        if kind == 'prepare' and not messagebox.askyesno('Download OCR models',
            'Download the official PP-OCRv6 detector/recognizer and text-line orientation model to the OCR cache?', parent=self.window): return
        if kind == 'detect' and self.state['labels'] and not messagebox.askyesno('Replace text list',
            'Replace this image\'s text review with new unreviewed detections? Existing assigned mask names are not changed until reapplying.', parent=self.window): return
        temporary = tempfile.TemporaryDirectory(prefix='plant-segmenter-ocr-')
        root = Path(temporary.name); output = root/'result.json'
        command = [str(python), '-u', str(Path(__file__).with_name('text_ocr_worker.py')),
                   '--cache', str(Path(self.cache.get()).expanduser()), '--output', str(output)]
        if kind == 'prepare': command.append('--download-models')
        else:
            Image.fromarray(self.image()).save(root/'image.png'); command += ['--image', str(root/'image.png')]
        try: process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        except Exception as exc:
            temporary.cleanup(); messagebox.showerror('OCR worker', str(exc), parent=self.window); return
        token = self.key; events = self._events; closed = self._closed
        self._job = dict(process=process, kind=kind)
        if self.window is not None and self.window.winfo_exists(): self.progress.start(15)
        self.status.set('Downloading/preparing OCR models...' if kind == 'prepare' else 'Detecting and reading text in the independent OCR worker...')
        def reader():
            tail = []
            try:
                for line in iter(process.stdout.readline, b''):
                    tail.append(line.decode(errors='replace').strip()); tail = tail[-8:]
                process.wait()
                data = json.loads(output.read_text()) if output.exists() else dict(error='\n'.join(tail)[-1800:])
                if process.returncode and not data.get('error'): data['error'] = 'OCR worker failed. '+str(process.returncode)
            except Exception as exc:
                if process.poll() is None:
                    process.terminate()
                    try: process.wait(timeout=3)
                    except subprocess.TimeoutExpired: process.kill(); process.wait()
                data = dict(error=str(exc))
            finally:
                process.stdout.close()
                try: temporary.cleanup()
                except OSError: pass
            if not closed.is_set(): events.put((kind, token, data))
        threading.Thread(target=reader, daemon=True).start()
        self._poll_id = self.app.root.after(60, self._poll)

    def _poll(self):
        self._poll_id = None
        if self._closed.is_set(): return
        try: kind, token, data = self._events.get_nowait()
        except queue.Empty:
            if self._job is not None: self._poll_id = self.app.root.after(60, self._poll)
            return
        cancelled = bool(self._job and self._job.get('cancelled'))
        self._job = None; self.sync()
        if self.window is not None and self.window.winfo_exists(): self.progress.stop()
        if cancelled:
            self.status.set('OCR cancelled. Existing review was kept.'); return
        if data.get('error'):
            self.status.set('OCR failed: '+data['error'])
            messagebox.showerror('OCR worker', data['error'], parent=self.app.root); return
        if kind == 'prepare': self.status.set('OCR models ready. Detect text, then review every label.'); return
        if self.key != token or not self.enabled.get():
            self.status.set('Image changed / text mode off: old OCR result ignored.'); return
        try:
            if (data.get('height'), data.get('width')) != self.image().shape[:2]:
                raise ValueError('OCR results use different image dimensions.')
            labels = [geometry.validate_label(label, self.image().shape) for label in data['labels']]
            if len(labels) > 2000 or len({label['id'] for label in labels}) != len(labels): raise ValueError('Invalid OCR labels.')
            for label in labels: label['reviewed'] = False
            self.state.pop('matches', None)
            self.state.update(labels=labels, reviewed=False)
            self.status.set(f'{len(labels)} text candidate(s). Review each; nothing is approved automatically.')
            self._refresh(); self.app._render_preview()
        except (ValueError, KeyError, TypeError) as exc:
            messagebox.showerror('OCR results', str(exc), parent=self.app.root)

    def cancel_job(self):
        if self._job:
            self._job['cancelled'] = True
            if self._job['process'].poll() is None: self._job['process'].terminate()
            self.status.set('OCR cancelled; waiting for worker shutdown.')

    def transform(self):
        if self.image() is None or not self.app._tk_img_id: return None
        if self.app._img_for_preview is None or self.app._img_for_preview.shape[:2] != self.image().shape[:2]: return None
        box = self.app.canvas.bbox(self.app._tk_img_id)
        if not box: return None
        left, top, right, bottom = box; h, w = self.image().shape[:2]
        return ImageCanvasTransform(w, h, left, top, right-left, bottom-top)

    def begin_box(self):
        if not self._editable(): return
        self.app.scale_tool.cancel(); self.app.roi_tools.cancel()
        self.app._crop_mode.set(False); self.app._clear_crop_overlay(); self.app._update_crop_buttons()
        self.app._edit_mode.set('none'); self.app._pick_mode.set(False)
        self.app._color_pick_active = False
        self.mode = True; self.start = self.end = None
        self.app.workspace.pages.select(self.app.workspace.segment_page)
        self.app.show_image(self.image()); self.app._bind_canvas_events()
        self.status.set('Drag a box around one missed text label on the image. Esc cancels.')
        if self.window is not None: self.window.withdraw()

    def bind_canvas(self):
        self.app.canvas.configure(cursor='tcross')
        self.app.canvas.bind('<ButtonPress-1>', self.press)
        self.app.canvas.bind('<B1-Motion>', self.motion)
        self.app.canvas.bind('<ButtonRelease-1>', self.release)

    def press(self, event):
        transform = self.transform(); self.start = transform.to_image(event.x, event.y) if transform else None
        self.end = self.start

    def motion(self, event):
        transform = self.transform()
        if transform and self.start:
            self.end = transform.to_image(event.x, event.y) or self.end
            self.app._render_preview()

    def release(self, event):
        self.motion(event)
        if self.start and self.end:
            x0, y0 = self.start; x1, y1 = self.end; h, w = self.image().shape[:2]
            left, right = sorted((min(w-1, x0), min(w-1, x1))); top, bottom = sorted((min(h-1, y0), min(h-1, y1)))
            if right-left >= 2 and bottom-top >= 2:
                label = dict(id=uuid.uuid4().hex, text='', raw_text='', score=None, model='manual',
                    mode='ignore', reviewed=False, polygon=[[left, top], [right, top], [right, bottom], [left, bottom]])
                self.state['labels'].append(label); self._changed()
        self.cancel_box(); self.open_review()
        if self.state['labels']: self.table.selection_set(self.state['labels'][-1]['id']); self.select()

    def cancel_box(self):
        if not self.mode: return
        self.mode = False; self.start = self.end = None
        self.app._bind_canvas_events(); self.app._render_preview()

    def draw(self):
        self.app.canvas.delete('text-labels')
        if not self.enabled.get() or not self.visible.get() or not self.state: return
        transform = self.transform()
        if not transform: return
        selected = self.table.selection() if self.table is not None and self.table.winfo_exists() else ()
        for i, label in enumerate(self.state['labels'], 1):
            points = [coordinate for point in label['polygon'] for coordinate in transform.to_canvas(point)]
            color = '#75d5b5' if label.get('reviewed') and label['mode'] == 'name' else '#eac17a'
            if label['id'] in selected: color = '#84bfff'
            self.app.canvas.create_polygon(points, fill='', outline=color, width=2, tags='text-labels')
            self.app.canvas.create_text(points[0], points[1]-4, text=f'T{i}: '+label.get('text', '')[:30],
                                        fill=color, anchor='sw', tags='text-labels')
        if self.mode and self.start and self.end:
            self.app.canvas.create_rectangle(*transform.to_canvas(self.start), *transform.to_canvas(self.end),
                outline='#84bfff', width=2, tags='text-labels')

    def save_review(self):
        if not self._editable(): return
        path = filedialog.asksaveasfilename(title='Save this image text review', defaultextension='.json',
            filetypes=[('JSON', '*.json')], parent=self.window)
        if not path: return
        try:
            path = Path(path)
            if path.suffix.lower() != '.json' or (self.app.img_path and path.resolve() == Path(self.app.img_path).resolve()):
                raise ValueError('Save the review as a separate .json file, not over the source image.')
            path.write_text(json.dumps(self.state, indent=2, allow_nan=False), encoding='utf-8')
        except (OSError, ValueError) as exc: messagebox.showerror('Save text review', str(exc), parent=self.window)

    def load_review(self):
        if not self._editable(): return
        path = filedialog.askopenfilename(title='Load matching image text review', filetypes=[('JSON', '*.json')], parent=self.window)
        if not path: return
        try:
            data = json.loads(Path(path).read_text())
            if data['image_sha256'] != self.key[1] or data['shape'] != list(self.image().shape[:2]):
                raise ValueError('This review belongs to a different image/rotation/crop.')
            labels = [geometry.validate_label(label, self.image().shape) for label in data['labels']]
            if len(labels) > 2000 or len({label['id'] for label in labels}) != len(labels): raise ValueError('Invalid review.')
            self.state.pop('matches', None)
            self.state.update(labels=labels, reviewed=False, has_text=True)
            self.enabled.set(True); self.status.set('Loaded text review. Check the labels and confirm again.'); self._refresh(); self.app._render_preview()
        except (OSError, ValueError, KeyError, TypeError) as exc: messagebox.showerror('Text review', str(exc), parent=self.window)

    def settings(self):
        return dict(python=self.python.get(), cache=self.cache.get(), max_gap=self.max_gap.get(), ambiguity=self.ambiguity.get(),
                    folder_enabled=self.folder_enabled.get())

    def restore_settings(self, values):
        for name in ('python', 'cache', 'max_gap', 'ambiguity', 'folder_enabled'):
            if name in values: getattr(self, name).set(values[name])

    def _destroy(self, event):
        if event.widget is self.app.root:
            self._closed.set(); self.cancel_job()
            if self._poll_id is not None: self.app.root.after_cancel(self._poll_id)
            self._photo = None
