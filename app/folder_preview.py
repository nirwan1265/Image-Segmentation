"""Bounded, read-only live previews of published folder annotation reports."""

from dataclasses import dataclass
import queue
import threading
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from batch_resume import safe_path

THUMBNAIL_SIZE = (1600, 1200)
DISPLAY_SIZE = (2400, 1800)


@dataclass(frozen=True)
class ReportPreview:
    image: object = None
    original_size: tuple = ()
    error: str = ''
    result_failed: bool = False
    loading: bool = False


@dataclass(frozen=True)
class HistoryEntry:
    root: object
    item: dict
    source_name: str
    action: str
    n_masks: int
    failure: str | None = None


class ReportLoader:
    """One independent reader, one replaceable pending request, no Tk objects."""
    def __init__(self):
        self.results = queue.Queue(maxsize=1)
        self._condition = threading.Condition()
        self._pending = None
        self._closed = False
        self._thread = None

    def request(self, token, root, item):
        with self._condition:
            if self._closed:
                return
            self._pending = (token, root, item)
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, daemon=True)
                self._thread.start()
            self._condition.notify()

    def _work(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                token, root, item = self._pending
                self._pending = None
            try:
                payload = load_report(root, item)
            except Exception as exc:
                payload = ReportPreview(error=str(exc))
            with self._condition:
                if self._closed:
                    return
                try:
                    self.results.get_nowait()
                except queue.Empty:
                    pass
                self.results.put_nowait((token, payload))

    def close(self):
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify()
            try:
                self.results.get_nowait()
            except queue.Empty:
                pass


def load_report(root, item):
    """Decode/thumbnail in the worker, never create Tk objects or change files."""
    try:
        if not item.get('annotated_png'):
            return ReportPreview(error=item.get('annotation_error') or 'No annotated report was saved.')
        path = safe_path(root, item['annotated_png'])
        with Image.open(path) as report:
            size = report.size
            report.thumbnail(THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
            thumbnail = report.convert('RGB')
        return ReportPreview(thumbnail, size)
    except Exception as exc:
        return ReportPreview(error=f'{type(exc).__name__}: {exc}')


class FolderPreview(ttk.Frame):
    def __init__(self, parent, colors):
        super().__init__(parent)
        self.payload = ReportPreview()
        self._photo = None
        self._scheduled = None
        self._zoom = None
        self._scale = 1.
        self._closed = False
        self.history = []
        self.history_index = -1
        self.following = True
        self._choice_labels = []
        self._visible_indices = []
        self._filter_query = None
        self._selection_token = 0
        self._history_poll = None
        self._loader = ReportLoader()
        self.title_text = tk.StringVar(value='Waiting for the first saved image...')
        self.detail = tk.StringVar(value='Mask outlines + length/width axes. Labels follow the run-start Labels setting.')
        self.position_text = tk.StringVar(value='No completed results yet')
        header = ttk.Frame(self); header.pack(fill='x', pady=(0, 6))
        self.title_label = ttk.Label(header, textvariable=self.title_text, style='Heading.TLabel', wraplength=600)
        self.title_label.pack(side='left', fill='x', expand=True)
        controls = ttk.Frame(header); controls.pack(side='right')
        ttk.Button(controls, text='-', width=3, command=lambda: self.zoom(.8)).pack(side='left', padx=2)
        ttk.Button(controls, text='+', width=3, command=lambda: self.zoom(1.25)).pack(side='left', padx=2)
        ttk.Button(controls, text='Fit', width=5, command=self.fit).pack(side='left', padx=2)
        navigation = ttk.Frame(self); navigation.pack(fill='x', pady=(0, 8))
        self.previous_button = ttk.Button(navigation, text='Previous', command=self.previous, state='disabled')
        self.previous_button.pack(side='left')
        self.next_button = ttk.Button(navigation, text='Next', command=self.next, state='disabled')
        self.next_button.pack(side='left', padx=6)
        self.live_button = ttk.Button(navigation, text='Live / Latest', command=self.live, state='disabled')
        self.live_button.pack(side='left')
        ttk.Label(navigation, textvariable=self.position_text, style='Muted.TLabel').pack(side='right')
        picker = ttk.Frame(self); picker.pack(fill='x', pady=(0, 8))
        picker.columnconfigure(1, weight=3, minsize=100)
        picker.columnconfigure(2, weight=1)
        ttk.Label(picker, text='Completed images').grid(row=0, column=0, padx=(0, 8))
        self.image_picker = ttk.Combobox(picker, state='disabled', height=12, width=30, exportselection=False)
        self.image_picker.grid(row=0, column=1, sticky='ew', padx=(0, 12))
        self.image_picker.set('No completed images yet')
        self.image_picker.bind('<<ComboboxSelected>>', self._choose_image)
        search = ttk.Frame(picker); search.grid(row=0, column=2, sticky='ew')
        ttk.Label(search, text='Search').pack(side='left', padx=(0, 6))
        self.search_var = tk.StringVar(master=self, value='')
        self.clear_search_button = ttk.Button(search, text='Clear', width=5, command=lambda: self.search_var.set(''))
        self.clear_search_button.pack(side='right', padx=(6, 0))
        self.search_entry = ttk.Entry(search, textvariable=self.search_var, width=14)
        self.search_entry.pack(side='left', fill='x', expand=True)
        self._search_trace = self.search_var.trace_add('write', self._filter_changed)
        viewport = ttk.Frame(self); viewport.pack(fill='both', expand=True)
        viewport.rowconfigure(0, weight=1); viewport.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(viewport, background=colors['bg_dark'], highlightthickness=0, width=400, height=220)
        self.canvas.grid(row=0, column=0, sticky='nsew')
        vertical = ttk.Scrollbar(viewport, orient='vertical', command=self.canvas.yview)
        vertical.grid(row=0, column=1, sticky='ns')
        horizontal = ttk.Scrollbar(viewport, orient='horizontal', command=self.canvas.xview)
        horizontal.grid(row=1, column=0, sticky='ew')
        self.canvas.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
        self.detail_label = ttk.Label(self, textvariable=self.detail, style='Muted.TLabel', wraplength=900)
        self.detail_label.pack(fill='x', pady=(6, 0))
        self.canvas.bind('<Configure>', self._resize)
        self.bind('<Destroy>', self._destroy, add='+')
        self.bind('<Configure>', lambda event: self.title_label.configure(wraplength=max(180, event.width-210)))

    def present(self, payload, source_name, action, n_masks):
        self.payload = payload
        label = {'segmented': 'Saved', 'reused': 'Reused', 'repaired': 'Rebuilt reports'}.get(action, action)
        self.title_text.set(f'{source_name} | {n_masks} regions | {label}')
        self._zoom = None
        self.canvas.xview_moveto(0); self.canvas.yview_moveto(0)
        self._render()

    def add_result(self, root, item, payload, source_name, action, n_masks):
        # Keep paths/metadata only; review reads thumbnails from the saved PNGs.
        report = {key: item.get(key, '') for key in ('annotated_png', 'annotation_error')}
        self.history.append(HistoryEntry(root, report, source_name, action, n_masks))
        if self.following:
            self.history_index = len(self.history)-1
            self._selection_token += 1
            self.present(payload, source_name, action, n_masks)
        self._navigation_state()

    def failed(self, source_name, reason):
        action = 'Failed (no completed result)'
        self.history.append(HistoryEntry(None, {}, source_name, action, 0, reason))
        if self.following:
            self.history_index = len(self.history)-1
            self._selection_token += 1
            self.present(ReportPreview(error=reason, result_failed=True), source_name, action, 0)
        self._navigation_state()

    def _navigation_state(self):
        count = len(self.history)
        changed = len(self._choice_labels) != count
        if changed:
            # Stable ordinal labels distinguish equal filenames; never select by name.
            for index in range(len(self._choice_labels), count):
                entry = self.history[index]
                label = {'segmented': 'Saved', 'reused': 'Reused', 'repaired': 'Rebuilt reports'}.get(entry.action, 'Failed')
                name = ' '.join(entry.source_name.splitlines())
                self._choice_labels.append(f'{index+1:04d} | {name} | {label} | {entry.n_masks} regions')
        query = self.search_var.get().strip().casefold()
        if changed or query != self._filter_query:
            self._filter_query = query
            self._visible_indices = [index for index, entry in enumerate(self.history)
                                     if query in entry.source_name.casefold()]
            self.image_picker.configure(values=[self._choice_labels[index] for index in self._visible_indices])
        self.image_picker.configure(state='readonly' if self._visible_indices else 'disabled')
        if self.history_index in self._visible_indices:
            self.image_picker.current(self._visible_indices.index(self.history_index))
        else:
            self.image_picker.set('No completed images yet' if not count else
                                  'Current image not in filter' if self._visible_indices else 'No matching filenames')
        self.previous_button.configure(state='normal' if self.history_index > 0 else 'disabled')
        self.next_button.configure(state='normal' if 0 <= self.history_index < count-1 else 'disabled')
        self.live_button.configure(state='normal' if count and not self.following else 'disabled')
        mode = 'Live' if self.following else 'Reviewing'
        position = f'{self.history_index+1} / {count} | {mode}' if count else 'No completed results yet'
        if query:
            position += f' | {len(self._visible_indices)} matches'
        self.position_text.set(position)

    def _filter_changed(self, *_args):
        if not self._closed:
            self._navigation_state()

    def _choose_image(self, _event=None):
        if not self._closed:
            index = self.image_picker.current()
            if 0 <= index < len(self._visible_indices):
                self._select(self._visible_indices[index])

    def previous(self):
        if self.history_index > 0:
            self._select(self.history_index-1)

    def next(self):
        if self.history_index < len(self.history)-1:
            self._select(self.history_index+1)

    def live(self):
        if self.history:
            self._select(len(self.history)-1, following=True)

    def _select(self, index, following=False):
        self.following = following
        self.history_index = index
        self._selection_token += 1
        entry = self.history[index]
        self._navigation_state()
        if entry.failure is not None:
            self.present(ReportPreview(error=entry.failure, result_failed=True), entry.source_name, entry.action, 0)
            return
        self.present(ReportPreview(loading=True), entry.source_name, entry.action, entry.n_masks)
        self._loader.request(self._selection_token, entry.root, entry.item)
        if self._history_poll is None:
            self._history_poll = self.after(30, self._poll_history)

    def _poll_history(self):
        self._history_poll = None
        if self._closed:
            return
        try:
            token, payload = self._loader.results.get_nowait()
        except queue.Empty:
            token, payload = None, None
        if token == self._selection_token:
            entry = self.history[self.history_index]
            self.present(payload, entry.source_name, entry.action, entry.n_masks)
        elif self.payload.loading:
            self._history_poll = self.after(30, self._poll_history)

    def fit(self):
        self._zoom = None
        self.canvas.xview_moveto(0); self.canvas.yview_moveto(0)
        self._render()

    def zoom(self, factor):
        if self.payload.image is not None:
            image = self.payload.image
            self._zoom = min(max(.05, self._scale*factor), 3., DISPLAY_SIZE[0]/image.width, DISPLAY_SIZE[1]/image.height)
            self._render()

    def _resize(self, _event):
        if self._scheduled is not None:
            self.after_cancel(self._scheduled)
        self._scheduled = self.after(60, self._render)

    def _render(self):
        if self._scheduled is not None:
            self.after_cancel(self._scheduled)
            self._scheduled = None
        if self._closed:
            return
        self.canvas.delete('all'); self._photo = None
        width, height = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        self.canvas.configure(scrollregion=(0, 0, width, height))
        if self.payload.image is None:
            message = ('Loading saved preview...' if self.payload.loading else
                       'Preview unavailable: '+self.payload.error if self.payload.error
                       else 'Completed images will appear here as they finish saving.')
            self.canvas.create_text(width/2, height/2, text=message, fill='#bcc9cd', width=max(80, width-40))
            if self.payload.loading:
                self.detail.set('Reading the saved report in the background; this does not pause a running batch.')
            elif self.payload.error:
                self.detail.set('No completed result for this image. Earlier saved results remain intact.'
                                if self.payload.result_failed else
                                'Preview only is unavailable. Saved masks/CSVs and stop/resume are unaffected.')
            return
        try:
            image = self.payload.image
            self._scale = self._zoom or min(max(1, width-20)/image.width, max(1, height-20)/image.height, 1.)
            size = (max(1, round(image.width*self._scale)), max(1, round(image.height*self._scale)))
            fitted = image.resize(size, Image.Resampling.LANCZOS)
            self._photo = ImageTk.PhotoImage(fitted, master=self.canvas)
            bounds = (max(width, size[0]+20), max(height, size[1]+20))
            self.canvas.configure(scrollregion=(0, 0, *bounds))
            self.canvas.create_image(bounds[0]/2, bounds[1]/2, image=self._photo, anchor='center')
            w, h = self.payload.original_size
            percent = size[0]/w*100
            self.detail.set(f'Preview {percent:.0f}% | Saved report {w} x {h} px | '
                            'Gold: masks; green: length; blue: width. +/- to enlarge; scroll to pan.')
        except Exception as exc:
            self.payload = ReportPreview(error=str(exc))
            self._render()

    def _destroy(self, event):
        if event.widget is self:
            self._closed = True
            self._loader.close()
            if self._history_poll is not None:
                self.after_cancel(self._history_poll)
                self._history_poll = None
            if self._scheduled is not None:
                self.after_cancel(self._scheduled)
                self._scheduled = None
            self.payload = ReportPreview()
            self.history.clear()
            self._choice_labels.clear()
            self._visible_indices.clear()
            self.search_var.trace_remove('write', self._search_trace)
            self._photo = None
            # Dispose Tk variables on Tk's thread, not during a worker GC cycle.
            self.title_text = self.detail = self.position_text = self.search_var = None
