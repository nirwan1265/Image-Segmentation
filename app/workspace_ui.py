#!/usr/bin/env python3
"""Workspace layout and presentation helpers; no model or segmentation logic."""

from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

from app_visuals import COLORS, FONTS, ToolTip


class FlowRow(ttk.Frame):
    """Wrap compact control groups instead of clipping them in a narrow dock.

    Children are initially packed by existing builders. On the first layout we
    retain label/field pairs and position those groups across as many lines as
    needed. Expanding sliders retain their extra horizontal space.
    """

    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self._items = None
        self._job = None
        self.bind('<Configure>', self._schedule)
        self._schedule()

    def _schedule(self, _event=None):
        if self._job is None:
            self._job = self.after_idle(self._reflow)

    def _reflow(self):
        self._job = None
        if self._items is None:
            self._items = []
            for widget in self.winfo_children():
                if widget.winfo_manager() == 'pack':
                    self._items.append((widget, bool(int(widget.pack_info()['expand']))))
                    widget.pack_forget()
        if not self._items:
            return
        available = max(80, self.winfo_width())
        groups = []
        for widget, expand in self._items:
            cls = widget.winfo_class()
            if (groups and cls in ('TEntry', 'TSpinbox', 'TCombobox', 'TScale')
                    and groups[-1][-1][0].winfo_class() in ('TLabel', 'TCheckbutton', 'Label', 'Checkbutton')):
                groups[-1].append((widget, expand))
            else:
                groups.append([(widget, expand)])
        if any(expand for _, expand in self._items):
            groups = [self._items]
        x = y = line_height = 0
        for group in groups:
            widths = [widget.winfo_reqwidth() for widget, _ in group]
            gap = 6
            total = sum(widths) + gap * (len(widths) - 1)
            if x and x + total > available:
                x = 0
                y += line_height + 6
                line_height = 0
            expandable = [i for i, (_, expand) in enumerate(group) if expand]
            fields = [i for i, (widget, _) in enumerate(group)
                      if widget.winfo_class() in ('TEntry', 'TSpinbox', 'TCombobox', 'TScale')]
            if expandable:
                widths[expandable[0]] = max(40, widths[expandable[0]] + available - x - total)
            elif total > available and fields:
                widths[fields[0]] = max(40, widths[fields[0]] - (total - available))
            height = max(widget.winfo_reqheight() for widget, _ in group)
            for i, (widget, _) in enumerate(group):
                h = widget.winfo_reqheight()
                widget.place(x=x, y=y + (height - h) // 2, width=widths[i], height=h)
                x += widths[i] + gap
            line_height = max(line_height, height)
        self.configure(height=y + line_height)


class ScrollRegion(ttk.Frame):
    """A width-following settings surface handled by the app's scroll router."""

    def __init__(self, parent, padding=12):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0, bd=0,
                                bg=COLORS['bg_medium'], width=1, height=1)
        scrollbar = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.canvas.pack(side='left', fill='both', expand=True)
        self.content = ttk.Frame(self.canvas, padding=padding)
        self._window = self.canvas.create_window(0, 0, anchor='nw', window=self.content)
        self.canvas.bind('<Configure>', self._resize)
        self.content.bind('<Configure>', self._update_region)
        self.content._bind_scroll = lambda: None

    def _resize(self, event):
        self.canvas.itemconfigure(self._window, width=event.width,
                                  height=max(event.height, self.content.winfo_reqheight()))

    def _update_region(self, _event):
        self.canvas.itemconfigure(self._window,
                                  height=max(self.canvas.winfo_height(), self.content.winfo_reqheight()))
        self.canvas.configure(scrollregion=self.canvas.bbox('all'))


class Disclosure(ttk.Frame):
    """An explicitly labelled, keyboard-focusable advanced-settings section."""

    def __init__(self, parent, title, opened=False):
        super().__init__(parent)
        self.title = title
        self.opened = opened
        self.button = ttk.Button(self, command=self.toggle, style='Toolbutton')
        self.button.pack(fill='x')
        self.body = ttk.Frame(self, padding=(10, 8))
        self._refresh()

    def _refresh(self):
        self.button.configure(text=f'{"-" if self.opened else "+"}  {self.title}')
        if self.opened:
            self.body.pack(fill='x')
        else:
            self.body.pack_forget()

    def toggle(self):
        self.opened = not self.opened
        self._refresh()


class WorkspaceShell:
    """Image-editor shell, separate from the existing scientific callbacks."""

    def __init__(self, app):
        self.app = app
        root = app.root
        c = COLORS
        root.title('Plant Segmenter | Phenotyping Workspace')
        width = min(1540, max(1000, root.winfo_screenwidth() - 64))
        height = min(960, max(680, root.winfo_screenheight() - 100))
        root.geometry(f'{width}x{height}+24+36')
        root.minsize(min(1080, width), min(700, height))
        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(1, weight=1)

        self._build_header(root)
        self.pages = ttk.Notebook(root, style='Workspace.TNotebook')
        self.pages.grid(row=1, column=0, sticky='nsew', padx=12, pady=(0, 8))
        self.segment_page = self._page('01  Segmentation')
        self.train_page = self._page('02  Model training')
        self.complete_page = self._page('03  Leaf completion')
        self.unfold_page = self._page('04  Leaf unfolding')
        self.pages.bind('<<NotebookTabChanged>>', self._page_changed)

        self.columns = ttk.PanedWindow(self.segment_page, orient='horizontal')
        self.columns.pack(fill='both', expand=True, pady=(8, 0))
        sidebar = ttk.Frame(self.columns, width=390)
        self.canvas_host = ttk.Frame(self.columns)
        inspector = ttk.Frame(self.columns, width=282)
        self.columns.add(sidebar, weight=0)
        self.columns.add(self.canvas_host, weight=1)
        self.columns.add(inspector, weight=0)
        self._sidebar = sidebar
        self._inspector = inspector
        self._focus_mode = False

        self._heading(sidebar, 'WORKSPACE SETTINGS', 'Prepare an image and choose a model')
        self.settings_tabs = ttk.Notebook(sidebar, style='Inspector.TNotebook')
        self.settings_tabs.pack(fill='both', expand=True, pady=(8, 0))
        self.setup_region = self._settings_tab('Setup')
        self.setup = self.setup_region.content
        self.adjust = self._settings_tab('Adjust').content
        self.export = self._settings_tab('Export').content

        self._heading(inspector, 'REGION INSPECTOR', 'Review, refine, and measure your masks')
        self.inspector_tabs = ttk.Notebook(inspector, style='Inspector.TNotebook')
        self.inspector_tabs.pack(fill='both', expand=True, pady=(8, 0))
        self.layers_host = ttk.Frame(self.inspector_tabs)
        self.inspector_tabs.add(self.layers_host, text='Regions')
        filter_region = ScrollRegion(self.inspector_tabs, padding=8)
        self.inspector_tabs.add(filter_region, text='Color filter')
        self.filter_host = filter_region.content

        self._initial_layout_done = False
        self.columns.bind('<Configure>', self._initial_layout)

    def _page(self, label):
        frame = ttk.Frame(self.pages)
        self.pages.add(frame, text=label)
        return frame

    @staticmethod
    def _heading(parent, title, subtitle):
        frame = ttk.Frame(parent, padding=(12, 12, 12, 4))
        frame.pack(fill='x')
        ttk.Label(frame, text=title, style='Heading.TLabel').pack(anchor='w')
        hint = ttk.Label(frame, text=subtitle, style='Muted.TLabel', wraplength=260)
        hint.pack(anchor='w', pady=(3, 0))
        frame.bind('<Configure>', lambda e: hint.configure(wraplength=max(120, e.width - 24)))

    def _settings_tab(self, title):
        region = ScrollRegion(self.settings_tabs)
        self.settings_tabs.add(region, text=title)
        return region

    def _build_header(self, root):
        c = COLORS
        header = tk.Frame(root, bg=c['bg_dark'], padx=20, pady=15)
        header.grid(row=0, column=0, sticky='ew')
        logo = tk.Canvas(header, width=38, height=42, highlightthickness=0,
                         bg=c['bg_dark'])
        logo.pack(side='left', padx=(0, 12))
        logo.create_polygon(7, 26, 9, 12, 28, 5, 31, 22, 21, 32,
                            fill=c['selection'], outline=c['accent'], width=2,
                            smooth=True)
        logo.create_line(5, 38, 15, 24, 26, 12, fill=c['accent'], width=2, smooth=True)
        brand = tk.Frame(header, bg=c['bg_dark'])
        brand.pack(side='left')
        tk.Label(brand, text='Plant Segmenter', font=FONTS['title'],
                 bg=c['bg_dark'], fg=c['text_light']).pack(anchor='w')
        tk.Label(brand, text='IMAGE TO INSIGHT  /  PHENOTYPING WORKSPACE',
                 font=FONTS['small'], bg=c['bg_dark'], fg=c['text_muted']).pack(anchor='w')

        actions = ttk.Frame(header, style='Chrome.TFrame')
        actions.pack(side='right')
        for label, command, style, tip in (
            ('Open image', self.app.open_image, 'TButton', 'Open an image (Ctrl/Cmd+O)'),
            ('Open folder', self.app.open_folder, 'Secondary.TButton', 'Browse images for batch processing'),
            ('Segment', self.app.segment, 'Accent.TButton', 'Segment the current image (Ctrl/Cmd+Enter)'),
        ):
            button = ttk.Button(actions, text=label,
                                command=lambda action=command: self.in_segmentation(action), style=style)
            button.pack(side='left', padx=(8, 0))
            ToolTip(button, tip)
        export_button = ttk.Menubutton(actions, text='Export', direction='below')
        export_button.pack(side='left', padx=(8, 0))
        menu = tk.Menu(export_button, tearoff=False)
        for label, command in (
            ('Selected regions...', self.app.save_selected_masks),
            ('All regions...', self.app.save_all_masks),
            ('Masks and phenotype tables...', self.app.save_all_outputs),
            ('Batch results...', self.app.save_all_batch_results),
        ):
            menu.add_command(label=label, command=command)
        export_button.configure(menu=menu)

    def _initial_layout(self, event):
        if event.width < 500 or self._focus_mode:
            return
        if self._initial_layout_done:
            if event.width < 1250:
                self.columns.sashpos(0, int(event.width * .28))
                self.columns.sashpos(1, int(event.width * .78))
            return
        self._initial_layout_done = True
        self.columns.sashpos(0, min(390, int(event.width * .29)))
        self.columns.sashpos(1, event.width - min(282, int(event.width * .23)))

    def in_segmentation(self, action):
        self.pages.select(self.segment_page)
        action()

    def toggle_focus(self):
        """Temporarily give the document the entire segmentation workspace."""
        if not self._focus_mode:
            self.columns.forget(self._sidebar)
            self.columns.forget(self._inspector)
        else:
            self.columns.insert(0, self._sidebar, weight=0)
            self.columns.add(self._inspector, weight=0)
            width = self.columns.winfo_width()
            self.columns.sashpos(0, min(390, int(width * .28)))
            self.columns.sashpos(1, width - min(282, int(width * .22)))
        self._focus_mode = not self._focus_mode
        self.focus_button.configure(text='Show panels' if self._focus_mode else 'Focus canvas')
        self.app.root.after_idle(self.app._render_preview)

    def show_guide(self):
        messagebox.showinfo('Workspace guide',
            'SEGMENTATION\n'
            'Setup: select SAM2, YOLO, Custom, or Contrast (thresholding, no weights).\n'
            'YOLO has independent downloads, classes, and inference settings.\n'
            'Adjust: preview image enhancements.\n'
            'Export: choose measurements and save masks or batches.\n'
            'Regions: select, edit, combine, and inspect masks.\n'
            'Color filter: preview and remove unwanted regions.\n\n'
            'TRAITS / PHENOTYPE TABLE\n'
            'Regions are measured automatically after segmentation or edits.\n'
            'Inspect a selected region in Traits or open the table under Export.\n'
            'Apply a px/mm scale for mm/mm^2; otherwise units are pixels.\n'
            'Scale tool: draw a ruler line, enter its length in mm, then Apply.\n'
            'Works before segmentation. Esc cancels an unfinished calibration.\n'
            'Measurements/Labels switches in Traits show axes and trait labels.\n'
            'Export > Measurements: annotated PNG/JPEG; All or Selected regions.\n'
            'Segment folder saves per-image/combined phenotype CSVs and annotated PNGs.\n'
            'Folder progress: Stop finishes/saves the current image.\n'
            'Live folder preview: saved masks + measurements; +/- zoom, Fit, scrollbars.\n'
            'Previous/Next pins a completed result; Live / Latest resumes automatic updates.\n'
            'Completed images dropdown jumps directly to any result without pausing the batch.\n'
            'Search filters dropdown filenames; Clear restores all. It does not move the preview.\n'
            'Resume: original input folder + same model/settings + SAME output root.\n'
            'These are 2D projected measurements, not mass or true 3D height.\n\n'
            'NATIVE MANUAL TOOLS / NAMED ROIs\n'
            'Curved ruler: click or drag a path; Finish/Enter stores it.\n'
            'Angle: endpoint, VERTEX, endpoint; the second point is the corner.\n'
            'ROIs tab: Polygon, From masks, names, hide/show, and Undo ROI edit.\n'
            'Save JSON to keep ROIs; Export ROI CSV measures them separately.\n'
            'Esc cancels a draft. Image/crop/rotation frames stay separate.\n\n'
            'MODEL TRAINING\nLabel examples and train a custom phenotype segmenter.\n\n'
            'LEAF COMPLETION / UNFOLDING\n'
            'Select regions in Segmentation before opening these tools.\n'
            'Completion is an estimate; review before measuring.\n\n'
            'SHORTCUTS\nCtrl/Cmd+O: open image\nCtrl/Cmd+Enter: segment\n'
            'Ctrl/Cmd+S: save selected masks\nCtrl/Cmd+Z: undo mask edit\n'
            'Ctrl+1/2/3/4: switch workspace\nF1: this guide', parent=self.app.root)

    def _page_changed(self, _event):
        # Keep the canvas geometry current when returning from a tool workspace.
        if hasattr(self.app, 'canvas'):
            self.app.root.after_idle(self.app._render_preview)

    def build_document_bar(self, parent):
        header = ttk.Frame(parent, padding=(14, 10))
        header.pack(fill='x')
        self.document_name = ttk.Label(header, text='Untitled workspace',
                                       style='Heading.TLabel', anchor='w')
        self.document_name.pack(side='left', fill='x', expand=True)
        self.image_info = ttk.Label(header, text='No image loaded', style='Muted.TLabel')
        self.image_info.pack(side='right')

    def build_canvas_footer(self, parent):
        footer = ttk.Frame(parent, padding=(12, 7))
        footer.pack(fill='x', side='bottom')
        self.canvas_hint = ttk.Label(footer, text='Drag to pan  /  Scroll to zoom',
                                     style='Muted.TLabel')
        self.canvas_hint.pack(side='left')
        self.zoom_info = ttk.Label(footer, text='FIT', style='Muted.TLabel')
        self.zoom_info.pack(side='right')

    def build_empty_state(self, canvas):
        c = COLORS
        self.empty = tk.Frame(canvas, bg=c['canvas_bg'], padx=20, pady=20)
        tk.Label(self.empty, text='A closer look starts here.',
                 font=FONTS['title'], fg=c['text_light'], bg=c['canvas_bg']).pack()
        tk.Label(self.empty, text='Bring your plant images into focus.',
                 font=FONTS['body'], fg=c['text_muted'], bg=c['canvas_bg']).pack(pady=(8, 22))
        actions = tk.Frame(self.empty, bg=c['canvas_bg'])
        actions.pack()
        ttk.Button(actions, text='Open an image', style='Accent.TButton',
                   command=self.app.open_image).pack(side='left', padx=4)
        ttk.Button(actions, text='Browse a folder', command=self.app.open_folder).pack(side='left', padx=4)
        tk.Label(self.empty, text='01  IMPORT     /     02  SEGMENT     /     03  MEASURE',
                 font=FONTS['small'], fg=c['text_muted'], bg=c['canvas_bg']).pack(pady=(24, 0))
        self.empty.place(relx=.5, rely=.48, anchor='center')

    def refresh_document(self):
        app = self.app
        arr = getattr(app, '_img_for_preview', None)
        if arr is None:
            if hasattr(self, 'document_name'):
                self.document_name.configure(text='Untitled workspace')
                self.image_info.configure(text='No image loaded')
                self.zoom_info.configure(text='FIT')
            if hasattr(self, 'empty'):
                self.empty.place(relx=.5, rely=.48, anchor='center')
            self.refresh_regions()
            return
        self.empty.place_forget()
        path = getattr(app, 'img_path', None)
        # Cap text length, keeping a long path from expanding the whole workspace.
        name = Path(path).name if path else 'Image preview'
        self.document_name.configure(text=name if len(name) <= 38 else name[:35] + '...')
        height, width = arr.shape[:2]
        self.image_info.configure(text=f'{width:,} x {height:,} px')
        canvas = app.canvas
        scale = min(canvas.winfo_width() / max(1, width), canvas.winfo_height() / max(1, height))
        if not getattr(app, '_fit_mode', True):
            scale *= getattr(app, '_zoom', 1.)
        fit = 'FIT  /  ' if getattr(app, '_fit_mode', True) else ''
        self.zoom_info.configure(text=f'{fit}{scale * 100:.0f}%')
        self.refresh_regions()

    def build_region_details(self, parent):
        self.region_count = ttk.Label(parent, text='0 regions', style='Muted.TLabel')
        self.region_count.pack(anchor='w', padx=10, pady=(2, 8))
        details = ttk.Frame(parent, padding=(12, 12))
        details.pack(fill='x', side='bottom')
        ttk.Separator(details).pack(fill='x', pady=(0, 12))
        self.region_title = ttk.Label(details, text='No region selected', style='Heading.TLabel')
        self.region_title.pack(anchor='w')
        self.region_details = ttk.Label(details,
            text='Run segmentation, then select a region\nto inspect its size and bounds.',
            style='Muted.TLabel', justify='left', wraplength=240)
        self.region_details.pack(anchor='w', pady=(8, 12))
        ttk.Button(details, text='Export selected regions',
                   command=self.app.save_selected_masks).pack(fill='x')
        ttk.Button(details, text='Inspect measured traits',
                   command=lambda: self.app.phenotypes.show_selected()).pack(fill='x', pady=(5, 0))
        self.region_hint = ttk.Label(details,
            text='Ctrl/Cmd + click to select multiple regions.\nFirst row shows the all-region overlay.',
            style='Muted.TLabel', wraplength=240, justify='left')
        self.region_hint.pack(anchor='w', pady=(12, 0))
        details.bind('<Configure>', lambda e: (
            self.region_details.configure(wraplength=max(100, e.width - 24)),
            self.region_hint.configure(wraplength=max(100, e.width - 24))))

    def refresh_regions(self, _event=None):
        if not hasattr(self, 'region_count') or not hasattr(self.app, 'lb'):
            return
        sr = getattr(self.app, 'sr', None)
        masks = sr.masks if sr is not None else []
        has_objects = bool(masks and (masks[0].get('meta') or {}).get('source') in ('yolo','contrast'))
        self.region_hint.configure(text='Ctrl/Cmd + click to select multiple regions.' +
                                   ('' if has_objects else '\nFirst row shows the all-region overlay.'))
        selected = tuple(i for i in self.app.lb.curselection() if i < len(masks))
        if hasattr(self.app, 'phenotypes'):
            self.app.phenotypes.selection_changed(selected)
        self.region_count.configure(text=f'{len(masks)} regions  /  {len(selected)} selected')
        if not selected:
            self.region_title.configure(text='No region selected')
            self.region_details.configure(text='Run segmentation, then select a region\nto inspect its size and bounds.')
            return
        if len(selected) > 1:
            self.region_title.configure(text=f'{len(selected)} regions selected')
            area = sum(int(masks[i].get('area', 0)) for i in selected)
            self.region_details.configure(text=f'Summed mask area: {area:,} px\nOverlapping regions may count pixels twice.')
            return
        idx = selected[0]
        mask = masks[idx]
        x, y, w, h = map(int, mask.get('bbox', (0, 0, 0, 0)))
        from export_names import record_label
        name = record_label(mask)
        self.region_title.configure(text=f'Region {idx:03d}' + (' | '+name if name else ''))
        self.region_details.configure(text=(
            f'Mask area     {int(mask.get("area", 0)):,} px\n'
            f'Bounds         {w:,} x {h:,} px\n'
            f'Origin           x {x:,}  /  y {y:,}'))
        meta = mask.get('meta') or {}
        if meta.get('source') == 'yolo':
            score = meta.get('confidence')
            suffix = f'\nClass             {meta.get("class_name", "object")} ({meta.get("class_id", "?")})'
            if isinstance(score, (int, float)):
                suffix += f'\nYOLO score   {score:.1%}'
            self.region_details.configure(text=self.region_details.cget('text') + suffix)

    def draw_canvas_grid(self):
        canvas = self.app.canvas
        width, height = canvas.winfo_width(), canvas.winfo_height()
        for x in range(0, width, 32):
            canvas.create_line(x, 0, x, height, fill=COLORS['grid'], tags='workspace_grid')
        for y in range(0, height, 32):
            canvas.create_line(0, y, width, y, fill=COLORS['grid'], tags='workspace_grid')
