"""Selectable, training-only paired augmentations for the native U-Net."""

import tkinter as tk
from tkinter import ttk

from training_augmentation import as_dict
from workspace_ui import FlowRow


class AugmentationControls(ttk.LabelFrame):
    def __init__(self, parent, preview_command):
        super().__init__(parent, text='Training-only augmentation / image + mask', padding=10)
        defaults = as_dict()
        self.variables = {}
        for key, value in defaults.items():
            if key == 'version':
                continue
            cls = tk.BooleanVar if type(value) is bool else tk.IntVar if type(value) is int else tk.DoubleVar if isinstance(value, float) else tk.StringVar
            self.variables[key] = cls(master=self, value=value)
        row = FlowRow(self); row.pack(fill='x', pady=4)
        for key, title in (('horizontal_flip', 'Left/right flip (50%)'), ('vertical_flip', 'Up/down flip (50%)'),
                           ('quarter_turns', 'Random 0/90/180/270 turns'), ('brightness_contrast', 'Mild brightness / contrast')):
            ttk.Checkbutton(row, text=title, variable=self.variables[key]).pack(side='left', padx=(0, 12))
        self.groups = {}
        for group, title in (('zoom', 'Gentle zoom / scale'), ('width', 'Experimental local thickness')):
            row = FlowRow(self); row.pack(fill='x', pady=5)
            ttk.Checkbutton(row, text=title, variable=self.variables[group]).pack(side='left', padx=(0, 12))
            self.groups[group] = []
            fields = (('Min scale', 'zoom_min', .5, 1.5, .05), ('Max scale', 'zoom_max', .5, 1.5, .05),
                      ('Chance (0-1)', 'zoom_probability', 0, 1, .05)) if group == 'zoom' else (
                      ('Displacement (px)', 'width_pixels', 1, 2, 1), ('Chance (0-1)', 'width_probability', 0, 1, .05))
            for label, key, lo, hi, step in fields:
                ttk.Label(row, text=label).pack(side='left', padx=(0, 4))
                widget = ttk.Spinbox(row, textvariable=self.variables[key], from_=lo, to=hi, increment=step, width=6)
                widget.pack(side='left', padx=(0, 12)); self.groups[group].append(widget)
            if group == 'width':
                widget = ttk.Combobox(row, textvariable=self.variables['width_direction'],
                                      values=('both', 'thicker', 'thinner'), state='readonly', width=9)
                widget.pack(side='left'); self.groups[group].append(widget)
            self.variables[group].trace_add('write', self._refresh_controls)
        self._refresh_controls()
        text = ('Zoom changes the sampled field of view, not saved image size. Thickness uses a shared image/mask warp '
                'and can be skipped by safety checks. Start with 1px; fine roots may be only 1px wide. '
                'Validation/test data and source files are never augmented. Resume requires matching settings.')
        hint = ttk.Label(self, text=text, wraplength=800, justify='left'); hint.pack(fill='x', pady=6)
        self.bind('<Configure>', lambda event: hint.configure(wraplength=max(200, event.width-25)))
        ttk.Button(self, text='Preview training variations (selected image)', command=preview_command).pack(anchor='w', pady=4)

    def _refresh_controls(self, *_args):
        for key, widgets in self.groups.items():
            for widget in widgets:
                widget.configure(state=('readonly' if isinstance(widget, ttk.Combobox) else 'normal')
                                 if self.variables[key].get() else 'disabled')

    def settings(self):
        return as_dict({key: variable.get() for key, variable in self.variables.items()})
