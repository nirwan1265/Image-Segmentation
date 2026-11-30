"""Native readonly device chooser with canonical values for existing callers."""

import tkinter as tk
from tkinter import ttk

from compute_devices import available_devices, canonical_device


class DeviceDropdown(ttk.Combobox):
    """Friendly labels with canonical values, preserving existing StringVar/Entry callers."""
    def __init__(self, parent, variable=None, default='cpu', **kwargs):
        self.variable = variable if variable is not None else tk.StringVar(master=parent, value=default)
        self._display = tk.StringVar(master=parent)
        self._devices = dict(available_devices())
        super().__init__(parent, textvariable=self._display, values=list(self._devices.values()),
                         state='readonly', **kwargs)
        self.bind('<<ComboboxSelected>>', self._selected)
        self._trace = self.variable.trace_add('write', self._sync)
        self.bind('<Destroy>', self._destroy, add='+')
        self._sync()

    def _sync(self, *_args):
        raw = self.variable.get()
        try:
            value = canonical_device(raw)
            label = self._devices.get(value, f'NVIDIA GPU {value.split(":")[-1]} (not currently available)')
        except ValueError:
            label = str(raw)
        self._display.set(label)

    def _selected(self, _event):
        label = self._display.get()
        value = next((key for key, text in self._devices.items() if text == label), None)
        if value is not None:
            self.variable.set(value)

    def get(self):
        return self.variable.get()

    def set(self, value):
        self.variable.set(canonical_device(value))

    def delete(self, first, last=None):
        self.variable.set('')

    def insert(self, index, value):
        self.set(value)

    def _destroy(self, event):
        if event.widget is self:
            self.variable.trace_remove('write', self._trace)
            self._display = self.variable = None
