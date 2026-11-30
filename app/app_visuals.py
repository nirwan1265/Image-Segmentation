#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared visual system for the Plant Segmenter desktop workspace."""

import tkinter as tk
from tkinter import ttk, font as tkfont


COLORS: dict[str, str] = {
    'bg_dark': '#191e23',
    'bg_medium': '#22282e',
    'bg_light': '#2e363e',
    'bg_pale': '#171d22',
    'canvas_bg': '#101519',
    'accent': '#75d5b5',
    'accent_hover': '#99e3ca',
    'accent_active': '#4ab792',
    'highlight': '#75d5b5',
    'text_light': '#e8eeed',
    'text_dark': '#e8eeed',
    'text_muted': '#a3afba',
    'success': '#75d5b5',
    'warning': '#eac17a',
    'error': '#f28c8c',
    'info': '#8ebfdb',
    'border': '#39434c',
    'on_accent': '#102b24',
    'panel_header': '#272f36',
    'selection': '#254b44',
    'grid': '#182127',
}

# Section names carry the meaning; avoid platform-dependent emoji decoration.
ICONS: dict[str, str] = dict.fromkeys(
    ('model', 'image', 'enhance', 'sam', 'phenotype', 'action', 'masks',
     'preview', 'training', 'folder', 'save', 'load', 'segment'), ''
)
ICONS.update(success='OK', warning='!', info='i')

FONTS = {
    'body': ('Helvetica', 11),
    'small': ('Helvetica', 10),
    'heading': ('Helvetica', 12, 'bold'),
    'title': ('Helvetica', 21, 'bold'),
    'mono': ('Menlo', 10),
}


def apply_theme(root: tk.Tk) -> None:
    """Apply a legible graphite theme without introducing GUI dependencies."""
    c = COLORS
    families = set(tkfont.families(root))
    family = next((name for name in ('Avenir Next', 'Trebuchet MS', 'DejaVu Sans')
                   if name in families), 'Helvetica')
    mono = next((name for name in ('Menlo', 'Cascadia Mono', 'DejaVu Sans Mono')
                 if name in families), 'Courier')
    FONTS.update(body=(family, 11), small=(family, 10),
                 heading=(family, 12, 'bold'), title=(family, 21, 'bold'),
                 mono=(mono, 10))
    for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont', 'TkHeadingFont'):
        tkfont.nametofont(name, root=root).configure(family=family, size=11)
    tkfont.nametofont('TkFixedFont', root=root).configure(family=mono, size=10)
    root.option_add('*Font', FONTS['body'])
    root.option_add('*Listbox.background', c['bg_pale'])
    root.option_add('*Listbox.foreground', c['text_light'])
    root.option_add('*Listbox.selectBackground', c['selection'])
    root.option_add('*Listbox.selectForeground', c['text_light'])
    root.option_add('*TCombobox*Listbox.background', c['bg_light'])
    root.option_add('*TCombobox*Listbox.foreground', c['text_light'])
    root.option_add('*TCombobox*Listbox.selectBackground', c['selection'])
    root.option_add('*Menu.background', c['bg_medium'])
    root.option_add('*Menu.foreground', c['text_light'])

    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure('.', background=c['bg_medium'], foreground=c['text_light'],
                    font=FONTS['body'], bordercolor=c['border'],
                    lightcolor=c['border'], darkcolor=c['border'])
    style.configure('TFrame', background=c['bg_medium'])
    style.configure('Chrome.TFrame', background=c['bg_dark'])
    style.configure('TLabel', background=c['bg_medium'], foreground=c['text_light'])
    style.configure('Muted.TLabel', foreground=c['text_muted'], font=FONTS['small'])
    style.configure('Heading.TLabel', font=FONTS['heading'])
    style.configure('TSeparator', background=c['border'])
    style.configure('TPanedwindow', background=c['bg_dark'])
    style.configure('Sash', sashthickness=6, background=c['bg_dark'])

    for widget in ('TCheckbutton', 'TRadiobutton'):
        style.configure(widget, background=c['bg_medium'],
                        foreground=c['text_light'], focuscolor=c['accent'],
                        indicatorbackground=c['bg_pale'], indicatorcolor=c['bg_pale'],
                        padding=(0, 3))
        style.map(widget, background=[('active', c['bg_medium'])],
                  foreground=[('disabled', c['text_muted'])],
                  indicatorbackground=[('selected', c['accent'])],
                  indicatorcolor=[('selected', c['accent'])])

    for variant in ('', 'Workspace.', 'Inspector.'):
        style.configure(variant + 'TNotebook', background=c['bg_dark'],
                        borderwidth=0, tabmargins=(0, 0, 0, 0))
        style.configure(variant + 'TNotebook.Tab', background=c['bg_medium'],
                        foreground=c['text_muted'], padding=(16, 10),
                        font=FONTS['body'], borderwidth=0, focuscolor=c['accent'])
        style.map(variant + 'TNotebook.Tab',
                  background=[('selected', c['bg_light']), ('active', c['panel_header'])],
                  foreground=[('selected', c['accent']), ('active', c['text_light'])])
    style.configure('Workspace.TNotebook.Tab', padding=(24, 12), font=FONTS['heading'])
    style.configure('Inspector.TNotebook.Tab', padding=(12, 9))

    for variant in ('', 'Model.', 'Options.', 'Preview.', 'Masks.', 'Training.'):
        style.configure(variant + 'TLabelframe', background=c['bg_medium'],
                        bordercolor=c['border'], borderwidth=1, relief='solid')
        style.configure(variant + 'TLabelframe.Label', background=c['bg_medium'],
                        foreground=c['text_light'], font=FONTS['heading'])

    for name, bg, fg, pad, font in (
        ('TButton', c['bg_light'], c['text_light'], (12, 7), FONTS['body']),
        ('Accent.TButton', c['accent'], c['on_accent'], (18, 9), FONTS['heading']),
        ('Secondary.TButton', c['bg_medium'], c['text_muted'], (10, 7), FONTS['body']),
        ('Compact.TButton', c['bg_light'], c['text_light'], (6, 4), FONTS['small']),
        ('Icon.TButton', c['bg_light'], c['text_light'], (8, 6), FONTS['body']),
        ('Danger.TButton', c['bg_light'], c['error'], (12, 7), FONTS['body']),
        ('Toolbutton', c['bg_medium'], c['text_light'], (10, 7), FONTS['body']),
    ):
        style.configure(name, background=bg, foreground=fg, padding=pad,
                        font=font, relief='flat', borderwidth=0,
                        focuscolor=c['accent'], anchor='center')
        style.map(name,
                  background=[('disabled', c['panel_header']),
                              ('pressed', c['accent_active'] if name == 'Accent.TButton' else c['selection']),
                              ('selected', c['selection']),
                              ('active', c['accent_hover'] if name == 'Accent.TButton' else c['border'])],
                  foreground=[('disabled', c['text_muted']),
                              ('selected', c['accent'])])
    style.configure('Icon.TButton', width=3)
    style.configure('Compact.TButton', width=0)
    style.configure('TMenubutton', background=c['bg_light'], foreground=c['text_light'],
                    arrowcolor=c['text_muted'], padding=(12, 9), borderwidth=0)
    style.map('TMenubutton', background=[('active', c['border'])])

    for widget in ('TEntry', 'TCombobox', 'TSpinbox'):
        style.configure(widget, fieldbackground=c['bg_pale'], background=c['bg_light'],
                        foreground=c['text_light'], insertcolor=c['text_light'],
                        bordercolor=c['border'], arrowcolor=c['text_muted'],
                        padding=5, selectbackground=c['selection'],
                        selectforeground=c['text_light'], borderwidth=1)
        style.map(widget, fieldbackground=[('readonly', c['bg_pale']),
                                           ('disabled', c['bg_medium'])],
                  foreground=[('disabled', c['text_muted'])],
                  bordercolor=[('focus', c['accent'])])
    style.configure('TScale', background=c['bg_medium'], troughcolor=c['bg_pale'],
                    sliderthickness=14, borderwidth=0)
    style.configure('TScrollbar', background=c['bg_light'], troughcolor=c['bg_medium'],
                    bordercolor=c['bg_medium'], arrowcolor=c['text_muted'],
                    arrowsize=11, width=11, relief='flat')
    style.map('TScrollbar', background=[('active', c['border'])])
    style.configure('TProgressbar', background=c['accent'], troughcolor=c['bg_pale'],
                    borderwidth=0, thickness=5)
    style.configure('Treeview', background=c['bg_pale'], foreground=c['text_light'],
                    fieldbackground=c['bg_pale'], borderwidth=0, rowheight=32)
    style.configure('Treeview.Heading', background=c['panel_header'],
                    foreground=c['text_muted'], font=FONTS['small'], padding=8)
    style.map('Treeview', background=[('selected', c['selection'])],
              foreground=[('selected', c['text_light'])])


# =============================================================================
# ToolTip  — fade-in hover tooltip
# =============================================================================

class ToolTip:
    """
    Attaches a fade-in tooltip to any tkinter widget.

    Usage:
        ToolTip(my_button, "Click to segment the image")
    """

    def __init__(self, widget: tk.Widget, text: str, delay: int = 400) -> None:
        self.widget = widget
        self.text = text
        self.delay = delay
        self.tip_window: tk.Toplevel | None = None
        self._after_id = None
        self.alpha = 0.0

        widget.bind("<Enter>",       self._schedule, add="+")
        widget.bind("<Leave>",       self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    # ── Scheduling ────────────────────────────────────────────────────────────

    def _schedule(self, _event=None) -> None:
        self._hide()
        self._after_id = self.widget.after(self.delay, self._show)

    # ── Show / fade-in ────────────────────────────────────────────────────────

    def _show(self) -> None:
        if self.tip_window:
            return
        x = self.widget.winfo_rootx() + self.widget.winfo_width() // 2
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4

        self.tip_window = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_attributes("-topmost", True)
        try:
            tw.wm_attributes("-alpha", 0.0)
        except Exception:
            pass

        frame = tk.Frame(tw, bg=COLORS['bg_dark'], bd=0, relief="flat")
        frame.pack()
        tk.Label(
            frame,
            text=self.text,
            bg=COLORS['bg_dark'],
            fg=COLORS['text_light'],
            font=("Helvetica", 10),
            padx=10,
            pady=6,
        ).pack()

        tw.update_idletasks()
        tw_w = tw.winfo_reqwidth()
        tw.wm_geometry(f"+{x - tw_w // 2}+{y}")
        self._fade_in()

    def _fade_in(self) -> None:
        if not self.tip_window:
            return
        self.alpha = min(1.0, self.alpha + 0.15)
        try:
            self.tip_window.wm_attributes("-alpha", self.alpha)
        except Exception:
            pass
        if self.alpha < 1.0:
            self.widget.after(20, self._fade_in)

    # ── Hide ─────────────────────────────────────────────────────────────────

    def _hide(self, _event=None) -> None:
        if self._after_id:
            self.widget.after_cancel(self._after_id)
            self._after_id = None
        if self.tip_window:
            self.tip_window.destroy()
            self.tip_window = None
        self.alpha = 0.0


# =============================================================================
# AnimatedSpinner  — full-canvas loading overlay
# =============================================================================

class AnimatedSpinner:
    """
    Animated spinning-arc overlay, displayed on top of a parent widget
    while a long operation is running.

    Usage:
        spinner = AnimatedSpinner(parent_frame)
        spinner.show("Segmenting…")
        # … do work …
        spinner.hide()
    """

    def __init__(self, parent: tk.Widget) -> None:
        self.parent = parent
        self.canvas: tk.Canvas | None = None
        self.angle = 0
        self.animating = False
        self.label_text = "Processing…"

    def show(self, text: str = "Processing…") -> None:
        self.label_text = text
        if self.canvas:
            return   # already visible

        self.canvas = tk.Canvas(
            self.parent,
            bg=COLORS['canvas_bg'],
            highlightthickness=0,
        )
        self.canvas.place(relx=0, rely=0, relwidth=1, relheight=1)

        # Semi-transparent dark overlay
        self.canvas.create_rectangle(
            0, 0, 2000, 2000,
            fill=COLORS['bg_dark'],
            stipple="gray50",
            tags="overlay",
        )

        self.animating = True
        self._draw()

    def _draw(self) -> None:
        if not self.canvas or not self.animating:
            return

        self.canvas.delete("spinner")
        self.canvas.delete("text")

        cx = max(10, self.canvas.winfo_width() // 2)
        cy = max(10, self.canvas.winfo_height() // 2)
        if cx == 10:    # not yet laid out
            cx, cy = 200, 150

        r = 30
        for i in range(8):
            start = self.angle + i * 45
            alpha = max(0.05, 1.0 - i * 0.12)
            color = _blend_hex(COLORS['accent'], COLORS['bg_dark'], alpha)
            self.canvas.create_arc(
                cx - r, cy - r, cx + r, cy + r,
                start=start, extent=30,
                style="arc", width=4, outline=color,
                tags="spinner",
            )

        self.canvas.create_text(
            cx, cy + r + 25,
            text=self.label_text,
            fill=COLORS['text_light'],
            font=("Helvetica", 12, "bold"),
            tags="text",
        )

        self.angle = (self.angle + 15) % 360
        self.parent.after(50, self._draw)

    def hide(self) -> None:
        self.animating = False
        if self.canvas:
            self.canvas.destroy()
            self.canvas = None


# =============================================================================
# Internal colour helpers
# =============================================================================

def _blend_hex(c1: str, c2: str, alpha: float) -> str:
    """Linearly blend two hex colours; alpha=1.0 → fully c1."""
    try:
        r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
        r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
        r = int(r1 * alpha + r2 * (1 - alpha))
        g = int(g1 * alpha + g2 * (1 - alpha))
        b = int(b1 * alpha + b2 * (1 - alpha))
        return f"#{r:02x}{g:02x}{b:02x}"
    except Exception:
        return c1


def status_color(status: str) -> str:
    """Map a status string to its display colour."""
    return {
        'success': COLORS['success'],
        'warning': COLORS['warning'],
        'error':   COLORS['error'],
        'info':    COLORS['info'],
    }.get(status.lower(), COLORS['text_light'])
