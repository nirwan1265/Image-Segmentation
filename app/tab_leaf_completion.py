#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tab_leaf_completion.py
======================
Builds the "Leaf Completion" tab content.

Two shape galleries in a sub-notebook:
  • Geometric Shapes  — classic botanical forms (Ovate, Lanceolate, …)
  • Crop Species      — stylized leaf/compound-leaf priors (Maize, Tomato, …)

Public function:
    build(app, parent_frame)
"""

import tkinter as tk
from tkinter import ttk


from leaf_shape_fitting import LEAF_SHAPES, CROP_SHAPES, template_mask
from workspace_ui import ScrollRegion
import cv2
import numpy as np

GALLERY_COLS = 3


def _draw_shape(canvas, shape, W, H, fill="#40c074", outline="#2ea85e"):
    """Render the same canonical silhouette that is used during fitting."""
    canvas.delete("all")
    mask = template_mask(shape)
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    factor = min((W-6)/mask.shape[1], (H-6)/mask.shape[0])
    dx, dy = (W-mask.shape[1]*factor)/2, (H-mask.shape[0]*factor)/2
    for contour in contours:
        points = contour.reshape(-1,2).astype(float)*factor+np.array([dx,dy])
        canvas.create_polygon(*points.ravel().tolist(), fill=fill, outline=outline, width=1)


def _draw_crop(canvas, species, W, H, fill="#40c074", outline="#2ea85e"):
    _draw_shape(canvas, species, W, H, fill, outline)


def _build_gallery(parent, app, shapes, draw_fn, cols=GALLERY_COLS):
    """Build a grid of shape thumbnails with radio buttons."""
    c = app.colors
    for i, shape in enumerate(shapes):
        row_i, col_i = divmod(i, cols)
        cell = ttk.Frame(parent)
        cell.grid(row=row_i, column=col_i, padx=4, pady=3)

        cv = tk.Canvas(cell, width=54, height=54,
                       bg=c['bg_dark'],
                       highlightthickness=2,
                       highlightbackground=c['bg_medium'])
        cv.pack()
        app._leaf_shape_canvases[shape] = cv
        draw_fn(cv, shape, 54, 54,
                fill=c['accent'], outline=c['accent_active'])

        # Highlight border when selected
        def _on_select(s=shape, cv=cv):
            # Reset all borders
            for name, other_cv in app._leaf_shape_canvases.items():
                other_cv.configure(
                    highlightbackground=app.colors['bg_medium'],
                    highlightthickness=2)
            # Highlight selected
            cv.configure(
                highlightbackground=app.colors['accent'],
                highlightthickness=2)
            app.shape_extend_var.set(s)
            app._on_leaf_shape_selected()

        cv.bind("<Button-1>", lambda e, fn=_on_select: fn())

        nf = ttk.Frame(cell)
        nf.pack(pady=(2, 0))
        rb = ttk.Radiobutton(nf, text="", variable=app.shape_extend_var,
                             value=shape, command=_on_select)
        rb.pack(side="left")
        # Truncate long names
        display = shape if len(shape) <= 10 else shape[:9] + "…"
        ttk.Label(nf, text=display,
                  font=("Helvetica", 7, "bold")).pack(side="left")


# =============================================================================
# Tab builder
# =============================================================================

def build(app, tab) -> None:
    """Populate the Leaf Completion tab."""

    # 3-column layout: options | original | completed
    main = ttk.Frame(tab)
    main.grid(row=0, column=0, sticky="nsew")
    tab.grid_columnconfigure(0, weight=1)
    tab.grid_rowconfigure(0, weight=1)
    main.grid_columnconfigure(0, weight=0)
    main.grid_columnconfigure(1, weight=1)
    main.grid_columnconfigure(2, weight=1)
    main.grid_rowconfigure(0, weight=1)

    # ── COLUMN 0: Options ────────────────────────────────────────────────────
    sidebar = ttk.Frame(main)
    sidebar.grid(row=0, column=0, sticky='nsew', padx=(0, 8), pady=4)
    action_footer = ttk.Frame(sidebar, padding=4)
    action_footer.pack(side='bottom', fill='x')
    options_region = ScrollRegion(sidebar, padding=4)
    options_region.canvas.configure(width=260)
    options_region.pack(fill='both', expand=True)
    opts = options_region.content

    # Shared state
    app._leaf_shape_canvases = {}
    app.shape_extend_var = tk.StringVar(value="Ellipse")

    # ── Gallery notebook: Geometric | Crop Species ───────────────────────────
    gallery_outer = ttk.LabelFrame(opts, text=" Shape Gallery ", padding=6)
    gallery_outer.pack(fill="x", pady=(0, 8))

    gallery_nb = ttk.Notebook(gallery_outer)
    gallery_nb.pack(fill="both", expand=True)

    # Tab A — Geometric shapes
    geo_outer = ttk.Frame(gallery_nb)
    gallery_nb.add(geo_outer, text=" Geometric ")
    geo_scroll_canvas = tk.Canvas(geo_outer, highlightthickness=0,
                                   bg=app.colors['bg_dark'], height=280)
    geo_sb = ttk.Scrollbar(geo_outer, orient="vertical",
                            command=geo_scroll_canvas.yview)
    geo_scroll_canvas.configure(yscrollcommand=geo_sb.set)
    geo_sb.pack(side="right", fill="y")
    geo_scroll_canvas.pack(side="left", fill="both", expand=True)
    geo_inner = ttk.Frame(geo_scroll_canvas)
    geo_win = geo_scroll_canvas.create_window((0, 0), window=geo_inner, anchor="nw")
    geo_inner.bind("<Configure>",
                   lambda e: geo_scroll_canvas.configure(
                       scrollregion=geo_scroll_canvas.bbox("all")))
    geo_scroll_canvas.bind("<Configure>",
                            lambda e: geo_scroll_canvas.itemconfig(
                                geo_win, width=e.width))
    _build_gallery(geo_inner, app, LEAF_SHAPES, _draw_shape)

    # Tab B — Crop species
    crop_outer = ttk.Frame(gallery_nb)
    gallery_nb.add(crop_outer, text=" Crop Species ")
    crop_scroll_canvas = tk.Canvas(crop_outer, highlightthickness=0,
                                    bg=app.colors['bg_dark'], height=280)
    crop_sb = ttk.Scrollbar(crop_outer, orient="vertical",
                             command=crop_scroll_canvas.yview)
    crop_scroll_canvas.configure(yscrollcommand=crop_sb.set)
    crop_sb.pack(side="right", fill="y")
    crop_scroll_canvas.pack(side="left", fill="both", expand=True)
    crop_inner = ttk.Frame(crop_scroll_canvas)
    crop_win = crop_scroll_canvas.create_window((0, 0), window=crop_inner, anchor="nw")
    crop_inner.bind("<Configure>",
                    lambda e: crop_scroll_canvas.configure(
                        scrollregion=crop_scroll_canvas.bbox("all")))
    crop_scroll_canvas.bind("<Configure>",
                             lambda e: crop_scroll_canvas.itemconfig(
                                 crop_win, width=e.width))
    _build_gallery(crop_inner, app, CROP_SHAPES, _draw_crop)

    # ── Apply Completion controls ────────────────────────────────────────────
    ctrl = ttk.LabelFrame(opts, text=" Apply Completion ", padding=8)
    ctrl.pack(fill="x", pady=(0, 8))

    sel_row = ttk.Frame(ctrl)
    sel_row.pack(fill="x", pady=(0, 6))
    ttk.Label(sel_row, text="Selected:").pack(side="left", padx=(0, 6))
    app._leaf_shape_canvas = tk.Canvas(
        sel_row, width=28, height=28,
        bg=app.colors['bg_dark'],
        highlightthickness=1,
        highlightbackground=app.colors['accent'])
    app._leaf_shape_canvas.pack(side="left", padx=(0, 6))
    app._selected_shape_label = ttk.Label(sel_row, text="Ellipse",
                                           font=("Helvetica", 10, "bold"))
    app._selected_shape_label.pack(side="left")

    app.leaf_fit_area_cost = tk.DoubleVar(value=0.6)
    app.leaf_fit_growth_limit = tk.DoubleVar(value=50.)
    app._leaf_fit_status = tk.StringVar(value='Fits visible tissue while penalizing extra area. Original pixels are kept.')
    for label, variable, low, high, step in (
            ('Added-area cost', app.leaf_fit_area_cost, .05, 5, .1),
            ('Max auto-added %', app.leaf_fit_growth_limit, 0, 200, 5)):
        row = ttk.Frame(ctrl); row.pack(fill='x', pady=3)
        ttk.Label(row, text=label).pack(side='left')
        ttk.Spinbox(row, textvariable=variable, from_=low, to=high, increment=step, width=7).pack(side='right')
    ttk.Label(ctrl, textvariable=app._leaf_fit_status, wraplength=225, style='Muted.TLabel').pack(fill='x', pady=4)
    ttk.Label(ctrl, text='Species are stylized priors, not learned anatomy. Arabidopsis is one leaf + petiole; '
              'Tomato/Potato/Soybean are compound leaves.', wraplength=225, style='Muted.TLabel').pack(fill='x', pady=4)

    app._leaf_preview_btn = ttk.Button(action_footer, text="▶ Preview",
               command=app._preview_leaf_completion, style="Accent.TButton")
    app._leaf_preview_btn.pack(fill="x", pady=(0, 4))

    size_row = ttk.Frame(ctrl)
    size_row.pack(fill="x", pady=(0, 4))
    ttk.Label(size_row, text="Size:").pack(side="left", padx=(0, 4))
    app._leaf_shrink_btn = ttk.Button(size_row, text=" − ", width=3,
                                       command=app._shrink_leaf_shape,
                                       state="disabled")
    app._leaf_shrink_btn.pack(side="left", padx=(0, 2))
    app._leaf_scale_label = ttk.Label(size_row, text="100%", width=5, anchor="center")
    app._leaf_scale_label.pack(side="left", padx=2)
    app._leaf_grow_btn = ttk.Button(size_row, text=" + ", width=3,
                                     command=app._grow_leaf_shape,
                                     state="disabled")
    app._leaf_grow_btn.pack(side="left", padx=(2, 0))
    app._leaf_scale_factor = 1.0

    app._leaf_edit_btn = ttk.Button(ctrl, text="✏ Edit Shape",
                                     command=app._edit_leaf_shape,
                                     state="disabled")
    app._leaf_edit_btn.pack(fill="x", pady=(0, 4))

    app._leaf_update_btn = ttk.Button(action_footer, text="✓ Update Mask",
                                       command=app._apply_leaf_completion,
                                       state="disabled")
    app._leaf_update_btn.pack(fill="x", pady=(0, 4))

    ttk.Button(action_footer, text="✗ Cancel",
               command=app._cancel_leaf_completion).pack(fill="x")

    ttk.Label(opts, text="Select mask → Pick shape → Preview → Update",
              font=("Helvetica", 8), wraplength=200).pack(anchor="w", pady=(4, 0))

    # ── COLUMN 1: Original mask ──────────────────────────────────────────────
    orig_lf = ttk.LabelFrame(main, text=" Original Mask ", padding=8)
    orig_lf.grid(row=0, column=1, sticky="nsew", padx=5, pady=4)
    orig_lf.grid_columnconfigure(0, weight=1)
    orig_lf.grid_rowconfigure(0, weight=1)
    app._leaf_orig_canvas = tk.Canvas(
        orig_lf, width=250, height=250,
        bg=app.colors['canvas_bg'],
        highlightthickness=2,
        highlightbackground=app.colors['bg_medium'])
    app._leaf_orig_canvas.pack(expand=True, fill="both", padx=10, pady=(10, 5))

    # ── COLUMN 2: Completed mask ─────────────────────────────────────────────
    comp_lf = ttk.LabelFrame(main, text=" Completed Mask ", padding=8)
    comp_lf.grid(row=0, column=2, sticky="nsew", padx=(5, 0), pady=4)
    comp_lf.grid_columnconfigure(0, weight=1)
    comp_lf.grid_rowconfigure(0, weight=1)
    app._leaf_comp_canvas = tk.Canvas(
        comp_lf, width=250, height=250,
        bg=app.colors['canvas_bg'],
        highlightthickness=2,
        highlightbackground=app.colors['bg_medium'])
    app._leaf_comp_canvas.pack(expand=True, fill="both", padx=10, pady=(10, 5))

    # ── Zoom controls ────────────────────────────────────────────────────────
    zoom_f = ttk.Frame(main)
    zoom_f.grid(row=1, column=1, columnspan=2, sticky="ew", pady=(0, 4))
    ttk.Label(zoom_f, text="Zoom:", font=("Helvetica", 9)).pack(
        side="left", padx=(10, 5))
    ttk.Button(zoom_f, text=" − ", width=3,
               command=lambda: app._leaf_zoom_by(0.8)).pack(side="left", padx=2)
    app._leaf_zoom_label = ttk.Label(zoom_f, text="100%", width=5, anchor="center")
    app._leaf_zoom_label.pack(side="left", padx=2)
    ttk.Button(zoom_f, text=" + ", width=3,
               command=lambda: app._leaf_zoom_by(1.25)).pack(side="left", padx=2)
    ttk.Button(zoom_f, text="Fit", width=4,
               command=app._leaf_zoom_fit).pack(side="left", padx=(10, 2))
    app._leaf_preview_zoom = 1.0

    # ── Canvas bindings ──────────────────────────────────────────────────────
    app._leaf_orig_canvas.bind("<MouseWheel>", app._leaf_canvas_mousewheel)
    app._leaf_comp_canvas.bind("<MouseWheel>", app._leaf_canvas_mousewheel)
    app._leaf_orig_canvas.bind("<Button-4>", lambda e: app._leaf_zoom_by(1.1))
    app._leaf_orig_canvas.bind("<Button-5>", lambda e: app._leaf_zoom_by(0.9))
    app._leaf_comp_canvas.bind("<Button-4>", lambda e: app._leaf_zoom_by(1.1))
    app._leaf_comp_canvas.bind("<Button-5>", lambda e: app._leaf_zoom_by(0.9))
    app._leaf_comp_canvas.bind("<ButtonPress-1>",  app._leaf_drag_start)
    app._leaf_comp_canvas.bind("<B1-Motion>",       app._leaf_drag_move)
    app._leaf_comp_canvas.bind("<ButtonRelease-1>", app._leaf_drag_end)

    # ── Position + Rotation controls ─────────────────────────────────────────
    adj_f = ttk.Frame(main)
    adj_f.grid(row=2, column=1, columnspan=2, sticky="ew", pady=(0, 4))
    ttk.Label(adj_f, text="Position:", font=("Helvetica", 9)).pack(
        side="left", padx=(10, 5))
    app._leaf_offset_label = ttk.Label(adj_f, text="(0, 0)", width=8, anchor="center")
    app._leaf_offset_label.pack(side="left", padx=2)
    ttk.Button(adj_f, text="Reset", width=4,
               command=app._leaf_reset_position).pack(side="left", padx=(5, 2))
    ttk.Separator(adj_f, orient="vertical").pack(side="left", padx=8, fill="y", pady=2)
    ttk.Label(adj_f, text="Rotate:", font=("Helvetica", 9)).pack(side="left", padx=(0, 5))
    ttk.Button(adj_f, text=" ↶ ", width=3,
               command=lambda: app._leaf_rotate(-5)).pack(side="left", padx=2)
    app._leaf_rotation_label = ttk.Label(adj_f, text="0°", width=5, anchor="center")
    app._leaf_rotation_label.pack(side="left", padx=2)
    ttk.Button(adj_f, text=" ↷ ", width=3,
               command=lambda: app._leaf_rotate(5)).pack(side="left", padx=2)
    ttk.Button(adj_f, text="Reset", width=4,
               command=app._leaf_reset_rotation).pack(side="left", padx=(5, 2))
    ttk.Label(adj_f, text="(Drag to move)",
              font=("Helvetica", 8)).pack(side="left", padx=(12, 0))

    # ── Stats label ──────────────────────────────────────────────────────────
    app._leaf_stats_label = ttk.Label(main, text="Select a mask to preview",
                                       font=("Helvetica", 9))
    app._leaf_stats_label.grid(row=1, column=0, columnspan=3,
                                sticky="w", pady=(4, 0))

    # ── State init ───────────────────────────────────────────────────────────
    app._leaf_shape_offset    = [0, 0]
    app._leaf_drag_start_pos  = None
    app._leaf_rotation_offset = 0
    app._pending_leaf_completion = None

    app.root.after(100, app._update_leaf_shape_preview)
    app.root.after(100, app._on_leaf_shape_selected)
