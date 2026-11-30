"""Two-point ruler calibration in source-image coordinates, independent of zoom."""

from dataclasses import dataclass
import math
import tkinter as tk
from tkinter import ttk, messagebox


@dataclass(frozen=True)
class ImageCanvasTransform:
    width: int
    height: int
    left: float
    top: float
    rendered_width: int
    rendered_height: int

    def to_image(self, x, y):
        ix = (x - self.left) * self.width / self.rendered_width
        iy = (y - self.top) * self.height / self.rendered_height
        if not (0 <= ix <= self.width and 0 <= iy <= self.height):
            return None
        return ix, iy

    def to_canvas(self, point):
        x, y = point
        return (self.left + x * self.rendered_width / self.width,
                self.top + y * self.rendered_height / self.height)


def reference_scale(start, end, length_mm):
    """Return (source pixel distance, px/mm); never accept a degenerate ruler."""
    distance = math.hypot(end[0] - start[0], end[1] - start[1])
    if not math.isfinite(distance) or distance < 1:
        raise ValueError('Draw a reference line at least one image pixel long.')
    if isinstance(length_mm, bool):
        raise ValueError('Enter a positive, finite reference length in mm.')
    try:
        length = float(length_mm)
    except (ValueError, TypeError):
        raise ValueError('Enter a positive, finite reference length in mm.') from None
    if not math.isfinite(length) or length <= 0:
        raise ValueError('Enter a positive, finite reference length in mm.')
    scale = distance / length
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('The reference produces an invalid scale.')
    return distance, scale


class ScaleTool:
    def __init__(self, app):
        self.app = app
        self.source = None
        self.start = self.end = None
        self.dialog = None
        self._second_click = False
        self._press_canvas = None
        ttk.Button(app._measurement_controls, text='Draw ruler line',
                   command=self.activate).pack(fill='x', pady=3, before=app.phenotypes.scale_row)
        app.root.bind('<Escape>', self._escape, add='+')

    def _source_image(self):
        return self.app.sr.img_color if self.app.sr is not None else self.app.img

    def activate(self):
        if hasattr(self.app, 'roi_tools'):
            self.app.roi_tools.cancel()
        source = self._source_image()
        if source is None:
            self.app._scale_mode.set(False)
            messagebox.showwarning('Ruler calibration', 'Open an image first. Masks are not required.',
                                   parent=self.app.root)
            return
        self.cancel()
        app = self.app
        app.workspace.pages.select(app.workspace.segment_page)
        app._crop_mode.set(False)
        app._clear_crop_overlay()
        app._update_crop_buttons()
        app._edit_mode.set('none')
        app._pick_mode.set(False)
        app._color_pick_active = False
        app._drag_start = None
        self.source = source
        self._path = str(app.img_path or '')
        self._working_image = app.img
        if app._img_for_preview is not source:
            app._fit_mode = True
            app._zoom = 1.0
            app._pan = [0, 0]
        app._scale_mode.set(True)
        app.show_image(source)
        app._bind_canvas_events()
        app.workspace.canvas_hint.configure(text='Scale: drag a ruler line, or click both ends. Esc cancels.')
        app.set_status('Draw along a known ruler length in the same plane as the plant.', 'info')

    def toggle(self):
        if self.app._scale_mode.get():
            self.activate()
        else:
            self.cancel()

    def _valid_context(self):
        return (self.source is not None and self.app._img_for_preview is self.source
                and self._source_image() is self.source
                and self.app.img is self._working_image
                and str(self.app.img_path or '') == self._path)

    def on_render(self):
        if self.source is not None and not self._valid_context():
            self.cancel()

    def transform(self):
        if not self._valid_context():
            return None
        box = self.app.canvas.bbox(self.app._tk_img_id)
        if not box:
            return None
        left, top, right, bottom = box
        h, w = self.source.shape[:2]
        # The actual image-item bounds include Tk's rounding of odd dimensions.
        return ImageCanvasTransform(w, h, left, top, right - left, bottom - top)

    def bind_canvas(self):
        canvas = self.app.canvas
        canvas.configure(cursor='tcross')
        canvas.bind('<ButtonPress-1>', self.press)
        canvas.bind('<B1-Motion>', self.motion)
        canvas.bind('<Motion>', self.motion)
        canvas.bind('<ButtonRelease-1>', self.release)
        canvas.bind('<MouseWheel>', self.app._on_wheel)
        canvas.bind('<Button-4>', lambda e: self.app._on_wheel(e, +120))
        canvas.bind('<Button-5>', lambda e: self.app._on_wheel(e, -120))

    def _point(self, event):
        transform = self.transform()
        return transform.to_image(event.x, event.y) if transform else None

    def press(self, event):
        point = self._point(event)
        self._press_canvas = None
        if point is None:
            self.app.set_status('Place both ruler endpoints inside the image.', 'warning')
            return 'break'
        self._second_click = self.start is not None
        self._press_canvas = (event.x, event.y)
        if self.start is None:
            self.start = point
        self.end = point
        self.draw_overlay()
        return 'break'

    def motion(self, event):
        if self.start is not None and self.app._scale_mode.get():
            point = self._point(event)
            if point is not None:
                self.end = point
                self.draw_overlay()
        return 'break'

    def release(self, event):
        if self._press_canvas is None:
            return 'break'
        moved = math.hypot(event.x - self._press_canvas[0], event.y - self._press_canvas[1])
        self._press_canvas = None
        point = self._point(event)
        if point is None:
            self.app.set_status('Endpoint outside image. Click the second ruler endpoint inside the image.', 'warning')
            return 'break'
        self.end = point
        self.draw_overlay()
        if self._second_click or moved >= 3:
            try:
                reference_scale(self.start, self.end, 1)
            except ValueError as exc:
                self.app.set_status(str(exc), 'warning')
                return 'break'
            self.app._scale_mode.set(False)
            self.app._bind_canvas_events()
            self._open_dialog()
        return 'break'

    def draw_overlay(self):
        canvas = self.app.canvas
        canvas.delete('scale_reference')
        transform = self.transform()
        if transform is None or self.start is None or self.end is None:
            return
        a, b = transform.to_canvas(self.start), transform.to_canvas(self.end)
        tag = 'scale_reference'
        canvas.create_line(*a, *b, width=5, fill='#142a30', tags=tag)
        canvas.create_line(*a, *b, width=2, fill='#5ce0c0', tags=tag)
        for x, y in (a, b):
            canvas.create_oval(x-4, y-4, x+4, y+4, fill='#5ce0c0', outline='#142a30', tags=tag)
        distance = math.hypot(self.end[0]-self.start[0], self.end[1]-self.start[1])
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        x = min(max((a[0]+b[0])/2, 70), max(70, cw-70))
        y = min(max((a[1]+b[1])/2-18, 14), max(14, ch-14))
        label = canvas.create_text(x, y, text=f'{distance:.2f} px', fill='#ffffff', tags=tag)
        box = canvas.bbox(label)
        background = canvas.create_rectangle(box[0]-6, box[1]-3, box[2]+6, box[3]+3,
                                             fill='#142a30', outline='', tags=tag)
        canvas.tag_lower(background, label)

    def _open_dialog(self):
        dialog = self.dialog = tk.Toplevel(self.app.root)
        dialog.title('Calibrate image scale')
        dialog.transient(self.app.root)
        dialog.resizable(False, False)
        body = ttk.Frame(dialog, padding=20)
        body.pack(fill='both', expand=True)
        distance, _ = reference_scale(self.start, self.end, 1)
        ttk.Label(body, text='RULER CALIBRATION', style='Heading.TLabel').pack(anchor='w')
        ttk.Label(body, text=f'Measured line: {distance:.4f} original-image pixels').pack(anchor='w', pady=(10, 8))
        ttk.Label(body, text='Real length of this line (mm)').pack(anchor='w')
        self.length_var = tk.StringVar(value='')
        entry = ttk.Entry(body, textvariable=self.length_var, width=24)
        entry.pack(fill='x', pady=5)
        self.result_var = tk.StringVar()
        ttk.Label(body, textvariable=self.result_var, wraplength=360).pack(anchor='w', pady=6)
        ttk.Label(body, text='Use a long reference in the same plane as the plant.\n'
                  'One scale cannot correct perspective or lens distortion.',
                  style='Muted.TLabel', wraplength=360).pack(anchor='w', pady=8)
        actions = ttk.Frame(body)
        actions.pack(fill='x', pady=(8, 0))
        self.apply_button = ttk.Button(actions, text='Apply calibration', command=self.apply)
        self.apply_button.pack(side='left')
        ttk.Button(actions, text='Redraw', command=self.activate).pack(side='left', padx=5)
        ttk.Button(actions, text='Cancel', command=self.cancel).pack(side='left')
        self.length_var.trace_add('write', lambda *_: self._update_result())
        self._update_result()
        dialog.protocol('WM_DELETE_WINDOW', self.cancel)
        dialog.bind('<Return>', lambda _e: self.apply())
        dialog.bind('<Escape>', self._escape)
        dialog.grab_set()
        entry.focus_set()

    def _update_result(self):
        try:
            _, scale = reference_scale(self.start, self.end, self.length_var.get())
        except ValueError as exc:
            self.result_var.set(str(exc))
            self.apply_button.configure(state='disabled')
        else:
            self.result_var.set(f'Scale: {scale:.6g} px/mm')
            self.apply_button.configure(state='normal')

    def apply(self):
        if not self._valid_context():
            self.cancel()
            return False
        try:
            _, scale = reference_scale(self.start, self.end, self.length_var.get())
        except ValueError:
            self._update_result()
            return False
        panel = self.app.phenotypes
        previous = panel.scale_var.get()
        panel.scale_var.set(repr(scale))
        if not panel.apply_calibration():
            panel.scale_var.set(previous)
            return False
        self.cancel()
        self.app.set_status(f'Image calibrated: {scale:.6g} px/mm. Phenotype measurements updated.', 'success')
        return True

    def _escape(self, _event):
        if self.source is not None:
            self.cancel()
            return 'break'

    def cancel(self):
        self.source = self.start = self.end = None
        self._press_canvas = None
        self.app._scale_mode.set(False)
        if self.dialog is not None:
            if self.dialog.winfo_exists():
                self.dialog.grab_release()
                self.dialog.destroy()
            self.dialog = None
        self.app.canvas.delete('scale_reference')
        self.app.workspace.canvas_hint.configure(text='Drag to pan  /  Scroll to zoom')
        self.app._bind_canvas_events()
        if hasattr(self.app, 'measurement_overlay'):
            self.app.measurement_overlay.draw()
        if hasattr(self.app, 'roi_tools'):
            self.app.roi_tools.draw()
