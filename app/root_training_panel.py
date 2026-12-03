"""General binary-label review, native tiled training and explicit HPC export.

Legacy module/class names and saved formats remain compatible with root pilots.
"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from compute_devices import resolve_device
from device_widgets import DeviceDropdown
from root_dataset import (child, digest, entry_paths, load_manifest, prepare_dataset,
                          reviewed_entries, save_review)
from root_hpc import DEFAULT_ENV, DEFAULT_REMOTE, export_job
from root_label_tools import MaskEditHistory, brush_patch, rectangle_bounds, small_components
from workspace_ui import Disclosure, FlowRow


class RootLabelReview:
    """Viewport rendering preserves native label coordinates while zooming/painting."""

    def __init__(self, panel, entry):
        self.panel, self.entry = panel, entry
        self.work, self.source = panel.work.get(), panel.source.get()
        image, mask = entry_paths(self.work, panel.data, entry, self.source)
        self.image_path, self.mask_path = image, mask
        self.image_digest, self.mask_digest = digest(image), digest(mask)
        self.foreground_name=getattr(panel,'foreground_name','root')
        with Image.open(image) as im: self.image = im.convert('RGB')
        if entry.get('negative'):
            self.mask=np.zeros((self.image.height,self.image.width),bool)
        else:
            with Image.open(mask) as im: self.mask = np.asarray(im.convert('L')).copy() > 0
        if self.mask.shape != (self.image.height, self.image.width):
            raise ValueError('Mask/image dimensions differ. No automatic resizing is allowed.')
        self.context_mask=None
        for relative in entry.get('context_masks',[]):
            with Image.open(child(self.work,relative)) as im: other=np.asarray(im.convert('L'))>0
            if other.shape!=self.mask.shape:raise ValueError('Another object mask has mismatched dimensions.')
            if self.context_mask is None:self.context_mask=np.zeros_like(self.mask)
            self.context_mask |= other
        self.window = tk.Toplevel(panel.app.root)
        self.window.title('Review '+self.foreground_name+' label - '+entry['image']+' / '+Path(entry['mask']).name)
        self.window.geometry('1080x800')
        self.window.columnconfigure(0, weight=1); self.window.rowconfigure(1, weight=1)
        self.mode = tk.StringVar(value='Pan'); self.radius = tk.IntVar(value=5)
        self.brush_shape = tk.StringVar(value='Round'); self.min_area = tk.IntVar(value=50)
        self.edit_status = tk.StringVar(value='Pink = active mask; cyan = other object masks. Edits are not saved until approval.')
        self.overlay = tk.BooleanVar(value=True); self.confirm = tk.BooleanVar(value=False)
        self.scale = None; self.offset = [0., 0.]; self.last = None; self.fitting = True
        self.history = MaskEditHistory(); self.rectangle_start = self.rectangle_end = None
        self.pointer = None; self.filter_preview = None; self.filter_busy = False
        self.filter_events = queue.Queue(); self.filter_generation = 0; self.filter_poll = None
        self.closed = False
        bar = FlowRow(self.window); bar.grid(row=0, column=0, sticky='ew', padx=8, pady=8)
        for name in ('Pan', 'Add root', 'Erase', 'Erase rectangle'):
            title='Add '+self.foreground_name if name=='Add root' else name
            ttk.Radiobutton(bar, text=title, variable=self.mode, value=name).pack(side='left', padx=4)
        ttk.Label(bar, text='Brush').pack(side='left')
        ttk.Combobox(bar, textvariable=self.brush_shape, values=('Round','Square'), state='readonly', width=8).pack(side='left')
        ttk.Label(bar, text='Radius (source px)').pack(side='left')
        ttk.Spinbox(bar, textvariable=self.radius, from_=1, to=1000, width=5).pack(side='left')
        ttk.Button(bar, text='Undo edit', command=self.undo_edit).pack(side='left', padx=4)
        ttk.Button(bar, text='Fit', command=self.fit).pack(side='left', padx=4)
        ttk.Button(bar, text='+', command=lambda: self.zoom(2)).pack(side='left')
        ttk.Button(bar, text='-', command=lambda: self.zoom(.5)).pack(side='left')
        ttk.Checkbutton(bar, text='Overlay', variable=self.overlay, command=self.render).pack(side='left')
        self.canvas = tk.Canvas(self.window, bg='#252c29', highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky='nsew')
        self.canvas.bind('<Configure>', lambda e: self.fit() if self.fitting else self.render())
        self.canvas.bind('<ButtonPress-1>', self.press)
        self.canvas.bind('<B1-Motion>', self.drag)
        self.canvas.bind('<ButtonRelease-1>', self.release)
        self.canvas.bind('<Motion>', self.hover)
        self.canvas.bind('<Leave>', self.leave_canvas)
        self.window.bind('<Escape>', lambda e:self.cancel_gesture())
        self.window.bind('<Control-z>', lambda e:(self.undo_edit(),'break')[-1])
        self.window.bind('<Command-z>', lambda e:(self.undo_edit(),'break')[-1])
        self.window.bind('<Destroy>', self.close, add='+')
        self.mode.trace_add('write', lambda *_:self.cancel_gesture())
        self.radius.trace_add('write', lambda *_:self.draw_cursor())
        self.brush_shape.trace_add('write', lambda *_:self.draw_cursor())
        self.min_area.trace_add('write', lambda *_:self.discard_filter())
        footer = ttk.Frame(self.window, padding=10); footer.grid(row=2, column=0, sticky='ew')
        cleanup = FlowRow(footer); cleanup.pack(fill='x', pady=(0,6))
        ttk.Label(cleanup, text='Keep connected regions >= (px area)').pack(side='left')
        ttk.Spinbox(cleanup, textvariable=self.min_area, from_=0, to=10000000, width=9).pack(side='left', padx=5)
        ttk.Button(cleanup, text='Preview size filter', command=self.preview_filter).pack(side='left', padx=4)
        self.apply_filter_button = ttk.Button(cleanup, text='Apply filter', command=self.apply_filter, state='disabled')
        self.apply_filter_button.pack(side='left', padx=4)
        ttk.Button(cleanup, text='Discard preview', command=self.discard_filter).pack(side='left', padx=4)
        warning = ttk.Label(footer, text='Size filtering is optional: detached foreground fragments may be small too. '
                            'Touching/crossing objects can share one region; attached background needs manual erasing.', wraplength=1000)
        warning.pack(anchor='w')
        edit_message = ttk.Label(footer, textvariable=self.edit_status, wraplength=1000)
        edit_message.pack(anchor='w', pady=3)
        footer.bind('<Configure>',lambda e:[label.configure(wraplength=max(200,e.width-20))
                                            for label in (warning,edit_message)])
        acknowledgment=('I inspected this mask and labelled ALL target instances in this image; cyan masks are other objects.'
                        if hasattr(panel,'save_label') else 'I inspected this label, including fine details and background artifacts')
        ttk.Checkbutton(footer, text=acknowledgment,
                        variable=self.confirm).pack(anchor='w', pady=5)
        buttons = FlowRow(footer); buttons.pack(fill='x')
        ttk.Button(buttons, text='Import corrected binary mask', command=self.import_mask).pack(side='left')
        ttk.Button(buttons, text='Save and approve', command=self.approve, style='Accent.TButton').pack(side='left', padx=8)
        ttk.Button(buttons, text='Approve + next', command=lambda:self.approve(next_label=True)).pack(side='left', padx=4)
        ttk.Button(buttons, text=getattr(panel,'reject_text','Reject image'), command=self.reject).pack(side='left')
        ttk.Button(buttons, text='Cancel', command=self.window.destroy).pack(side='left', padx=8)

    def fit(self):
        self.cancel_gesture(redraw=False)
        self.fitting = True
        w, h = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        self.scale = min(w/self.image.width, h/self.image.height)
        self.offset = [(w-self.image.width*self.scale)/2, (h-self.image.height*self.scale)/2]
        self.render()

    def zoom(self, factor):
        self.cancel_gesture(redraw=False)
        if self.scale is None: self.fit()
        self.fitting = False
        cx, cy = self.canvas.winfo_width()/2, self.canvas.winfo_height()/2
        new = min(16., max(.01, self.scale*factor)); ratio = new/self.scale
        self.offset = [cx+(self.offset[0]-cx)*ratio, cy+(self.offset[1]-cy)*ratio]
        self.scale = new; self.render()

    def point(self, event):
        return ((event.x-self.offset[0])/self.scale, (event.y-self.offset[1])/self.scale)

    def press(self, event):
        self.cancel_gesture(redraw=False)
        self.pointer = (event.x,event.y)
        self.last = (event.x, event.y)
        if self.mode.get() == 'Erase rectangle':
            self.rectangle_start = self.rectangle_end = self.point(event)
            self.render()
        elif self.mode.get() in ('Add root','Erase'):
            self.history.begin(); self.paint(event, event)

    def drag(self, event):
        if self.last is None: return
        self.pointer = (event.x,event.y)
        if self.mode.get() == 'Pan':
            self.fitting = False
            self.offset[0] += event.x-self.last[0]; self.offset[1] += event.y-self.last[1]
            self.render()
        elif self.mode.get() == 'Erase rectangle':
            self.rectangle_end = self.point(event); self.render()
        else:
            previous = type('Point', (), dict(x=self.last[0], y=self.last[1]))()
            self.paint(previous, event)
        self.last = (event.x, event.y)

    def release(self, event):
        if self.rectangle_start is not None:
            box = rectangle_bounds(self.rectangle_start, self.point(event), self.mask.shape)
            if box:
                x0,y0,x1,y1 = box
                if self.mask[y0:y1,x0:x1].any():
                    self.history.begin(); self.history.capture(self.mask,box)
                    self.mask[y0:y1,x0:x1] = False
                    self.mark_changed(f'Erased rectangle {x1-x0} x {y1-y0} source pixels. Undo edit restores it.')
        self.history.end(); self.rectangle_start = self.rectangle_end = None; self.last = None
        self.render()

    def cancel_gesture(self, redraw=True):
        self.history.end(); self.rectangle_start = self.rectangle_end = None; self.last = None
        if redraw and self.scale: self.render()

    def mark_changed(self, message):
        self.confirm.set(False)
        self.discard_filter(redraw=False)
        self.edit_status.set(message)

    def paint(self, start, end):
        try:
            box, patch = brush_patch(self.mask, self.point(start), self.point(end), self.radius.get(),
                                     self.brush_shape.get(), self.mode.get()=='Add root')
        except (ValueError,tk.TclError): return
        if box is None: return
        x0,y0,x1,y1 = box
        if np.array_equal(self.mask[y0:y1,x0:x1],patch): return
        standalone = self.history.active is None
        if standalone: self.history.begin()
        self.history.capture(self.mask,box); self.mask[y0:y1,x0:x1] = patch
        if standalone: self.history.end()
        self.mark_changed('Mask changed. Undo edit restores the previous stroke.'); self.render()

    def undo_edit(self):
        self.cancel_gesture(redraw=False)
        if self.history.undo(self.mask):
            self.mark_changed('Previous mask edit restored. Inspect again before approval.')
            self.render()
        else: self.edit_status.set('Nothing to undo (history retains up to 30 edits / 64 MiB).')

    def hover(self, event):
        self.pointer = (event.x,event.y); self.draw_cursor()

    def leave_canvas(self, event):
        self.pointer = None; self.canvas.delete('brush-cursor')

    def draw_cursor(self):
        self.canvas.delete('brush-cursor')
        if not self.pointer or not self.scale or self.mode.get() not in ('Add root','Erase'): return
        try: radius = self.radius.get()
        except tk.TclError: return
        if not 1 <= radius <= 1000: return
        x,y = self.pointer; r = (radius+.5)*self.scale
        method = self.canvas.create_oval if self.brush_shape.get()=='Round' else self.canvas.create_rectangle
        method(x-r,y-r,x+r,y+r,outline='#6fe1c2' if self.mode.get()=='Add root' else '#ffb45b',
               width=2,tags='brush-cursor')

    def preview_filter(self):
        if self.filter_busy:
            self.edit_status.set('Size analysis is already running; wait for it to finish.'); return
        self.cancel_gesture(redraw=False)
        try:
            minimum = self.min_area.get()
            if minimum < 0: raise ValueError('Component area must be nonnegative.')
        except (ValueError,tk.TclError) as exc:
            messagebox.showerror('Size filter',str(exc),parent=self.window); return
        self.discard_filter(redraw=False)
        generation = self.filter_generation; snapshot = self.mask.copy(); self.filter_busy = True
        self.edit_status.set('Analyzing connected regions... No mask pixels have been changed.')
        def worker():
            try: self.filter_events.put((generation,small_components(snapshot,minimum),None))
            except Exception as exc: self.filter_events.put((generation,None,str(exc)))
        threading.Thread(target=worker,daemon=True).start()
        self.filter_poll = self.window.after(50,self.poll_filter)

    def poll_filter(self):
        self.filter_poll = None
        if self.closed: return
        try: generation,result,error = self.filter_events.get_nowait()
        except queue.Empty:
            self.filter_poll = self.window.after(50,self.poll_filter); return
        self.filter_busy = False
        if generation != self.filter_generation:
            self.edit_status.set('Mask or size setting changed; discarded stale filter result. Preview again.'); return
        if error:
            self.edit_status.set('Size filter failed: '+error); return
        self.filter_preview = result
        self.apply_filter_button.configure(state='normal' if result['removed_pixels'] else 'disabled')
        self.edit_status.set(f"AMBER preview: remove {result['removed_components']:,} of {result['components']:,} regions "
                             f"({result['removed_pixels']:,} pixels), each below {result['min_area']:,} px area. "
                             'Inspect, then Apply or Discard. Nothing changed yet.')
        self.render()

    def discard_filter(self, redraw=True):
        self.filter_generation += 1; self.filter_preview = None
        self.apply_filter_button.configure(state='disabled')
        if redraw:
            self.edit_status.set('Size preview cleared. No filter changes applied.')
            if self.scale: self.render()

    def apply_filter(self):
        if not self.filter_preview or not self.filter_preview['removed_pixels']: return
        removed = self.filter_preview['removed']; count = self.filter_preview['removed_components']
        self.cancel_gesture(redraw=False)
        self.history.begin(); self.history.capture(self.mask,(0,0,self.image.width,self.image.height))
        self.mask[removed] = False; self.history.end()
        self.mark_changed(f'Removed {count:,} small regions. Detached foreground may be removed too; inspect or Undo edit.')
        self.render()

    def close(self, event):
        if event.widget is not self.window: return
        self.closed = True; self.filter_generation += 1
        if self.filter_poll:
            try: self.window.after_cancel(self.filter_poll)
            except tk.TclError: pass

    def render(self):
        if not self.scale: return
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        x0 = max(0, int(-self.offset[0]/self.scale)); y0 = max(0, int(-self.offset[1]/self.scale))
        x1 = min(self.image.width, int((cw-self.offset[0])/self.scale)+1)
        y1 = min(self.image.height, int((ch-self.offset[1])/self.scale)+1)
        self.canvas.delete('all')
        if x1 <= x0 or y1 <= y0: return
        size = (max(1, round((x1-x0)*self.scale)), max(1, round((y1-y0)*self.scale)))
        rgb = np.asarray(self.image.crop((x0, y0, x1, y1)).convert('RGB').resize(size)).copy()
        if self.overlay.get():
            if self.context_mask is not None:
                others=np.asarray(Image.fromarray(self.context_mask[y0:y1,x0:x1]).resize(size,Image.Resampling.NEAREST))>0
                rgb[others]=(.45*rgb[others]+.55*np.array([40,185,200])).astype(np.uint8)
            m = Image.fromarray(self.mask[y0:y1, x0:x1]).resize(size, Image.Resampling.NEAREST)
            binary = np.asarray(m) > 0
            rgb[binary] = (.4*rgb[binary]+.6*np.array([215, 55, 145])).astype(np.uint8)
        if self.filter_preview is not None:
            removed = self.filter_preview['removed'][y0:y1,x0:x1]
            amber = np.asarray(Image.fromarray(removed).resize(size,Image.Resampling.NEAREST)) > 0
            rgb[amber] = (.25*rgb[amber]+.75*np.array([255,160,35])).astype(np.uint8)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.create_image(self.offset[0]+x0*self.scale, self.offset[1]+y0*self.scale,
                                 image=self.photo, anchor='nw')
        if self.rectangle_start is not None and self.rectangle_end is not None:
            x,y = self.rectangle_start; xx,yy = self.rectangle_end
            self.canvas.create_rectangle(self.offset[0]+x*self.scale,self.offset[1]+y*self.scale,
                                          self.offset[0]+xx*self.scale,self.offset[1]+yy*self.scale,
                                          outline='#ffb45b',dash=(6,3),width=2,tags='erase-box')
        self.draw_cursor()

    def import_mask(self):
        path = filedialog.askopenfilename(parent=self.window, title='Same-size corrected binary mask',
                                          filetypes=[('Binary mask', '*.png *.tif *.tiff')])
        if not path: return
        try:
            with Image.open(path) as im:
                if im.size != self.image.size or im.mode not in ('1', 'L'):
                    raise ValueError('Import an exactly same-size grayscale binary mask.')
                a = np.asarray(im)
                if not set(np.unique(a).tolist()) <= {0, 1, 255, False, True}:
                    raise ValueError('Use only binary mask values 0/255 (or 0/1).')
                imported = a > 0
            if not np.array_equal(self.mask,imported):
                self.cancel_gesture(redraw=False)
                self.history.begin();self.history.capture(self.mask,(0,0,self.image.width,self.image.height))
                self.mask = imported.copy();self.history.end()
                self.mark_changed('Imported corrected mask. Undo edit restores the previous mask.')
            self.render()
        except Exception as exc: messagebox.showerror('Label review', str(exc), parent=self.window)

    def approve(self, next_label=False):
        if self.filter_busy or self.filter_preview is not None:
            messagebox.showwarning('Review required','Finish size analysis and Apply or Discard its preview before approval.',parent=self.window)
            return
        if not self.confirm.get():
            messagebox.showwarning('Review required', 'Inspect the label and check the review acknowledgment.', parent=self.window)
            return
        try:
            if digest(self.image_path)!=self.image_digest or digest(self.mask_path)!=self.mask_digest:
                raise ValueError('Image or saved label changed while reviewing. Reopen and inspect it again.')
            if hasattr(self.panel,'save_label'):self.panel.save_label(self.entry,self.mask)
            else:save_review(self.work, self.entry['id'], mask=self.mask, source_root=self.source)
            self.panel.reload(); self.window.destroy()
            if next_label:
                pending=[e for e in self.panel.data['entries'] if e['review']=='unreviewed']
                if pending:
                    self.panel.tree.selection_set(pending[0]['id']);self.panel.tree.see(pending[0]['id'])
                    self.panel.review()
        except Exception as exc: messagebox.showerror('Label review', str(exc), parent=self.window)

    def reject(self):
        if hasattr(self.panel,'reject_label'):self.panel.reject_label(self.entry)
        else:save_review(self.work, self.entry['id'], approved=False, source_root=self.source)
        self.panel.reload(); self.window.destroy()


class RootTrainingPanel:
    """General native-resolution pixel training; legacy name/files stay compatible."""
    foreground_name='foreground'

    def __init__(self, app, parent, train_parent=None, use_parent=None):
        self.app = app; self.frame = ttk.Frame(parent); self.frame.pack(fill='both', expand=True)
        self.train_frame=self.frame if train_parent is None else ttk.Frame(train_parent)
        self.use_frame=self.frame if use_parent is None else ttk.Frame(use_parent)
        if train_parent is not None:self.train_frame.pack(fill='both',expand=True)
        if use_parent is not None:self.use_frame.pack(fill='both',expand=True)
        project = Path(__file__).resolve().parents[1]
        source = project/'root_images' if (project/'root_images').is_dir() else Path.home()/'Downloads/root_images'
        self.source = tk.StringVar(value=str(source))
        self.work = tk.StringVar(value=str(project/'root_dataset'))
        self.run = tk.StringVar(value=str(project/'root_runs/pilot'))
        self.remote = tk.StringVar(value=DEFAULT_REMOTE)
        self.remote_env = tk.StringVar(value=DEFAULT_ENV)
        self.partition = tk.StringVar(value='gpu_partners'); self.qos = tk.StringVar(value='short_gpu')
        self.gres = tk.StringVar(value='gpu:rtx_6000_pro:1'); self.walltime = tk.StringVar(value='01:55:00')
        self.limit = tk.IntVar(value=48); self.threshold = tk.IntVar(value=205)
        self.steps = tk.IntVar(value=1000); self.tile = tk.IntVar(value=512); self.batch = tk.IntVar(value=2)
        self.every = tk.IntVar(value=100); self.count = tk.IntVar(value=3)
        self.lr = tk.DoubleVar(value=.0001); self.connectivity = tk.DoubleVar(value=0.)
        self.seed = tk.IntVar(value=0); self.arch = tk.StringVar(value='unet_resnet34')
        self.device = tk.StringVar(value='auto'); self.resume = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value='Prepare a small pilot, correct labels, then export a Slurm job. No automatic submission.')
        self.checkpoint = tk.StringVar(); self.data = None
        self.events = queue.Queue(); self.busy = False; self.process = None; self.closed = False
        self.photo = None; self._preview_stamp = None
        self._augmentation_preview_index = 0
        self._build(); self._poll_id = app.root.after(250, self.poll)
        self.frame.bind('<Destroy>', self.destroy, add='+')
        if (Path(self.work.get())/'manifest.json').is_file():self.reload()

    def _build(self):
        f = self.frame; f.columnconfigure(1, weight=1)
        ttk.Label(f, text='BINARY MASK DATASET / ANY FOREGROUND SHAPE', style='Heading.TLabel').grid(row=0, column=0, columnspan=3, sticky='w')
        ttk.Label(f, text='One aligned foreground mask per image, including explicit empty masks. '
                  'Leaves, roots, lesions, kernels or other shapes use the same workflow. Review every label before training.', wraplength=850).grid(row=1, column=0, columnspan=3, sticky='ew', pady=8)
        for row, label, var in ((2,'Original images',self.source),(3,'Reviewed label workspace',self.work)):
            ttk.Label(f,text=label).grid(row=row,column=0,sticky='w',pady=4)
            ttk.Entry(f,textvariable=var).grid(row=row,column=1,sticky='ew',padx=6)
            ttk.Button(f,text='Choose',command=lambda v=var:self.choose(v)).grid(row=row,column=2)
        settings=ttk.Frame(f); settings.grid(row=5,column=0,columnspan=3,sticky='ew',pady=8)
        for i,(label,var,lo,hi) in enumerate((('Pilot images',self.limit,3,500),('Threshold proposal',self.threshold,0,255),('Split seed',self.seed,0,99999))):
            ttk.Label(settings,text=label).grid(row=0,column=i*2,sticky='e')
            ttk.Spinbox(settings,textvariable=var,from_=lo,to=hi,width=7).grid(row=0,column=i*2+1,padx=6)
        actions=FlowRow(f);actions.grid(row=6,column=0,columnspan=3,sticky='ew',pady=6)
        for label,callback in (('Prepare pilot labels',self.prepare),('Open existing labels',self.reload),('Review selected label',self.review),('Verify reviewed splits',self.verify)):
            ttk.Button(actions,text=label,command=callback).pack(side='left',padx=4)
        self.tree=ttk.Treeview(f,columns=('split','review','group'),height=7,selectmode='browse')
        self.tree.heading('#0',text='Image / collection');self.tree.column('#0',width=390)
        for col,width in (('split',55),('review',90),('group',160)):
            self.tree.heading(col,text=col.title());self.tree.column(col,width=width)
        self.tree.grid(row=7,column=0,columnspan=3,sticky='ew'); self.tree.bind('<Double-1>',lambda e:self.review())
        sb=ttk.Scrollbar(f,orient='vertical',command=self.tree.yview); sb.grid(row=7,column=3,sticky='ns')
        self.tree.configure(yscrollcommand=sb.set)
        ttk.Label(f,text='Groups are conservative filename guesses. Verify sample/repeated-view IDs in manifest.json before training.',
                  style='Muted.TLabel',wraplength=850).grid(row=8,column=0,columnspan=3,sticky='ew',pady=6)
        ttk.Label(f,textvariable=self.status,wraplength=850).grid(row=9,column=0,columnspan=3,sticky='ew',pady=6)
        training=self.train_frame;training.columnconfigure(1,weight=1)
        ttk.Label(training,text='U-Net: pixel segmentation / native-resolution tiles',style='Heading.TLabel').grid(row=0,column=0,columnspan=3,sticky='w')
        ttk.Label(training,text='A general binary segmentation model. No biological category is hard-coded. '
                  'This checkpoint family is different from classic U-Net and YOLO.',wraplength=850).grid(row=1,column=0,columnspan=3,sticky='ew',pady=6)
        ttk.Label(training,text='Local / returned run folder').grid(row=2,column=0,sticky='w')
        ttk.Entry(training,textvariable=self.run,width=45).grid(row=2,column=1,sticky='ew',padx=6)
        ttk.Button(training,text='Choose',command=lambda:self.choose(self.run)).grid(row=2,column=2)
        params=ttk.LabelFrame(training,text='Training settings and architecture',padding=10);params.grid(row=3,column=0,columnspan=3,sticky='ew')
        items=(('Steps',self.steps,1,200000),('Tile pixels',self.tile,64,2048),('Batch',self.batch,1,64),
               ('Preview every steps',self.every,1,10000),('Validation preview crops',self.count,1,12))
        for row,(label,var,lo,hi) in enumerate(items):
            ttk.Label(params,text=label).grid(row=row,column=0,sticky='e')
            ttk.Spinbox(params,textvariable=var,from_=lo,to=hi,width=9).grid(row=row,column=1,padx=6,pady=3)
        for row,label,var in ((0,'Learning rate',self.lr),(1,'Connectivity loss (0 = off)',self.connectivity)):
            ttk.Label(params,text=label).grid(row=row,column=2,sticky='e')
            ttk.Entry(params,textvariable=var,width=12).grid(row=row,column=3,padx=6)
        ttk.Label(params,text='Architecture').grid(row=2,column=2,sticky='e')
        ttk.Combobox(params,textvariable=self.arch,values=('unet_resnet34','unet_small'),state='readonly',width=20).grid(row=2,column=3,padx=6)
        DeviceDropdown(params,self.device,width=29).grid(row=3,column=2,columnspan=2,padx=6)
        ttk.Checkbutton(params,text='Resume this run (same labels/settings)',variable=self.resume).grid(row=4,column=2,columnspan=2,sticky='w')
        ttk.Label(params,text='New runs start from random weights; Resume continues this same run including optimizer state. '
                  'Connectivity guidance is optional for thin/branching targets, not required for broad shapes. '
                  'Validation uses fixed crops; test images stay held out. '
                  'No largest-component filter or automatic removal of small fragments.',wraplength=800).grid(row=5,column=0,columnspan=4,sticky='ew',pady=6)
        from augmentation_panel import AugmentationControls
        self.augmentation_controls=AugmentationControls(training,self.preview_augmentations)
        self.augmentation_controls.grid(row=4,column=0,columnspan=3,sticky='ew',pady=8)
        hpc=Disclosure(training,'Server / Slurm settings',opened=True);hpc.grid(row=5,column=0,columnspan=3,sticky='ew',pady=8)
        hpc.body.columnconfigure(1,weight=1)
        for row,label,var in ((0,'Server project path',self.remote),(1,'Server Conda prefix',self.remote_env),
                             (2,'Partition',self.partition),(3,'QOS',self.qos),(4,'GPU resource (GRES)',self.gres),(5,'Wall time',self.walltime)):
            ttk.Label(hpc.body,text=label).grid(row=row,column=0,sticky='w')
            ttk.Entry(hpc.body,textvariable=var,width=48).grid(row=row,column=1,sticky='ew',padx=6,pady=3)
        ttk.Label(hpc.body,text='Export creates files only. Transfer source/images/labels and submit sbatch yourself. '
                  'Server training always requests CUDA; local device selection does not change it.',wraplength=820).grid(row=6,column=0,columnspan=2,sticky='ew',pady=6)
        jobs=FlowRow(training);jobs.grid(row=6,column=0,columnspan=3,sticky='ew',pady=8)
        ttk.Button(jobs,text='Export Slurm job kit',command=self.export,style='Accent.TButton').pack(side='left')
        ttk.Button(jobs,text='Train locally (optional)',command=self.start_local).pack(side='left',padx=6)
        ttk.Button(jobs,text='Stop local training',command=self.stop).pack(side='left')
        ttk.Button(jobs,text='Refresh returned run / preview',command=self.refresh_run).pack(side='left',padx=6)
        ttk.Label(training,textvariable=self.status,wraplength=850).grid(row=7,column=0,columnspan=3,sticky='ew',pady=6)
        evaluation=self.use_frame;evaluation.columnconfigure(0,weight=1)
        ttk.Label(evaluation,text='Evaluate / use a native tiled-U-Net checkpoint',style='Heading.TLabel').grid(row=0,column=0,sticky='w')
        ttk.Label(evaluation,text='Choose the returned/local run folder in Train, then refresh its fixed-validation preview. '
                  'For a genuine generalization test use independent images; preview IoU is not biological validation.',wraplength=850).grid(row=1,column=0,sticky='ew',pady=8)
        ttk.Button(evaluation,text='Refresh run status / validation preview',command=self.refresh_run).grid(row=2,column=0,sticky='w')
        ttk.Label(evaluation,textvariable=self.status,wraplength=850).grid(row=3,column=0,sticky='ew',pady=6)
        self.preview_label=ttk.Label(evaluation,text='Training preview appears here after the configured interval, or after copying a server run back.')
        self.preview_label.grid(row=4,column=0,sticky='w',pady=6)
        infer=ttk.LabelFrame(evaluation,text='Matching native tiled-U-Net weights',padding=10);infer.grid(row=5,column=0,sticky='ew')
        infer.columnconfigure(0,weight=1)
        ttk.Entry(infer,textvariable=self.checkpoint).grid(row=0,column=0,sticky='ew')
        ttk.Button(infer,text='Choose best.pth / last.pth',command=self.pick_checkpoint).grid(row=0,column=1,padx=6)
        ttk.Button(infer,text='Predict current image',command=self.predict).grid(row=1,column=0,sticky='w',pady=6)
        ttk.Label(infer,text='Uses its saved tile size and overlapping inference. Replaces current regions only after confirmation; '
                  'does not activate leaf-specific color filters.',wraplength=820).grid(row=2,column=0,columnspan=2,sticky='ew')
        DeviceDropdown(evaluation,self.device,width=35).grid(row=6,column=0,sticky='w',pady=8)

    def choose(self,var):
        p=filedialog.askdirectory(title='Choose folder',mustexist=False)
        if p:var.set(p)

    def launch(self,func,kind='done'):
        if self.busy:
            messagebox.showwarning('Pixel segmentation','Wait for the current pixel-segmentation operation.');return
        self.busy=True; self.status.set('Working...')
        def worker():
            try:self.events.put((kind,func()))
            except Exception as exc:self.events.put(('error',str(exc)))
        threading.Thread(target=worker,daemon=True).start()

    def prepare(self):
        try:
            source,work,limit,thr,seed=self.source.get(),self.work.get(),self.limit.get(),self.threshold.get(),self.seed.get()
            self.launch(lambda:prepare_dataset(source,work,limit=limit,threshold=thr,seed=seed,
                        progress=lambda s:self.events.put(('log',s))))
        except Exception as exc:messagebox.showerror('Pixel segmentation',str(exc))

    def reload(self):
        try:
            self.data=load_manifest(self.work.get());selected=self.tree.selection()
            self.tree.delete(*self.tree.get_children())
            for e in self.data['entries']:
                self.tree.insert('', 'end', iid=e['id'], text=e['image'],values=(e['split'],e['review'],e['group']))
            if selected and self.tree.exists(selected[0]):self.tree.selection_set(selected[0])
            elif self.data['entries']:self.tree.selection_set(self.data['entries'][0]['id'])
            counts=Counter((e['split'],e['review']) for e in self.data['entries'])
            self.status.set('Labels: '+', '.join(f'{s}/{r}: {n}' for (s,r),n in sorted(counts.items())))
        except Exception as exc:messagebox.showerror('Binary-mask dataset',str(exc))

    def review(self):
        if self.busy:return
        try:
            if hasattr(self,'reviewer') and self.reviewer.window.winfo_exists():
                self.reviewer.window.lift();return
            if self.data is None:raise ValueError('Prepare or open a root label workspace first.')
            selected=self.tree.selection()
            if not selected:return
            entry=next(e for e in self.data['entries'] if e['id']==selected[0])
            self.reviewer=RootLabelReview(self,entry)
        except Exception as exc:messagebox.showerror('Label review',str(exc))

    def verify(self):
        work,source=self.work.get(),self.source.get()
        self.launch(lambda:reviewed_entries(work,source_root=source)[1], 'verified')

    def options(self):
        return dict(steps=self.steps.get(),tile=self.tile.get(),batch=self.batch.get(),lr=self.lr.get(),
                    preview_every=self.every.get(),preview_count=self.count.get(),connectivity_weight=self.connectivity.get(),
                    arch=self.arch.get(),seed=self.seed.get(),resume=self.resume.get(),
                    augmentations=self.augmentation_controls.settings())

    def preview_augmentations(self):
        try:
            if hasattr(self,'reviewer') and self.reviewer.window.winfo_exists():
                raise ValueError('Save or cancel the open label review first. Training previews use saved labels.')
            if self.data is None:raise ValueError('Open a label workspace in Dataset & Label Review first.')
            ids=self.tree.selection()
            if not ids:raise ValueError('Select an image in Dataset & Label Review first.')
            entry=dict(next(e for e in self.data['entries'] if e['id']==ids[0]))
            work,source,data=self.work.get(),self.source.get(),dict(self.data)
            tile,seed=self.tile.get(),self.seed.get()
            if not 64<=tile<=2048 or tile%32 or seed<0:raise ValueError('Use tile 64-2048 (multiple of 32) and nonnegative seed.')
            settings=self.augmentation_controls.settings();index=self._augmentation_preview_index
            def render_sample():
                from root_trainer import RootPatches
                reference=RootPatches(work,data,[entry],tile,source,seed,False).sample(index)
                augmented=RootPatches(work,data,[entry],tile,source,seed,True,settings).sample(index,with_metadata=True)
                size=256;sheet=Image.new('RGB',(2*size,2*(size+26)),'#f0f0eb');draw=ImageDraw.Draw(sheet)
                for row,sample in enumerate((reference,augmented)):
                    rgb=(sample[0].permute(1,2,0).numpy()*255).clip(0,255).astype(np.uint8)
                    mask=sample[1][0].numpy()>0;overlay=rgb.copy()
                    overlay[mask]=(.4*overlay[mask]+.6*np.array([215,55,145])).astype(np.uint8)
                    for col,(title,pixels) in enumerate((('image',rgb),('label overlay',overlay))):
                        y=row*(size+26)
                        draw.text((col*size+5,y+5),('Reference ' if row==0 else 'Augmented ')+title,fill='#183c32')
                        sheet.paste(Image.fromarray(pixels).resize((size,size)),(col*size,y+26))
                return sheet,entry['image'],augmented[3]
            if not self.busy:self._augmentation_preview_index+=1
            self.launch(render_sample,'augmentation_preview')
        except Exception as exc:messagebox.showerror('Augmentation preview',str(exc))

    def show_augmentation_preview(self,value):
        sheet,name,info=value
        if hasattr(self,'augmentation_window') and self.augmentation_window.winfo_exists():self.augmentation_window.destroy()
        window=self.augmentation_window=tk.Toplevel(self.app.root)
        window.title('Training variations - '+name)
        photo=ImageTk.PhotoImage(sheet);label=ttk.Label(window,image=photo);label.image=photo;label.pack(padx=12,pady=8)
        description=(f'Scale {info["zoom_scale"]:.3f}x; rotation {info["rotation_degrees"]} degrees; '
                     f'left/right flip {info["horizontal_flip"]}; up/down flip {info["vertical_flip"]}; '
                     f'thickness: {info["thickness"]}.')
        ttk.Label(window,text=description,wraplength=510).pack(fill='x',padx=12,pady=6)
        ttk.Label(window,text='Reference and augmented crops can differ with zoom. This is a settings snapshot, '
                  'not a model prediction or label approval. Original files are unchanged.',wraplength=510).pack(fill='x',padx=12,pady=6)
        ttk.Button(window,text='Another variation',command=self.preview_augmentations).pack(pady=8)
        self.status.set('Training variation preview ready; no labels changed and no training started.')

    def export(self):
        try:
            destination=filedialog.askdirectory(title='New empty Slurm job-kit folder',mustexist=False)
            if not destination:return
            kwargs=dict(work=self.work.get(),source_root=self.source.get(),remote_root=self.remote.get(),
                        remote_env=self.remote_env.get(),
                        partition=self.partition.get(),qos=self.qos.get(),gres=self.gres.get(),time_limit=self.walltime.get(),**self.options())
            self.launch(lambda:export_job(destination,**kwargs),'exported')
        except Exception as exc:messagebox.showerror('Pixel segmentation / HPC',str(exc))

    def start_local(self):
        try:
            if self.busy:raise ValueError('Wait for the current pixel-segmentation operation.')
            cfg=dict(work=self.work.get(),source_root=self.source.get(),run_dir=self.run.get(),
                     device=resolve_device(self.device.get()),**self.options())
            reviewed_entries(cfg['work'],source_root=cfg['source_root'])
            if not messagebox.askyesno('Local pixel-segmentation training',f'Train on this computer using {cfg["device"]}?\nFor the server, use Export Slurm job kit instead.'):return
            from tempfile import NamedTemporaryFile
            with NamedTemporaryFile(mode='w',suffix='.json',delete=False) as f:
                json.dump(cfg,f);config_path=f.name
            script=Path(__file__).with_name('root_trainer.py')
            self.process=subprocess.Popen([sys.executable,'-u',str(script),'--config',config_path],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            self.busy=True
            process=self.process
            def reader():
                try:
                    for line in process.stdout:self.events.put(('log',line.rstrip()))
                    self.events.put(('trained',process.wait()))
                finally:Path(config_path).unlink(missing_ok=True)
            threading.Thread(target=reader,daemon=True).start()
        except Exception as exc:messagebox.showerror('Pixel-segmentation training',str(exc))

    def stop(self):
        if self.process and self.process.poll() is None:
            # Trainer handles SIGTERM and atomically saves its current checkpoint.
            self.process.terminate();self.status.set('Stop requested; finishing the current step and saving last.pth.')
        else:messagebox.showinfo('Pixel-segmentation training','No local tiled-U-Net training is active. Use scancel JOBID for a server job.')

    def refresh_run(self):
        try:
            run=Path(self.run.get());status=run/'status.json';preview=run/'preview.png'
            if status.is_file():
                info=json.loads(status.read_text());self.status.set(f"{info['status']}: step {info['step']}/{info['target_steps']}; validation crop IoU {info.get('val_crop_iou','pending')}")
            if preview.is_file():
                stamp=(str(preview),preview.stat().st_mtime_ns)
                if stamp!=self._preview_stamp:
                    with Image.open(preview) as im:
                        im.thumbnail((900,650));self.photo=ImageTk.PhotoImage(im.copy())
                    self.preview_label.configure(image=self.photo,text='');self._preview_stamp=stamp
            if (run/'best.pth').is_file():self.checkpoint.set(str(run/'best.pth'))
        except (OSError,ValueError,KeyError):pass  # A run may be arriving via rsync.

    def pick_checkpoint(self):
        p=filedialog.askopenfilename(title='Native tiled-U-Net checkpoint',filetypes=[('Native tiled-U-Net','*.pth')])
        if p:self.checkpoint.set(p)

    def predict(self):
        try:
            if self.app.img is None:raise ValueError('Open an image in Segmentation first.')
            if self.app.sr and self.app.sr.masks and not messagebox.askyesno('Pixel prediction','Replace the current regions with a pixel-segmentation prediction?'):return
            image=self.app.img;path=self.app.img_path;rgb=image.copy()
            document_token=self.document_token()
            rotated=bool(self.app.chk_rotate.get())
            checkpoint=self.checkpoint.get();device=resolve_device(self.device.get())
            def worker():
                from root_model import load_model,predict_tiled
                model,meta=load_model(checkpoint,device)
                mask=predict_tiled(model,rgb,device=device,tile=meta['tile'],overlap=meta['tile']//4)
                return image,path,rgb,mask,checkpoint,document_token,rotated
            self.launch(worker,'prediction')
        except Exception as exc:messagebox.showerror('Pixel prediction',str(exc))

    def poll(self):
        if self.closed:return
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind=='log':self.app._append_train_log(str(value));continue
                self.busy=False
                if kind=='error':self.status.set('Failed: '+value);messagebox.showerror('Pixel segmentation',value)
                elif kind=='done':self.reload()
                elif kind=='verified':self.status.set('Reviewed labels and train/val/test splits verified. Ready to export.')
                elif kind=='exported':self.status.set('Slurm kit exported. Transfer files and submit sbatch on the server; nothing was submitted here.')
                elif kind=='trained':self.status.set(f'Local training exited with code {value}.');self.process=None;self.refresh_run()
                elif kind=='prediction':self.apply_prediction(value)
                elif kind=='augmentation_preview':self.show_augmentation_preview(value)
        except queue.Empty:pass
        if self.process and self.process.poll() is None:self.refresh_run()
        self._poll_id=self.app.root.after(500,self.poll)

    def document_token(self):
        sr=self.app.sr
        return (id(sr),tuple(hashlib.sha256(np.ascontiguousarray(m['segmentation']).tobytes()).hexdigest()
                             for m in sr.masks) if sr else ())

    def apply_prediction(self,value):
        image,path,rgb,mask,weights,token,rotated=value
        if self.app.img is not image or self.app.img_path!=path or self.document_token()!=token:
            self.status.set('Image changed; discarded stale pixel-segmentation prediction.');return
        from gui_app import SegResult
        self.app._push_undo('root prediction')
        record=dict(segmentation=mask,area=int(mask.sum()),bbox=list(cv2.boundingRect(mask.astype(np.uint8))),
                    model_source='root_unet',model_weights=weights,meta=dict(source='root_unet'))
        self.app.sr=SegResult([record] if mask.any() else [],rgb,rgb.copy(),rotated)
        self.app._rebuild_mask_list();self.app.show_image(self.app._overlay_all_masks_colored(rgb))
        self.app.workspace.pages.select(0)
        self.status.set('Foreground predicted at native resolution. Review before measuring; no hidden structure inferred.')

    def destroy(self,event):
        if event.widget is not self.frame:return
        self.closed=True
        if self._poll_id:
            try:self.app.root.after_cancel(self._poll_id)
            except tk.TclError:pass
        if self.process and self.process.poll() is None:self.process.terminate()
