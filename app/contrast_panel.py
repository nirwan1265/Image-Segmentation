"""Weight-free Contrast controls and queued CPU segmentation for the main app."""

import hashlib
import queue
import threading
import tkinter as tk
from tkinter import ttk,messagebox

import numpy as np

from contrast_segmentation import ContrastOptions,predict_masks
from workspace_ui import FlowRow


class ContrastPanel:
    DEFAULTS = dict(threshold=205,polarity='dark',min_area=0,split_components=False)

    def __init__(self,app,result_factory):
        self.app,self.result_factory=app,result_factory
        self.threshold=tk.IntVar(value=205);self.polarity=tk.StringVar(value='dark')
        self.min_area=tk.IntVar(value=0);self.split_components=tk.BooleanVar(value=False)
        self.status=tk.StringVar(value='Ready: CPU thresholding; no checkpoint, GPU or training needed.')
        self.busy=False;self.closed=False;self.events=queue.Queue();self.poll_id=None
        app.root.bind('<Destroy>',self.destroy,add='+')

    def build_controls(self,parent):
        self.frame=ttk.Frame(parent)
        description=ttk.Label(self.frame,text='CONTRAST / THRESHOLDING\nFor dark objects on a light background, or light objects on a dark background. '
                              'This is not a trained model.',wraplength=280,style='Muted.TLabel')
        description.pack(fill='x',pady=6)
        description.bind('<Configure>',lambda e:description.configure(wraplength=max(100,e.width)))
        for label,value in (('Dark objects / light background','dark'),('Light objects / dark background','light')):
            ttk.Radiobutton(self.frame,text=label,variable=self.polarity,value=value).pack(anchor='w',pady=3)
        row=FlowRow(self.frame);row.pack(fill='x',pady=5)
        ttk.Label(row,text='Gray threshold').pack(side='left')
        ttk.Spinbox(row,textvariable=self.threshold,from_=0,to=255,width=7).pack(side='left',padx=6)
        presets=FlowRow(self.frame);presets.pack(fill='x',pady=4)
        ttk.Button(presets,text='White background preset',command=lambda:self.preset('dark',205)).pack(side='left')
        ttk.Button(presets,text='Black background preset',command=lambda:self.preset('light',50)).pack(side='left',padx=4)
        row=FlowRow(self.frame);row.pack(fill='x',pady=5)
        ttk.Label(row,text='Min region area (px)').pack(side='left')
        ttk.Spinbox(row,textvariable=self.min_area,from_=0,to=10000000,width=8).pack(side='left',padx=6)
        ttk.Checkbutton(self.frame,text='Separate connected regions',variable=self.split_components).pack(anchor='w',pady=4)
        hint=ttk.Label(self.frame,text='Default: one mask containing all selected pixels; area 0 removes nothing. '
                       'Small detached roots can be lost when filtering by area. '
                       'Uses the working image without Adjust or leaf color filters. '
                       'Change settings, then click Segment.',wraplength=280,style='Muted.TLabel')
        hint.pack(fill='x',pady=6);hint.bind('<Configure>',lambda e:hint.configure(wraplength=max(100,e.width)))
        status=ttk.Label(self.frame,textvariable=self.status,wraplength=280)
        status.pack(fill='x',pady=4);status.bind('<Configure>',lambda e:status.configure(wraplength=max(100,e.width)))

    def preset(self,polarity,threshold):
        self.polarity.set(polarity);self.threshold.set(threshold)

    def settings(self):
        return dict(threshold=self.threshold.get(),polarity=self.polarity.get(),min_area=self.min_area.get(),
                    split_components=self.split_components.get())

    def apply_settings(self,value):
        options=ContrastOptions(**{k:value.get(k,v) for k,v in self.DEFAULTS.items()}).validate()
        for name in self.DEFAULTS:getattr(self,name).set(getattr(options,name))

    def options(self):return ContrastOptions(**self.settings()).validate()

    def document_token(self):
        sr=self.app.sr
        return (id(sr),tuple(hashlib.sha256(np.ascontiguousarray(m['segmentation']).tobytes()).hexdigest()
                             for m in sr.masks) if sr else ())

    def segment(self):
        if self.busy:return
        try:
            options=self.options();image=self.app.img;rgb=image.copy()
            path=self.app.img_path;token=self.document_token();rotated=self.app.chk_rotate.get()
            image_hash=hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
        except Exception as exc:
            messagebox.showerror('Contrast settings',str(exc),parent=self.app.root);return
        self.busy=True;self.status.set('Thresholding image on CPU...');self.app._show_busy('Contrast segmentation...')
        def worker():
            try:self.events.put((predict_masks(rgb,options),None))
            except Exception as exc:self.events.put((None,str(exc)))
        self.context=(image,path,rgb,token,rotated,image_hash,options)
        threading.Thread(target=worker,daemon=True).start()
        self.poll_id=self.app.root.after(30,self.poll)

    def poll(self):
        self.poll_id=None
        if self.closed:return
        try:masks,error=self.events.get_nowait()
        except queue.Empty:
            self.poll_id=self.app.root.after(30,self.poll);return
        self.busy=False;self.app._hide_busy()
        if error:
            self.status.set('Contrast failed: '+error)
            messagebox.showerror('Contrast segmentation',error,parent=self.app.root);return
        image,path,rgb,token,rotated,image_hash,options=self.context
        try: same_options = self.options()==options
        except (ValueError,tk.TclError): same_options = False
        if (self.app.img is not image or self.app.img_path!=path or self.document_token()!=token
                or self.app.model_type_var.get()!='contrast' or not same_options
                or hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()!=image_hash):
            self.status.set('Image, regions, settings or backend changed; discarded stale Contrast result.');return
        self.app._push_undo('contrast segmentation')
        result=self.result_factory(masks=masks,img_color=rgb,img_seg=rgb.copy(),rotate_applied=rotated,
                                   source_name=getattr(self.app.sr,'source_name',None))
        self.app.sr=result
        if path:self.app._batch_mask_cache[path]=result
        if hasattr(self.app,'text_labels'):self.app.text_labels.segment_completed(result)
        self.app._picks.clear();self.app._pick_blacklist=set()
        self.app._rebuild_mask_list()
        self.app.show_image(self.app._overlay_all_masks_colored(rgb) if masks else rgb)
        self.status.set(f'Contrast: {len(masks)} mask(s); {sum(m["area"] for m in masks):,} selected pixels.')
        self.app.set_status(self.status.get(),'success')

    def destroy(self,event):
        if event.widget is not self.app.root:return
        self.closed=True
        if self.poll_id:
            try:self.app.root.after_cancel(self.poll_id)
            except tk.TclError:pass
