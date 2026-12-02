"""Root label review, local pilots and explicit HPC job export inside the app."""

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
from PIL import Image, ImageTk

from compute_devices import resolve_device
from device_widgets import DeviceDropdown
from root_dataset import (digest, entry_paths, load_manifest, prepare_dataset,
                          reviewed_entries, save_review)
from root_hpc import DEFAULT_ENV, DEFAULT_REMOTE, export_job
from workspace_ui import Disclosure, FlowRow


class RootLabelReview:
    """Viewport rendering preserves native label coordinates while zooming/painting."""

    def __init__(self, panel, entry):
        self.panel, self.entry = panel, entry
        self.work, self.source = panel.work.get(), panel.source.get()
        image, mask = entry_paths(self.work, panel.data, entry, self.source)
        self.image_path, self.mask_path = image, mask
        self.image_digest, self.mask_digest = digest(image), digest(mask)
        with Image.open(image) as im: self.image = im.convert('L')
        with Image.open(mask) as im: self.mask = np.asarray(im.convert('L')).copy() > 0
        if self.mask.shape != (self.image.height, self.image.width):
            raise ValueError('Mask/image dimensions differ. No automatic resizing is allowed.')
        self.window = tk.Toplevel(panel.app.root)
        self.window.title('Review root label - '+entry['image'])
        self.window.geometry('1080x800')
        self.window.columnconfigure(0, weight=1); self.window.rowconfigure(1, weight=1)
        self.mode = tk.StringVar(value='Pan'); self.radius = tk.IntVar(value=5)
        self.overlay = tk.BooleanVar(value=True); self.confirm = tk.BooleanVar(value=False)
        self.scale = None; self.offset = [0., 0.]; self.last = None; self.fitting = True
        bar = FlowRow(self.window); bar.grid(row=0, column=0, sticky='ew', padx=8, pady=8)
        for name in ('Pan', 'Add root', 'Erase'):
            ttk.Radiobutton(bar, text=name, variable=self.mode, value=name).pack(side='left', padx=4)
        ttk.Label(bar, text='Brush radius (source px)').pack(side='left')
        ttk.Spinbox(bar, textvariable=self.radius, from_=1, to=200, width=5).pack(side='left')
        ttk.Button(bar, text='Fit', command=self.fit).pack(side='left', padx=4)
        ttk.Button(bar, text='+', command=lambda: self.zoom(2)).pack(side='left')
        ttk.Button(bar, text='-', command=lambda: self.zoom(.5)).pack(side='left')
        ttk.Checkbutton(bar, text='Overlay', variable=self.overlay, command=self.render).pack(side='left')
        self.canvas = tk.Canvas(self.window, bg='#252c29', highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky='nsew')
        self.canvas.bind('<Configure>', lambda e: self.fit() if self.fitting else self.render())
        self.canvas.bind('<ButtonPress-1>', self.press)
        self.canvas.bind('<B1-Motion>', self.drag)
        self.canvas.bind('<ButtonRelease-1>', lambda e: setattr(self, 'last', None))
        footer = ttk.Frame(self.window, padding=10); footer.grid(row=2, column=0, sticky='ew')
        ttk.Label(footer, text='Zoom and pan to inspect thin roots. Crossings are NOT labelled biological branches. '
                  'All disconnected root fragments are retained.', wraplength=1000).pack(anchor='w')
        ttk.Checkbutton(footer, text='I inspected this label, including fine roots and background artifacts',
                        variable=self.confirm).pack(anchor='w', pady=5)
        buttons = FlowRow(footer); buttons.pack(fill='x')
        ttk.Button(buttons, text='Import corrected binary mask', command=self.import_mask).pack(side='left')
        ttk.Button(buttons, text='Save and approve', command=self.approve, style='Accent.TButton').pack(side='left', padx=8)
        ttk.Button(buttons, text='Approve + next', command=lambda:self.approve(next_label=True)).pack(side='left', padx=4)
        ttk.Button(buttons, text='Reject image', command=self.reject).pack(side='left')
        ttk.Button(buttons, text='Cancel', command=self.window.destroy).pack(side='left', padx=8)

    def fit(self):
        self.fitting = True
        w, h = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        self.scale = min(w/self.image.width, h/self.image.height)
        self.offset = [(w-self.image.width*self.scale)/2, (h-self.image.height*self.scale)/2]
        self.render()

    def zoom(self, factor):
        if self.scale is None: self.fit()
        self.fitting = False
        cx, cy = self.canvas.winfo_width()/2, self.canvas.winfo_height()/2
        new = min(16., max(.01, self.scale*factor)); ratio = new/self.scale
        self.offset = [cx+(self.offset[0]-cx)*ratio, cy+(self.offset[1]-cy)*ratio]
        self.scale = new; self.render()

    def point(self, event):
        return ((event.x-self.offset[0])/self.scale, (event.y-self.offset[1])/self.scale)

    def press(self, event):
        self.last = (event.x, event.y)
        if self.mode.get() != 'Pan': self.paint(event, event)

    def drag(self, event):
        if self.last is None: return
        if self.mode.get() == 'Pan':
            self.fitting = False
            self.offset[0] += event.x-self.last[0]; self.offset[1] += event.y-self.last[1]
            self.render()
        else:
            previous = type('Point', (), dict(x=self.last[0], y=self.last[1]))()
            self.paint(previous, event)
        self.last = (event.x, event.y)

    def paint(self, start, end):
        radius = int(self.radius.get())
        if not 1 <= radius <= 200: return
        p, q = self.point(start), self.point(end)
        # Work on a bounded patch rather than copying a 50-megapixel mask per stroke.
        x0 = max(0, int(min(p[0], q[0]))-radius-2); y0 = max(0, int(min(p[1], q[1]))-radius-2)
        x1 = min(self.image.width, int(max(p[0], q[0]))+radius+3)
        y1 = min(self.image.height, int(max(p[1], q[1]))+radius+3)
        if x1 <= x0 or y1 <= y0: return
        patch = self.mask[y0:y1, x0:x1].astype(np.uint8)
        value = int(self.mode.get() == 'Add root')
        a, b = (round(p[0]-x0), round(p[1]-y0)), (round(q[0]-x0), round(q[1]-y0))
        cv2.line(patch, a, b, value, 2*radius+1)
        cv2.circle(patch, b, radius, value, -1)
        self.mask[y0:y1, x0:x1] = patch > 0
        self.confirm.set(False); self.render()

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
            m = Image.fromarray(self.mask[y0:y1, x0:x1]).resize(size, Image.Resampling.NEAREST)
            binary = np.asarray(m) > 0
            rgb[binary] = (.4*rgb[binary]+.6*np.array([215, 55, 145])).astype(np.uint8)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.create_image(self.offset[0]+x0*self.scale, self.offset[1]+y0*self.scale,
                                 image=self.photo, anchor='nw')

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
                self.mask = a > 0
            self.confirm.set(False); self.render()
        except Exception as exc: messagebox.showerror('Root label', str(exc), parent=self.window)

    def approve(self, next_label=False):
        if not self.confirm.get():
            messagebox.showwarning('Review required', 'Inspect the label and check the review acknowledgment.', parent=self.window)
            return
        try:
            if digest(self.image_path)!=self.image_digest or digest(self.mask_path)!=self.mask_digest:
                raise ValueError('Image or saved label changed while reviewing. Reopen and inspect it again.')
            save_review(self.work, self.entry['id'], mask=self.mask, source_root=self.source)
            self.panel.reload(); self.window.destroy()
            if next_label:
                pending=[e for e in self.panel.data['entries'] if e['review']=='unreviewed']
                if pending:
                    self.panel.tree.selection_set(pending[0]['id']);self.panel.tree.see(pending[0]['id'])
                    self.panel.review()
        except Exception as exc: messagebox.showerror('Root label', str(exc), parent=self.window)

    def reject(self):
        save_review(self.work, self.entry['id'], approved=False, source_root=self.source)
        self.panel.reload(); self.window.destroy()


class RootTrainingPanel:
    def __init__(self, app, parent):
        self.app = app; self.frame = ttk.Frame(parent); self.frame.pack(fill='both', expand=True)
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
        self.lr = tk.DoubleVar(value=.0001); self.connectivity = tk.DoubleVar(value=.2)
        self.seed = tk.IntVar(value=0); self.arch = tk.StringVar(value='unet_resnet34')
        self.device = tk.StringVar(value='auto'); self.resume = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value='Prepare a small pilot, correct labels, then export a Slurm job. No automatic submission.')
        self.checkpoint = tk.StringVar(); self.data = None
        self.events = queue.Queue(); self.busy = False; self.process = None; self.closed = False
        self.photo = None; self._preview_stamp = None
        self._build(); self._poll_id = app.root.after(250, self.poll)
        self.frame.bind('<Destroy>', self.destroy, add='+')
        if (Path(self.work.get())/'manifest.json').is_file():self.reload()

    def _build(self):
        f = self.frame; f.columnconfigure(1, weight=1)
        ttk.Label(f, text='ROOT SEGMENTATION / GPU TRAINING', style='Heading.TLabel').grid(row=0, column=0, columnspan=3, sticky='w')
        ttk.Label(f, text='Train visible root masks, not hidden branch identities. Threshold labels require individual review. '
                  'SAM2, YOLO and leaf models stay independent.', wraplength=850).grid(row=1, column=0, columnspan=3, sticky='ew', pady=8)
        for row, label, var in ((2,'Original root images',self.source),(3,'Reviewed label workspace',self.work),(4,'Local / returned run folder',self.run)):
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
        params=ttk.LabelFrame(f,text='Native-resolution U-Net pilot',padding=10);params.grid(row=9,column=0,columnspan=3,sticky='ew')
        items=(('Steps',self.steps,1,200000),('Tile pixels',self.tile,64,2048),('Batch',self.batch,1,64),
               ('Preview every steps',self.every,1,10000),('Validation preview crops',self.count,1,12))
        for row,(label,var,lo,hi) in enumerate(items):
            ttk.Label(params,text=label).grid(row=row,column=0,sticky='e')
            ttk.Spinbox(params,textvariable=var,from_=lo,to=hi,width=9).grid(row=row,column=1,padx=6,pady=3)
        for row,label,var in ((0,'Learning rate',self.lr),(1,'Connectivity loss weight',self.connectivity)):
            ttk.Label(params,text=label).grid(row=row,column=2,sticky='e')
            ttk.Entry(params,textvariable=var,width=12).grid(row=row,column=3,padx=6)
        ttk.Label(params,text='Architecture').grid(row=2,column=2,sticky='e')
        ttk.Combobox(params,textvariable=self.arch,values=('unet_resnet34','unet_small'),state='readonly',width=20).grid(row=2,column=3,padx=6)
        DeviceDropdown(params,self.device,width=29).grid(row=3,column=2,columnspan=2,padx=6)
        ttk.Checkbutton(params,text='Resume this run (same labels/settings)',variable=self.resume).grid(row=4,column=2,columnspan=2,sticky='w')
        ttk.Label(params,text='No pretrained downloads. Validation uses fixed crops; test plants stay held out. '
                  'No largest-component filter or automatic removal of small roots.',wraplength=800).grid(row=5,column=0,columnspan=4,sticky='ew',pady=6)
        hpc=Disclosure(f,'Server / Slurm settings',opened=True);hpc.grid(row=10,column=0,columnspan=3,sticky='ew',pady=8)
        hpc.body.columnconfigure(1,weight=1)
        for row,label,var in ((0,'Server project path',self.remote),(1,'Server Conda prefix',self.remote_env),
                             (2,'Partition',self.partition),(3,'QOS',self.qos),(4,'GPU resource (GRES)',self.gres),(5,'Wall time',self.walltime)):
            ttk.Label(hpc.body,text=label).grid(row=row,column=0,sticky='w')
            ttk.Entry(hpc.body,textvariable=var,width=48).grid(row=row,column=1,sticky='ew',padx=6,pady=3)
        ttk.Label(hpc.body,text='Export creates files only. Transfer source/images/labels and submit sbatch yourself. '
                  'Server training always requests CUDA; local device selection does not change it.',wraplength=820).grid(row=6,column=0,columnspan=2,sticky='ew',pady=6)
        jobs=FlowRow(f);jobs.grid(row=11,column=0,columnspan=3,sticky='ew',pady=8)
        ttk.Button(jobs,text='Export Slurm job kit',command=self.export,style='Accent.TButton').pack(side='left')
        ttk.Button(jobs,text='Train locally (optional)',command=self.start_local).pack(side='left',padx=6)
        ttk.Button(jobs,text='Stop local root training',command=self.stop).pack(side='left')
        ttk.Button(jobs,text='Refresh returned run / preview',command=self.refresh_run).pack(side='left',padx=6)
        ttk.Label(f,textvariable=self.status,wraplength=850).grid(row=12,column=0,columnspan=3,sticky='ew',pady=6)
        self.preview_label=ttk.Label(f,text='Training preview appears here after the configured interval, or after copying a server run back.')
        self.preview_label.grid(row=13,column=0,columnspan=3,sticky='w',pady=6)
        infer=ttk.LabelFrame(f,text='Returned root model',padding=10);infer.grid(row=14,column=0,columnspan=3,sticky='ew')
        infer.columnconfigure(0,weight=1)
        ttk.Entry(infer,textvariable=self.checkpoint).grid(row=0,column=0,sticky='ew')
        ttk.Button(infer,text='Choose best.pth',command=self.pick_checkpoint).grid(row=0,column=1,padx=6)
        ttk.Button(infer,text='Predict current image',command=self.predict).grid(row=1,column=0,sticky='w',pady=6)
        ttk.Label(infer,text='Uses its saved tile size and overlapping inference. Replaces current regions only after confirmation; '
                  'does not activate leaf-specific color filters.',wraplength=820).grid(row=2,column=0,columnspan=2,sticky='ew')

    def choose(self,var):
        p=filedialog.askdirectory(title='Choose folder',mustexist=False)
        if p:var.set(p)

    def launch(self,func,kind='done'):
        if self.busy:
            messagebox.showwarning('Roots','Wait for the current root operation.');return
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
        except Exception as exc:messagebox.showerror('Roots',str(exc))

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
        except Exception as exc:messagebox.showerror('Root dataset',str(exc))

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
        except Exception as exc:messagebox.showerror('Root label',str(exc))

    def verify(self):
        work,source=self.work.get(),self.source.get()
        self.launch(lambda:reviewed_entries(work,source_root=source)[1], 'verified')

    def options(self):
        return dict(steps=self.steps.get(),tile=self.tile.get(),batch=self.batch.get(),lr=self.lr.get(),
                    preview_every=self.every.get(),preview_count=self.count.get(),connectivity_weight=self.connectivity.get(),
                    arch=self.arch.get(),seed=self.seed.get(),resume=self.resume.get())

    def export(self):
        try:
            destination=filedialog.askdirectory(title='New empty Slurm job-kit folder',mustexist=False)
            if not destination:return
            kwargs=dict(work=self.work.get(),source_root=self.source.get(),remote_root=self.remote.get(),
                        remote_env=self.remote_env.get(),
                        partition=self.partition.get(),qos=self.qos.get(),gres=self.gres.get(),time_limit=self.walltime.get(),**self.options())
            self.launch(lambda:export_job(destination,**kwargs),'exported')
        except Exception as exc:messagebox.showerror('Root HPC',str(exc))

    def start_local(self):
        try:
            if self.busy:raise ValueError('Wait for the current root operation.')
            cfg=dict(work=self.work.get(),source_root=self.source.get(),run_dir=self.run.get(),
                     device=resolve_device(self.device.get()),**self.options())
            reviewed_entries(cfg['work'],source_root=cfg['source_root'])
            if not messagebox.askyesno('Local root training',f'Train on this computer using {cfg["device"]}?\nFor the server, use Export Slurm job kit instead.'):return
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
        except Exception as exc:messagebox.showerror('Root training',str(exc))

    def stop(self):
        if self.process and self.process.poll() is None:
            # Trainer handles SIGTERM and atomically saves its current checkpoint.
            self.process.terminate();self.status.set('Stop requested; finishing the current step and saving last.pth.')
        else:messagebox.showinfo('Root training','No local root training is active. Use scancel JOBID for a server job.')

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
        p=filedialog.askopenfilename(title='Root model checkpoint',filetypes=[('Root U-Net','*.pth')])
        if p:self.checkpoint.set(p)

    def predict(self):
        try:
            if self.app.img is None:raise ValueError('Open an image in Segmentation first.')
            if self.app.sr and self.app.sr.masks and not messagebox.askyesno('Root prediction','Replace the current regions with a root prediction?'):return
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
        except Exception as exc:messagebox.showerror('Root prediction',str(exc))

    def poll(self):
        if self.closed:return
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind=='log':self.app._append_train_log(str(value));continue
                self.busy=False
                if kind=='error':self.status.set('Failed: '+value);messagebox.showerror('Roots',value)
                elif kind=='done':self.reload()
                elif kind=='verified':self.status.set('Reviewed labels and train/val/test splits verified. Ready to export.')
                elif kind=='exported':self.status.set('Slurm kit exported. Transfer files and submit sbatch on the server; nothing was submitted here.')
                elif kind=='trained':self.status.set(f'Local training exited with code {value}.');self.process=None;self.refresh_run()
                elif kind=='prediction':self.apply_prediction(value)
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
            self.status.set('Image changed; discarded stale root prediction.');return
        from gui_app import SegResult
        self.app._push_undo('root prediction')
        record=dict(segmentation=mask,area=int(mask.sum()),bbox=list(cv2.boundingRect(mask.astype(np.uint8))),
                    model_source='root_unet',model_weights=weights,meta=dict(source='root_unet'))
        self.app.sr=SegResult([record] if mask.any() else [],rgb,rgb.copy(),rotated)
        self.app._rebuild_mask_list();self.app.show_image(self.app._overlay_all_masks_colored(rgb))
        self.app.workspace.pages.select(0)
        self.status.set('Root mask predicted at native resolution. Review before measuring; no hidden paths inferred.')

    def destroy(self,event):
        if event.widget is not self.frame:return
        self.closed=True
        if self._poll_id:
            try:self.app.root.after_cancel(self._poll_id)
            except tk.TclError:pass
        if self.process and self.process.poll() is None:self.process.terminate()
