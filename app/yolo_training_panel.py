"""Native YOLO training controls; U-Net keeps its own trainer and checkpoint."""

import json
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import ttk,filedialog,messagebox

from compute_devices import resolve_device
from device_widgets import DeviceDropdown
from workspace_ui import FlowRow
import yolo_segmentation as backend


class YoloTrainingPanel:
    def __init__(self,app,parent):
        self.app=app;self.frame=ttk.LabelFrame(parent,text='YOLO instance-segmentation training',padding=10)
        self.weights=tk.StringVar(value=str(backend.DEFAULT_CACHE/'yolo11n-seg.pt'))
        self.output=tk.StringVar(value=str(Path.home()/'plant_segmenter_yolo_runs'))
        self.class_name=tk.StringVar(value='target');self.epochs=tk.IntVar(value=50)
        self.size=tk.IntVar(value=640);self.batch=tk.IntVar(value=2);self.lr=tk.DoubleVar(value=.001)
        self.device=tk.StringVar(value='auto');self.validation=tk.DoubleVar(value=.2);self.seed=tk.IntVar(value=0)
        self.negatives=tk.BooleanVar(value=True);self.approximate=tk.BooleanVar(value=False)
        self.status=tk.StringVar(value='Save one separate corrected mask per target instance. Label ALL targets in each image.')
        self._events=queue.Queue();self._poll_id=None;self._process=None;self._download_busy=False
        self._closed=False;self._active=False;self.close_when_finished=False
        self._closed_event=threading.Event();self._download_cancel=threading.Event()
        self.run_dir=None;self.last_checkpoint=None
        self._build()
        app.root.bind('<Destroy>',self._destroy,add='+')

    def _build(self):
        f=self.frame;f.columnconfigure(1,weight=1)
        for row,label,var in ((0,'Base segmentation weights',self.weights),(1,'Output parent folder',self.output),
                              (2,'Phenotype / class name',self.class_name)):
            ttk.Label(f,text=label).grid(row=row,column=0,sticky='w',pady=4)
            ttk.Entry(f,textvariable=var,width=35).grid(row=row,column=1,sticky='ew',padx=6)
        ttk.Button(f,text='Browse',command=self.browse_weights).grid(row=0,column=2)
        ttk.Button(f,text='Choose',command=self.browse_output).grid(row=1,column=2)
        actions=FlowRow(f);actions.grid(row=3,column=0,columnspan=3,sticky='ew',pady=6)
        ttk.Button(actions,text='Download YOLO11 Nano base',command=self.download).pack(side='left')
        ttk.Button(actions,text='Use loaded YOLO weights',command=self.use_loaded).pack(side='left',padx=6)
        grid=ttk.Frame(f);grid.grid(row=4,column=0,columnspan=3,sticky='ew',pady=8)
        for row,label,var,low,high,inc in ((0,'Epochs',self.epochs,1,10000,1),
            (1,'Image size',self.size,32,4096,32),(2,'Batch size',self.batch,1,128,1),
            (3,'Validation fraction',self.validation,.05,.9,.05),(4,'Split seed',self.seed,0,100000,1)):
            ttk.Label(grid,text=label).grid(row=row,column=0,sticky='e',pady=3)
            ttk.Spinbox(grid,textvariable=var,from_=low,to=high,increment=inc,width=9).grid(row=row,column=1,sticky='w',padx=6)
        ttk.Label(grid,text='Device').grid(row=0,column=2,sticky='e')
        self.device_widget=DeviceDropdown(grid,self.device,width=29);self.device_widget.grid(row=0,column=3,sticky='w',padx=6)
        ttk.Label(grid,text='Learning rate').grid(row=1,column=2,sticky='e')
        ttk.Entry(grid,textvariable=self.lr,width=10).grid(row=1,column=3,sticky='w',padx=6)
        ttk.Checkbutton(f,text='Include explicit NO-target images',variable=self.negatives).grid(row=5,column=0,columnspan=3,sticky='w')
        ttk.Checkbutton(f,text='Allow polygon approximation (fill holes / bridge disconnected parts)',variable=self.approximate).grid(row=6,column=0,columnspan=3,sticky='w')
        ttk.Label(f,text='One class per dataset. YOLO epochs differ from U-Net steps. Keep independent plants/images for validation. '
                  'Source masks are never resized or overwritten.',wraplength=820,style='Muted.TLabel').grid(row=7,column=0,columnspan=3,sticky='ew',pady=6)
        ttk.Label(f,textvariable=self.status,wraplength=820).grid(row=8,column=0,columnspan=3,sticky='ew',pady=6)
        self.stop_button=ttk.Button(f,text='Stop YOLO after current epoch',command=self.stop,state='disabled')
        self.stop_button.grid(row=9,column=0,columnspan=3,sticky='w')

    def browse_weights(self):
        path=filedialog.askopenfilename(title='Choose trusted YOLO segmentation weights',filetypes=[('PyTorch weights','*.pt')])
        if path:self.weights.set(path)

    def browse_output(self):
        path=filedialog.askdirectory(title='Choose parent folder for new YOLO training runs')
        if path:self.output.set(path)

    def use_loaded(self):
        path=self.app.yolo.loaded_path
        if path:self.weights.set(path)
        else:messagebox.showwarning('YOLO training','No inference YOLO weights are loaded. Download a base here or Browse for one.')

    def _schedule(self):
        if self._poll_id is None:self._poll_id=self.app.root.after(50,self._poll)

    def download(self):
        if self._download_busy or self.running():return
        self._download_busy=True;self.status.set('Downloading the official YOLO11 Nano segmentation base...')
        events,closed,cancel=self._events,self._closed_event,self._download_cancel
        def work():
            try:
                value=backend.download_model('YOLO11 Nano',backend.DEFAULT_CACHE,cancelled=cancel)
                if not closed.is_set():events.put(('download',str(value)))
            except Exception as exc:
                if not closed.is_set():events.put(('error',str(exc)))
        threading.Thread(target=work,daemon=True).start();self._schedule()

    def running(self):
        process=getattr(self.app,'_train_proc',None)
        return self._active or (process is not None and process.poll() is None)

    def start(self):
        if self.running() or self._download_busy:
            messagebox.showwarning('Training','Wait for the current training/download to finish.');return
        try:
            if not self.app._ensure_target_dirs():raise ValueError('Choose a corrected-mask dataset folder first.')
            from target_label_review import require_reviewed
            require_reviewed(self.app.target_root,allow_empty=self.negatives.get())
            backend.require_ultralytics()
            weights=Path(self.weights.get()).expanduser().resolve()
            if not weights.is_file():raise ValueError('Download or Browse for YOLO segmentation base weights first.')
            device=resolve_device(self.device.get())
            epochs,size,batch=int(self.epochs.get()),int(self.size.get()),int(self.batch.get())
            lr,validation=float(self.lr.get()),float(self.validation.get());seed=int(self.seed.get())
            if epochs<1 or batch<1 or not 32<=size<=4096 or size%32 or not 0<lr<1 or not 0<validation<1 or seed<0:
                raise ValueError('Check epochs/batch, image size (multiple of 32), learning rate, validation fraction and nonnegative seed.')
            name=self.class_name.get().strip()
            if not name:raise ValueError('Enter the target class name, e.g. leaf or lesion.')
            if not messagebox.askyesno('Train YOLO segmentation',
                'Have you corrected and included ALL target instances in each labeled image? Unselected targets become background.\n'
                'This trains one class and preserves separate masks. A deterministic source-group split holds out validation images. Continue?'):
                return
            parent=Path(self.output.get()).expanduser().resolve()
            source_root=Path(self.app.target_images_dir).resolve().parent
            if parent==source_root or source_root in parent.parents:
                raise ValueError('Choose an output folder outside your annotation dataset.')
            parent.mkdir(parents=True,exist_ok=True)
            self.run_dir=Path(tempfile.mkdtemp(dir=parent,prefix='yolo-seg-'))
            command=[sys.executable,'-u',str(Path(__file__).with_name('yolo_trainer.py')),
                '--images',str(self.app.target_images_dir),'--masks',str(self.app.target_masks_dir),
                '--run-dir',str(self.run_dir),'--weights',str(weights),'--class-name',name,
                '--epochs',str(epochs),'--size',str(size),'--batch',str(batch),'--lr',str(lr),
                '--device',device,'--val-fraction',str(validation),'--seed',str(seed),
                '--stop-file',str(self.run_dir/'stop.requested'),'--require-reviewed']
            if not self.negatives.get():command.append('--exclude-negatives')
            if self.approximate.get():command.append('--allow-approximation')
            self.app._append_train_log('Launching YOLO segmentation training on '+device)
            self.app._append_train_log('Run: '+str(self.run_dir))
            self._process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            self.app._train_proc=self._process
            self._active=True;self.last_checkpoint=None
            process,events,closed=self._process,self._events,self._closed_event
            def reader():
                try:
                    for raw in iter(process.stdout.readline,b''):
                        if not closed.is_set():events.put(('line',raw.decode(errors='replace').rstrip()))
                finally:
                    process.stdout.close();process.wait()
                    if not closed.is_set():events.put(('finished',process.returncode))
            threading.Thread(target=reader,daemon=True).start()
            self.status.set('YOLO training is running. Log below; checkpoints are saved in '+str(self.run_dir))
            self.stop_button.configure(state='normal');self._schedule()
        except Exception as exc:messagebox.showerror('YOLO training',str(exc))

    def stop(self):
        if self.run_dir is not None and self._process is not None and self._process.poll() is None:
            (self.run_dir/'stop.requested').write_text('stop after epoch\n')
            self.status.set('Stopping after the current epoch and checkpoint save...')
            self.stop_button.configure(state='disabled')

    def load_trained(self):
        if self.running():
            messagebox.showwarning('YOLO model','Wait for training to finish before loading its checkpoint.');return
        path=self.last_checkpoint
        if not path or not Path(path).is_file():
            path=filedialog.askopenfilename(title='Load trained YOLO segmentation checkpoint',filetypes=[('PyTorch weights','*.pt')])
        if path:
            self.app.yolo.path.set(str(path));self.app.model_type_var.set('yolo');self.app._on_model_type_change()
            self.app.yolo.load()

    def _poll(self):
        self._poll_id=None
        if self._closed:return
        for _ in range(200):
            try:kind,value=self._events.get_nowait()
            except queue.Empty:break
            if kind=='line':self.app._append_train_log(value)
            elif kind=='download':
                self._download_busy=False;self.weights.set(value);self.status.set('Downloaded base: '+value)
            elif kind=='error':
                self._download_busy=False;self.status.set(value);messagebox.showerror('YOLO training',value)
            elif kind=='finished':
                self._active=False
                self.stop_button.configure(state='disabled')
                summary_path=self.run_dir/'training_summary.json'
                try:summary=json.loads(summary_path.read_text())
                except (OSError,ValueError):summary={}
                self.last_checkpoint=(summary.get('best') or summary.get('last')) if value==0 else None
                self.status.set(f'YOLO {summary.get("status", "failed")}, exit {value}. '+
                                (f'Checkpoint: {self.last_checkpoint}' if self.last_checkpoint else summary.get('error','Review the training log.')))
                self.app._append_train_log(self.status.get())
                if self.close_when_finished:
                    self.app.root.destroy();return
        if self._download_busy or self._active or not self._events.empty():
            self._schedule()

    def _destroy(self,event):
        if event.widget is self.app.root:
            self._closed=True
            self._closed_event.set();self._download_cancel.set()
            if self._active and self.run_dir is not None:
                try:(self.run_dir/'stop.requested').write_text('stop after epoch\n')
                except OSError:pass
            if self._poll_id is not None:self.app.root.after_cancel(self._poll_id)
