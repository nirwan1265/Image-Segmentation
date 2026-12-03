"""One general workflow, with explicit label-format and checkpoint compatibility."""

import tkinter as tk
from tkinter import ttk
from workspace_ui import FlowRow


class TrainingWorkflow:
    BINARY='One foreground mask per image'
    OBJECTS='Separate masks per object'

    def __init__(self,app,parent):
        self.app=app
        self.kind=tk.StringVar(value=self.BINARY)
        bar=FlowRow(parent);bar.pack(fill='x',pady=(0,8))
        ttk.Label(bar,text='Label format:').pack(side='left')
        self.format_box=ttk.Combobox(bar,textvariable=self.kind,values=(self.BINARY,self.OBJECTS),state='readonly',width=32)
        self.format_box.pack(side='left',padx=8);self.format_box.bind('<<ComboboxSelected>>',self.show_kind)
        self.hint=tk.StringVar()
        ttk.Label(parent,textvariable=self.hint,wraplength=850).pack(fill='x',pady=(0,8))
        self.pages=ttk.Notebook(parent);self.pages.pack(fill='both',expand=True)
        self.binary=[];self.objects=[]
        for title in ('1  Dataset & Label Review','2  Train','3  Evaluate & Use'):
            page=ttk.Frame(self.pages,padding=8);page.columnconfigure(0,weight=1)
            self.pages.add(page,text=title)
            for frames in (self.binary,self.objects):
                frame=ttk.Frame(page);frame.grid(row=0,column=0,sticky='nsew');frames.append(frame)
        navigation=FlowRow(parent);navigation.pack(fill='x',pady=8)
        ttk.Button(navigation,text='< Previous step',command=lambda:self.move(-1)).pack(side='left')
        ttk.Button(navigation,text='Next step >',command=lambda:self.move(1)).pack(side='left',padx=8)
        import tab_train
        tab_train.build(app,*self.objects)
        from root_training_panel import RootTrainingPanel
        app.root_training=RootTrainingPanel(app,self.binary[0],train_parent=self.binary[1],use_parent=self.binary[2])
        self.show_kind()

    def show_kind(self,event=None):
        binary=self.kind.get()==self.BINARY
        for frame in self.binary:frame.grid() if binary else frame.grid_remove()
        for frame in self.objects:frame.grid_remove() if binary else frame.grid()
        self.hint.set('General pixel segmentation: aligned binary masks, native-resolution U-Net tiles, optional connectivity loss and HPC. '
                      'Works for any foreground shape; existing root_dataset projects stay compatible.' if binary else
                      'General saved examples: review each object mask/NO-target image, then choose U-Net pixel segmentation or YOLO object segmentation. '
                      'Label formats and weights are not silently merged or converted.')

    def move(self,delta):
        self.pages.select(max(0,min(2,self.pages.index('current')+delta)))
