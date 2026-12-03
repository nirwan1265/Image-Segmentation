"""Shared mask editor adapted to individual object masks and explicit negatives."""

from pathlib import Path
import tkinter as tk
from tkinter import ttk,messagebox

from workspace_ui import FlowRow
import target_label_review as labels


class TargetReviewPanel:
    foreground_name='target'
    reject_text='Leave unreviewed'

    def __init__(self,app,parent):
        self.app=app;self.frame=ttk.LabelFrame(parent,text='Review saved labels before training',padding=10)
        self.frame.pack(fill='both',expand=True,pady=8)
        self.work=tk.StringVar();self.source=tk.StringVar();self.data=None
        ttk.Label(self.frame,text='Review one object mask at a time; other object masks appear cyan. '
                  'U-Net combines the objects during training; YOLO retains them separately. '
                  'NO target means none of the chosen phenotype is present, not an incorrect mask.',
                  wraplength=820).pack(fill='x')
        row=FlowRow(self.frame);row.pack(fill='x',pady=8)
        for title,action in (('Refresh saved labels',self.reload),('Review selected label',self.review),
                             ('Verify all labels',self.verify),('Remove selected object mask',self.remove)):
            ttk.Button(row,text=title,command=action).pack(side='left',padx=4)
        self.tree=ttk.Treeview(self.frame,columns=('kind','review'),selectmode='browse',height=7)
        self.tree.heading('#0',text='Image / object mask');self.tree.column('#0',width=520)
        for col in ('kind','review'):self.tree.heading(col,text=col.title());self.tree.column(col,width=115)
        self.tree.pack(fill='both',expand=True);self.tree.bind('<Double-1>',lambda e:self.review())
        self.status=tk.StringVar(value='Save labelled examples from Segmentation, then Refresh saved labels.')
        ttk.Label(self.frame,textvariable=self.status,wraplength=820).pack(fill='x',pady=6)

    def reload(self):
        try:
            root=Path(self.app.target_root_var.get() or self.app.target_root or '').expanduser()
            if not str(root) or not (root/'images').is_dir():raise ValueError('Choose the saved-example dataset first.')
            self.work.set(str(root.resolve()));self.source.set(str((root/'images').resolve()))
            self.data=labels.scan(root);selected=self.tree.selection();self.tree.delete(*self.tree.get_children())
            self.app.target_root=str(root.resolve())
            self.app.target_images_dir=root.resolve()/'images';self.app.target_masks_dir=root.resolve()/'masks'
            for e in self.data['entries']:
                kind='NO target' if e['negative'] else 'Object mask'
                self.tree.insert('', 'end',iid=e['id'],text=e['image']+' / '+Path(e['mask']).name,values=(kind,e['review']))
            if selected and self.tree.exists(selected[0]):self.tree.selection_set(selected[0])
            elif self.data['entries']:self.tree.selection_set(self.data['entries'][0]['id'])
            approved=sum(e['review']=='approved' for e in self.data['entries'])
            self.status.set(f'{approved}/{len(self.data["entries"])} labels approved; '
                            f'{len({e["image"] for e in self.data["entries"]})} labelled images. '
                            'Changed images/masks need review again. Unlabelled images are not negatives.')
            return True
        except Exception as exc:
            messagebox.showerror('Dataset review',str(exc),parent=self.app.root)
            return False

    def selected(self):
        ids=self.tree.selection()
        if self.data is None or not ids:raise ValueError('Refresh labels and select one row first.')
        return next(e for e in self.data['entries'] if e['id']==ids[0])

    def review(self):
        try:
            if hasattr(self,'reviewer') and self.reviewer.window.winfo_exists():self.reviewer.window.lift();return
            if getattr(self.app,'_train_proc',None) is not None and self.app._train_proc.poll() is None:
                raise ValueError('Finish training before editing its source labels.')
            from root_training_panel import RootLabelReview
            self.reviewer=RootLabelReview(self,self.selected())
        except Exception as exc:messagebox.showerror('Dataset review',str(exc),parent=self.app.root)

    def save_label(self,entry,mask):labels.save_annotation(self.work.get(),entry,mask)

    def reject_label(self,entry):self.status.set('Left unreviewed: '+entry['image'])

    def verify(self):
        try:
            if not self.reload():return
            items=labels.require_reviewed(self.work.get())
            self.status.set(f'All {len(items)} current labels verified. Ready for Train.')
        except Exception as exc:messagebox.showerror('Dataset review',str(exc),parent=self.app.root)

    def remove(self):
        try:
            e=self.selected()
            if not messagebox.askyesno('Remove object mask',
                'Back up and remove this object mask only? The image is kept. Removing the final mask creates a '
                'NO-target example that must be reviewed again.',parent=self.app.root):return
            labels.remove_instance(self.work.get(),e);self.reload()
        except Exception as exc:messagebox.showerror('Dataset review',str(exc),parent=self.app.root)
