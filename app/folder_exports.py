"""Image-folder export workflow shared by SAM2, custom, and YOLO inference."""

import copy
import json
import hashlib
import io
import queue
import threading
from dataclasses import asdict
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image
from image_processing import ensure_uint8_rgb
import batch_inference
import batch_resume as resume
from folder_preview import FolderPreview, ReportPreview, load_report

from export_names import folder_names, image_name, unused_directory
from mask_exports import ExportOptions, write_package
import batch_phenotypes as bp


class FolderExports:
    def __init__(self, app):
        self.app = app
        self.run = None
        self.failed_cache = {}
        self.identities = batch_inference.ModelIdentities()
        self._events = queue.Queue()
        self._poll_id = None
        self._closed = False
        self._close_when_finished = False
        self.window = None
        app.root.protocol('WM_DELETE_WINDOW', self._close_root)
        app.root.bind('<Destroy>', self._destroy, add='+')

    def options(self):
        return ExportOptions(padding=int(self.app.save_crop_padding.get()),
                             erode=int(self.app.s_halo_erode.get()),
                             feather=int(self.app.s_halo_feather.get()),
                             close=int(self.app.s_close_iters.get())).validate()

    def segment(self):
        if self.run is not None or self.app.yolo.busy or getattr(getattr(self.app,'contrast',None),'busy',False):
            messagebox.showwarning('Folder segmentation', 'A folder/model operation is already running.', parent=self.app.root)
            return
        panel = getattr(self.app, 'text_labels', None)
        review_text = bool(panel and (panel.folder_enabled.get() or panel.enabled.get()))
        if panel and panel._job is not None:
            messagebox.showwarning('OCR busy', 'Finish or cancel the current OCR job before starting a folder run.', parent=self.app.root)
            return
        if not self.app.batch_images and getattr(self.app, 'target_images_dir', None):
            self.app._maybe_use_dataset_images_for_batch(self.app.target_images_dir, allow_empty=True)
        if not self.app.batch_images:
            messagebox.showwarning('Folder segmentation', 'Open an image folder first.', parent=self.app.root)
            return
        mode = self.app.model_type_var.get()
        if ((mode == 'sam2' and self.app.sam2_model is None) or (mode == 'tip' and self.app.tipseg_model is None)):
            messagebox.showwarning('Folder segmentation', f'Load the selected {mode} model first.', parent=self.app.root)
            return
        if mode == 'yolo' and not self.app.yolo.ready():
            return
        try:
            options = self.options()
            runner = batch_inference.capture(self.app)
        except Exception as exc:
            messagebox.showerror('Folder settings', str(exc), parent=self.app.root)
            return
        root = filedialog.askdirectory(title='Choose output folder (same folder resumes completed images)')
        if not root:
            return
        if not messagebox.askyesno('Segment / resume folder',
            'Save each image as it finishes. Verified compatible images are skipped.\n'
            'Changed sources or model settings are processed into new image folders; old files are kept.\n'
            + ('Text review is ON: approve each pending image before it is saved. '
               'Stopping during review leaves that image pending.\n' if review_text else
               'Stop finishes and saves the current image before stopping.\n') + 'Continue?', parent=self.app.root):
            return
        lock = None
        try:
            root = Path(root).resolve(); root.mkdir(parents=True, exist_ok=True)
            lock = resume.OutputLock(root); lock.acquire()
            paths = list(dict.fromkeys(self.app.batch_images))
            sources = self._logical_sources(paths)
            self.run = dict(root=root, paths=paths, names=folder_names(paths, sources), sources=sources, options=options,
                images=[], failures={}, fresh={}, settings=self.app._get_all_settings(),
                phenotype_flags=dict(self.app._phen_flags()),
                phenotype_scales={path: self.app.phenotypes.scale_for(path) for path in paths},
                annotation_labels=bool(self.app.measurement_overlay.labels.get()), runner=runner, lock=lock,
                stop=threading.Event(), position=0, reused=0, repaired=0, segmented=0, processed=0,
                checking=True, work_paths=[], checked=0,
                status='preparing', candidates={}, allow_legacy=False, text_review=review_text,
                awaiting_review=None)
            self.failed_cache = {}
            self._close_when_finished = False
            self._progress_window(len(paths))
            if mode == 'yolo':
                self.app.yolo.busy = True
            self._submit(lambda: self._prepare(self.run), self._prepared)
        except Exception as exc:
            if lock:
                lock.release()
            self.run = None
            self.app.yolo.busy = False
            messagebox.showerror('Folder segmentation', str(exc), parent=self.app.root)

    def _progress_window(self, total):
        if self.window is not None and self.window.winfo_exists():
            self.window.destroy()
        self.window = tk.Toplevel(self.app.root)
        self.window.title('Segment folder | Safe stop and resume')
        self.window.transient(self.app.root)
        width = min(1100, self.app.root.winfo_screenwidth()-80)
        height = min(820, self.app.root.winfo_screenheight()-100)
        self.window.geometry(f'{width}x{height}')
        self.window.minsize(740, 560)
        body = ttk.Frame(self.window, padding=20); body.pack(fill='both', expand=True)
        self.stop_button = ttk.Button(body, text='Stop after current image', command=self.request_stop)
        self.stop_button.pack(side='bottom', anchor='e', pady=(8, 0))
        self.review_button = ttk.Button(body, text='Resume text review', command=self.resume_text_review, state='disabled')
        self.review_button.pack(side='bottom', anchor='e', pady=(8, 0))
        ttk.Label(body, text='FOLDER SEGMENTATION', style='Heading.TLabel').pack(anchor='w')
        self.progress_text = tk.StringVar(value=f'0 / {total} images')
        self.phase = tk.StringVar(value='Checking model and saved results...')
        ttk.Label(body, textvariable=self.progress_text, wraplength=590).pack(anchor='w', pady=(12, 8))
        self.progress = ttk.Progressbar(body, mode='determinate', maximum=max(1, total))
        self.progress.pack(fill='x')
        ttk.Label(body, textvariable=self.phase, wraplength=590).pack(fill='x', pady=8)
        ttk.Label(body, text=('Text review: approve before saving. Stop leaves an unapproved image pending. '
            if self.run.get('text_review') else 'Stop completes the current image. ')+
            'Restart into this same output folder to resume.',
                  style='Muted.TLabel', wraplength=590).pack(fill='x', pady=4)
        self.preview = FolderPreview(body, self.app.colors)
        self.preview.pack(fill='both', expand=True, pady=(10, 0))
        self.window.protocol('WM_DELETE_WINDOW', self.request_stop)
        # Lay out/map Stop before any worker can report that inference has begun.
        self.window.update_idletasks()
        self.window.grab_set()

    def request_stop(self):
        if self.run is None or 'stop' not in self.run:
            if self.window is not None and self.window.winfo_exists():
                self.window.destroy()
            return
        self.run['stop'].set()
        if self.run.get('awaiting_review') is not None:
            self.run['awaiting_review'] = None
            self.app.text_labels.cancel_job()
            self.app.text_labels.end_folder_review()
            self.review_button.configure(state='disabled')
            self.phase.set('Stopping: unapproved image stays pending; completed results are kept.')
            self.stop_button.configure(text='Stopping...', state='disabled')
            self._next_image()
            return
        self.phase.set('Stopping safely: finishing and saving the current image...')
        self.stop_button.configure(text='Stopping...', state='disabled')

    def _close_root(self):
        if self.run is not None:
            question = ('Stop the folder and close? Saved results are kept; an unapproved image remains pending.'
                        if self.run.get('text_review') else 'Finish saving the current image, stop, and then close?')
            if messagebox.askyesno('Stop and close?', question, parent=self.app.root):
                self._close_when_finished = True
                self.request_stop()
        else:
            training=getattr(self.app,'yolo_training',None)
            if training is not None and training._active:
                if messagebox.askyesno('Stop training and close?',
                    'Finish the current YOLO epoch, save its checkpoint, then close?',parent=self.app.root):
                    training.close_when_finished=True
                    training.stop()
            else:
                self.app.root.destroy()

    def _destroy(self, event):
        if event.widget is self.app.root:
            self._closed = True
            if self._poll_id is not None:
                self.app.root.after_cancel(self._poll_id)
            if self.run and 'stop' in self.run:
                self.run['stop'].set()

    def _submit(self, work, done):
        def worker():
            try:
                self._events.put((done, work(), None))
            except Exception as exc:
                self._events.put((done, None, f'{type(exc).__name__}: {exc}'))
        threading.Thread(target=worker, daemon=True).start()
        if self._poll_id is None:
            self._poll_id = self.app.root.after(30, self._poll)

    def _poll(self):
        self._poll_id = None
        try:
            done, value, error = self._events.get_nowait()
        except queue.Empty:
            if not self._closed:
                self._poll_id = self.app.root.after(30, self._poll)
            return
        if not self._closed:
            try:
                done(value, error)
            except Exception as exc:
                if self.run is not None:
                    run = self.run
                    run['internal_error'] = str(exc)
                    run['stop'].set()
                    run['status'] = 'stopped'
                    self.phase.set('Stopping after an internal error: '+str(exc))
                    self._submit(lambda: self._finalize_files(run), self._finished_worker)
                else:
                    messagebox.showerror('Folder operation', str(exc), parent=self.app.root)

    def _prepare(self, run):
        runner = run['runner']
        model = runner.model_fingerprint(self.identities)
        config = {k: v for k, v in run['settings'].items() if not k.startswith(('ph_', 'save_'))
                  and k not in ('yolo', 'contrast_segmentation', 'text_labels', '_description', '_version', 'halo_erode', 'halo_feather', 'close_iters')
                  and (runner.mode == 'sam2' or not k.startswith('sam_'))}
        config['rotation_angle'] = runner.angle
        if runner.mode == 'tip':
            config['custom'] = {k: v for k, v in runner.values.items() if k.startswith(('tipseg_', 'target_tipseg_'))}
            config['custom_meta'] = runner.frozen.tipseg_meta
        if runner.mode == 'sam2':
            config['sam_generator'] = {k: v for k, v in runner.values.items() if k.startswith('m_')}
            config['target_filter'] = {k: v for k, v in runner.values.items()
                if k.startswith(('target_filter_', 'target_cls_')) or k == 'target_use_classifier'}
            config['filter_stats'] = runner.frozen.target_filter_stats
            config['classifier_meta'] = runner.frozen.target_clf_meta
        if runner.mode == 'yolo':
            config['yolo'] = asdict(runner.options)
        if runner.mode == 'contrast':
            # Other backend weights, enhancement/color cleanup and training
            # controls have no influence on deterministic Contrast output.
            config = dict(segmentation_backend='contrast',rotation_angle=runner.angle,
                          contrast=asdict(runner.options))
        base = Path(__file__).parent
        inference_names = ('gui_app.py','batch_inference.py','image_processing.py','contrast_segmentation.py') if runner.mode == 'contrast' else (
            'gui_app.py','batch_inference.py','image_processing.py','mask_utils.py','tip_segmenter_model.py','yolo_segmentation.py')
        inference_code = {name: resume.digest_file(base/name) for name in
            inference_names}
        export_code = {name: resume.digest_file(base/name) for name in
            ('mask_exports.py', 'batch_phenotypes.py', 'phenotype_measurements.py', 'measurement_overlay.py',
             'export_names.py', 'text_label_geometry.py')}
        return dict(inference_hash=resume.digest(dict(schema=resume.SCHEMA, model=model, config=config, code=inference_code)),
                    export_code=export_code, candidates=resume.candidates(run['root']))

    def _prepared(self, value, error):
        run = self.run
        if error:
            self.phase.set(error)
            run['stop'].set()
            self._end_prepare_error(error)
            return
        run.update(value)
        if run['stop'].is_set():
            self._end_prepare_error(None)
            return
        has_legacy = any(not data.get('resume') for path in run['paths']
            for _, data in run['candidates'].get(str(Path(path).resolve()), []))
        if has_legacy:
            run['allow_legacy'] = messagebox.askyesno('Older results need confirmation',
                'Older results lack a verifiable model fingerprint. Reuse their saved masks without segmentation?\n'
                'Choose Yes ONLY if you know they came from the intended model/settings. The input pixels must still match.\n'
                'No keeps those folders but re-segments unverified images.', default='no', parent=self.window)
        run['status'] = 'running'
        # Archive the previous index/table once; their image folders are never changed.
        for name in ('batch_results.json', bp.COMBINED_NAME):
            source = run['root']/name
            if source.exists():
                suffix, index = source.suffix, 1
                backup = source.with_name(source.stem+f'.previous_{index:03d}'+suffix)
                while backup.exists():
                    index += 1; backup = source.with_name(source.stem+f'.previous_{index:03d}'+suffix)
                import shutil
                shutil.copy2(source, backup)
        if not self._checkpoint():
            run['stop'].set()
        self._next_image()

    def _end_prepare_error(self, error):
        run, self.run = self.run, None
        run['lock'].release()
        self.app.yolo.busy = False
        self.window.grab_release()
        self.stop_button.configure(text='Close', state='normal', command=self.window.destroy)
        self.window.protocol('WM_DELETE_WINDOW', self.window.destroy)
        if not error:
            self.phase.set('Stopped before segmentation. Existing results were not changed.')
        if error:
            messagebox.showerror('Folder preparation', error, parent=self.window)
        if self._close_when_finished:
            self.app.root.destroy()

    def _next_image(self):
        run = self.run
        paths = run['paths'] if run['checking'] else run['work_paths']
        if run['stop'].is_set() or (not run['checking'] and run['position'] >= len(paths)):
            run['status'] = 'stopped' if run['stop'].is_set() else 'completed'
            self.phase.set('Finalizing the combined CSV and checkpoint...')
            self._submit(lambda: self._finalize_files(run), self._finished_worker)
            return
        if run['position'] >= len(paths):
            run['checking'] = False
            run['position'] = 0
            return self._next_image()
        path = paths[run['position']]
        phase = f'Verifying saved results ({run["checked"]+1}/{len(paths)})' if run['checking'] else 'Segmenting / saving'
        self.phase.set(f'{phase}: {Path(path).name}')
        self._submit(lambda: self._process_with_preview(run, path, check_only=run['checking']),
                     lambda result, error: self._image_done(path, result, error))

    def _process_with_preview(self, run, path, check_only=False):
        result = self._process_image(run, path, check_only)
        if result['action'] not in ('pending', 'review'):
            # Use only the published report; thumbnail I/O never blocks Tk.
            try:
                result['preview'] = load_report(run['root'], result['item'])
            except Exception as exc:
                result['preview'] = ReportPreview(error=str(exc))
        return result

    def resume_text_review(self):
        run = self.run
        pending = run.get('awaiting_review') if run else None
        if pending is None: return
        path, sr = pending['path'], pending['sr']
        self.window.grab_release()
        self.review_button.configure(state='normal')
        self.stop_button.configure(text='Stop; leave review pending')
        self.phase.set('Waiting for text approval: '+Path(path).name+' (not saved yet)')
        self.app.img_path = path
        self.app.img_orig = self.app.img = sr.img_color
        self.app.img_preview = None
        self.app.sr = sr
        self.app._picks.clear(); self.app._undo_stack.clear()
        if path in self.app.batch_images:
            self.app.batch_idx = self.app.batch_images.index(path)
            self.app._update_batch_status()
        self.app.workspace.pages.select(self.app.workspace.segment_page)
        self.app._rebuild_mask_list()
        self.app.show_image(self.app._overlay_all_masks_colored(sr.img_color) if sr.masks else sr.img_color)
        self.app.text_labels.begin_folder_review(
            lambda result: self._review_approved(run, pending, result), self.request_stop)

    def _review_approved(self, run, pending, sr):
        if self.run is not run or run.get('awaiting_review') is not pending or run['stop'].is_set(): return
        path = pending['path']
        if sr is not pending['sr']: raise ValueError('The approved masks are not the pending folder image.')
        run['awaiting_review'] = None
        self.app.text_labels.end_folder_review()
        self.review_button.configure(state='disabled')
        self.stop_button.configure(text='Stop after current save')
        self.window.grab_set()
        self.phase.set('Saving reviewed image: '+Path(path).name)
        def save():
            self._unchanged(path, pending['proof']['source_sha256'])
            result = dict(action=pending['completion_action'], sr=sr,
                item=self._export_image(run, path, sr, pending['proof']))
            try: result['preview'] = load_report(run['root'], result['item'])
            except Exception as exc: result['preview'] = ReportPreview(error=str(exc))
            return result
        self._submit(save, lambda result, error: self._image_done(path, result, error))

    def _export_hash(self, run, path):
        return resume.digest(dict(options=asdict(run['options']), flags=run['phenotype_flags'],
            scale=run['phenotype_scales'][path], labels=run['annotation_labels'],
            reviewed_text=bool(run.get('text_review')),
            source_name=run['sources'].get(path) or Path(path).name, code=run['export_code']))

    def _load_saved(self, run, bundle, data):
        directory = bundle.parent
        rgb = ensure_uint8_rgb(Image.open(resume.safe_path(directory, data['image_png'])))
        masks = []
        frozen = run['runner'].frozen
        import mask_exports
        for item in data['masks']:
            binary, _ = mask_exports.read_mask(item, directory, rgb.shape)
            bbox, area = frozen._bbox_area_from_mask(binary)
            masks.append(dict(segmentation=binary, bbox=bbox, area=area,
                meta={**(item.get('meta') or {}), **frozen._restore_geometry_metadata(item, directory, binary.shape)}))
        from gui_app import SegResult
        return SegResult(masks, rgb, run['runner'].preview(rgb), bool(data.get('rotate_applied')), data.get('source_name'),
                         copy.deepcopy(data.get('text_review')))

    @staticmethod
    def _review_hash(review, labels):
        return resume.digest(dict(review=review, labels=labels))

    @classmethod
    def _review_verified(cls, data):
        review = data.get('text_review')
        if (not isinstance(review, dict) or review.get('reviewed') is not True
                or review.get('folder_approval') not in ('reviewed', 'defaults_confirmed')
                or not isinstance(review.get('labels'), list)
                or not all(isinstance(label, dict) and label.get('reviewed') is True for label in review['labels'])):
            return False
        labels = [(item.get('meta') or {}).get('text_label') for item in data.get('masks', [])]
        return (data.get('resume') or {}).get('text_review_hash') == cls._review_hash(review, labels)

    def _publish_or_review(self, run, path, sr, proof, action, reviewed=False):
        if run.get('text_review') and not reviewed:
            return dict(action='review', completion_action=action, sr=sr, proof=proof)
        return dict(action=action, item=self._export_image(run, path, sr, proof), sr=sr)

    def _process_image(self, run, path, check_only=False):
        from gui_app import SegResult
        raw = Path(path).read_bytes()
        source_hash = hashlib.sha256(raw).hexdigest()
        export_hash = self._export_hash(run, path)
        proof = dict(source_image=str(Path(path).resolve()), source_sha256=source_hash,
                     inference_hash=run['inference_hash'], export_hash=export_hash)
        matching = run['candidates'].get(str(Path(path).resolve()), [])
        repair = None
        for bundle, data in reversed(matching):
            action = resume.verify(bundle, data, source_hash, run['inference_hash'], export_hash)
            approved = not run.get('text_review') or self._review_verified(data)
            if action == 'reused' and approved:
                self._unchanged(path, source_hash)
                return dict(action='reused', item=self._entry(run, path, bundle, data), sr=None)
            if action in ('repaired', 'reused') and repair is None:
                repair = (bundle, data)
        if check_only:
            return dict(action='pending')
        if repair is not None:
            sr = self._load_saved(run, *repair)
            self._unchanged(path, source_hash)
            return self._publish_or_review(run, path, sr, proof, 'repaired', self._review_verified(repair[1]))
        rgb = ensure_uint8_rgb(Image.open(io.BytesIO(raw)))
        del raw
        if abs(run['runner'].angle) > 1e-6:
            rgb = run['runner'].frozen._rotate_any(rgb, run['runner'].angle)
        if run['allow_legacy']:
            for bundle, data in reversed(matching):
                if not data.get('resume'):
                    try:
                        sr = self._load_saved(run, bundle, data)
                        if np.array_equal(sr.img_color, rgb):
                            self._unchanged(path, source_hash)
                            proof['adopted_legacy'] = True
                            return self._publish_or_review(run, path, sr, proof, 'repaired')
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
        masks, preview, original = run['runner'].predict(rgb)
        self._unchanged(path, source_hash)
        sr = SegResult(masks, original, preview, bool(abs(run['runner'].angle)>1e-6), run['sources'].get(path))
        return self._publish_or_review(run, path, sr, proof, 'segmented')

    @staticmethod
    def _unchanged(path, source_hash):
        if resume.digest_file(path) != source_hash:
            raise ValueError('Source image changed during processing; retry it on resume.')

    def _entry(self, run, path, bundle, data):
        directory = Path(bundle).parent
        png = data.get('annotated_png')
        return dict(name=directory.name, source_name=Path(path).name, source_image=str(path),
            bundle=Path(bundle).relative_to(run['root']).as_posix(), n_masks=len(data['masks']),
            phenotypes_csv=(directory/data['phenotypes_csv']).relative_to(run['root']).as_posix(),
            phenotype_rows=data.get('phenotype_rows', len(data['masks'])),
            scale_px_per_mm=run['phenotype_scales'][path], measurement_errors=data.get('measurement_errors', 0),
            annotated_png=(directory/png).relative_to(run['root']).as_posix() if png else '',
            annotation_error=data.get('annotation_error', ''))

    def _export_image(self, run, path, sr, proof=None):
        if not getattr(sr, 'source_name', None):
            sr.source_name = run['sources'].get(path)
        rows = bp.measure_image(sr, path, run['phenotype_flags'], run['phenotype_scales'][path])
        if proof is not None and run.get('text_review'):
            from export_names import text_label_payload
            proof = dict(proof, text_review_hash=self._review_hash(sr.text_review,
                [text_label_payload(record) for record in sr.masks]))
        directory, bundle, _ = write_package(run['root'], path, sr, options=run['options'],
            folder_name=run['names'][path], phenotype_rows=rows, annotation_labels=run['annotation_labels'],
            annotation_scale=run['phenotype_scales'][path], resume_proof=proof)
        return self._entry(run, path, bundle, json.loads(bundle.read_text(encoding='utf-8')))

    def _image_done(self, path, result, error):
        run = self.run
        if not error and result['action'] == 'review':
            if run['stop'].is_set():
                self._next_image()
            else:
                run['awaiting_review'] = dict(result, path=path)
                self.resume_text_review()
            return
        if error:
            self.record_failure(path, error)
            run['processed'] += 1
        elif result['action'] == 'pending':
            run['work_paths'].append(path)
        else:
            run[result['action']] += 1
            run['images'].append(result['item'])
            run['fresh'][path] = result['sr']
            self.app._batch_bundle_paths[path] = str(run['root']/result['item']['bundle'])
            if result['sr'] is not None:
                self.app._batch_mask_cache[path] = result['sr']
            else:
                self.app._batch_mask_cache.pop(path, None)
            run['processed'] += 1
        run['position'] += 1
        if run['checking']:
            run['checked'] += 1
        self.progress.configure(value=run['processed'])
        self.progress_text.set(f'{run["processed"]} / {len(run["paths"])} done | '
            f'{run["segmented"]} new, {run["reused"]} reused, {run["repaired"]} repaired, {len(run["failures"])} failed')
        if (error or result['action'] != 'pending') and not self._checkpoint():
            run['stop'].set()
        if error:
            self.preview.failed(Path(path).name, error)
        elif result['action'] != 'pending':
            self.preview.add_result(run['root'], result['item'], result['preview'], Path(path).name,
                                    result['action'], result['item']['n_masks'])
        self.app.root.after(1, self._next_image)

    def _checkpoint(self):
        try:
            self._index(self.run)
            return True
        except Exception as exc:
            self.phase.set('Checkpoint write failed; stopping safely: '+str(exc))
            return False

    def _finalize_files(self, run):
        run['phenotypes'] = dict(combined_csv='', combined_rows=0, combined_error='',
            measurement_errors=sum(item['measurement_errors'] for item in run['images']),
            measurement_flags=run['phenotype_flags'])
        try:
            count = bp.combine_csvs([run['root']/item['phenotypes_csv'] for item in run['images']], run['root']/bp.COMBINED_NAME)
            run['phenotypes'].update(combined_csv=bp.COMBINED_NAME, combined_rows=count)
        except Exception as exc:
            run['phenotypes']['combined_error'] = str(exc)
        self._index(run)

    def _finished_worker(self, _result, error):
        run, self.run = self.run, None
        if run.get('text_review'):
            self.app.text_labels.cancel_job()
            self.app.text_labels.end_folder_review()
        self.review_button.configure(state='disabled')
        error = error or run.get('internal_error')
        try:
            run['lock'].release()
        except OSError as exc:
            error = (error+'; ' if error else '')+'Could not remove output lock: '+str(exc)
        self.app.yolo.busy = False
        self.window.grab_release()
        self.stop_button.configure(text='Close', state='normal', command=self.window.destroy)
        self.window.protocol('WM_DELETE_WINDOW', self.window.destroy)
        self.phase.set(f'{run["status"].title()}. Saved results: {run["root"]}')
        current = run['fresh'].get(str(self.app.img_path or ''))
        if current is not None:
            self.app.sr = current; self.app.img = current.img_color
            self.app._picks.clear(); self.app._rebuild_mask_list(); self.app.show_image(current.img_color)
        elif self.app.img_path in run['fresh']:
            self.app.sr = None
            if self.app.img_path in self.app.batch_images:
                self.app._load_batch_index(self.app.batch_images.index(self.app.img_path))
        warning = (error or run['status']=='stopped' or run['failures'] or
                   run.get('phenotypes', {}).get('combined_error') or
                   any(item['annotation_error'] or item['measurement_errors'] for item in run['images']))
        self.app.set_status(f'{run["status"].title()}: {len(run["images"])} saved / reused; '
                            f'{len(run["paths"])-run["processed"]} pending.', 'warning' if warning else 'success')
        if self._close_when_finished:
            self.app.root.destroy()
            return
        if error:
            messagebox.showerror('Folder checkpoint', 'Image folders are saved, but finalization failed: '+error, parent=self.window)
        else:
            annotations = sum(bool(item['annotation_error']) for item in run['images'])
            messagebox.showinfo('Folder '+run['status'],
                f'{run["processed"]} / {len(run["paths"])} images checked. {len(run["images"])} saved/reused.\n'
                f'{run["reused"]} reused, {run["repaired"]} repaired without inference.\n'
                f'{len(run["failures"])} failed, {len(run["paths"])-run["processed"]} pending.\n'
                f'Annotation errors: {annotations}. Measurement errors: {run["phenotypes"]["measurement_errors"]}.\n'
                f'Combined CSV: {run["phenotypes"]["combined_error"] or bp.COMBINED_NAME}\n\n'
                f'{run["root"]}\nChoose this SAME output folder to resume.' +
                ('\n\nFailures:\n'+'\n'.join(f'{Path(path).name}: {reason}'
                    for path, reason in list(run['failures'].items())[:6]) if run['failures'] else ''), parent=self.window)

    @staticmethod
    def _run_root(root):
        root = Path(root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        if (root/'batch_results.json').exists() or (root/bp.COMBINED_NAME).exists():
            root = unused_directory(root, 'batch_export')
            root.mkdir()
        return root

    def _logical_sources(self, paths):
        sources = {path: getattr(self.app._batch_mask_cache.get(path), 'source_name', None) for path in paths}
        if self.app.img_path in paths and self.app.sr is not None:
            sources[self.app.img_path] = self.app.sr.source_name
        return sources

    def record_failure(self, path, error):
        if self.run is not None:
            self.run['failures'][path] = str(error)
            if path in self.app._batch_mask_cache:
                self.failed_cache[path] = self.app._batch_mask_cache[path]

    def record_result(self, path, sr):
        if self.run is None:
            return
        self.run['fresh'][path] = sr
        try:
            self.run['images'].append(self._export_image(self.run, path, sr))
            self.app.set_status(f'Saved {len(self.run["images"])} / {len(self.run["paths"])} images', 'processing')
            self.app.root.update_idletasks()
        except Exception as exc:
            self.run['failures'][path] = 'Export failed: ' + str(exc)

    def finish(self):
        run, self.run = self.run, None
        if run is None:
            return
        for path in run['paths']:
            if path not in run['fresh'] and path not in run['failures']:
                run['failures'][path] = 'No new segmentation result was produced.'
        run['phenotypes'] = dict(combined_csv='', combined_rows=0, combined_error='',
            measurement_errors=sum(item['measurement_errors'] for item in run['images']),
            measurement_flags=run['phenotype_flags'])
        try:
            count = bp.combine_csvs([run['root']/item['phenotypes_csv'] for item in run['images']],
                                    run['root']/bp.COMBINED_NAME)
            run['phenotypes'].update(combined_csv=bp.COMBINED_NAME, combined_rows=count)
        except Exception as exc:
            run['phenotypes']['combined_error'] = str(exc)
        try:
            self._index(run)
            current = run['fresh'].get(str(self.app.img_path or ''))
            if current is not None:
                self.app.sr = current
                self.app.img = current.img_color
                self.app.img_preview = None
                self.app._picks.clear()
                self.app._rebuild_mask_list()
                self.app.show_image(current.img_color)
            count = len(run['images'])
            total = sum(item['n_masks'] for item in run['images'])
            annotation_errors = [item for item in run['images'] if item['annotation_error']]
            self.app.set_status(f'Folder finished: {count} images saved, {len(run["failures"])} failed.',
                                'warning' if run['failures'] or run['phenotypes']['combined_error'] or
                                run['phenotypes']['measurement_errors'] or annotation_errors else 'success')
            messagebox.showinfo('Folder segmentation saved',
                f'Saved {count} / {len(run["paths"])} images and {total} regions to:\n{run["root"]}\n\n'
                'Each image has its own folder with full-size masks, padded cropped masks, and RGBA segments.\n'
                'A phenotype CSV is included in each image folder.\n' +
                f'Annotated measurement PNGs: {count-len(annotation_errors)} / {count} images.\n' +
                (f'Combined CSV: {bp.COMBINED_NAME} ({run["phenotypes"]["combined_rows"]} rows).\n'
                 if not run['phenotypes']['combined_error'] else
                 'Combined CSV FAILED; per-image CSVs are intact: ' + run['phenotypes']['combined_error'] + '\n') +
                f'Measurement error rows: {run["phenotypes"]["measurement_errors"]}. Review QC before analysis.\n' +
                ('\nAnnotation errors (masks/CSVs were kept):\n' + '\n'.join(
                    f'{item["source_name"]}: {item["annotation_error"]}' for item in annotation_errors[:8])+'\n'
                 if annotation_errors else '') +
                'Open batch_results.json with Load batch results.\n' +
                ('\nFailures (not exported as fresh results):\n' + '\n'.join(
                    f'{Path(path).name}: {error}' for path, error in list(run['failures'].items())[:8])
                 if run['failures'] else ''), parent=self.app.root)
        except Exception as exc:
            messagebox.showerror('Batch index', 'Image folders already written are intact, but the batch index failed:\n' + str(exc),
                                 parent=self.app.root)

    @staticmethod
    def _index(run):
        from roi_geometry import atomic_text
        data = dict(version=2, type='batch_results', images=run['images'], n_images=len(run['images']),
                    total_masks=sum(item['n_masks'] for item in run['images']),
                    mask_save=dict(full=True, crop=True, padding_px=run['options'].padding),
                    failures=[dict(source_image=str(path), error=error) for path, error in run['failures'].items()],
                    phenotypes=run.get('phenotypes', dict(combined_csv='', combined_pending=True)),
                    resume_schema=resume.SCHEMA if 'lock' in run else None,
                    status=run.get('status', 'completed'),
                    progress=dict(total=len(run['paths']), processed=run.get('processed', len(run['images'])),
                        reused=run.get('reused', 0), repaired=run.get('repaired', 0), segmented=run.get('segmented', 0),
                        pending=[path for path in run['paths'] if path not in run['fresh'] and path not in run['failures']]),
                    annotated_images=dict(enabled=True, labels=run['annotation_labels'],
                        scope='all_exported_regions', format='PNG',
                        saved=sum(bool(item['annotated_png']) for item in run['images']),
                        errors=sum(bool(item['annotation_error']) for item in run['images'])),
                    settings=run['settings'])
        atomic_text(run['root']/'batch_results.json', json.dumps(data, indent=2))

    def save_cached(self):
        if self.run is not None or self.app.yolo.busy:
            messagebox.showwarning('Batch export', 'Wait for the current operation to finish.', parent=self.app.root)
            return
        cache = dict(self.app._batch_mask_cache)
        if self.app.img_path and self.app.sr is not None:
            cache[str(self.app.img_path)] = self.app.sr
        paths = [path for path in self.app.batch_images if path in cache
                 and self.failed_cache.get(path) is not cache[path]]
        if not paths:
            messagebox.showwarning('Batch export', 'No valid cached batch results. Run Segment folder first.', parent=self.app.root)
            return
        root = filedialog.askdirectory(title='Choose output folder for cached batch results')
        if not root:
            return
        try:
            options = self.options()
            root = self._run_root(root)
            sources = self._logical_sources(paths)
            self.run = dict(root=root, paths=paths, names=folder_names(paths, sources), sources=sources, options=options,
                            images=[], failures={}, fresh={}, settings=self.app._get_all_settings(),
                            phenotype_flags=dict(self.app._phen_flags()),
                            phenotype_scales={path: self.app.phenotypes.scale_for(path) for path in paths},
                            annotation_labels=bool(self.app.measurement_overlay.labels.get()))
            for path in paths:
                self.record_result(path, cache[path])
            self.finish()
        except Exception as exc:
            self.run = None
            messagebox.showerror('Batch export', str(exc), parent=self.app.root)

    def save_current(self, indices, phenotypes=False):
        if self.app.sr is None:
            messagebox.showwarning('Mask export', 'Segment an image or load masks first.', parent=self.app.root)
            return
        if not indices:
            messagebox.showwarning('Mask export', 'No mask regions to export.', parent=self.app.root)
            return
        root = filedialog.askdirectory(title='Choose output root (an image-named folder will be created)')
        if not root:
            return
        try:
            source = str(self.app.img_path or '')
            directory, bundle, _ = write_package(root, source, self.app.sr, list(indices), self.options())
            if phenotypes:
                name = image_name(self.app.sr.source_name or source)
                self.app._write_individual_phenotypes(indices, self.app._phen_flags(), directory/f'{name}_phenotypes_individual.csv')
                self.app._write_joint_phenotypes(indices, self.app._phen_flags(), directory/f'{name}_phenotypes_joint.csv')
            messagebox.showinfo('Masks saved', f'Saved {len(indices)} regions to:\n{directory}\n\n'
                f'Full-size and padded cropped masks are both included.\nBundle: {bundle.name}', parent=self.app.root)
        except Exception as exc:
            messagebox.showerror('Mask export', str(exc), parent=self.app.root)
