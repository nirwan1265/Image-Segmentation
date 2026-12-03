"""Local YOLO segmentation training from corrected, separate instance masks."""

import argparse
import json
from pathlib import Path
import traceback

from compute_devices import resolve_device, yolo_device
from roi_geometry import atomic_text
from yolo_training_data import export_dataset
from yolo_segmentation import load_local_model


def train(*, images, masks, run_dir, weights, class_name='target', epochs=50, size=640,
          batch=2, lr=.001, device='auto', val_fraction=.2, seed=0, allow_empty=True,
          allow_approximation=False, stop_file=None, require_reviewed=False):
    if require_reviewed:
        from target_label_review import require_reviewed as check_review
        source_root=Path(images).resolve().parent
        if Path(images).resolve()!=source_root/'images' or Path(masks).resolve()!=source_root/'masks':
            raise ValueError('Reviewed examples must use one dataset images/ and masks/ directory pair.')
        check_review(source_root,allow_empty=allow_empty)
    run_dir = Path(run_dir).resolve()
    for source in (Path(images).resolve(), Path(masks).resolve()):
        if run_dir==source or source in run_dir.parents or run_dir in source.parents:
            raise ValueError('Choose a training run directory outside the source annotation folders.')
    run_dir.mkdir(parents=True, exist_ok=True)
    result_file = run_dir/'training_summary.json'
    if result_file.exists() or (run_dir/'dataset').exists():
        raise ValueError('Use a new training run directory. Existing runs are never overwritten.')
    if epochs<1 or batch<1 or not 32<=size<=4096 or size%32 or not 0<lr<1 or seed<0:
        raise ValueError('Use epochs/batch >= 1, size 32-4096 in multiples of 32, 0 < learning rate < 1, and seed >= 0.')
    resolved = resolve_device(device)
    summary = dict(status='preparing', run_dir=str(run_dir), device=resolved, class_name=class_name,
                   best='', last='', epochs_completed=0, error='')
    stop_file = Path(stop_file) if stop_file else run_dir/'stop.requested'
    def save():
        atomic_text(result_file,json.dumps(summary,indent=2))
    try:
        # Loading validates a real segmentation task and never auto-downloads weights.
        model = load_local_model(weights)
        print(f'Preparing corrected masks for class {class_name!r}...',flush=True)
        report = export_dataset(images,masks,run_dir/'dataset',class_name=class_name,
            val_fraction=val_fraction,seed=seed,allow_empty=allow_empty,allow_approximation=allow_approximation)
        summary['dataset'] = str(run_dir/'dataset/dataset.yaml')
        summary['train_images'],summary['val_images'] = report['train_images'],report['val_images']
        print(f'Dataset: {report["train_images"]} train / {report["val_images"]} validation images; '
              f'{report["approximated_instances"]} explicitly approximated instances.',flush=True)
        if report['skipped_unlabeled']:
            print('Skipped unlabeled images: '+', '.join(report['skipped_unlabeled']),flush=True)
        if stop_file.exists():
            summary['status']='stopped';save();return summary
        summary['status']='training';save()
        def epoch_finished(trainer):
            summary['epochs_completed'] = int(trainer.epoch)+1
            print(f'YOLO epoch {summary["epochs_completed"]}/{epochs}',flush=True)
            if stop_file.exists():
                trainer.stop = True
                print('Stop requested: finishing this epoch and saving its checkpoint.',flush=True)
        model.add_callback('on_train_epoch_end',epoch_finished)
        # Older 8.x trainers may overwrite `stop` during validation. Reapply
        # after their checkpoint save so a request still stops at this epoch.
        def fit_finished(trainer):
            if stop_file.exists():trainer.stop=True
        model.add_callback('on_fit_epoch_end',fit_finished)
        print(f'Training YOLO segmentation on {resolved}; workers=0; local output: {run_dir}',flush=True)
        model.train(data=summary['dataset'],epochs=epochs,imgsz=size,batch=batch,lr0=lr,
                    device=yolo_device(resolved),workers=0,seed=seed,project=str(run_dir),
                    name='training',exist_ok=False,plots=False,amp=False,save=True,verbose=True,
                    optimizer='AdamW')
        trainer=model.trainer
        for key in ('best','last'):
            path=Path(getattr(trainer,key,run_dir/'training/weights'/f'{key}.pt'))
            if path.is_file():summary[key]=str(path.resolve())
        if not summary['best'] and not summary['last']:
            raise RuntimeError('Training returned without a saved best.pt or last.pt checkpoint.')
        summary['status']='stopped' if stop_file.exists() else 'completed'
        save();print('Training result: '+str(result_file),flush=True)
        return summary
    except Exception as exc:
        summary.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        save();raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('images','masks','run-dir','weights'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--class-name',default='target')
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--size',type=int,default=640)
    parser.add_argument('--batch',type=int,default=2)
    parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--device',default='auto')
    parser.add_argument('--val-fraction',type=float,default=.2)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--exclude-negatives',action='store_true')
    parser.add_argument('--allow-approximation',action='store_true')
    parser.add_argument('--stop-file')
    parser.add_argument('--require-reviewed',action='store_true')
    args=vars(parser.parse_args());args['allow_empty']=not args.pop('exclude_negatives')
    try:train(**args)
    except Exception:traceback.print_exc();raise SystemExit(1)


if __name__=='__main__':main()
