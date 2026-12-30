#!/usr/bin/env python3
"""Run fresh inference or score an ordinary COCO detection list.

infer delegates to the repository's native test-only/deploy/EMA entry point.
score independently evaluates the saved pred.json with COCO bbox AP.
For the archived Zenodo 2.0 Table 3 predictions, use score_table3.py instead.
"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Optional local defaults for "infer". Leave these blank in shared copies.
# Command-line flags override the corresponding paths. Relative paths are
# resolved from the directory where you run the command.
INFER_PATHS = {
    'config': r'',       # Experiment YAML, not the architecture graph
    'checkpoint': r'',   # Matching .pth file
    'annotation': r'',   # COCO annotation JSON for the evaluation split
    'images': r'',       # Image directory for that same split
    'output_dir': r'',   # New or empty directory for this run
}
KEYS = ['AP', 'AP50', 'AP75', 'APs', 'APm', 'APl', 'AR1', 'AR10', 'AR100', 'ARs', 'ARm', 'ARl']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def score(annotation, prediction, output, *, source='provided COCO detections'):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO(str(annotation))
    # Some pycocotools versions expect optional metadata in loadRes.
    gt.dataset.setdefault('info', {})
    gt.dataset.setdefault('licenses', [])
    # Match the native non-crowd default without changing the annotation on disk.
    for ann in gt.dataset['annotations']:
        ann.setdefault('iscrowd', 0)
        ann.setdefault('area', ann['bbox'][2] * ann['bbox'][3])
    rows = json.loads(Path(prediction).read_text(encoding='utf-8'))
    if not isinstance(rows, list) or not rows:
        raise ValueError('Expected a nonempty native COCO detection list.')
    ids = set(gt.getImgIds())
    categories = set(gt.getCatIds())
    if any(r['image_id'] not in ids or r['category_id'] not in categories for r in rows):
        raise ValueError('Unknown image/category id: check the frozen annotation and mapping.')
    ev = COCOeval(gt, gt.loadRes(rows), 'bbox')
    ev.params.imgIds = sorted(ids)
    ev.params.catIds = sorted(c['id'] for c in gt.dataset['categories']
                             if str(c.get('name', '')).lower() not in
                             {'ignored regions', 'ignored', 'ignore', 'others', 'other'})
    ev.params.maxDets = [1, 10, 100]
    ev.evaluate(); ev.accumulate(); ev.summarize()
    result = {
        'source': source,
        'protocol': 'COCO bbox, maxDets=1/10/100',
        'annotation': str(Path(annotation).resolve()), 'annotation_sha256': sha(annotation),
        'prediction': str(Path(prediction).resolve()), 'prediction_sha256': sha(prediction),
        'pycocotools': importlib.metadata.version('pycocotools'),
        'python': platform.python_version(), 'image_count': len(ids),
        'raw': dict(zip(KEYS, map(float, ev.stats))),
        'percent': dict(zip(KEYS, [float(x) * 100 for x in ev.stats])),
        'rounding': 'round full-precision percent to two decimals; never pad console precision',
        'no_extra_score_threshold': True, 'no_box_clipping': True,
        'category_ids': list(map(int, ev.params.catIds)),
        'annotation_defaults_in_memory': {'iscrowd': 0, 'area_if_missing': 'bbox width * height'},
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


def check_categories(config, annotation):
    """Check the Zenodo dataset conventions before starting the native process."""
    datasets = {'sard': range(1), 'seadronessee_odv2': range(6), 'visdrone2019': range(10)}
    dataset = next((p.name for p in Path(config).parents if p.name in datasets), None)
    if dataset is None:
        return
    with Path(annotation).open(encoding='utf-8-sig') as stream:
        ids = sorted(c['id'] for c in json.load(stream)['categories'])
    expected = list(datasets[dataset])
    if ids != expected:
        raise ValueError(f'{dataset} requires category IDs {expected} in the Zenodo 2.0 '
                         f'convention, got {ids}. Use the matching zero-based COCO annotation.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    a = sub.add_parser('score', help='Score a COCO JSON list such as pred.json.')
    a.add_argument('--annotation', required=True)
    a.add_argument('--prediction', required=True)
    a.add_argument('--output', required=True)
    a = sub.add_parser('infer', help='Run a matching DRQ-DETR or DEIM checkpoint and write metrics.json.')
    for key, default in INFER_PATHS.items():
        a.add_argument('--' + key.replace('_', '-'), default=default,
                       help='Required unless set in INFER_PATHS.')
    a.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    if args.mode == 'score':
        score(args.annotation, args.prediction, args.output)
        return
    missing = ['--' + k.replace('_', '-') for k in INFER_PATHS if not getattr(args, k).strip()]
    if missing:
        p.error('Supply these paths on the command line or in INFER_PATHS: ' + ', '.join(missing))
    for key in ('config', 'checkpoint', 'annotation', 'images'):
        path = Path(getattr(args, key)).expanduser().resolve()
        valid = path.is_dir() if key == 'images' else path.is_file()
        if not valid:
            p.error(f'Invalid {key} path: {path}')
        setattr(args, key, str(path))
    try:
        check_categories(args.config, args.annotation)
    except (ValueError, KeyError) as exc:
        p.error(f'Invalid annotation: {exc}')
    out = Path(args.output_dir).expanduser().resolve()
    # BaseSolver appends "_eval" in test-only mode. Never consume stale
    # predictions or let a new run overwrite a previous native export.
    if not out.name:
        p.error('Choose a dedicated output directory, not a filesystem root.')
    native_out = out.with_name(out.name + '_eval')
    for folder in (out, native_out):
        if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            p.error(f'Choose a new output directory; this path is in use: {folder}')
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, '-X', 'utf8', '-u', str(ROOT / 'train.py'), '-c', args.config,
           '-r', args.checkpoint, '--test-only', '--seed', '0',
           '--device', args.device, '--no-use-amp', '--output-dir', str(out), '-u',
           'eval_spatial_size=[640,640]',
           'val_dataloader.dataset.img_folder=' + json.dumps(Path(args.images).as_posix()),
           'val_dataloader.dataset.ann_file=' + json.dumps(Path(args.annotation).as_posix())]
    if sys.platform == 'win32':
        # Avoid spawning eight copies of the model dependencies for validation.
        cmd.append('val_dataloader.num_workers=0')
    evidence = {'command': cmd, 'config_sha256': sha(args.config),
                'checkpoint_sha256': sha(args.checkpoint), 'annotation_sha256': sha(args.annotation),
                'entry_sha256': sha(__file__), 'seed': 0, 'input_size': [640, 640],
                'native_entry': 'train.py --test-only / DetSolver.val() / EMA / deploy()',
                'python': sys.version, 'platform': platform.platform()}
    (out / 'invocation.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    log = out / 'native_eval.log'
    print('Native evaluation log:', log, flush=True)
    with log.open('w', encoding='utf-8') as stream:
        run = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if run.returncode:
        raise RuntimeError(f'Native evaluation failed (exit {run.returncode}); see {log}.')
    predictions = [folder / 'pred.json' for folder in (out, native_out)
                   if (folder / 'pred.json').is_file()]
    if len(predictions) != 1:
        raise RuntimeError(f'Expected exactly one fresh pred.json in {out} or {native_out}; '
                           f'found {len(predictions)}. Check native_eval.log.')
    metrics = out / 'metrics.json'
    score(args.annotation, predictions[0], metrics, source='fresh native inference')
    print('Predictions:', predictions[0])
    print('Metrics:', metrics)


if __name__ == '__main__':
    main()
