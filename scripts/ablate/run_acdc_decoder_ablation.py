"""Run per-class ACDC Mask Decoder frozen/unfrozen comparisons."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path(sys.executable)
BASE = ROOT / 'outputs/legacy/acdc_decoder_ablation_10ep_seed1337_20261103'
OLD_ROOT = ROOT / 'outputs/legacy/acdc_perclass_10pct_seed1337'
CLASSES = {'LV': 'acdc-lv', 'MYO': 'acdc-myo', 'RV': 'acdc-rv'}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize():
    rows = []
    for cls in CLASSES:
        for variant in ('frozen', 'unfrozen'):
            tag = f'acdc_{cls.lower()}_{variant}'
            result = BASE / tag / 'eval_original/prediction_summary.json'
            if not result.is_file():
                continue
            metrics = json.loads(result.read_text())
            rows.append({
                'dataset': f'ACDC-{cls}', 'class': cls, 'budget_pct': 10,
                'variant': variant, 'epochs': 10,
                'dice': metrics['reported_mean_f1'] * 100,
                'iou': metrics['reported_mean_iou'] * 100,
                'recall': metrics['mean_recall'] * 100 if metrics['mean_recall'] is not None else '',
                'empty_pred': metrics['empty_pred_count'], 'images': metrics['num_images'],
                'best_validation_epoch': metrics['best_validation_epoch'],
                'train_source': 'reused_frozen_baseline' if variant == 'frozen' else 'decoder_unfrozen',
                'checkpoint': metrics['checkpoint'],
            })
    if rows:
        with (BASE / 'summary.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def prepare():
    if BASE.exists():
        raise FileExistsError(f'Output already exists; refusing to overwrite: {BASE}')
    BASE.mkdir(parents=True)
    fixed = BASE / 'fixed_inputs'
    fixed.mkdir()
    source = BASE / 'source'
    source.mkdir()
    shutil.copy2(Path(__file__), BASE / 'launcher_snapshot.py')
    for name in ("duetsam", "third_party"):
        shutil.copytree(ROOT / name, source / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (source / "scripts" / "train").mkdir(parents=True)
    (source / "scripts" / "evaluate").mkdir()
    shutil.copy2(ROOT / "scripts" / "__init__.py", source / "scripts" / "__init__.py")
    for name in ("__init__.py", "run_medical_manifest.py"):
        shutil.copy2(ROOT / "scripts" / "train" / name, source / "scripts" / "train" / name)
    for name in ("__init__.py", "export_test_predictions.py"):
        shutil.copy2(ROOT / "scripts" / "evaluate" / name, source / "scripts" / "evaluate" / name)
    for name in ('data', 'assets', 'checkpoints'):
        (source / name).symlink_to(ROOT / name, target_is_directory=True)
    (source / 'source_root.txt').write_text(str(ROOT) + '\\n')

    source_hashes = {
        str(p.relative_to(source)): sha256(p)
        for p in source.rglob('*')
        if p.is_file() and p.suffix in ('.py', '.yaml', '.yml')
        and not any(part in ('data', 'assets', 'checkpoints')
                    for part in p.relative_to(source).parts)
    }
    runs = []
    frozen_status = {}
    for cls, dataset in CLASSES.items():
        old = OLD_ROOT / f'{dataset}_drop01'
        cfg = json.loads((old / 'effective_config.json').read_text())
        summary = json.loads((old / 'dataset_summary.json').read_text())
        old_checkpoint = old / f'ACDC-{cls}/save/best-student.pth'
        alignment = old / 'ifp_alignment/ifp_medical_foreground_best.pt'
        assert old_checkpoint.is_file() and alignment.is_file()
        manifest_dir = old / 'lists'
        labeled = fixed / f'{cls.lower()}_labeled_indices.json'
        support = fixed / f'{cls.lower()}_support_indices.json'
        write_json(labeled, summary['labeled_indices'])
        write_json(support, summary['support_indices'])
        alignment_copy = fixed / f'{cls.lower()}_alignment.pt'
        shutil.copy2(alignment, alignment_copy)

        current_root = ROOT / f'Data/ACDC-{cls}'
        for split, file in (('train', 'train.csv'), ('validation', 'validation.csv'), ('test', 'test.csv')):
            old_rows = list(csv.DictReader((manifest_dir / file).open()))
            current_rows = list(csv.DictReader((current_root / 'manifests' / file).open()))
            assert [(r['image'], r['mask']) for r in old_rows] == [
                (r['image'], r['mask']) for r in current_rows], f'{dataset} {split} manifest不一致'

        frozen_tag = f'acdc_{cls.lower()}_frozen'
        frozen_eval_dir = BASE / frozen_tag / 'eval_original'
        (frozen_eval_dir / 'pred_masks').mkdir(parents=True)
        eval_command = [str(PYTHON), '-u', str(source / 'scripts' / 'evaluate' / 'export_test_predictions.py'),
                        '--dataset', dataset, '--experiment-dir', str(old),
                        '--test-list', str(manifest_dir / 'test.csv'),
                        '--device', 'cuda', '--batch-size', '1',
                        '--metrics-resolution', 'original', '--logit-threshold', '0.0',
                        '--result-dir', str(frozen_eval_dir)]
        frozen_status[frozen_tag] = {'state': 'pending', 'training_skipped': True,
                                     'reused_checkpoint': str(old_checkpoint),
                                     'source_effective_config': str(old / 'effective_config.json'),
                                     'alignment_sha256': sha256(alignment)}

        unfrozen_tag = f'acdc_{cls.lower()}_unfrozen'
        run = BASE / unfrozen_tag
        train_command = [str(PYTHON), '-u', str(source / 'scripts' / 'train' / 'run_medical_manifest.py'),
                         '--dataset', dataset, '--labeled-ratio', '0.10', '--gpu', '1',
                         '--output-dir', str(run), '--epochs', '10', '--seed', '1337',
                         '--batch-size', '4', '--val-batch-size', '16',
                         '--alignment-checkpoint', str(alignment_copy),
                         '--labeled-indices-file', str(labeled),
                         '--support-indices-file', str(support),
                         '--labeled-prompt-mode', cfg['labeled_prompt_mode'],
                         '--labeled-gt-prompt-probability', str(cfg['labeled_gt_prompt_probability']),
                         '--labeled-batch-probability', str(cfg['labeled_batch_probability']),
                         '--train-prompt-dropout', str(cfg['train_prompt_dropout']),
                         '--teacher-weight', str(cfg['teacher_weight']),
                         '--anchor-weight', str(cfg['anchor_weight']),
                         '--contrast-weight', str(cfg['contrast_weight']),
                         '--supervised-weight', str(cfg['supervised_weight']),
                         '--supervised-iou-weight', str(cfg['supervised_iou_weight']),
                         '--learning-rate', str(cfg['learning_rate']),
                         '--warmup-steps', str(cfg['warmup_steps']),
                         '--unsupervised-rampup-epochs', str(cfg['unsupervised_rampup_epochs']),
                         '--verify-decoder-update', '--train-mask-decoder',
                         '--decoder-learning-rate', str(cfg['learning_rate'] * 0.1)]
        unfrozen_eval = [str(PYTHON), '-u', str(source / 'scripts' / 'evaluate' / 'export_test_predictions.py'),
                         '--dataset', dataset, '--experiment-dir', str(run),
                         '--device', 'cuda', '--batch-size', '1',
                         '--metrics-resolution', 'original', '--logit-threshold', '0.0',
                         '--result-dir', str(run / 'eval_original')]
        runs.append({
            'class': cls, 'dataset': dataset, 'budget_pct': 10, 'epochs': 10,
            'labeled_count': summary['labeled_count'], 'tag': unfrozen_tag,
            'decoder_lr': cfg['learning_rate'] * 0.1,
            'lora_lr': cfg['learning_rate'], 'alignment_sha256': sha256(alignment),
            'initial_checkpoint': str(ROOT / 'checkpoints/sam2.1_hiera_large.pt'),
            'initial_checkpoint_sha256': sha256(ROOT / 'checkpoints/sam2.1_hiera_large.pt'),
            'train_command': train_command, 'eval_command': unfrozen_eval,
            'frozen_reference_tag': frozen_tag,
        })

    manifest = {
        'created_at': datetime.now().isoformat(), 'seed': 1337, 'gpu': 1,
        'execution': 'sequential', 'source_root': str(source),
        'source_hashes': source_hashes, 'runs': runs,
        'frozen_references': frozen_status,
        'selection': 'validation_mean_iou', 'test_metrics': 'original_resolution',
        'comparison': '每类只新增Mask Decoder可训练性，Decoder LR为LoRA LR的1/10；冻结版复用原10epoch checkpoint',
        'caveat': '旧冻结run无历史源码快照与初始权重哈希，已复用配置、列表、标注索引和IFP头，但跨run训练非严格重放。',
    }
    write_json(BASE / 'experiment_manifest.json', manifest)
    status = {tag: {'state': 'pending', **data} for tag, data in frozen_status.items()}
    status.update({run['tag']: {'state': 'pending', 'gpu': 1} for run in runs})
    write_json(BASE / 'queue_status.json', status)
    return manifest


def run_queue():
    lock = (BASE / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((BASE / 'experiment_manifest.json').read_text())
    status = json.loads((BASE / 'queue_status.json').read_text())
    # A killed evaluator is safe to retry because it only rewrites derived outputs.
    for tag, entry in status.items():
        summary = BASE / tag / 'eval_original/prediction_summary.json'
        if entry['state'] == 'evaluating' and not summary.is_file():
            entry.update(state='pending', interrupted_evaluation=True)
    write_json(BASE / 'queue_status.json', status)
    environment = os.environ.copy()
    environment.pop('LD_LIBRARY_PATH', None)
    environment.update({'CUDA_VISIBLE_DEVICES': '1', 'OMP_NUM_THREADS': '4',
                        'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
                        'WESAM_NUM_WORKERS': '0', 'NO_ALBUMENTATIONS_UPDATE': '1',
                        'PYTHONUNBUFFERED': '1'})
    for tag, entry in manifest['frozen_references'].items():
        if status[tag]['state'] == 'completed':
            continue
        if status[tag]['state'] != 'pending':
            raise RuntimeError(f'{tag} is not pending; inspect logs before resuming')
        status[tag].update(state='evaluating', started_at=datetime.now().isoformat(), gpu=1)
        write_json(BASE / 'queue_status.json', status)
        source_root = Path(manifest['source_root'])
        command = [str(PYTHON), '-u', str(source_root / 'scripts' / 'evaluate' / 'export_test_predictions.py')]
        frozen = next(run for run in manifest['runs'] if run['frozen_reference_tag'] == tag)
        reference = Path(entry['reused_checkpoint']).parents[2]
        old_run = Path(entry['source_effective_config']).parent
        command += ['--dataset', frozen['dataset'], '--experiment-dir', str(reference),
                    '--test-list', str(old_run / 'lists/test.csv'), '--root-dir', str(ROOT / f'Data/{frozen["dataset"].upper()}'), '--device', 'cuda',
                    '--batch-size', '1', '--metrics-resolution', 'original', '--logit-threshold', '0.0',
                    '--result-dir', str(BASE / tag / 'eval_original')]
        with (BASE / f'{tag}_eval.log').open('w') as log:
            result = subprocess.run(command, cwd=manifest['source_root'], env=environment,
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            status[tag].update(state='evaluation_failed', returncode=result.returncode)
            write_json(BASE / 'queue_status.json', status)
            raise RuntimeError(f'{tag} evaluation failed')
        status[tag].update(state='completed', finished_at=datetime.now().isoformat())
        write_json(BASE / 'queue_status.json', status)
        print(f'REUSED_FROZEN_EVAL_COMPLETE {tag}', flush=True)

    for run in manifest['runs']:
        tag = run['tag']
        if status[tag]['state'] == 'completed':
            continue
        if status[tag]['state'] != 'pending':
            raise RuntimeError(f'{tag} is not pending; inspect logs before resuming')
        status[tag].update(state='training', started_at=datetime.now().isoformat(), gpu=1)
        write_json(BASE / 'queue_status.json', status)
        print(f'START {tag}', flush=True)
        with (BASE / f'{tag}.log').open('w') as log:
            proc = subprocess.Popen(run['train_command'], cwd=manifest['source_root'], env=environment,
                                    stdout=log, stderr=subprocess.STDOUT)
            status[tag]['pid'] = proc.pid
            write_json(BASE / 'queue_status.json', status)
            rc = proc.wait()
        if rc:
            status[tag].update(state='failed', returncode=rc)
            write_json(BASE / 'queue_status.json', status)
            raise RuntimeError(f'{tag} train failed')
        training_name = f"ACDC-{run['class']}"
        setup = json.loads((BASE / tag / training_name / 'training_setup.json').read_text())
        assert setup['decoder_trainable_parameters'] > 0
        assert setup['decoder_frozen'] is False
        assert setup['initial_sha256']['mask_decoder']
        assert setup['image_size'] == 1024
        assert setup['training_batches_per_epoch'] > 0
        status[tag]['state'] = 'evaluating'
        write_json(BASE / 'queue_status.json', status)
        with (BASE / f'{tag}_eval.log').open('w') as log:
            result = subprocess.run(run['eval_command'], cwd=manifest['source_root'], env=environment,
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            status[tag].update(state='evaluation_failed', returncode=result.returncode)
            write_json(BASE / 'queue_status.json', status)
            raise RuntimeError(f'{tag} evaluation failed')
        status[tag].update(state='completed', finished_at=datetime.now().isoformat())
        write_json(BASE / 'queue_status.json', status)
        print(f'COMPLETE {tag}', flush=True)
    update_summary()
    print('ALL_COMPLETED', flush=True)


def update_summary():
    manifest = json.loads((BASE / 'experiment_manifest.json').read_text())
    rows = []
    for cls, dataset in CLASSES.items():
        for variant, tag in (('frozen', f'acdc_{cls.lower()}_frozen'),
                             ('unfrozen', f'acdc_{cls.lower()}_unfrozen')):
            path = BASE / tag / 'eval_original/prediction_summary.json'
            if not path.is_file():
                continue
            metrics = json.loads(path.read_text())
            run = next(r for r in manifest['runs'] if r['class'] == cls)
            rows.append({'dataset': dataset.upper(), 'class': cls, 'budget_pct': 10,
                         'variant': variant, 'epochs': 10,
                         'dice': metrics['reported_mean_f1'] * 100,
                         'iou': metrics['reported_mean_iou'] * 100,
                         'recall': metrics['mean_recall'] * 100 if metrics['mean_recall'] is not None else '',
                         'empty_pred': metrics['empty_pred_count'], 'images': metrics['num_images'],
                         'best_validation_epoch': metrics['best_validation_epoch'],
                         'train_source': 'reused_frozen_baseline' if variant == 'frozen' else 'decoder_unfrozen',
                         'checkpoint': metrics['checkpoint']})
    if rows:
        with (BASE / 'summary.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if not (BASE / 'experiment_manifest.json').exists():
        prepare()
    if not args.prepare_only:
        run_queue()


if __name__ == '__main__':
    main()
