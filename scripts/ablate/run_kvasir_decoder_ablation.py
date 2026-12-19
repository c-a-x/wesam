"""Run paired Kvasir Decoder-frozen/unfrozen tests after the ACDC queue."""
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
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path(sys.executable)
BASE = ROOT / 'outputs/legacy/kvasir_decoder_ablation_10ep_seed1337_20261103'
CLASSES = {1: 8, 10: 81}
BENCHMARK_LISTS = ROOT.parent / 'experiments/semi_supervised/benchmark/sam_baselines_data/lists/Kvasir'
ACDC_QUEUE = ROOT / 'outputs/legacy/acdc_decoder_ablation_10ep_seed1337_20261103/queue_status.json'
MIN_FREE_MIB = 40960
PROMPTS = [
    'a colonoscopy image of a polyp',
    'an endoscopic view showing a colorectal polyp',
    'a gastrointestinal endoscopy image with a visible polyp',
]


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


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
    for name in ("__init__.py", "run_semisup_manifest.py", "run_medical_manifest.py"):
        shutil.copy2(ROOT / "scripts" / "train" / name, source / "scripts" / "train" / name)
    for name in ("__init__.py", "export_test_predictions.py"):
        shutil.copy2(ROOT / "scripts" / "evaluate" / name, source / "scripts" / "evaluate" / name)
    for name in ('data', 'assets', 'checkpoints'):
        (source / name).symlink_to(ROOT / name, target_is_directory=True)

    data_root = ROOT / 'Data/kvasir-seg/organized/Kvasir'
    train_rows = list(csv.DictReader((data_root / 'train.csv').open()))
    val_rows = list(csv.DictReader((data_root / 'validation.csv').open()))
    test_rows = list(csv.DictReader((data_root / 'test.csv').open()))
    assert len(train_rows) == 810 and len(val_rows) == 90 and len(test_rows) == 100
    manifest_hashes = {}
    for split in ('train', 'validation', 'test'):
        path = data_root / f'{split}.csv'
        shutil.copy2(path, fixed / f'{split}.csv')
        manifest_hashes[str(path)] = sha256(path)
    source_hashes = {
        str(p.relative_to(source)): sha256(p)
        for p in source.rglob('*')
        if p.is_file() and p.suffix in ('.py', '.yaml', '.yml')
        and not any(part in ('data', 'assets', 'checkpoints') for part in p.relative_to(source).parts)
    }
    kvasir_summary = ROOT / 'outputs/legacy/wesam/Kvasir/1pct/Kvasir/metrics.csv'
    historic_summary = ROOT / 'outputs/legacy/wesam/Kvasir/10pct/Kvasir/metrics.csv'
    if not kvasir_summary.is_file() or not historic_summary.is_file():
        raise FileNotFoundError('Expected the historical Kvasir metrics to remain available.')
    image_to_index = {Path(row['image']).stem: index for index, row in enumerate(train_rows)}
    assert len(image_to_index) == len(train_rows), 'Training image stems must be unique'
    benchmark_labels = {}
    for budget, count in CLASSES.items():
        selected = (BENCHMARK_LISTS / f'train_{budget}pct.txt').read_text().splitlines()
        labels = sorted(image_to_index[Path(name.strip()).stem] for name in selected if name.strip())
        assert len(labels) == count and len(set(labels)) == count
        benchmark_labels[budget] = set(labels)
    assert benchmark_labels[1] <= benchmark_labels[10], 'Benchmark的1%标注必须嵌套于10%'

    manifest_runs = []
    for budget, count in CLASSES.items():
        labels = sorted(benchmark_labels[budget])
        shutil.copy2(BENCHMARK_LISTS / f'train_{budget}pct.txt', fixed / f'benchmark_train_{budget}pct.txt')
        index_file = fixed / f'labeled_{budget}pct.json'
        support_file = fixed / f'support_{budget}pct.json'
        write_json(index_file, labels)
        write_json(support_file, labels)
        save_names = fixed / f'labeled_names_{budget}pct.json'
        write_json(save_names, [train_rows[i]['image'] for i in labels])

        alignment = fixed / f'alignment_{budget}pct.pt'
        head_dir = fixed / f'alignment_build_{budget}pct'
        command = [str(PYTHON), '-u', '-m', 'duetsam.ifp_alignment.train_medical',
                   '--reference-root', str(BASE / f'support_{budget}pct'),
                   '--output-dir', str(head_dir), '--prompts', *PROMPTS,
                   '--target', 'foreground', '--dino-variant', 'dino3h',
                   '--clip-variant', 'clipl', '--ifp-root', str(ROOT / 'assets'),
                   '--device', 'cuda', '--epochs', '1', '--batch-size', '1', '--seed', '1337']
        support = BASE / f'support_{budget}pct'
        (support / 'reference_images').mkdir(parents=True)
        (support / 'reference_masks').mkdir(parents=True)
        for idx in labels:
            row = train_rows[idx]
            image = data_root / row['image']
            mask = data_root / row['mask']
            assert image.is_file() and mask.is_file(), row
            image_link = support / 'reference_images' / image.name
            mask_link = support / 'reference_masks' / f'{image.stem}{mask.suffix}'
            image_link.symlink_to(image)
            mask_link.symlink_to(mask)
        historic = list(csv.DictReader((ROOT / f'outputs/legacy/wesam/Kvasir/{budget}pct/Kvasir/metrics.csv').open()))
        historic_final = [row for row in historic if row['Name'].endswith('_final_test_best_student')]
        manifest_runs.append({'budget_pct': budget, 'labeled_count': count,
                              'historical_run_dir': str(ROOT / f'outputs/legacy/wesam/Kvasir/{budget}pct'),
                              'historical_test_row': historic_final[-1] if historic_final else None,
                              'labeled_indices': labels,
                              'labeled_names_file': str(save_names),
                              'indices_file': str(index_file), 'support_file': str(support_file),
                              'alignment_file': str(alignment), 'alignment_command': command,
                              'alignment_output': str(head_dir)})

    plans = []
    for item in manifest_runs:
        for variant in ('frozen', 'unfrozen'):
            tag = f'kvasir_{item["budget_pct"]}pct_{variant}'
            run = BASE / tag
            args = [str(PYTHON), '-u', str(source / 'scripts' / 'train' / 'run_semisup_manifest.py'),
                    '--dataset', 'kvasir', '--labeled-ratio', str(item['budget_pct'] / 100),
                    '--gpu', '1', '--output-dir', str(run), '--epochs', '10',
                    '--alignment-epochs', '1', '--alignment-seed', '1337',
                    '--batch-size', '4', '--val-batch-size', '16', '--seed', '1337',
                    '--prompt-backend', 'ifp', '--labeled-prompt-mode', 'ifp',
                    '--labeled-gt-prompt-probability', '0', '--labeled-batch-probability', '0.7',
                    '--teacher-weight', '0.1', '--anchor-weight', '0', '--contrast-weight', '0',
                    '--supervised-weight', '1', '--supervised-iou-weight', '0',
                    '--learning-rate', '2e-4', '--warmup-steps', '100',
                    '--unsupervised-rampup-epochs', '1', '--train-prompt-dropout', '0.1',
                    '--alignment-checkpoint', str(item['alignment_file']),
                    '--labeled-indices-file', item['indices_file'],
                    '--support-indices-file', item['support_file'],
                    '--verify-decoder-update']
            if variant == 'unfrozen':
                args += ['--train-mask-decoder', '--decoder-learning-rate', '2e-5']
            eval_args = [str(PYTHON), '-u', str(source / 'scripts' / 'evaluate' / 'export_test_predictions.py'),
                         '--dataset', 'kvasir', '--experiment-dir', str(run),
                         '--device', 'cuda', '--batch-size', '1',
                         '--metrics-resolution', 'original', '--logit-threshold', '0.0',
                         '--result-dir', str(run / 'eval_original')]
            plans.append({'tag': tag, 'budget_pct': item['budget_pct'], 'variant': variant,
                          'labeled_count': item['labeled_count'], 'epochs': 10,
                          'lora_lr': 2e-4, 'decoder_lr': 2e-5 if variant == 'unfrozen' else None,
                          'alignment_file': item['alignment_file'],
                          'alignment_command': item['alignment_command'],
                          'alignment_output': item['alignment_output'],
                          'train_command': args, 'eval_command': eval_args})

    write_json(BASE / 'experiment_manifest.json', {
        'created_at': datetime.now().isoformat(), 'seed': 1337, 'gpu': 1,
        'execution': 'serial after current ACDC queue completes', 'source_root': str(source),
        'predecessor_queue': str(ACDC_QUEUE), 'minimum_free_gpu_mib': MIN_FREE_MIB,
        'source_hashes': source_hashes, 'dataset_manifest_sha256': manifest_hashes,
        'initial_checkpoint': str(ROOT / 'checkpoints/sam2.1_hiera_large.pt'),
        'initial_checkpoint_sha256': sha256(ROOT / 'checkpoints/sam2.1_hiera_large.pt'),
        'backbone': 'sam2.1_hiera_large', 'image_size': 1024, 'prompts': PROMPTS,
        'evidence_scope': 'exploratory decoder ablation; not a SAM1 main-table comparison',
        'train_count': 810, 'validation_count': 90,
        'test_count': 100, 'benchmark_labeled_names': {
            str(budget): [train_rows[i]['image'] for i in sorted(benchmark_labels[budget])]
            for budget in CLASSES
        }, 'train_manifest': str(data_root / 'train.csv'),
        'validation_manifest': str(data_root / 'validation.csv'),
        'test_manifest': str(data_root / 'test.csv'), 'budgets': manifest_runs, 'runs': plans,
        'selection': 'validation_mean_iou', 'test_metrics': 'original_resolution',
        'pairing': 'Each budget uses the exact same 8/81 labeled images and same 1-epoch IFP head for frozen/unfrozen pair.',
        'historical_frozen_checkpoint': 'not available; recreate frozen baselines in this queue.',
    })
    write_json(BASE / 'queue_status.json', {p['tag']: {'state': 'pending'} for p in plans})


def wait_for_predecessor():
    terminal = {'completed', 'failed', 'evaluation_failed', 'alignment_failed'}
    while ACDC_QUEUE.exists():
        try:
            state = json.loads(ACDC_QUEUE.read_text())
        except json.JSONDecodeError:
            time.sleep(5)
            continue
        if state and all(value['state'] in terminal for value in state.values()):
            print('ACDC_QUEUE_FINISHED', datetime.now().isoformat(), flush=True)
            return
        progress = {key: value['state'] for key, value in state.items()}
        write_json(BASE / 'runtime_status.json', {
            'state': 'waiting_for_acdc', 'supervisor_pid': os.getpid(),
            'predecessor_queue': str(ACDC_QUEUE), 'predecessor_states': progress,
            'updated_at': datetime.now().isoformat(),
        })
        print('WAITING_FOR_ACDC_QUEUE', datetime.now().isoformat(), progress, flush=True)
        time.sleep(60)


def wait_for_gpu(stage):
    while True:
        result = subprocess.run(
            ['nvidia-smi', '--id=1', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
            check=True, capture_output=True, text=True,
        )
        free_mib = int(result.stdout.strip())
        if free_mib >= MIN_FREE_MIB:
            print(f'GPU_READY {stage} free_mib={free_mib}', flush=True)
            return
        write_json(BASE / 'runtime_status.json', {
            'state': 'waiting_for_gpu', 'stage': stage, 'supervisor_pid': os.getpid(),
            'free_mib': free_mib, 'minimum_free_mib': MIN_FREE_MIB,
            'updated_at': datetime.now().isoformat(),
        })
        print(f'WAITING_FOR_GPU {stage} free_mib={free_mib} required_mib={MIN_FREE_MIB}', flush=True)
        time.sleep(60)


def run_queue():
    lock = (BASE / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((BASE / 'experiment_manifest.json').read_text())
    status = json.loads((BASE / 'queue_status.json').read_text())
    source = Path(manifest['source_root'])
    for name, digest in manifest['source_hashes'].items():
        assert sha256(source / name) == digest, f'Source snapshot changed: {name}'
    for name, digest in manifest['dataset_manifest_sha256'].items():
        assert sha256(Path(name)) == digest, f'Dataset manifest changed: {name}'
    assert sha256(Path(manifest['initial_checkpoint'])) == manifest['initial_checkpoint_sha256']
    wait_for_predecessor()
    env = os.environ.copy()
    env.pop('LD_LIBRARY_PATH', None)
    env.update({'CUDA_VISIBLE_DEVICES': '1', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
                'OMP_NUM_THREADS': '4',
                'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
                'WESAM_NUM_WORKERS': '0', 'NO_ALBUMENTATIONS_UPDATE': '1',
                'PYTHONUNBUFFERED': '1'})
    for run in manifest['runs']:
        tag = run['tag']
        if status[tag]['state'] == 'completed':
            continue
        if status[tag]['state'] != 'pending':
            raise RuntimeError(f'{tag} is not pending; inspect before resume')
        head = Path(run['alignment_file'])
        if not head.exists():
            wait_for_gpu(f'alignment_{run["budget_pct"]}pct')
            status[tag].update(state='alignment_training', started_at=datetime.now().isoformat(), gpu=1)
            write_json(BASE / 'queue_status.json', status)
            align_cmd = run['alignment_command']
            with (BASE / f'alignment_{run["budget_pct"]}pct.log').open('a') as log:
                proc = subprocess.Popen(align_cmd, cwd=manifest['source_root'], env=env,
                                        stdout=log, stderr=subprocess.STDOUT)
                rc = proc.wait()
            if rc:
                status[tag].update(state='alignment_failed', returncode=rc)
                write_json(BASE / 'queue_status.json', status)
                raise RuntimeError(f'Kvasir {run["budget_pct"]}% IFP alignment failed')
            output = Path(run['alignment_output']) / 'ifp_medical_foreground_best.pt'
            if not output.is_file():
                raise FileNotFoundError(output)
            shutil.copy2(output, head)
            status[tag]['state'] = 'pending'
        wait_for_gpu(tag)
        status[tag].update(state='training', started_at=datetime.now().isoformat(), gpu=1,
                           alignment_sha256=sha256(head))
        write_json(BASE / 'queue_status.json', status)
        write_json(BASE / 'runtime_status.json', {'state': 'training', 'tag': tag,
                   'supervisor_pid': os.getpid(), 'updated_at': datetime.now().isoformat()})
        print(f'START {tag}', flush=True)
        with (BASE / f'{tag}.log').open('w') as log:
            proc = subprocess.Popen(run['train_command'], cwd=manifest['source_root'], env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
            status[tag]['pid'] = proc.pid
            write_json(BASE / 'queue_status.json', status)
            rc = proc.wait()
        if rc:
            status[tag].update(state='failed', returncode=rc)
            write_json(BASE / 'queue_status.json', status)
            raise RuntimeError(f'{tag} training failed')
        dataset_name = 'Kvasir'
        setup = json.loads((BASE / tag / dataset_name / 'training_setup.json').read_text())
        assert setup['decoder_frozen'] == (run['variant'] == 'frozen')
        assert (setup['decoder_trainable_parameters'] == 0) == (run['variant'] == 'frozen')
        assert setup['image_size'] == 1024 and setup['training_batches_per_epoch'] > 0
        summary = json.loads((BASE / tag / 'dataset_summary.json').read_text())
        budget = next(item for item in manifest['budgets'] if item['budget_pct'] == run['budget_pct'])
        assert summary['labeled_indices'] == summary['support_indices'] == budget['labeled_indices']
        assert sha256(BASE / tag / 'ifp_alignment/ifp_medical_foreground_best.pt') == sha256(head)
        update = json.loads((BASE / tag / dataset_name / 'decoder_update_check.json').read_text())
        assert (update['student_update_max_abs'] == 0) == (run['variant'] == 'frozen')
        peer = next(p for p in manifest['runs']
                    if p['budget_pct'] == run['budget_pct'] and p['tag'] != tag)
        peer_setup = BASE / peer['tag'] / 'Kvasir/training_setup.json'
        if peer_setup.exists():
            other_setup = json.loads(peer_setup.read_text())
            assert setup['initial_sha256'] == other_setup['initial_sha256'], '同预算配对组初始参数不同'
        wait_for_gpu(f'{tag}_evaluation')
        status[tag]['state'] = 'evaluating'
        write_json(BASE / 'queue_status.json', status)
        write_json(BASE / 'runtime_status.json', {'state': 'evaluating', 'tag': tag,
                   'supervisor_pid': os.getpid(), 'updated_at': datetime.now().isoformat()})
        with (BASE / f'{tag}_eval.log').open('w') as log:
            result = subprocess.run(run['eval_command'], cwd=manifest['source_root'], env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            status[tag].update(state='evaluation_failed', returncode=result.returncode)
            write_json(BASE / 'queue_status.json', status)
            raise RuntimeError(f'{tag} evaluation failed')
        status[tag].update(state='completed', finished_at=datetime.now().isoformat())
        write_json(BASE / 'queue_status.json', status)
        summarize()
        print(f'COMPLETE {tag}', flush=True)
    write_json(BASE / 'runtime_status.json', {'state': 'completed',
               'supervisor_pid': os.getpid(), 'updated_at': datetime.now().isoformat()})
    print('ALL_COMPLETED', flush=True)


def summarize():
    rows = []
    for budget in (1, 10):
        for variant in ('frozen', 'unfrozen'):
            tag = f'kvasir_{budget}pct_{variant}'
            f = BASE / tag / 'eval_original/prediction_summary.json'
            if not f.is_file():
                continue
            d = json.loads(f.read_text())
            rows.append({'dataset': 'Kvasir', 'budget_pct': budget, 'variant': variant,
                         'epochs': 10, 'dice': d['reported_mean_f1'] * 100,
                         'iou': d['reported_mean_iou'] * 100,
                         'recall': d['mean_recall'] * 100 if d['mean_recall'] is not None else '',
                         'empty_pred': d['empty_pred_count'], 'images': d['num_images'],
                         'best_validation_epoch': d['best_validation_epoch'],
                         'training_source': 'new_matched_run',
                         'lora_lr': 2e-4, 'decoder_lr': 2e-5 if variant == 'unfrozen' else ''})
    if rows:
        with (BASE / 'summary.csv').open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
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
