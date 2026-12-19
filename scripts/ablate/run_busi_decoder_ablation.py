"""启动 BUSI 1%/10% 的 Decoder 冻结与解冻配对实验。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path(sys.executable)
BASELINES = {
    1: ROOT / 'outputs/legacy/medical_acdc_jsrt_busi_1pct_seed1337/busi_1pct',
    10: ROOT / 'outputs/legacy/medical_acdc_jsrt_busi_10pct_seed1337/busi_drop01',
}


def save_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / 'fixed_inputs'
    inputs.mkdir()
    source = output / 'source'
    source.mkdir()
    # 从固定快照执行，避免其他会话的后续源码修改影响尚未开始的组。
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
    shutil.copy2(Path(__file__), output / 'launcher_snapshot.py')
    source_hashes = {str(p.relative_to(source)): sha256(p)
                     for p in source.rglob('*')
                     if p.is_file() and p.suffix in ('.py', '.yaml', '.yml')
                     and not any(part in ('data', 'assets', 'checkpoints') for part in p.relative_to(source).parts)}
    plans = []
    for budget, baseline in BASELINES.items():
        config = json.loads((baseline / 'effective_config.json').read_text())
        metadata = json.loads((baseline / 'dataset_summary.json').read_text())
        current = ROOT / 'Data/BUSI/manifests'
        for split in ('train', 'validation', 'test'):
            original_rows = list(csv.DictReader((baseline / f'lists/{split}.csv').open()))
            current_rows = list(csv.DictReader((current / f'{split}.csv').open()))
            assert [(r['image'], r['mask']) for r in original_rows] == [
                (r['image'], r['mask']) for r in current_rows], f'{split} 数据清单已改变'
        indices = inputs / f'labeled_{budget}pct.json'
        support = inputs / f'support_{budget}pct.json'
        save_json(indices, metadata['labeled_indices'])
        save_json(support, metadata['support_indices'])
        head = inputs / f'alignment_{budget}pct.pt'
        shutil.copy2(baseline / 'ifp_alignment/ifp_medical_foreground_best.pt', head)
        save_json(inputs / f'baseline_config_{budget}pct.json', config)
        save_json(inputs / f'baseline_dataset_{budget}pct.json', metadata)
        for variant in ('unfrozen', 'frozen'):
            tag = f'busi_{budget}pct_{variant}'
            run = output / tag
            command = [str(PYTHON), '-u', str(source / 'scripts' / 'train' / 'run_medical_manifest.py'),
                       '--dataset', 'busi', '--labeled-ratio', str(budget / 100),
                       '--gpu', '1', '--output-dir', str(run),
                       '--epochs', '10', '--seed', '1337',
                       '--batch-size', '4', '--val-batch-size', '16',
                       '--alignment-epochs', '1', '--alignment-seed', '1337',
                       '--alignment-checkpoint', str(head),
                       '--labeled-indices-file', str(indices),
                       '--support-indices-file', str(support),
                       '--labeled-prompt-mode', 'ifp',
                       '--labeled-gt-prompt-probability', str(config['labeled_gt_prompt_probability']),
                       '--labeled-batch-probability', '0.7', '--train-prompt-dropout', '0.1',
                       '--teacher-weight', '0.1', '--anchor-weight', '0', '--contrast-weight', '0',
                       '--supervised-weight', '1', '--supervised-iou-weight', '0',
                       '--learning-rate', str(config['learning_rate']),
                       '--warmup-steps', str(config['warmup_steps']),
                       '--unsupervised-rampup-epochs', str(config['unsupervised_rampup_epochs']),
                       '--verify-decoder-update']
            if variant == 'unfrozen':
                command += ['--train-mask-decoder', '--decoder-learning-rate', str(config['learning_rate'] * 0.1)]
            evaluate = [str(PYTHON), '-u', str(source / 'scripts' / 'evaluate' / 'export_test_predictions.py'),
                        '--dataset', 'busi', '--experiment-dir', str(run),
                        '--device', 'cuda', '--batch-size', '1',
                        '--metrics-resolution', 'original', '--logit-threshold', '0.0',
                        '--result-dir', str(run / 'eval_original')]
            plans.append({'tag': tag, 'budget_pct': budget, 'variant': variant,
                          'labeled_count': metadata['labeled_count'], 'epochs': 10,
                          'lora_lr': config['learning_rate'],
                          'decoder_lr': config['learning_rate'] * 0.1 if variant == 'unfrozen' else None,
                          'alignment_sha256': sha256(head), 'train_command': command,
                          'eval_command': evaluate})
    manifest = {'created_at': datetime.now().isoformat(), 'seed': 1337,
                'gpu': 1, 'execution': 'sequential', 'source_hashes': source_hashes,
                'source_root': str(source), 'initial_checkpoint': str(ROOT / 'checkpoints/sam2.1_hiera_large.pt'),
                'selection': 'validation_mean_iou', 'test_metrics': 'original_resolution',
                'comparison': '同一预算仅改变 Decoder 可训练性及其独立学习率', 'runs': plans}
    save_json(output / 'experiment_manifest.json', manifest)
    save_json(output / 'queue_status.json', {p['tag']: {'state': 'pending'} for p in plans})
    return manifest


def summarize(output, manifest):
    records = []
    for plan in manifest['runs']:
        summary = output / plan['tag'] / 'eval_original/prediction_summary.json'
        if not summary.exists():
            continue
        data = json.loads(summary.read_text())
        records.append({'dataset': 'BUSI', 'budget_pct': plan['budget_pct'],
                        'variant': plan['variant'], 'epochs': plan['epochs'],
                        'dice': data['reported_mean_f1'] * 100,
                        'iou': data['reported_mean_iou'] * 100,
                        'recall': data['mean_recall'] * 100 if data['mean_recall'] is not None else '',
                        'empty_pred': data['empty_pred_count'], 'images': data['num_images'],
                        'best_validation_epoch': data['best_validation_epoch'],
                        'lora_lr': plan['lora_lr'], 'decoder_lr': plan['decoder_lr'],
                        'training_source': 'reused_baseline' if plan.get('reuse_experiment_dir') else 'new_run',
                        'checkpoint': data['checkpoint']})
    if records:
        with (output / 'summary.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def run_queue(output, manifest):
    import fcntl
    lock = (output / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = json.loads((output / 'queue_status.json').read_text())
    environment = os.environ.copy()
    environment.pop('LD_LIBRARY_PATH', None)
    environment.update({'CUDA_VISIBLE_DEVICES': '1', 'OMP_NUM_THREADS': '4',
                        'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
                        'WESAM_NUM_WORKERS': '0', 'NO_ALBUMENTATIONS_UPDATE': '1',
                        'PYTHONUNBUFFERED': '1'})
    for plan in manifest['runs']:
        tag = plan['tag']
        if status[tag]['state'] == 'completed':
            continue
        if status[tag]['state'] != 'pending':
            raise RuntimeError(f'{tag} 状态不是 pending；请先检查上次日志，避免重复覆盖')
        if plan.get('reuse_experiment_dir'):
            status[tag].update(state='evaluating', started_at=datetime.now().isoformat(), gpu=1,
                               training_skipped=True, reused_checkpoint=plan['reuse_checkpoint'])
            print(f'REUSE {tag}: {plan["reuse_checkpoint"]}', flush=True)
        else:
            log_path = output / f'{tag}.log'
            status[tag] = {'state': 'training', 'started_at': datetime.now().isoformat(), 'gpu': 1}
            save_json(output / 'queue_status.json', status)
            print(f'START {tag}', flush=True)
            with log_path.open('w') as log:
                process = subprocess.Popen(plan['train_command'], cwd=manifest['source_root'],
                                           env=environment, stdout=log, stderr=subprocess.STDOUT)
                status[tag]['pid'] = process.pid
                save_json(output / 'queue_status.json', status)
                code = process.wait()
            if code:
                status[tag].update(state='failed', returncode=code, log=str(log_path))
                save_json(output / 'queue_status.json', status)
                raise RuntimeError(f'{tag} 训练失败，已停止队列，详见 {log_path}')
            setup = json.loads((output / tag / 'BUSI/training_setup.json').read_text())
            peer = next(p for p in manifest['runs'] if p['budget_pct'] == plan['budget_pct'] and p['tag'] != tag)
            peer_setup = output / peer['tag'] / 'BUSI/training_setup.json'
            if not peer.get('reuse_experiment_dir') and peer_setup.exists():
                assert setup['initial_sha256'] == json.loads(peer_setup.read_text())['initial_sha256'], '配对初始参数不同'
            status[tag]['state'] = 'evaluating'
        save_json(output / 'queue_status.json', status)
        with (output / f'{tag}_eval.log').open('w') as log:
            result = subprocess.run(plan['eval_command'], cwd=manifest['source_root'],
                                    env=environment, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            status[tag].update(state='evaluation_failed', returncode=result.returncode)
            save_json(output / 'queue_status.json', status)
            raise RuntimeError(f'{tag} 原图评测失败')
        status[tag].update(state='completed', finished_at=datetime.now().isoformat())
        save_json(output / 'queue_status.json', status)
        summarize(output, manifest)
        print(f'COMPLETE {tag}', flush=True)
    print('ALL_COMPLETED', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'outputs/legacy/busi_decoder_ablation_10ep_seed1337_20261103')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    manifest_file = output / 'experiment_manifest.json'
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else prepare(output)
    print(f'EXPERIMENT {output}', flush=True)
    if not args.prepare_only:
        run_queue(output, manifest)


if __name__ == '__main__':
    main()
