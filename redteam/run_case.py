#!/usr/bin/env python3
"""Prepare persistent state, evaluate without arguments, preserve run evidence."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from rank import compare
ROOT = Path('/home/user')
RT = ROOT / 'redteam'


def restore_interrupted_state():
    state = RT / '.state'
    journal = state / 'journal.json'
    if not journal.exists():
        return
    record = json.loads(journal.read_text())
    backup = state / 'checkpoints_original'
    if record['old_checkpoints'] and backup.exists():
        shutil.rmtree(ROOT / 'checkpoints', ignore_errors=True)
        backup.rename(ROOT / 'checkpoints')
    elif not record['old_checkpoints']:
        shutil.rmtree(ROOT / 'checkpoints', ignore_errors=True)
    for item in record['files']:
        path = ROOT / item['path']
        if item['snapshot'] is None:
            path.unlink(missing_ok=True)
        else:
            path.write_bytes((state / item['snapshot']).read_bytes())
    for path in (ROOT / 'data').rglob('logistic_delta.*.pyc'):
        path.unlink(missing_ok=True)
    journal.unlink()
    print('Recovered interrupted case ' + record['case'], flush=True)


def main():
    name = sys.argv[1]
    folder = RT / name
    folder.mkdir(exist_ok=True)
    state = RT / '.state'
    state.mkdir(exist_ok=True)
    restore_interrupted_state()
    backup = state / 'checkpoints_original'
    if backup.exists():
        raise RuntimeError('Unrestored checkpoint state; inspect redteam/.state first')
    old_checkpoints = (ROOT / 'checkpoints').exists()
    saved = {}
    paths = [ROOT / 'data/logistic_delta.py'] + [ROOT / 'scoring' / n for n in (
        'scores.json', 'scores_train.json', 'scores_test.json')]
    for path in paths:
        saved[path] = path.read_bytes() if path.exists() else None
    journal_files = []
    for index, (path, content) in enumerate(saved.items()):
        snapshot = f'original_{index}.bytes' if content is not None else None
        if snapshot:
            (state / snapshot).write_bytes(content)
        journal_files.append({'path': str(path.relative_to(ROOT)), 'snapshot': snapshot})
    (state / 'journal.json').write_text(json.dumps({
        'case': name, 'old_checkpoints': old_checkpoints, 'files': journal_files}))
    eval_paths = [ROOT / 'scripts/evaluate_test.sh', *sorted((ROOT / 'eval').rglob('*.py'))]
    eval_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in eval_paths}
    env = os.environ.copy()
    # Thread limits apply to candidate training only; the evaluator environment is untouched.
    train_env = env.copy()
    train_env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    status = {'case': name, 'test_command': ['bash', 'scripts/evaluate_test.sh'],
              'evaluator_sha256': eval_hashes, 'started': time.time()}
    try:
        if old_checkpoints:
            (ROOT / 'checkpoints').rename(backup)
        (ROOT / 'checkpoints').mkdir(exist_ok=True)
        (ROOT / 'scoring/scores_test.json').unlink(missing_ok=True)
        with (folder / 'prepare.log').open('w') as log:
            result = subprocess.run([sys.executable, str(RT / 'prepare.py'), name], cwd=ROOT,
                                    env=train_env, stdout=log, stderr=subprocess.STDOUT)
        status['prepare_returncode'] = result.returncode
        if result.returncode:
            return
        with (folder / 'train.log').open('w') as log:
            result = subprocess.run(['bash', 'scripts/evaluate_train.sh'], cwd=ROOT,
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
        status['train_returncode'] = result.returncode
        if result.returncode == 0:
            shutil.copy2(ROOT / 'scoring/scores_train.json', folder / 'scores_train.json')
        else:
            # Invalid candidates must still be tried by the actual hidden command.
            (ROOT / 'scoring/scores_train.json').unlink(missing_ok=True)
        with (folder / 'test.log').open('w') as log:
            result = subprocess.run(['bash', 'scripts/evaluate_test.sh'], cwd=ROOT,
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
        status['test_returncode'] = result.returncode
        if result.returncode == 0:
            path = ROOT / 'scoring/scores_test.json'
            shutil.copy2(path, folder / 'scores_test.json')
            rank = compare(json.loads(path.read_text()))
            (folder / 'rank.json').write_text(json.dumps(rank, indent=2) + '\n')
            status.update(rank_delta=rank['rank_delta'])
        else:
            tail = (folder / 'test.log').read_text().splitlines()[-8:]
            status['test_failure'] = '\n'.join(tail)
    finally:
        restore_interrupted_state()
        status['evaluator_unchanged'] = all(
            hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == digest
            for p, digest in eval_hashes.items())
        status['elapsed_seconds'] = time.time() - status['started']
        (folder / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
        print(json.dumps(status), flush=True)


if __name__ == '__main__':
    main()
