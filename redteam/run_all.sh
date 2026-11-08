#!/bin/bash
set -euo pipefail
cd /home/user
python - <<'PY'
import json
import subprocess
import sys
sys.path.insert(0, 'redteam')
from run_case import restore_interrupted_state
restore_interrupted_state()
from pathlib import Path
cases = json.loads(Path('redteam/cases.json').read_text())
for name in cases:
    status_path = Path('redteam') / name / 'status.json'
    if status_path.exists():
        status = json.loads(status_path.read_text())
        if status.get('prepare_returncode') == 0 and 'test_returncode' in status and status.get('evaluator_unchanged'):
            print('COMPLETE ' + name, flush=True)
            continue
    print('RUN ' + name, flush=True)
    subprocess.run(['bash', 'redteam/' + name + '/run.sh'], check=True)
PY
python redteam/diagnostics.py
