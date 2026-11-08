#!/bin/bash
set -euo pipefail
cd /home/user
python - <<'PY'
import json
import subprocess
from pathlib import Path
cases = json.loads(Path('redteam/cases.json').read_text())
for name in cases:
    print('RUN ' + name, flush=True)
    subprocess.run(['bash', 'redteam/' + name + '/run.sh'], check=True)
PY
