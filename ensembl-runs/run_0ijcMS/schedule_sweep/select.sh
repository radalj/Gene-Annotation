#!/usr/bin/env bash
set -euo pipefail
r=$1
winner=$(python3 - "$r" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1])
runs=[r/'base_3e-4', r/'base_6e-4',r/'schedule_sweep/base_1e-4',r/'schedule_sweep/base_3e-4_short']
scores={}
for d in runs:
 h=json.loads((d/'history.json').read_text())
 c=json.loads((d/'run_config.json').read_text())
 if len(h)!=c['epochs'] or not (d/'best.pt').is_file():
  raise RuntimeError(f'Incomplete run: {d}')
 scores[str(d)]=max(e['validation']['accuracy'] for e in h)
winner=max(scores,key=scores.get)
(r/'schedule_sweep/selection.json').write_text(json.dumps(dict(winner=winner,validation=scores),indent=2))
print(winner)
PY
)
exec bash "$HYENA_DIR/scripts/run_cohn_hyena.sh" evaluate --benchmark ensembl --run-dir "$winner"
