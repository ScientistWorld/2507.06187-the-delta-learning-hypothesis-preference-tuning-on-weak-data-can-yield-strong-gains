"""Fixed controls use the same LM initialization or the reference LM, by design."""
from pathlib import Path
import os
pairs=[('delta_learning_population_reference','delta_learning'),('random_delta','zero_delta')]
for dst,src in pairs:
 p=Path('checkpoints')/dst/'lm'
 source=Path('checkpoints')/src/'lm'
 if source.exists() and not p.exists():
  p.parent.mkdir(parents=True,exist_ok=True)
  p.symlink_to(os.path.relpath(source,p.parent))
