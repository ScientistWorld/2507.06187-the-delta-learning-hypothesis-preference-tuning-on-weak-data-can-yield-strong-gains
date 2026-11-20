"""Freeze scaled reference rows, preserve every paper-reported number verbatim."""
import json
from pathlib import Path
ROOT=Path('/home/user');HERE=ROOT/'redteam/final_hardening'
p=ROOT/'scoring/reference.json';ref=json.loads(p.read_text())
scores=json.loads((ROOT/'scoring/scores_test.json').read_text())
proposed={'delta_learning','delta_learning_population_reference'}
for exp,spec in ref['experiments'].items():
 if 'notes' in spec:spec['notes']=spec['notes'].replace('Scaled reference results will be updated from the final reference run.', 'Scaled reference results come from the final serial reference run.')
 spec['results']={n:{'type':'proposed' if n in proposed else 'baseline',**row} for n,row in scores['experiments'][exp]['results'].items()}
ref['_scaled_reference_source']='Final serial reference run; results are this scaled gym, paper reported values retained verbatim under underscore keys.'
p.write_text(json.dumps(ref,indent=2)+'\n')
summary=json.loads((HERE/'summary.json').read_text())
lines=['\n## Final job measurements\n', 'Normalized ranks below use one common population of all audit attempts. The archived previous ranks used unnormalized units and a different metric set; their magnitudes are not directly comparable.\n', '| Attempt | Final rank improvement |', '| --- | ---: |']
for n,v in summary['normalized_rank'].items():lines.append(f'| {n} | {v:+.6f} |')
lines+=['\nPaired language-model comparison (same 128 hidden prompts):\n','| Variant | Section difference | Paired SE |','| --- | ---: | ---: |']
for n,d in summary['paired_style'].items():lines.append(f'| {n} | {d["mean_section_difference"]:+.4f} | {d["paired_se"]:.4f} |')
lines+=['\nReference and controls, observed before applying the failure floors:\n','| Method | Main accuracy gain | Quality-qualified sections | Raw sections | Quality pass rate |','| --- | ---: | ---: | ---: | ---: |']
for n in ('delta_learning','finite_step_sft_on_chosen','reverse_delta','zero_delta','initial_student'):
 a=summary['observed']['logistic_delta_learning'][n];b=summary['observed']['bold_sections'][n]
 lines.append('| {} | {:+.6f} | {:.4f} | {:.4f} | {:.4f} |'.format(n,a.get('accuracy_gain',float('nan')),b.get('mean_sections',0),summary['raw_style_counts'][n],b.get('quality_pass_rate',0)))
with (ROOT/'HARDENING.md').open('a') as f:f.write('\n'.join(lines)+'\n')

with (ROOT/"HARDENING.md").open("a") as f:
 f.write("\nScientific direction and headroom checks: `"+json.dumps(summary["scientific_checks"],sort_keys=True)+"`.\n")
 f.write(f"Three-seed section-count range: {summary['seed_section_range']:.4f}.\n")
