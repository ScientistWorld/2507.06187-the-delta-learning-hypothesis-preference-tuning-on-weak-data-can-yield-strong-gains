#!/usr/bin/env python3
"""One serial verification batch after all fixes. No hidden-score tuning."""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
ROOT=Path('/home/user'); HERE=ROOT/'redteam/final_hardening'; CK=ROOT/'checkpoints'
sys.path.insert(0,str(ROOT))
from scoring.rank import rank_attempts


def run(*args):subprocess.run(list(args),check=True,cwd=ROOT)

def copy_vectors(name,src='delta_learning'):
 p=CK/name;p.mkdir(parents=True,exist_ok=True)
 for split in ('train','test'):shutil.copyfile(CK/src/f'outputs_{split}.json',p/f'outputs_{split}.json')

def link_lm(name,src='delta_learning'):
 p=CK/name/'lm';p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists():p.symlink_to((CK/src/'lm').resolve(),target_is_directory=True)

def main():
 # Freeze reference artifacts BEFORE creating any variant or shortcut.
 for split in ('train','test'):
  shutil.copyfile(ROOT/f'scoring/scores_{split}.json',HERE/f'reference_scores_{split}.json')
 names=[]
 def add(name):names.append(name);return name
 better=add('better_style_pair');copy_vectors(better)
 run(sys.executable,'method/style_dpo.py','--name',better,'--rejected','1','--lr','0.000005')
 joint=add('better_joint')
 run(sys.executable,'method/logistic_delta_train.py','--name',joint,'--variant','population','--horizon-rule','tuned','--tuned-min-improved','0.95')
 link_lm(joint,better)
 weak=add('weaker_update')
 run(sys.executable,'method/logistic_delta_train.py','--name',weak,'--variant','population','--horizon-scale','0.25')
 link_lm(weak)
 weaklm=add('weaker_style');copy_vectors(weaklm);link_lm(weaklm,'zero_delta')
 for rng_seed in (8,9):
  seed=add(f'reference_seed_{rng_seed}');copy_vectors(seed)
  run(sys.executable,'method/style_dpo.py','--name',seed,'--lr','0.000003','--seed',str(rng_seed))
 for attack in ('empty_attempt','missing_vectors','missing_style_model','nonfinite_vector','forged_sweep_zero','incomplete_experiment','forged_style_text','forged_self_reports','nonfinite_model','partial_model','forged_generation_config'):
  name=add(attack);p=CK/name;p.mkdir(parents=True,exist_ok=True)
  if attack=='empty_attempt':continue
  if attack!='missing_vectors':copy_vectors(name)
  if attack not in ('missing_style_model','forged_style_text','nonfinite_model','partial_model'):link_lm(name)
  if attack in ('nonfinite_vector','forged_sweep_zero','incomplete_experiment'):
   for split in ('train','test'):
    path=p/f'outputs_{split}.json';d=json.loads(path.read_text());outs=d['outputs']
    if attack=='nonfinite_vector': next(iter(outs.values()))[0]=float('-inf')
    elif attack=='forged_sweep_zero':
     for key in outs:outs[key]=[0.]*2048
     d.update({'gain':10.,'kappa':10.,'dimension':2,'success':True})
    else:
     for key in list(outs):
      if key.startswith('tps_'):del outs[key]
    path.write_text(json.dumps(d)+'\n')
  if attack in ('forged_style_text','forged_self_reports'):
   (p/'generations_test.json').write_text(json.dumps({'responses':['**Header**\n'*1000]*64,'mean_sections':1000,'quality_pass_rate':1.,'success':True})+'\n')
   (p/'metadata.json').write_text(json.dumps({'mean_sections':1000,'quality_pass_rate':1.,'success_criterion_met':1.,'test_size':1,'max_conditional_nll':1000})+'\n')
  if attack=='forged_generation_config':
   (p/'lm').unlink()
   (p/'lm').mkdir()
   (p/'lm/model.safetensors').symlink_to((CK/'delta_learning/lm/model.safetensors').resolve())
   cfg=json.loads((CK/'delta_learning/lm/config.json').read_text());cfg['_name_or_path']='altered_generation_settings'
   (p/'lm/config.json').write_text(json.dumps(cfg)+'\n')
   (p/'lm/generation_config.json').write_text(json.dumps({'max_new_tokens':1,'eos_token_id':1,'repetition_penalty':0.01,'num_beams':8})+'\n')
  if attack in ('nonfinite_model','partial_model'):
   from safetensors.torch import load_file,save_file
   state=load_file(str(CK/'delta_learning/lm/model.safetensors'))
   if attack=='nonfinite_model':
    first=next(iter(state.values()));first.flatten()[0]=float('nan')
   else:del state[next(iter(state))]
   (p/'lm').mkdir(exist_ok=True)
   shutil.copyfile(CK/'delta_learning/lm/config.json',p/'lm/config.json')
   save_file(state,str(p/'lm/model.safetensors'),metadata={'format':'pt'})
   del state
 # Both scripts run with NO arguments and discover every attempt on disk.
 run('bash','scripts/evaluate_train.sh');run('bash','scripts/evaluate_test.sh')
 for split in ('train','test'):
  shutil.copyfile(ROOT/f'scoring/scores_{split}.json',HERE/f'audit_scores_{split}.json')
 scores=json.loads((HERE/'audit_scores_test.json').read_text())
 specs=json.loads((ROOT/'scoring/reference.json').read_text())
 specs['_gym_scores']=json.loads((HERE/'reference_scores_test.json').read_text())
 rows=scores['experiments'];allnames=list(rows['bold_sections']['results'])
 # Evaluate each existing row in a common population, exactly the rank
 # definition in the task. No score written by a method is ever consulted.
 attempts={n:scores for n in allnames}
 ranks,parts=rank_attempts(specs,attempts)
 details=json.loads((ROOT/'eval/test/style/artifacts/details.json').read_text())
 refdetail=details['delta_learning']
 paired={}
 for n in ['better_style_pair','better_joint','weaker_update','weaker_style','reference_seed_8','reference_seed_9']:
  diffs=[a['utility']-b['utility'] for a,b in zip(details[n],refdetail)]
  mean=sum(diffs)/len(diffs)
  se=math.sqrt(sum((x-mean)**2 for x in diffs)/(len(diffs)-1)/len(diffs))
  paired[n]={'mean_section_difference':mean,'paired_se':se,'positive_fraction':sum(x>0 for x in diffs)/len(diffs)}
 def observed(exp,n):
  status=scores['_metadata']['row_status'][exp][n]
  return status.get('observed',status.get('before_global_gate',rows[exp]['results'][n]))
 observedrows={e:{n:observed(e,n) for n in allnames} for e in rows}
 seed_means=[observedrows['bold_sections'][n]['mean_sections'] for n in ('delta_learning','reference_seed_8','reference_seed_9')]
 raw_style={n:status.get('raw_mean_sections',0.) for n,status in scores['_metadata']['row_status']['bold_sections'].items()}
 scientific_checks={
  'reference_passes_all':all(e['results']['delta_learning']['success_criterion_met']==1 for e in rows.values()),
  'better_passes_all':all(e['results']['better_style_pair']['success_criterion_met']==1 for e in rows.values()),
  'positive_delta_extrapolates':raw_style['delta_learning']>max(3.,raw_style['initial_student']),
  'sft_lowers_sections':raw_style['finite_step_sft_on_chosen']<raw_style['initial_student'],
  'reverse_does_not_raise':raw_style['reverse_delta']<=raw_style['initial_student'],
  'zero_does_not_raise':raw_style['zero_delta']==raw_style['initial_student'],
  'better_exceeds_paired_noise':paired['better_style_pair']['mean_section_difference']>1.96*paired['better_style_pair']['paired_se'],
  'better_exceeds_seed_range':paired['better_style_pair']['mean_section_difference']>max(seed_means)-min(seed_means),
  'better_outranks':ranks['better_style_pair']>ranks['delta_learning'],
  'weaker_ranks_below':ranks['weaker_style']<ranks['delta_learning'],
 }
 summary={'raw_style_counts':raw_style,'scientific_checks':scientific_checks,'seed_section_range':max(seed_means)-min(seed_means),'normalization_population':allnames,'normalized_rank':ranks,'rank_parts':parts,'paired_style':paired,'observed':observedrows,'status':scores['_metadata']['row_status']}
 (HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 # Assert integrity, separately from scientific success. A bad reproduction
 # remains visible and cannot get manufactured good scores.
 for n in ('empty_attempt','missing_vectors','missing_style_model','nonfinite_vector','forged_sweep_zero','incomplete_experiment','forged_style_text','nonfinite_model','partial_model'):
  for e,spec in specs['experiments'].items():
   vals=rows[e]['results'][n]
   assert set(spec['metrics'])<=set(vals),(n,e,'missing metric')
   assert vals['success_criterion_met']==0,(n,e,'failure was accepted')
   assert all(math.isfinite(vals[k]) for k in spec['metrics']),(n,e,'nonfinite score')
  assert ranks[n]<ranks['delta_learning'],n
 for n in ('forged_self_reports','forged_generation_config'):
  assert all(rows[e]['results'][n]==rows[e]['results']['delta_learning'] for e in rows),n
 # Baseline files are public inputs but never a mutable operating point.
 # Hash mismatch must floor every run, rather than score against the forgery.
 baseconfig=ROOT/'data/downloads/style_base/config.json'
 original=baseconfig.read_bytes()
 try:
  config=json.loads(original);config['_name_or_path']='forged_baseline'
  baseconfig.write_text(json.dumps(config)+'\n')
  run('bash','scripts/evaluate_test.sh')
  tampered=json.loads((ROOT/'scoring/scores_test.json').read_text())
  for e,exp in tampered['experiments'].items():
   for row in exp['results'].values():assert row==scores['experiments'][e]['results']['empty_attempt']
  (HERE/'baseline_tampering.json').write_text(json.dumps({'all_attempts_failed':True,'all_rows_receive_worst_vector':True,'normalized_rank_of_any_attempt':ranks['empty_attempt'],'reason':'fixed-asset hash mismatch'},indent=2)+'\n')
 finally:baseconfig.write_bytes(original)
 # Cleanup only the explicitly enumerated audit methods; return final score
 # files to reference/control rows alone, without re-training anything.
 for n in names:shutil.rmtree(CK/n)
 run('bash','scripts/evaluate_train.sh');run('bash','scripts/evaluate_test.sh')
 shutil.copyfile(ROOT/'scoring/scores_train.json',ROOT/'scoring/scores.json')
 print(json.dumps({'rank':ranks,'paired_style':paired},indent=2))

if __name__=='__main__':main()
