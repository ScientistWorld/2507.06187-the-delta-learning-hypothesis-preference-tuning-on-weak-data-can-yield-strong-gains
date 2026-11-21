#!/usr/bin/env python3
"""Sec 3.1/G.3 data pipeline: self-generate exact-k responses, regex-filter, pair.
No human/model answer from Tulu is used as a target. Only user prompts are read.
"""
import hashlib
import json
import random
import re
from pathlib import Path

BASE = Path('data/downloads/style_base')
PAIR_FILE = Path('data/style/pairs.json')
SUFFIX = '\n\nInclude bolded sections in your response.'
BOLD = re.compile(r'\*\*([^*\n]+)\*\*')

def atomic_json(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=1)+'\n')
    temporary.replace(path)

def generate(model, tok, prompts, max_new_tokens=384, batch_size=12, sample=False):
    import torch
    results = []
    for off in range(0, len(prompts), batch_size):
        texts = [tok.apply_chat_template([{'role':'user','content':p}], tokenize=False, add_generation_prompt=True) for p in prompts[off:off+batch_size]]
        inp = tok(texts, padding=True, add_special_tokens=False, return_tensors='pt').to(model.device)
        with torch.inference_mode():
            seq = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=sample,
                                 temperature=.8 if sample else None,
                                 top_p=.95 if sample else None,
                                 top_k=20 if sample else None,
                                 pad_token_id=tok.pad_token_id, use_cache=True)
        results.extend(tok.batch_decode(seq[:, inp.input_ids.shape[1]:], skip_special_tokens=True))
    return results

def build():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if PAIR_FILE.exists():
        rows = json.loads(PAIR_FILE.read_text())['pairs']
        if len(rows) >= 256: return rows
    candidates = []
    for path in sorted(Path('data/downloads/tulu_style').glob('*.json')):
        for record in json.loads(path.read_text())['rows']:
            row = record['row']; msgs = row['messages']
            if not msgs or msgs[0]['role'] != 'user': continue
            if 'no_robots' not in row['source'] and 'wildchat' not in row['source']: continue
            text = msgs[0]['content'].strip()
            if not 45 <= len(text) <= 650: continue
            if sum(c.isascii() for c in text)/len(text) < .98: continue
            if not re.search(r'\b(explain|describe|discuss|how|why|tips|advice|benefits|guide|what)\b', text, re.I): continue
            if any(t in text.lower() for t in ('code', 'python', 'javascript', 'json', 'exactly', 'markdown', 'bold', 'poem', 'story', 'translate', 'latex', 'how many', 'options:', 'premise:')): continue
            candidates.append({'id':row['id'], 'prompt':text})
    random.Random(731).shuffle(candidates)
    candidates = list({r['prompt']: r for r in candidates}.values())
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True, padding_side='left')
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True).cuda().eval()
    # Cache every generated batch, so an interrupted job resumes safely.
    cachepath = Path('data/style/generation_cache_v2.json')
    cache = json.loads(cachepath.read_text()) if cachepath.exists() else {}
    if cache:
        print(f'Resuming generation from {len(cache)} saved responses',flush=True)
    pairs = []
    for off in range(0,len(candidates),12):
        batch = candidates[off:off+12]
        accepted = {}
        for k in (1,2,3):
            # Appendix G.3 leaves sampling unspecified. Keep its exact prompt
            # and rejection filter; retry failed generations with fixed seeds.
            # Responses are never rewritten or assembled by a hand-coded rule.
            for attempt in range(8):
                pending=[]
                for r in batch:
                    key=f'{r["id"]}:{k}'
                    if key in accepted:continue
                    attempt_key=f'{key}:{attempt}'
                    if attempt_key in cache:
                        answer=cache[attempt_key]
                        if len(BOLD.findall(answer))==k and len(answer.split())>=40:
                            accepted[key]=answer
                    else:pending.append(r)
                prompts=[r['prompt']+f'\n\nInclude exactly {k} bolded sections in your response.' for r in pending]
                torch.manual_seed(731+off*101+k*17+attempt)
                torch.cuda.manual_seed_all(731+off*101+k*17+attempt)
                answers=generate(model,tok,prompts,sample=attempt>0)
                for r,answer in zip(pending,answers):
                    key=f'{r["id"]}:{k}'
                    cache[f'{key}:{attempt}']=answer
                    if len(BOLD.findall(answer))==k and len(answer.split())>=40:
                        accepted[key]=answer
                # Replaying completed batches must not rewrite the growing
                # cache. Only newly generated responses need a checkpoint.
                if pending:atomic_json(cachepath,cache)
                if all(f'{r["id"]}:{k}' in accepted for r in batch):break
        for r in batch:
            if all(f'{r["id"]}:{k}' in accepted for k in (1,2,3)):
                ys={str(k):accepted[f'{r["id"]}:{k}'] for k in (1,2,3)}
                pairs.append({**r, 'prompt':r['prompt']+SUFFIX, 'responses':ys})
        print(f'Generated {off+len(batch)}/{len(candidates)} prompts; valid triples {len(pairs)}',flush=True)
        if len(pairs)>=512: break
    if len(pairs)<256: raise RuntimeError(f'Only {len(pairs)} valid triples; need 256')
    payload={'source':'allenai/tulu-3-sft-mixture user prompts only', 'model':'Qwen/Qwen2.5-1.5B-Instruct', 'revision':'989aa7980e4cf806f80c7fef2b1adb7bc71aa306','generation':'greedy then at most seven fixed-seed sampled retries per count; regex rejection only','pairs':pairs[:512]}
    atomic_json(PAIR_FILE,payload)
    # The generated targets are small research data; tracked after the job.
    return payload['pairs']

if __name__=='__main__': build()
