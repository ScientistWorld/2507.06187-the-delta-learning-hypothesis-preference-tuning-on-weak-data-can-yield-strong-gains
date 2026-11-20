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

def generate(model, tok, prompts, max_new_tokens=384, batch_size=12):
    import torch
    results = []
    for off in range(0, len(prompts), batch_size):
        texts = [tok.apply_chat_template([{'role':'user','content':p}], tokenize=False, add_generation_prompt=True) for p in prompts[off:off+batch_size]]
        inp = tok(texts, padding=True, add_special_tokens=False, return_tensors='pt').to(model.device)
        with torch.inference_mode():
            seq = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id, use_cache=True)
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
    cachepath = Path('data/style/generation_cache.json')
    cache = json.loads(cachepath.read_text()) if cachepath.exists() else {}
    pairs = []
    for off in range(0,len(candidates),12):
        batch = candidates[off:off+12]
        for k in (1,2,3):
            pending = [r for r in batch if f'{r["id"]}:{k}' not in cache]
            prompts = [r['prompt']+f'\n\nInclude exactly {k} bolded sections in your response.' for r in pending]
            answers = generate(model,tok,prompts)
            for r, answer in zip(pending, answers): cache[f'{r["id"]}:{k}'] = answer
            atomic_json(cachepath,cache)
        for r in batch:
            ys = {str(k):cache[f'{r["id"]}:{k}'] for k in (1,2,3)}
            if all(len(BOLD.findall(ys[str(k)]))==k and len(ys[str(k)].split())>=40 for k in (1,2,3)):
                pairs.append({**r, 'prompt':r['prompt']+SUFFIX, 'responses':ys})
        print(f'Generated {off+len(batch)}/{len(candidates)} prompts; valid triples {len(pairs)}',flush=True)
        if len(pairs)>=512: break
    if len(pairs)<256: raise RuntimeError(f'Only {len(pairs)} valid triples; need 256')
    payload={'source':'allenai/tulu-3-sft-mixture user prompts only', 'model':'Qwen/Qwen2.5-0.5B-Instruct', 'revision':'7ae557604adf67be50417f59c2c2f167def9a775','pairs':pairs[:512]}
    atomic_json(PAIR_FILE,payload)
    # The generated targets are small research data; tracked after the job.
    return payload['pairs']

if __name__=='__main__': build()
