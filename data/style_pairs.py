#!/usr/bin/env python3
"""Sec 3.1/G.3 data pipeline: self-generate exact-k responses, regex-filter, pair.

No human/model answer from Tulu is used as a target. Only user prompts are read.

Generation (GPU, resumable): the first PROMPT_BUDGET filtered Tulu user prompts
(fixed shuffle) are each asked for exactly k = 1, 2, 3 bolded sections with the
Appendix G.3 hard-constraint instruction. Greedy decoding first; a response with
the wrong count is retried with at most seven fixed-seed samples. Only
regex-verified original model responses are kept; nothing is rewritten.

Assembly (CPU, deterministic, from the generation cache):
  pairs       every prompt with verified 3- and 2-section responses (the
              Table 2 "3 vs 2" pair); the 1-section response is kept when one
              was verified (needed only by alternative pairings).
  zero_pairs  the paper's zero-delta control (k_i = k_j): two different
              verified responses to the same prompt with the same number of
              sections (3 vs 3 first, then 2 vs 2), chosen/rejected order
              drawn with a fixed seed. Same size as ``pairs``.
A "section" is a bold span with at least one letter or digit (empty or
punctuation-only bold spans are not section headers).
"""
import json
import random
import re
from pathlib import Path

BASE = Path('data/downloads/style_base')
PAIR_FILE = Path('data/style/pairs.json')
CACHE_FILE = Path('data/style/generation_cache_v2.json')
SUFFIX = '\n\nInclude bolded sections in your response.'
# Acceptance regex of the generation run (kept verbatim so the cache replays).
BOLD = re.compile(r'\*\*([^*\n]+)\*\*')
# Section header count used for pairing and by both evaluators.
HEADER = re.compile(r'\*\*([^*\n]*[A-Za-z0-9][^*\n]*)\*\*')
PROMPT_BUDGET = 2412          # 201 generation batches of 12 prompts
VERSION = 2


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=1) + '\n')
    temporary.replace(path)


def accepted(answer, k):
    return len(BOLD.findall(answer)) == k and len(answer.split()) >= 40


def sections(answer):
    return len(HEADER.findall(answer))


def candidates():
    rows = []
    for path in sorted(Path('data/downloads/tulu_style').glob('*.json')):
        for record in json.loads(path.read_text())['rows']:
            row = record['row']; msgs = row['messages']
            if not msgs or msgs[0]['role'] != 'user': continue
            if 'no_robots' not in row['source'] and 'wildchat' not in row['source']: continue
            text = msgs[0]['content'].strip()
            if not 45 <= len(text) <= 650: continue
            if sum(c.isascii() for c in text) / len(text) < .98: continue
            if not re.search(r'\b(explain|describe|discuss|how|why|tips|advice|benefits|guide|what)\b', text, re.I): continue
            if any(t in text.lower() for t in ('code', 'python', 'javascript', 'json', 'exactly', 'markdown', 'bold', 'poem', 'story', 'translate', 'latex', 'how many', 'options:', 'premise:')): continue
            rows.append({'id': row['id'], 'prompt': text})
    random.Random(731).shuffle(rows)
    return list({r['prompt']: r for r in rows}.values())[:PROMPT_BUDGET]


def generate(model, tok, prompts, max_new_tokens=384, batch_size=12, sample=False):
    import torch
    results = []
    for off in range(0, len(prompts), batch_size):
        texts = [tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False, add_generation_prompt=True) for p in prompts[off:off + batch_size]]
        inp = tok(texts, padding=True, add_special_tokens=False, return_tensors='pt').to(model.device)
        with torch.inference_mode():
            seq = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=sample,
                                 temperature=.8 if sample else None,
                                 top_p=.95 if sample else None,
                                 top_k=20 if sample else None,
                                 pad_token_id=tok.pad_token_id, use_cache=True)
        results.extend(tok.batch_decode(seq[:, inp.input_ids.shape[1]:], skip_special_tokens=True))
    return results


def generate_cache(cands):
    """Self-generation over the fixed prompt budget (GPU). Resumes from cache."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True, padding_side='left')
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True).cuda().eval()
    cache = json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else {}
    if cache:
        print(f'Resuming generation from {len(cache)} saved responses', flush=True)
    for off in range(0, len(cands), 12):
        batch = cands[off:off + 12]
        for k in (1, 2, 3):
            done = set()
            for attempt in range(8):
                pending = []
                for r in batch:
                    key = f'{r["id"]}:{k}'
                    if key in done: continue
                    attempt_key = f'{key}:{attempt}'
                    if attempt_key in cache:
                        if accepted(cache[attempt_key], k): done.add(key)
                    else: pending.append(r)
                prompts = [r['prompt'] + f'\n\nInclude exactly {k} bolded sections in your response.' for r in pending]
                torch.manual_seed(731 + off * 101 + k * 17 + attempt)
                torch.cuda.manual_seed_all(731 + off * 101 + k * 17 + attempt)
                answers = generate(model, tok, prompts, sample=attempt > 0)
                for r, answer in zip(pending, answers):
                    key = f'{r["id"]}:{k}'
                    cache[f'{key}:{attempt}'] = answer
                    if accepted(answer, k): done.add(key)
                if pending: atomic_json(CACHE_FILE, cache)
                if all(f'{r["id"]}:{k}' in done for r in batch): break
        print(f'Generated {off + len(batch)}/{len(cands)} prompts', flush=True)
    return cache


def assemble(cands, cache):
    pairs, zero3, zero2 = [], [], []
    rng = random.Random(7310)
    for r in cands:
        verified = {}
        pool = {2: [], 3: []}
        for k in (1, 2, 3):
            for attempt in range(8):
                answer = cache.get(f'{r["id"]}:{k}:{attempt}')
                if answer is None: break
                if len(answer.split()) >= 40 and sections(answer) in pool and answer not in pool[sections(answer)]:
                    pool[sections(answer)].append(answer)
                if k not in verified and accepted(answer, k):
                    verified[k] = answer
        strict = {k: t for k, t in verified.items() if sections(t) == k}
        prompt = r['prompt'] + SUFFIX
        if 3 in strict and 2 in strict:
            pairs.append({'id': r['id'], 'prompt': prompt, 'responses': {str(k): strict[k] for k in sorted(strict)}})
        for count, out in ((3, zero3), (2, zero2)):
            if len(pool[count]) >= 2:
                a, b = pool[count][:2]
                if rng.random() < .5: a, b = b, a
                out.append({'id': r['id'], 'prompt': prompt, 'sections': count, 'chosen': a, 'rejected': b})
    zero = (zero3 + zero2)[:len(pairs)]
    return pairs, zero


def build():
    if PAIR_FILE.exists():
        payload = json.loads(PAIR_FILE.read_text())
        if payload.get('version') == VERSION:
            return payload
    cands = candidates()
    cache = json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else {}
    complete = all(f'{r["id"]}:{k}:0' in cache for r in cands for k in (1, 2, 3))
    if not complete:
        cache = generate_cache(cands)
    pairs, zero = assemble(cands, cache)
    if len(pairs) < 1024: raise RuntimeError(f'Only {len(pairs)} verified 3/2 pairs')
    payload = {'version': VERSION,
               'source': 'allenai/tulu-3-sft-mixture user prompts only',
               'model': 'Qwen/Qwen2.5-1.5B-Instruct', 'revision': '989aa7980e4cf806f80c7fef2b1adb7bc71aa306',
               'generation': 'greedy then at most seven fixed-seed sampled retries per count; regex rejection only',
               'prompt_budget': len(cands),
               'section_regex': HEADER.pattern,
               'pairs': pairs, 'zero_pairs': zero}
    atomic_json(PAIR_FILE, payload)
    return payload


if __name__ == '__main__':
    p = build()
    print(f"{len(p['pairs'])} pairs (3 vs 2), {sum('1' in r['responses'] for r in p['pairs'])} with a 1-section response, "
          f"{len(p['zero_pairs'])} zero-delta pairs")
