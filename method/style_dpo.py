#!/usr/bin/env python3
"""Actual full-parameter DPO/SFT for Sec 3.1 (scaled model/data).

DPO: -logsigmoid(beta * [(mean log pi_c - mean log pi_r)
                         - (mean log ref_c - mean log ref_r)]).
Reference is frozen at the initial instruct model. Response tokens including
EOS only; identical chat template for training and evaluator generation.

Modes
  dpo      chosen = 3-section response, rejected = 2-section response (Table 2)
  reverse  the same pairs with the preference reversed (negative delta)
  zero     two different responses with equal section counts (zero delta)
  sft      maximise the likelihood of the 3-section (preferred) response

``--pairing all`` additionally uses every other positive-delta pair the data
provides (3 over 1, 2 over 1). ``--from-selection`` takes lr/beta from the
validation-selected reference (checkpoints/delta_learning/style_selection.json).
"""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from data.style_pairs import BASE, PAIR_FILE, build

SELECTION = Path('checkpoints/delta_learning/style_selection.json')
REF_CACHE = Path('tmp/style_reference_logps')


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)


def encode(tok, prompt, answer):
    prefix = tok.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=True, add_generation_prompt=True)
    suffix = tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id]
    # Dropping an over-long pair is preferable to teaching a truncated
    # response with a different header count.
    if len(prefix) + len(suffix) > 768: return None
    ids = torch.tensor([prefix + suffix], device='cuda')
    return ids, len(prefix)


def mean_logp(model, encoded):
    ids, prefix = encoded
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :]
    target = ids[:, 1:]
    nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), target.reshape(-1), reduction='none').reshape(target.shape)
    return -nll[:, prefix - 1:].mean()


def text_pairs(payload, mode, pairing):
    """(prompt, preferred, dispreferred) text triples for a training mode."""
    rows = []
    if mode == 'zero':
        return [(z['prompt'], z['chosen'], z['rejected']) for z in payload['zero_pairs']]
    for r in payload['pairs']:
        ys = r['responses']
        combos = [('3', '2')]
        if pairing == 'all':
            combos += [(c, '1') for c in ('3', '2') if '1' in ys]
        for c, j in combos:
            rows.append((r['prompt'], ys[c], ys[j]) if mode != 'reverse' else (r['prompt'], ys[j], ys[c]))
    return rows


def train(name, mode='dpo', lr=3e-6, beta=5., pairing='3v2', epochs=None, seed=7, out_root='checkpoints'):
    seed_all(seed)
    payload = build()
    epochs = epochs or (2 if mode == 'sft' else 1)
    out = Path(out_root) / name / 'lm'
    out.mkdir(parents=True, exist_ok=True)
    config = {'code': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'pairs': hashlib.sha256(PAIR_FILE.read_bytes()).hexdigest(),
              'mode': mode, 'lr': lr, 'beta': beta, 'pairing': pairing, 'seed': seed,
              'batch_size': 256 if mode == 'sft' else 32, 'epochs': epochs, 'saved_dtype': 'bfloat16'}
    stamp = out / 'training.json'
    if stamp.exists() and json.loads(stamp.read_text()).get('config') == config and (out / 'model.safetensors').exists():
        print(f'{name}: cached', flush=True); return
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    # FP32 trainable/master weights preserve small AdamW updates; forwards use
    # BF16 autocast, as in mixed-precision distributed training.
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32, attn_implementation='sdpa', local_files_only=True).cuda()
    model.config.use_cache = False
    records = []
    for prompt, good, bad in text_pairs(payload, mode, pairing):
        eg = encode(tok, prompt, good)
        if mode == 'sft':
            if eg is not None: records.append((eg, None))
            continue
        eb = encode(tok, prompt, bad)
        if eg is not None and eb is not None: records.append((eg, eb))
    if mode == 'sft':
        # SFT on each distinct preferred response once per epoch.
        seen, unique = set(), []
        for rec in records:
            key = tuple(rec[0][0][0].tolist())
            if key not in seen: seen.add(key); unique.append(rec)
        records = unique
    print(f'{name}: {len(records)} training examples ({mode}, {pairing})', flush=True)
    refs = []
    if mode != 'sft':
        # Frozen reference log-probabilities, computed before any update and
        # cached per (pairs file, mode, pairing) since they do not depend on
        # the optimiser settings.
        key = hashlib.sha256(f"{config['pairs']}:{mode}:{pairing}:{len(records)}".encode()).hexdigest()[:24]
        cache = REF_CACHE / f'{key}.json'
        if cache.is_file():
            refs = json.loads(cache.read_text())
        if len(refs) != len(records):
            model.eval()
            with torch.inference_mode():
                refs = [float(mean_logp(model, c) - mean_logp(model, r)) for c, r in records]
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(refs) + '\n')
    order = []
    for epoch in range(epochs):
        one = list(range(len(records))); random.Random(seed + epoch).shuffle(one); order.extend(one)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(.9, .95), weight_decay=0., foreach=False)
    batch_size = config['batch_size']
    steps = math.ceil(len(order) / batch_size); warm = max(1, math.ceil(.03 * steps))
    log = []
    for step in range(steps):
        if step < warm: factor = (step + 1) / warm
        else: factor = .5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        for group in optimizer.param_groups: group['lr'] = lr * factor
        optimizer.zero_grad(set_to_none=True)
        batch = order[step * batch_size:(step + 1) * batch_size]; total = 0.
        for idx in batch:
            c, r = records[idx]
            pc = mean_logp(model, c)
            if mode == 'sft': loss = -pc
            else:
                pr = mean_logp(model, r)
                loss = -F.logsigmoid(beta * (pc - pr - refs[idx]))
            (loss / len(batch)).backward(); total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        log.append(total / len(batch))
        print(f'{name}: step {step + 1}/{steps}, loss {total / len(batch):.5f}', flush=True)
    model.eval(); model.config.use_cache = True
    del optimizer
    # The evaluator generates in bfloat16; saving the bfloat16 cast of the
    # FP32 master weights is exactly what it would load.
    model = model.to(torch.bfloat16)
    model.config.torch_dtype = torch.bfloat16
    model.save_pretrained(out, safe_serialization=True, max_shard_size='10GB')
    stamp.write_text(json.dumps({'config': config, 'examples': len(records), 'steps': steps, 'loss': log}, indent=1) + '\n')
    del model; torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='delta_learning')
    p.add_argument('--mode', choices=['dpo', 'sft', 'reverse', 'zero'], default='dpo')
    p.add_argument('--lr', type=float, default=3e-6)
    p.add_argument('--beta', type=float, default=5.)
    p.add_argument('--pairing', choices=['3v2', 'all'], default='3v2')
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--out-root', default='checkpoints')
    p.add_argument('--from-selection', action='store_true', help='use the validation-selected lr/beta of the reference')
    a = vars(p.parse_args())
    if a.pop('from_selection'):
        chosen = json.loads(SELECTION.read_text())['selected']
        a['lr'], a['beta'] = chosen['lr'], chosen['beta']
    a['out_root'] = a.pop('out_root')
    train(**a)


if __name__ == '__main__':
    main()
