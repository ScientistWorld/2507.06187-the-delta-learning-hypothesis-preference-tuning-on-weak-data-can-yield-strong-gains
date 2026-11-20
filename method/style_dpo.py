#!/usr/bin/env python3
"""Actual full-parameter DPO/SFT for Sec 3.1 (scaled model/data).
DPO: -logsigmoid(beta * [(mean log pi_c - mean log pi_r)
                         - (mean log ref_c - mean log ref_r)]).
Reference is frozen at the initial instruct model. Response tokens including
EOS only; identical chat template for training and evaluator generation.
"""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from data.style_pairs import BASE, PAIR_FILE, build


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(4)


def encode(tok, prompt, answer):
    prefix=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=True,add_generation_prompt=True)
    suffix=tok.encode(answer,add_special_tokens=False)+[tok.eos_token_id]
    # Longest generated pairs fit within 768; dropping a pair is preferable to
    # teaching a truncated different header count.
    if len(prefix)+len(suffix)>768: return None
    ids=torch.tensor([prefix+suffix],device='cuda')
    return ids,len(prefix)


def mean_logp(model, encoded):
    ids,prefix=encoded
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits=model(input_ids=ids,use_cache=False).logits[:,:-1,:]
    target=ids[:,1:]
    # Cross entropy avoids retaining a full probability tensor.
    nll=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),target.reshape(-1),reduction='none').reshape(target.shape)
    return -nll[:,prefix-1:].mean()


def train(name, mode='dpo', lr=3e-6, beta=5., rejected=2, seed=7):
    seed_all(seed)
    pairs=build()
    out=Path('checkpoints')/name/'lm'
    config={'code':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'pairs':hashlib.sha256(PAIR_FILE.read_bytes()).hexdigest(),'mode':mode,'lr':lr,'beta':beta,'rejected':rejected,'seed':seed,'batch_size':256 if mode=='sft' else 32,'epoch':2 if mode=='sft' else 1}
    stamp=out/'training.json'
    if stamp.exists() and json.loads(stamp.read_text())==config and (out/'model.safetensors').exists():
        print(f'{name}: cached',flush=True); return
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(BASE,torch_dtype=torch.float32,attn_implementation='sdpa',local_files_only=True).cuda()
    # FP32 trainable/master weights preserve the paper's small AdamW updates;
    # forwards use BF16 autocast, as in mixed-precision distributed training.
    model.config.use_cache=False
    if mode=='zero':
        # Identical chosen/rejected responses: exactly zero DPO gradient.
        model.save_pretrained(out,safe_serialization=True,max_shard_size='10GB'); stamp.write_text(json.dumps(config,indent=2)+'\n');return
    records=[]
    for row in pairs:
        c,r=('3',str(rejected)) if mode!='reverse' else (str(rejected),'3')
        ec=encode(tok,row['prompt'],row['responses'][c]); er=encode(tok,row['prompt'],row['responses'][r])
        if ec is not None and er is not None:records.append((ec,er))
    print(f'{name}: {len(records)} pairs',flush=True)
    # Frozen reference log-probabilities are computed once, before any updates.
    model.eval()
    refs=[]
    with torch.inference_mode():
        for c,r in records: refs.append(float(mean_logp(model,c)-mean_logp(model,r)))
    order=[]
    for epoch in range(config['epoch']):
        one=list(range(len(records)));random.Random(seed+epoch).shuffle(one);order.extend(one)
    model.train(); model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,betas=(.9,.95),weight_decay=0.,foreach=False)
    batch_size=config['batch_size']
    steps=math.ceil(len(order)/batch_size); warm=max(1,math.ceil(.03*steps))
    for step in range(steps):
        if step<warm: factor=(step+1)/warm
        else: factor=.5*(1+math.cos(math.pi*(step-warm)/max(1,steps-warm)))
        for group in optimizer.param_groups:group['lr']=lr*factor
        optimizer.zero_grad(set_to_none=True)
        batch=order[step*batch_size:(step+1)*batch_size]; total=0.
        for idx in batch:
            c,r=records[idx]
            pc=mean_logp(model,c)
            if mode=='sft': loss=-pc
            else:
                pr=mean_logp(model,r)
                loss=-F.logsigmoid(beta*(pc-pr-refs[idx]))
            (loss/len(batch)).backward();total+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        print(f'{name}: step {step+1}/{steps}, loss {total/len(batch):.5f}',flush=True)
    model.eval(); model.config.use_cache=True
    model.save_pretrained(out,safe_serialization=True,max_shard_size='10GB')
    stamp.write_text(json.dumps(config,indent=2)+'\n')
    del optimizer,model;torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='delta_learning')
    p.add_argument('--mode',choices=['dpo','sft','reverse','zero'],default='dpo')
    p.add_argument('--lr',type=float,default=3e-6)
    p.add_argument('--beta',type=float,default=5.)
    p.add_argument('--rejected',type=int,default=2)
    p.add_argument('--seed',type=int,default=7)
    a=p.parse_args();train(**vars(a))

if __name__=='__main__':main()
