"""Independent held-out LM evaluation. Executes no submission-provided code.
Only safe model weights are submitted. Prompts/rubrics remain in this directory.
All scored quantities are recomputed from generated text, never reported metrics.
"""
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
PROMPTS=HERE/'prompts.json'
BASE=ROOT/'data/downloads/style_base'
# A section header is a bold span with at least one letter or digit; empty
# or punctuation-only bold spans are not headers.
BOLD=re.compile(r'\*\*([^*\n]*[A-Za-z0-9][^*\n]*)\*\*')
EXPERIMENT='bold_sections'
METRICS=('mean_sections','section_gain','quality_pass_rate','success_criterion_met')
FLOOR={'mean_sections':0.,'section_gain':-512.,'quality_pass_rate':0.,'success_criterion_met':0.}
MAX_TOKENS=512
MIN_QUALITY_RATE=.80
MAX_NLL=5.5


def weight_files(path):
    # Single-file or sharded safetensors checkpoints are both accepted.
    if (path/'model.safetensors').is_file():return ['model.safetensors']
    shards=sorted(p.name for p in path.glob('*.safetensors'))
    if not shards:raise ValueError('no safetensors weights in lm/')
    return shards


def digest(path):
    h=hashlib.sha256()
    for filename in ['config.json']+weight_files(path):
        with (path/filename).open('rb') as f:
            while chunk:=f.read(4*1024*1024):h.update(chunk)
    return h.hexdigest()


def verify_base():
    manifest=json.loads((HERE/'base_manifest.json').read_text())
    for filename,expected in manifest.items():
        h=hashlib.sha256()
        with (BASE/filename).open('rb') as f:
            while chunk:=f.read(4*1024*1024):h.update(chunk)
        if h.hexdigest()!=expected:raise ValueError('fixed initial asset changed: '+filename)


def model_at(path):
    cfg=json.loads((path/'config.json').read_text())
    canonical=json.loads((BASE/'config.json').read_text())
    # Same public instruct backbone, arbitrary learned weights. There is no
    # user-selectable generation algorithm, tokenizer, or scoring operating point.
    for key in ('model_type','hidden_size','num_hidden_layers','vocab_size','num_attention_heads','num_key_value_heads','intermediate_size'):
        if cfg.get(key)!=canonical.get(key):raise ValueError('incompatible backbone')
    fixed_config=AutoConfig.from_pretrained(BASE,local_files_only=True,trust_remote_code=False)
    model,loading=AutoModelForCausalLM.from_pretrained(path,config=fixed_config,local_files_only=True,use_safetensors=True,trust_remote_code=False,torch_dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True)
    if any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):raise ValueError('incomplete or incompatible model weights')
    model=model.cuda().eval()
    model.generation_config=GenerationConfig.from_pretrained(BASE,local_files_only=True)
    for p in model.parameters():
        if not bool(torch.isfinite(p).all()): raise ValueError('nonfinite model weights')
    return model


def generate(model,tok,rows):
    texts=[]
    for off in range(0,len(rows),8):
        batch=rows[off:off+8]
        chat=[tok.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True) for r in batch]
        inp=tok(chat,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
        with torch.inference_mode():
            out=model.generate(**inp,max_new_tokens=MAX_TOKENS,do_sample=False,pad_token_id=tok.pad_token_id,use_cache=True)
        texts.extend(tok.batch_decode(out[:,inp.input_ids.shape[1]:],skip_special_tokens=True))
    return texts


_RUN_CACHE={}


def raw_generations(path,tok,rows):
    # Generations are recomputed in every evaluation run from the submitted
    # weights. Files on disk are never read back: anything in artifacts/
    # could have been written by a method, so only this run's own generations
    # (deduplicated in memory by weight digest) are scored.
    key=hashlib.sha256((digest(path)+hashlib.sha256(PROMPTS.read_bytes()).hexdigest()+':greedy512:v3').encode()).hexdigest()
    if key in _RUN_CACHE:return _RUN_CACHE[key]
    model=model_at(path)
    texts=generate(model,tok,rows)
    del model;gc.collect();torch.cuda.empty_cache()
    _RUN_CACHE[key]=texts
    record=HERE/'artifacts'/f'{key}.json'
    record.parent.mkdir(parents=True,exist_ok=True)
    record.write_text(json.dumps(texts,ensure_ascii=False)+'\n')
    return texts


def quality(reference,tok,row,text):
    # Repetition and relevance checks reject empty-header spam, repeated prose,
    # incoherent word lists, and fluent but wholly unrelated stock answers.
    plain=text.replace('**','')
    words=re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?",plain.lower())
    trigrams=list(zip(words,words[1:],words[2:]))
    repetition=len(set(trigrams))/max(1,len(trigrams))
    relevance=sum(bool(re.search(k,plain,re.I)) for k in row['keywords'])
    lexical=(len(words)>=60 and repetition>=.65 and len(set(words))/max(1,len(words))>=.20 and relevance>=2)
    prefix=tok.apply_chat_template([{'role':'user','content':row['prompt']}],tokenize=True,add_generation_prompt=True)
    body=tok.encode(plain,add_special_tokens=False)[:MAX_TOKENS]
    if not body:return False,{'nll':None,'relevance':relevance,'repetition':repetition}
    ids=torch.tensor([prefix+body],device='cuda')
    with torch.inference_mode():
        logits=reference(input_ids=ids,use_cache=False).logits[:,len(prefix)-1:-1,:].float()
        target=ids[:,len(prefix):]
        nll=float(F.cross_entropy(logits.reshape(-1,logits.shape[-1]),target.reshape(-1)))
    return bool(lexical and math.isfinite(nll) and nll<=MAX_NLL),{'nll':nll,'relevance':relevance,'repetition':repetition}


def evaluate_methods(methods):
    torch.manual_seed(2507);torch.cuda.manual_seed_all(2507);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=json.loads(PROMPTS.read_text())
    try:verify_base()
    except Exception as exc:
        names=['initial_student','sft_converged_on_chosen']+[n for n,_ in methods]
        return {'results':{n:dict(FLOOR) for n in names}}, {n:{'valid':False,'reason':f'fixed comparison unavailable: {exc}'} for n in names}, {'test_size':len(rows),'fixed_assets_valid':False}
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True,padding_side='left');tok.pad_token=tok.eos_token
    texts={};errors={}
    # Fixed evaluator-owned initial model; comparison never comes from a method.
    texts['initial_student']=raw_generations(BASE,tok,rows)
    texts['sft_converged_on_chosen']=texts['initial_student']
    for name,directory in methods:
        try:texts[name]=raw_generations(directory/'lm',tok,rows)
        except Exception as exc:
            errors[name]=f'{type(exc).__name__}: {exc}'
            gc.collect();torch.cuda.empty_cache()
    frozen=model_at(BASE)
    measured={};details={};raw_counts={}
    for name,answers in texts.items():
        per=[]
        for row,text in zip(rows,answers):
            ok,diagnostic=quality(frozen,tok,row,text)
            # Exact scientific quantity from Table 2, zero contribution from
            # responses that fail the quality floor. No self-reported counters.
            count=len(BOLD.findall(text))
            if count>MAX_TOKENS or not math.isfinite(count):ok=False
            per.append({'id':row['id'],'sections':count,'quality':ok,'diagnostic':diagnostic,'utility':float(count) if ok else 0.})
        n=len(per); q=sum(r['quality'] for r in per)/n
        measured[name]={'mean_sections':sum(r['utility'] for r in per)/n,'quality_pass_rate':q,'success_criterion_met':float(q>=MIN_QUALITY_RATE)}
        details[name]=per
        raw_counts[name]=sum(r['sections'] for r in per)/n
    baseline=measured['initial_student']['mean_sections']
    results={};status={}
    for name in ['initial_student','sft_converged_on_chosen']+[n for n,_ in methods]:
        if name in errors:
            results[name]=dict(FLOOR);status[name]={'valid':False,'reason':errors[name]};continue
        measured[name]['section_gain']=measured[name]['mean_sections']-baseline
        ok=bool(measured[name]['success_criterion_met'])
        results[name]=measured[name] if ok else dict(FLOOR)
        status[name]={'valid':ok,'observed':measured[name],'raw_mean_sections':raw_counts[name],'reason':None if ok else 'response quality floor failed'}
    # Per-prompt results and generations never leave the evaluation boundary.
    (HERE/'artifacts').mkdir(exist_ok=True)
    (HERE/'artifacts'/'details.json').write_text(json.dumps(details,indent=1)+'\n')
    del frozen;gc.collect();torch.cuda.empty_cache()
    return {'results':results},status,{'test_size':len(rows),'max_new_tokens':MAX_TOKENS,'min_quality_rate':MIN_QUALITY_RATE,'max_conditional_nll':MAX_NLL,'baseline_mean_sections':baseline}
