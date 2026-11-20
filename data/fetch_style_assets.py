#!/usr/bin/env python3
"""Idempotently fetch public, pinned model files and Tulu user prompts (no responses)."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import time
import urllib.request

MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
REVISION = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
FILES = ['config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'model.safetensors', 'LICENSE']

def fetch(url, path):
    path = Path(path)
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(12):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, path.with_suffix(path.suffix+'.part').open('wb') as f:
                while chunk := r.read(4*1024*1024):
                    f.write(chunk)
            path.with_suffix(path.suffix+'.part').replace(path)
            return
        except Exception:
            if attempt == 11: raise
            time.sleep(min(30, 2+attempt*3))

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-dir', default='data/downloads/style_base')
    p.add_argument('--prompts-dir', default='data/downloads/tulu_style')
    a = p.parse_args()
    def model_file(name):
        fetch(f'https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}', Path(a.model_dir)/name)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(model_file, FILES))
    # Consecutive rows in a human-written English-heavy portion of Tulu 3.
    # Files are fetched, never agent-authored. The method later filters prompts.
    def page(offset):
        u = f'https://datasets-server.huggingface.co/rows?dataset=allenai%2Ftulu-3-sft-mixture&config=default&split=train&offset={offset}&length=100'
        path=Path(a.prompts_dir)/f'{offset}.json'
        fetch(u,path)
        # Retain user prompts only, including when upgrading an existing cache.
        # External assistant responses are not weak self-generated targets.
        raw=json.loads(path.read_text())
        rows=[]
        for record in raw['rows']:
            r=record['row'];messages=r['messages']
            rows.append({'row':{'id':r['id'],'source':r['source'],
                               'messages':messages[:1] if messages and messages[0]['role']=='user' else []}})
        clean={'rows':rows}
        if raw!=clean:path.write_text(json.dumps(clean,ensure_ascii=False)+'\n')
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(page, range(95000, 120000, 100)))
    print('Public model and Tulu prompt pages fetched.')

if __name__ == '__main__': main()
