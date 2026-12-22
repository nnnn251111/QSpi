"""Download public model candidates at fixed revisions without changing active models."""
import argparse,json,time
from pathlib import Path
from huggingface_hub import snapshot_download
MODELS={
 'Qwen3-VL-4B-Instruct':'ebb281ec70b05090aa6165b016eac8ec08e71b17',
 'Qwen3-VL-8B-Instruct':'0c351dd01ed87e9c1b53cbc748cba10e6187ff3b',
 'Qwen3.5-4B':'851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a',
 'Qwen3.5-9B':'c202236235762e1c871ad0ccb60c8ee5ba337b9a',
 'Qwen3.5-2B':'15852e8c16360a2fea060d615a32b45270f8a8fc',
}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=MODELS);args=p.parse_args()
 r=Path(__file__).resolve().parents[1];out=r/'models'/args.model
 snapshot_download(repo_id='Qwen/'+args.model,revision=MODELS[args.model],local_dir=out,token=False,
   allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja','LICENSE','README.md'],max_workers=4)
 index=out/'model.safetensors.index.json'
 files=sorted(set(json.loads(index.read_text())['weight_map'].values())) if index.exists() else ['model.safetensors']
 assert all((out/f).stat().st_size>1024 for f in files)
 marker=out/'download_complete.json';marker.write_text(json.dumps(dict(repo='Qwen/'+args.model,revision=MODELS[args.model],weight_shards=files,completed_unix=time.time()),indent=2)+'\n')
 print('COMPLETE',args.model,flush=True)
