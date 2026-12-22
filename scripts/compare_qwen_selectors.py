"""Frozen-model comparison on identical causal candidate inputs; never trains policy weights."""
import argparse,json,time,sys
from pathlib import Path
import torch
from PIL import Image
from qspi.frontend import ROOT,load_config,selector_inputs
from qspi.contract import parse_json
from qspi.prepare import write


def parse_candidate_ids(answer):
    """Accept the requested ID fields even when a VLM adds a short preamble."""
    import re
    fields = {}
    for key in ("object_id", "destination_id"):
        match = re.search(rf"\b{key}\s*[=:]\s*(-?\d+)\b", answer, re.I)
        if match:
            fields[key] = int(match.group(1))
    if len(fields) == 2:
        return fields
    decoder = json.JSONDecoder()
    for start, char in enumerate(answer):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(answer[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and all(k in obj for k in ("object_id", "destination_id")):
            try:
                return {k: int(obj[k]) for k in ("object_id", "destination_id")}
            except (TypeError, ValueError):
                continue
    return None


def main():
    p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('--device',default='cuda:0');args=p.parse_args()
    if args.model.startswith('Qwen3.5'):
        sys.path[:0]=[str(ROOT/'.experiment-deps/qwen35-core'),str(ROOT/'.experiment-deps/qwen35-tokenizers'),str(ROOT/'.experiment-deps/qwen35-hub'),str(ROOT/'.experiment-deps/qwen35-safe')]
    import numpy as np,transformers
    run=ROOT/'outputs/mainline_20261214';out=run/'model_comparison_v8'/args.model;out.mkdir(parents=True,exist_ok=False)
    path=ROOT/'models'/args.model
    from transformers import AutoProcessor,AutoModelForImageTextToText
    start=time.time()
    processor=AutoProcessor.from_pretrained(path,local_files_only=True,min_pixels=256*28*28,max_pixels=768*28*28)
    processor.tokenizer.padding_side='left'
    model=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to(args.device).eval()
    load_s=time.time()-start;torch.cuda.reset_peak_memory_stats(args.device)
    selection=json.loads((run/'selection.json').read_text());cases=[]
    for eid in selection['splits']['validation']:
        f=next((run/'terminal_teacher').glob(f'shard_*/{eid}_candidates.json'));cases.append(('development_validation',f))
    for eid in [126,140,157,163,166]:
        f=next((run/'hard_terminal_teacher_apple').glob(f'shard_*/{eid}_candidates.json'));cases.append(('hard_case',f))
    report=[]
    for split,f in cases:
        label=json.loads(f.read_text());eid=label['episode'];row=dict(episode=eid,split=split,target_id=label['target_id'],destination_id=label['destination_id'])
        image=np.asarray(Image.open(f.with_name(f'{eid}_first.png')).convert('RGB'))
        candidates=[dict(id=c['id'],box=c['box'],prompt=c['prompts'][0]) for c in label['candidates'] if c['score']>=.5]
        images,prompt=selector_inputs(image,load_config()['task'],candidates)
        content=[{'type':'image'}]*3+[{'type':'text','text':prompt}]
        text=processor.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=processor(text=[text],images=images,return_tensors='pt').to(args.device)
        torch.cuda.synchronize(args.device);started=time.perf_counter()
        with torch.inference_mode():result=model.generate(**inputs,max_new_tokens=512,do_sample=False)
        torch.cuda.synchronize(args.device);elapsed=time.perf_counter()-started
        answer=processor.batch_decode(result[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
        row.update(answer=answer,inference_s=elapsed,input_tokens=inputs.input_ids.shape[1],generated_tokens=result.shape[1]-inputs.input_ids.shape[1])
        ids=parse_candidate_ids(answer)
        row.update(object_correct=bool(ids and ids['object_id']==label['target_id']),destination_correct=bool(ids and ids['destination_id']==label['destination_id']))
        if not row['object_correct'] or not row['destination_correct']:row['parse_error']='Missing or incorrect candidate ID fields'
        report.append(row);write(out/'report.json',report);print(json.dumps(row),flush=True)
    assert len(report)==15
    summary=dict(model=args.model,transformers=transformers.__version__,torch=torch.__version__,parameters=sum(p.numel() for p in model.parameters()),load_s=load_s,peak_allocated_gib=torch.cuda.max_memory_allocated(args.device)/2**30,weights_updated=False,uses_future_frames=False,prompt='shared qspi.frontend.selector_inputs: current-frame scene, equal-scale candidate montage, object reference',max_new_tokens=512,output_format='JSON object_id and destination_id; reasoning disabled where supported')
    for split in ['development_validation','hard_case']:
        rows=[x for x in report if x['split']==split]
        summary[split]=dict(n=len(rows),object_correct=sum(x['object_correct'] for x in rows),destination_correct=sum(x['destination_correct'] for x in rows),joint_correct=sum(x['object_correct'] and x['destination_correct'] for x in rows),median_inference_s=float(np.median([x['inference_s'] for x in rows])))
    write(out/'summary.json',summary);print('COMPLETE',json.dumps(summary),flush=True)


if __name__=='__main__':main()
