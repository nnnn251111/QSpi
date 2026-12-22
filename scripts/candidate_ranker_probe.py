"""Small supervised causal candidate-ranker baseline; no Qwen/SAM/policy weights change."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'outputs/mainline_20261214'
FEATURES=['log_relative_box_area','log_aspect_ratio','sam_score','red_mean','green_mean','blue_mean']


def features(candidates, image):
    h,w=image.shape[:2]
    result=[]
    for c in candidates:
        x0,y0,x1,y1=np.asarray(c['box'],int)
        if not (0<=x0<x1<=w and 0<=y0<y1<=h):raise ValueError('Invalid candidate box')
        rgb=image[y0:y1,x0:x1].mean((0,1))/255
        result.append([np.log((x1-x0)*(y1-y0)/(w*h)),np.log((x1-x0)/(y1-y0)),c['score'],*rgb])
    return np.asarray(result)


def fit(rows, seed, steps=500):
    mean=np.concatenate([x for x,y in rows]).mean(0)
    scale=np.concatenate([x for x,y in rows]).std(0)
    scale=np.maximum(scale,1e-6)
    w=np.random.default_rng(seed).normal(0,.01,len(mean))
    for _ in range(steps):
        grad=np.zeros_like(w)
        for x,y in rows:
            x=(x-mean)/scale
            scores=x@w
            probs=np.exp(scores-scores.max());probs/=probs.sum();probs[y]-=1
            grad+=x.T@probs
        w-=.05*(grad/len(rows)+.01*w)
    return dict(mean=mean.tolist(),scale=scale.tolist(),weights=w.tolist())


def predict(model, x):
    score=((x-model['mean'])/model['scale'])@model['weights']
    return int(np.argmax(score)),score.tolist()


def main():
    selection=json.loads((RUN/'selection.json').read_text());data={}
    for split in ['train','validation']:
        data[split]=[]
        for eid in selection['splits'][split]:
            paths=list((RUN/'terminal_teacher').glob(f'shard_*/{eid}_candidates.json'))+list((RUN/'terminal_teacher_reserve').glob(f'shard_*/{eid}_candidates.json'))
            assert len(paths)==1,(eid,paths)
            path=paths[0];label=json.loads(path.read_text())
            candidates=[c for c in label['candidates'] if 'red apple' in c['prompts']]
            image=np.asarray(Image.open(path.with_name(f'{eid}_first.png')).convert('RGB'))
            x=features(candidates,image);y=[c['id'] for c in candidates].index(label['target_id'])
            data[split].append((eid,x,y))
    assert len(data['train'])==70 and len(data['validation'])==10
    results=[];models=[]
    for seed in [42,43,44]:
        model=fit([(x,y) for e,x,y in data['train']],seed);models.append(model)
        report={}
        for split,rows in data.items():
            report[split]=[dict(episode=e,correct=predict(model,x)[0]==y,scores=predict(model,x)[1]) for e,x,y in rows]
        results.append(dict(seed=seed,train_correct=sum(x['correct'] for x in report['train']),validation_correct=sum(x['correct'] for x in report['validation']),report=report))
    out=RUN/'candidate_ranker_probe';out.mkdir(exist_ok=False)
    (out/'model_seed42.json').write_text(json.dumps(dict(features=FEATURES,**models[0]),indent=2)+'\n')
    summary=dict(train_episodes=70,validation_episodes=10,qwen_sam_weights_updated=False,uses_only_current_frame_features=True,ground_truth='terminal teacher identity, not independent human labeling',feature_names=FEATURES,runs=results,ready_for_robot=False)
    (out/'report.json').write_text(json.dumps(summary,indent=2)+'\n')
    print([(x['seed'],x['train_correct'],x['validation_correct']) for x in results])


if __name__=='__main__':main()
