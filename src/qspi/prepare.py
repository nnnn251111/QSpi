"""Build lossless, causal segmented LeRobot subsets; never changes source data."""
import argparse
from fractions import Fraction
import gc
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from qspi.frontend import ROOT, Frontend, fingerprint, load_config, load_qwen, publish, qwen_plan
from qspi.contract import parse_json


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2))
    tmp.replace(path)


def video_frames(path):
    import av
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format='rgb24')


def source_paths(dataset, info, eid):
    fields=dict(episode_index=eid,episode_chunk=eid//info['chunks_size'])
    return (dataset/info['data_path'].format(**fields),
        {camera:dataset/info['video_path'].format(**fields,video_key='observation.images.'+camera)
         for camera in ('head_left','wrist_right')})


def plans(args, config, selection, info):
    teacher_roots=[ROOT/'outputs/mainline_20261214/terminal_teacher_apple',
        ROOT/'outputs/mainline_20261214/terminal_teacher_reserve',
        ROOT/'outputs/mainline_20261214/hard_terminal_teacher_apple']
    def verify_teacher(eid,record):
        matches=[p for root in teacher_roots for p in root.glob(f'shard_*/{eid}_candidates.json')]
        if not matches:raise ValueError(f'Episode {eid}: missing terminal teacher record')
        teachers=[json.loads(p.read_text()) for p in matches]
        ids=parse_json(record['raw_answer'])
        if not isinstance(ids,dict):raise ValueError(f'Episode {eid}: invalid saved Qwen response')
        def iou(a,b):
            lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:]);inter=np.prod(np.maximum(hi-lo,0))
            area_a=np.prod(np.maximum(a[2:]-a[:2],0));area_b=np.prod(np.maximum(b[2:]-b[:2],0))
            return float(inter/max(area_a+area_b-inter,1.))
        for key,label,teacher_key in (('object_id','object_box','target_id'),
                ('destination_id','destination_box','destination_id')):
            if type(ids.get(key)) is not int or ids[key]<0:
                raise ValueError(f'Episode {eid}: invalid saved Qwen {key}')
            selected=np.asarray(record['plan'][label],dtype=float)*[.64,.48,.64,.48]
            for teacher in teachers:
                boxes={int(c['id']):np.asarray(c['box'],dtype=float) for c in teacher['candidates']}
                target=boxes.get(int(teacher[teacher_key]))
                if target is None or iou(selected,target)<.5:
                    raise ValueError(f'Episode {eid}: deployed Qwen {key} disagrees with terminal teacher')
    adapter=ROOT/config['qwen_adapter'] if config.get('qwen_adapter') else None
    loaded=load_qwen(args.models/config['qwen_model'],args.device,adapter)
    frontend=Frontend(config,args.models,args.device)
    for row in selection['rows']:
        if row['split'] not in ('train','validation'):
            continue
        eid=row['episode_index']; out=args.output/'plans_joint_candidates_v2'/f'{eid:06d}.json'
        if out.exists():
            record=json.loads(out.read_text())
        else:
            _, videos=source_paths(args.dataset,info,eid)
            image=next(video_frames(videos['head_left']))
            frontend.reset(image,qwen_loaded=loaded)
            record=dict(plan=frontend.plan,raw_answer=frontend.raw_answer,
                first_frame_sha256=hashlib.sha256(image.tobytes()).hexdigest())
            write(out,record)
        verify_teacher(eid,record)
        plan,raw=record['plan'],record['raw_answer']
        print('PLAN',eid,plan,flush=True)
    del loaded,frontend
    write(args.output/'teacher_plan_audit.json',dict(config_sha256=fingerprint(config),
        episodes=selection['splits']['train']+selection['splits']['validation'],passed=True,
        scope='deployed selector box matches terminal teacher at IoU >= 0.5; not pixel ground truth'))
    gc.collect()
    import torch
    torch.cuda.empty_cache()


def encode_episode(frontend, source, target, n, plan, artifacts, config):
    import av
    target.parent.mkdir(parents=True,exist_ok=True)
    partial=target.with_name(target.stem+'.partial.mp4')
    samples, quality, expected, raw_first = [], [], hashlib.sha256(), None
    with av.open(str(partial),'w') as container:
        stream=container.add_stream('libx264rgb',rate=30)
        stream.width,stream.height,stream.pix_fmt=640,480,'rgb24'
        stream.options={'crf':'0','preset':'ultrafast'}
        count=0
        for i,rgb in enumerate(video_frames(source)):
            if i==0:
                raw_first=hashlib.sha256(rgb.tobytes()).hexdigest()
                if raw_first!=plan['first_frame_sha256']:
                    raise ValueError('Cached Qwen plan belongs to another frame')
                frontend.reset(rgb,plan['plan'],plan['raw_answer'])
            if i%config['observation_stride']==0:
                enhanced,masks,meta=frontend.process(rgb,i//config['observation_stride'])
                samples.append(np.packbits(np.stack([masks['object'],masks['destination']]),axis=None))
                quality.append(meta)
                if i==0 or i%150==0:
                    publish(artifacts,rgb,enhanced,masks,meta)
            # Only cadence-aligned observations are sampled by the trainer. Action/video clocks stay 30 Hz.
            expected.update(enhanced.tobytes())
            frame=av.VideoFrame.from_ndarray(enhanced,format='rgb24')
            frame.pts=i; frame.time_base=Fraction(1,30)
            for packet in stream.encode(frame): container.mux(packet)
            count+=1
        for packet in stream.encode(): container.mux(packet)
    if count!=n:
        raise ValueError(f'Frame count mismatch {count} != {n}')
    actual=hashlib.sha256()
    for rgb in video_frames(partial): actual.update(rgb.tobytes())
    if actual.digest()!=expected.digest():
        raise ValueError('RGB lossless round-trip failed')
    partial.replace(target)
    np.savez_compressed(artifacts/'masks.npz',packed=np.stack(samples),shape=np.array([2,480,640]),
        source_frame_indices=np.arange(0,n,config['observation_stride']))
    write(artifacts/'quality.json',dict(updates=quality,decoded_rgb_sha256=actual.hexdigest(),
        lossless_rgb_verified=True,source_frames=n))


def build(args,config,selection,info):
    import pyarrow as pa
    import pyarrow.parquet as pq
    frontend=Frontend(config,args.models,args.device)
    original_stats={r['episode_index']:r['stats'] for r in map(json.loads,
        (args.dataset/'meta/episodes_stats.jsonl').read_text().splitlines())}
    original_episodes={r['episode_index']:r for r in map(json.loads,
        (args.dataset/'meta/episodes.jsonl').read_text().splitlines())}
    summary={}
    for split in ('train','validation'):
        root=args.output/split; root.mkdir(parents=True,exist_ok=True)
        rows, stats, mapping, offset=[],[],[],0
        for new_id,eid in enumerate(selection['splits'][split]):
            parquet,videos=source_paths(args.dataset,info,eid)
            n=original_episodes[eid]['length']
            fields=dict(episode_index=new_id,episode_chunk=new_id//info['chunks_size'])
            head=root/info['video_path'].format(**fields,video_key='observation.images.head_left')
            artifacts=args.output/'episodes'/f'{eid:06d}'
            if not (artifacts/'complete.json').exists():
                artifacts.mkdir(parents=True,exist_ok=True)
                plan=json.loads((args.output/'plans_joint_candidates_v2'/f'{eid:06d}.json').read_text())
                encode_episode(frontend,videos['head_left'],head,n,plan,artifacts,config)
                write(artifacts/'complete.json',dict(source_episode=eid,new_episode=new_id,split=split))
            elif not head.exists():
                raise ValueError('Episode marker without output video')
            wrist=root/info['video_path'].format(**fields,video_key='observation.images.wrist_right')
            wrist.parent.mkdir(parents=True,exist_ok=True)
            if not wrist.exists(): shutil.copyfile(videos['wrist_right'],wrist)
            table=pq.read_table(parquet)
            for key,values in (('episode_index',np.full(n,new_id)),('index',np.arange(offset,offset+n))):
                column=table.schema.get_field_index(key)
                table=table.set_column(column,key,pa.array(values,type=table.schema.field(key).type))
            destination=root/info['data_path'].format(**fields)
            destination.parent.mkdir(parents=True,exist_ok=True); pq.write_table(table,destination)
            s=json.loads(json.dumps(original_stats[eid]))
            # Image mean/std are not consumed by OpenPI; derive them from the new encoded inputs.
            means=[]
            for j,rgb in enumerate(video_frames(head)):
                if j%config['observation_stride']==0: means.append(rgb.reshape(-1,3).astype(np.float64)/255)
            pixels=np.concatenate(means)
            s['observation.images.head_left']={k:np.asarray(v).reshape(3,1,1).tolist()
                for k,v in dict(min=pixels.min(0),max=pixels.max(0),mean=pixels.mean(0),std=pixels.std(0)).items()}
            s['observation.images.head_left']['count']=[len(means)]
            for key,lo,hi in (('episode_index',new_id,new_id),('index',offset,offset+n-1)):
                s[key]=dict(min=[lo],max=[hi],mean=[(lo+hi)/2],std=[0 if lo==hi else np.arange(n).std()],count=[n])
            rows.append(dict(episode_index=new_id,tasks=[config['task']],length=n))
            stats.append(dict(episode_index=new_id,stats=s))
            mapping.append(dict(episode_index=new_id,source_episode_index=eid,source_mcap=next(
                r['source'] for r in selection['rows'] if r['episode_index']==eid),length=n))
            offset+=n
            print('PREPARED',split,new_id,eid,n,flush=True)
        meta=root/'meta'; meta.mkdir(parents=True,exist_ok=True)
        for name,value in (('episodes.jsonl',rows),('episodes_stats.jsonl',stats)):
            (meta/name).write_text(''.join(json.dumps(x)+'\n' for x in value))
        shutil.copyfile(args.dataset/'meta/tasks.jsonl',meta/'tasks.jsonl')
        new_info=json.loads(json.dumps(info))
        new_info.update(total_episodes=len(rows),total_frames=offset,total_videos=len(rows)*2,
            total_chunks=(len(rows)+info['chunks_size']-1)//info['chunks_size'],splits={'train':f'0:{len(rows)}'})
        new_info['features']['observation.images.head_left']['info'].update(
            {'video.codec':'h264','video.pix_fmt':'gbrp'})
        write(meta/'info.json',new_info)
        write(meta/'qspi_contract.json',dict(config=config,sha256=fingerprint(config),source_mapping=mapping,
            observation_indices='episode frame_index % observation_stride == 0',
            action_labels='original 30 Hz, unchanged absolute 8-D labels',head_video_lossless=True))
        summary[split]=dict(episodes=len(rows),frames=offset,observations=sum((r['length']+config['observation_stride']-1)//config['observation_stride'] for r in rows))
    write(args.output/'READY.json',dict(config_sha256=fingerprint(config),splits=summary,
        training_started=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/mainline.json')
    p.add_argument('--models',type=Path,default=ROOT/'models')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--stage',choices=('plans','build','all'),default='all')
    args=p.parse_args(); config=load_config(args.config)
    selection=json.loads(args.selection.read_text()); info=json.loads((args.dataset/'meta/info.json').read_text())
    if selection['selection_status']!='complete': raise ValueError('Selection incomplete')
    args.output.mkdir(parents=True,exist_ok=True)
    provenance=dict(config_sha256=fingerprint(config),selection_sha256=sha(args.selection),
        source_info_sha256=sha(args.dataset/'meta/info.json'))
    marker=args.output/'provenance.json'
    if marker.exists() and json.loads(marker.read_text())!=provenance:
        raise ValueError('Refusing to mix different preparation versions')
    write(marker,provenance)
    if args.stage in ('plans','all'): plans(args,config,selection,info)
    if args.stage in ('build','all'): build(args,config,selection,info)


if __name__=='__main__': main()
