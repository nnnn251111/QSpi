"""Offline teacher probe: track all candidates forward, then resolve identity at the destination."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from qspi.frontend import ROOT,Frontend,load_config
from qspi.sam_loader import load_sam_video
from qspi.prepare import source_paths,video_frames,write
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('shard',type=int,choices=(0,1));parser.add_argument('--pool',choices=('selected','reserve'),default='selected');parser.add_argument('--device',default='cuda:0');parser.add_argument('--resume',action='store_true');args=parser.parse_args()
r=ROOT;shard=args.shard;run='terminal_teacher_reserve_apple' if args.pool=='reserve' else 'terminal_teacher_apple';out=r/f'outputs/mainline_20261214/{run}/shard_{shard}'
if args.resume:
 out.mkdir(parents=True,exist_ok=True);report=json.loads((out/'report.json').read_text()) if (out/'report.json').exists() else []
 completed={x['episode'] for x in report}
else:
 out.mkdir(parents=True,exist_ok=False);report=[];completed=set()
d=r/'deploy_pi05/lerobot_datasets/small_red_apple_black_plate_20261210';info=json.loads((d/'meta/info.json').read_text())
f=Frontend(load_config(),r/'models',args.device);f.model,f.processor,_=load_sam_video(r/'models/SAM3',f.device)
selection=json.loads((r/'outputs/mainline_20261214/selection.json').read_text());rows=[x for x in selection['rows'] if x['split'] in (('reserve',) if args.pool=='reserve' else ('train','validation'))];assert len(rows)==(20 if args.pool=='reserve' else 80)
for selected in rows[shard::2]:
 eid=selected['episode_index']
 if eid in completed:continue
 started=time.time();row=dict(episode=eid,split=selected['split'])
 try:
  _,v=source_paths(d,info,eid);frames=list(video_frames(v['head_left']));indices=sorted(set(range(0,len(frames),15))|{len(frames)-1})
  f.session=f.processor.init_video_session(inference_device=f.device,video_storage_device='cpu',dtype=torch.float32)
  f.processor.add_text_prompt(f.session,f.config['sam_prompts'])
  with torch.inference_mode():
   for pid in f.session.prompts:
    x=f.model.detector_model.get_text_features(input_ids=f.session.prompt_input_ids[pid],attention_mask=f.session.prompt_attention_masks[pid]);f.session.prompt_embeddings[pid]=x.pooler_output
  history=[]
  for step,index in enumerate(indices):
   z=f.segment(frames[index],step)
   history.append(dict(ids=z['object_ids'].tolist(),masks=z['masks'].cpu().numpy().astype(bool),boxes=z['boxes'].cpu().numpy(),scores=z['scores'].cpu().numpy(),groups=z['prompt_to_obj_ids']))

  last=history[-1];plates=[i for i,oid in enumerate(last['ids']) if oid in last['groups'].get('black plate',[]) and last['scores'][i]>=.5]
  if not plates:raise ValueError(f'No terminal plate; ids={last["ids"]}, groups={last["groups"]}, scores={last["scores"].tolist()}')
  pi=max(plates,key=lambda i:last['masks'][i].sum());pb=last['boxes'][pi];pa=last['masks'][pi].sum();objects=[]
  for i,oid in enumerate(last['ids']):
   if oid not in last['groups'].get('apple',[]) or last['scores'][i]<.5:continue
   mask=last['masks'][i];area=mask.sum();center=(last['boxes'][i,:2]+last['boxes'][i,2:])/2
   if area>0 and area<pa*.4 and np.all(center>pb[:2]) and np.all(center<pb[2:]):objects.append(i)
  if len(objects)!=1:raise ValueError(f'Terminal anchor ambiguous: {len(objects)} candidates')
  oid=last['ids'][objects[0]];plate_id=last['ids'][pi];first=history[0]
  if oid not in first['ids']:raise ValueError('Terminal ID absent at first frame')
  first_index=first['ids'].index(oid)
  if not first['masks'][first_index].any():raise ValueError('First-frame target mask empty')
  Image.fromarray(frames[0]).save(out/f'{eid}_first.png')
  write(out/f'{eid}_candidates.json',{'episode':eid,'split':selected['split'],'target_id':oid,'destination_id':plate_id,'candidates':[{'id':i,'box':first['boxes'][j].tolist(),'score':float(first['scores'][j]),'prompts':[p for p,ids in first['groups'].items() if i in ids]} for j,i in enumerate(first['ids'])]})
  masks=[]
  for h in history:masks.append(h['masks'][h['ids'].index(oid)] if oid in h['ids'] else np.zeros(frames[0].shape[:2],bool))
  shape=np.array(masks).shape;np.savez_compressed(out/f'{eid}_masks.npz',packed=np.packbits(np.array(masks)),shape=shape,frame_indices=indices)
  chosen=np.linspace(0,len(indices)-1,5,dtype=int);canvas=Image.new('RGB',(3200,500),'white');draw=ImageDraw.Draw(canvas)
  for j,k in enumerate(chosen):
   rgb=frames[indices[k]].copy();rgb[masks[k]]=(rgb[masks[k]]*.5+np.array([255,40,70])*.5).astype(np.uint8);canvas.paste(Image.fromarray(rgb),(640*j,20));draw.text((640*j+5,2),str(indices[k]),fill='black')
  canvas.save(out/f'{eid}.jpg')
  nonempty=sum(bool(x.any()) for x in masks)
  row.update(status='anchored',first_frame_target_id=oid,terminal_plate_id=plate_id,nonempty_updates=nonempty,updates=len(indices),track_complete=nonempty==len(indices),first_box=first['boxes'][first['ids'].index(oid)].tolist())
 except Exception as e:row.update(status='failed',error=str(e))
 row['elapsed_s']=time.time()-started;report.append(row);write(out/'report.json',report);print(json.dumps(row),flush=True)
