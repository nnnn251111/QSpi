"""First-frame SAM proposals on the five quarantined identity cases; no terminal labels used."""
import json
import argparse
from PIL import Image,ImageDraw
from qspi.frontend import ROOT,Frontend,load_config
from qspi.prepare import source_paths,video_frames,write
parser=argparse.ArgumentParser();parser.add_argument('--prompt',choices=['red apple','apple','fruit','small red apple','small dark red apple'],default='red apple');parser.add_argument('--device',default='cuda:0');args=parser.parse_args()
r=ROOT;suffix='' if args.prompt=='red apple' else '_'+args.prompt.replace(' ','_');out=r/('outputs/mainline_20261214/hard_candidate_recall'+suffix);out.mkdir(exist_ok=False)
d=r/'deploy_pi05/lerobot_datasets/small_red_apple_black_plate_20261210';info=json.loads((d/'meta/info.json').read_text())
config=load_config();config['sam_prompts']=[args.prompt,'black plate'];f=Frontend(config,r/'models',args.device);report=[]
placeholder=dict(supported=True,object='red apple',destination='black plate',object_box=[0,0,10,10],destination_box=[20,20,30,30])
for eid in [126,140,157,163,166]:
 _,v=source_paths(d,info,eid);rgb=next(video_frames(v['head_left']));f.reset(rgb,placeholder)
 result=f.initial_result;ids=result['object_ids'].tolist();im=Image.fromarray(rgb);draw=ImageDraw.Draw(im);candidates=[]
 for i,oid in enumerate(ids):
  box=result['boxes'][i].cpu().tolist();score=float(result['scores'][i]);prompts=[p for p,objs in result['prompt_to_obj_ids'].items() if oid in objs]
  draw.rectangle(box,outline='yellow',width=2);draw.text((box[0],max(0,box[1]-12)),f'{oid}: {score:.2f}',fill='yellow')
  candidates.append(dict(id=oid,box=box,score=score,prompts=prompts))
 im.save(out/f'{eid}_overlay.png');Image.fromarray(rgb).save(out/f'{eid}_first.png');report.append(dict(episode=eid,candidates=candidates));write(out/'report.json',report)
 print(eid,flush=True)
assert len(report)==5
