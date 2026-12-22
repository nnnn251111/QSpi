"""Six-panel QSpi presentation from actual candidate, mask and policy outputs."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyarrow.parquet as pq

from render_validation_showcase import DATA, FONT, camera_frames
from qspi.render_deployment import infer_tiles

COLORS = [(40,220,255),(220,120,255),(255,190,80),(90,235,150),(255,110,120),(130,160,255),(230,225,110)]
STAGES = ['任务与参考图', 'SAM3 候选', 'Qwen 选择', '交给 π0.5']


def fit(canvas, image, box):
    picture = Image.fromarray(image)
    x,y,w,h = box
    scale=min(w/picture.width,h/picture.height)
    picture=picture.resize((max(1,round(picture.width*scale)),max(1,round(picture.height*scale))))
    canvas.paste(picture,(x+(w-picture.width)//2,y+(h-picture.height)//2))


def action_plot(actions, step):
    if actions.shape != (50,8) or not np.isfinite(actions).all() or not 0 <= step < 15:
        raise ValueError('Invalid action horizon or display step')
    canvas=Image.new('RGB',(640,480),(8,17,25)); draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype(FONT,18)
    lo,hi=float(actions[:,:7].min()),float(actions[:,:7].max())
    pad=max((hi-lo)*.1,.05);lo-=pad;hi+=pad
    for k in range(5):
        y=30+k*86
        draw.line((65,y,610,y),fill=(40,54,67))
        draw.text((2,y-10),f'{hi-(hi-lo)*k/4:.2f}',font=font,fill=(170,180,190))
    for j,color in enumerate(COLORS):
        points=[(65+k/49*545,30+(hi-float(actions[k,j]))/(hi-lo)*344) for k in range(50)]
        draw.line(points,fill=color,width=2)
        draw.text((20+j*88,440),f'J{j+1}',font=font,fill=color)
    x=65+step/49*545
    draw.line((x,25,x,380),fill='white',width=2)
    draw.text((65,395),f'action[{step}]   /   horizon = 50 steps @ 30 Hz',font=font,fill='white')
    return np.asarray(canvas)


def opening_frames(eid, task, candidates, selected, first, montage, reference, tiles):
    font=ImageFont.truetype(FONT,26);small=ImageFont.truetype(FONT,21)
    ids=json.loads(selected['raw_answer'])
    frames=[]
    for stage,title in enumerate(STAGES):
        canvas=Image.new('RGB',(1920,1080),(8,17,25));draw=ImageDraw.Draw(canvas)
        draw.text((28,14),f'QSpi  |  Episode {eid}  |  视觉选择与策略推理',font=font,fill=(100,220,235))
        for j,name in enumerate(STAGES):
            x=20+j*475
            draw.rounded_rectangle((x,62,x+460,108),radius=10,
                                   fill=(25,98,110) if j==stage else (24,36,49))
            draw.text((x+15,72),f'0{j+1}  {name}',font=small,fill='white')
        draw.text((28,122),task,font=small,fill='white')
        scene=Image.fromarray(first); ink=ImageDraw.Draw(scene)
        if stage in (1,2):
            for c in candidates['candidates']:
                target=stage==2 and c['id']==ids['object_id']
                plate=stage==2 and c['id']==ids['destination_id']
                color=COLORS[0] if target else COLORS[1] if plate else (165,175,185)
                box=c['box'];ink.rectangle(box,outline=color,width=4 if target or plate else 2)
                ink.text((box[0],max(0,box[1]-24)),f"ID {c['id']} / {c['prompt']}",font=small,fill=color)
        fit(canvas,tiles[1] if stage==3 else np.asarray(scene),(20,165,1270,870))
        if stage==0:
            fit(canvas,reference,(1410,230,360,330))
            text=['目标参考图','任务目标：small red apple','放置位置：black plate',
                  '场景图 + 候选图 + 参考图 → Qwen']
            y=620
        elif stage in (1,2):
            fit(canvas,montage,(1320,200,570,250))
            if stage==1:
                text=['SAM3 查询：apple / black plate',f"候选数量：{len(candidates['candidates'])}",
                      'ID 对应左侧场景框和右侧候选图','候选裁剪为实际 Qwen 输入，保持相对大小',
                      '→ Qwen 联合比较候选与目标参考图']
            else:
                text=['Qwen3-VL-4B-Instruct + LoRA',f"small red apple → ID {ids['object_id']}",
                      f"black plate → ID {ids['destination_id']}",'Qwen 输出：',selected['raw_answer'],
                      f"选择阶段 {selected['selection_elapsed_s']:.3f} s（含模型切换）",
                      '→ 将目标 ID 交给 SAM3 持续跟踪']
            y=530
        else:
            fit(canvas,tiles[2],(1320,180,570,428))
            text=['头部：目标与黑盘保留原像素，背景 ×0.1','腕部：原始 RGB 与头部图像共同输入 π0.5',
                  'Qwen 开局选择完成；SAM3 持续跟踪','π0.5 预测 50 步 action，动作序列为 30 Hz',
                  '→ 持续展示分割、state 与预测 action']
            y=660
        for line in text:
            draw.text((1320,y),line,font=small,fill=(210,225,235));y+=48
        frames.append((title,canvas))
    return frames


def render(folder, output):
    folder,output=Path(folder),Path(output)
    report=json.loads((folder/'inference.json').read_text())
    if not report['complete']:
        raise ValueError('Incomplete inference capture')
    eid=report['episode']; frontend=Path(report['frontend'])
    snapshots=[json.loads(p.read_text()) for p in sorted(frontend.glob('[0-9]*.json'))]
    candidates=next(r for r in snapshots if r['status']=='candidates')
    selected=next(r for r in snapshots if r['status']=='selected')
    tracks={r['capture']['source_frame_index']:r for r in snapshots if r['status']=='tracking'}
    observations={r['source_frame']:r for r in report['rows']}
    if tracks.keys()!=observations.keys():
        raise ValueError('Policy/segmentation frame alignment mismatch')
    contract=json.loads((DATA/'validation/meta/qspi_contract.json').read_text())
    mapping=next(m for m in contract['source_mapping'] if m['source_episode_index']==eid)
    states=np.asarray(pq.read_table(DATA/'validation/data/chunk-000'/f"episode_{mapping['episode_index']:06d}.parquet",
                                   columns=['observation.state']).to_pydict()['observation.state'])
    if states.shape!=(mapping['length'],8) or sorted(observations)!=list(range(0,len(states),15)):
        raise ValueError('Missing inference observations')
    summary=json.loads((frontend/'recording_summary.json').read_text())
    if not summary['complete']:
        raise ValueError('Frontend recording is incomplete')
    ids=json.loads(selected['raw_answer'])
    step=report['metadata']['r1arm_contract']['checkpoint_step']
    font=ImageFont.truetype(FONT,26);small=ImageFont.truetype(FONT,21)
    with np.load(frontend/candidates['arrays'],allow_pickle=False) as archive:
        first=archive['raw'].copy(); montage=archive['selector_montage'].copy();reference=archive['selector_reference'].copy()
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise FileExistsError(output)
    writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),30,(1920,1080))
    if not writer.isOpened():raise OSError(output)
    frame_count=0
    try:
        for _,canvas in opening_frames(eid,contract['config']['task'],candidates,selected,
                                      first,montage,reference,infer_tiles(frontend,tracks[0])):
            bgr=cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR)
            for _ in range(60):writer.write(bgr);frame_count+=1
        tiles=actions=None
        for i,(head,wrist) in enumerate(camera_frames(Path(report['source_mcap']))):
            source=(i//15)*15;k=i-source
            if k==0:
                tiles=infer_tiles(frontend,tracks[source])
                with np.load(folder/f'{source:06d}.npz',allow_pickle=False) as archive:
                    actions=archive['actions'].copy()
                    if not np.allclose(archive['state'],states[source],rtol=0,atol=1e-6):
                        raise ValueError('State/inference alignment mismatch')
            canvas=Image.new('RGB',(1920,1080),(8,17,25));draw=ImageDraw.Draw(canvas)
            draw.text((22,10),f'QSpi  |  Episode {eid}  |  SAM3 → π0.5  |  checkpoint {step}',font=font,fill=(100,220,235))
            timing=observations[source]
            pi_ms=timing.get('model_infer_ms')
            pi_text=f'{pi_ms:.1f} ms' if pi_ms is not None else 'n/a'
            draw.text((22,50),f"Frame {i+1}/{len(states)}  ·  Obs #{source//15+1} @ frame {source}  ·  t={i/30:.2f}s  ·  SAM {tracks[source]['elapsed_s']*1000:.1f} ms  ·  π0.5 {pi_text}  ·  请求 {timing['request_seconds']*1000:.1f} ms",font=small,fill='white')
            panels=[(head[:,:,::-1],'头部相机'),(wrist[:,:,::-1],'腕部相机 · 原图'),
                    (tiles[1],'π0.5 视觉输入 · 背景 ×0.1'),(tiles[2],'SAM3 · 分割叠加与标签'),
                    (tiles[3],'目标 / 黑盘 · 独立 mask'),(action_plot(actions,k),'π0.5 · 预测 action horizon')]
            for cell,(image,title) in enumerate(panels):
                x,y=(cell%3)*640,(cell//3)*410+95
                draw.text((x+25,y),title,font=small,fill=(100,220,235))
                fit(canvas,image,(x+70,y+32,500,375))
            draw.line((20,925,1900,925),fill=(55,75,90))
            for j,label in enumerate(['J1','J2','J3','J4','J5','J6','J7','Gripper']):
                draw.text((250+j*203,937),label,font=small,fill=(180,190,200))
            for y,label,values,color in [(970,'state',states[i],'white'),(1005,f'action[{k}]',actions[k],(40,220,255)),
                                          (1040,'action − state',actions[k]-states[i],(240,210,140))]:
                draw.text((22,y),label,font=small,fill=color)
                for j,value in enumerate(values):
                    draw.text((230+j*203,y),f'{value:+.4f}',font=small,fill=color)
            writer.write(cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR));frame_count+=1
        if frame_count!=len(states)+240:
            raise ValueError('Video frame coverage mismatch')
    finally:
        writer.release()
    output.with_suffix('.json').write_text(json.dumps(dict(episode=eid,frames=frame_count,fps=30,
        inference_capture=str(folder.resolve()),source_frames=len(states),inference_samples=len(observations),
        checkpoint_step=step,selection=ids,panels=6,scope=report['scope'],
        chapters=[dict(title=title,start_seconds=i*2) for i,title in enumerate(STAGES)],
        tracking_start_seconds=8,
        notes='Frames are indexed by source camera sequence. Actual inference timings are measured per observation. Actions are model predictions; camera motion is not generated by these predictions. State is the source-frame measured model-space state; action[k] is step k of the latest 50-step horizon.'),indent=2))
    return frame_count


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',nargs='+',type=int,default=[99,100,114,125,160])
    a=p.parse_args()
    for eid in a.episodes:
        print(eid,render(a.inference/f'episode_{eid:03d}',a.output/f'episode_{eid:03d}.mp4'),flush=True)
