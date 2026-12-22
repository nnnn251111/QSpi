"""Render saved selector/tracker evidence and recorded robot demonstrations."""
import argparse
import base64
import io
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from mcap.reader import make_reader
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'outputs/mainline_20261214/dataset_frozen_sam3_qwen4b_v1'
MCAPS = Path(os.environ.get('QSPI_MCAP_DIR',str(ROOT/'data/raw')))
EVAL = ROOT/'outputs/mainline_20261214/eval_local_95000_all308.json'
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'


def camera_frames(path):
    with path.open('rb') as stream:
        for _, _, message in make_reader(stream).iter_messages(topics=['/whole_body/frame']):
            row = json.loads(message.data)
            images = []
            for name in ('color_0_head_left', 'color_3_wrist_right'):
                encoded = base64.b64decode(row['colors'][name]['data'], validate=True)
                images.append(cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR))
            if any(im is None or im.shape != (480,640,3) for im in images):
                raise ValueError(f'Invalid camera frame in {path}')
            yield images


def render(eid, output):
    contract = json.loads((DATA/'validation/meta/qspi_contract.json').read_text())
    mapping = next(m for m in contract['source_mapping'] if m['source_episode_index'] == eid)
    index = mapping['episode_index']
    episode = DATA/'episodes'/f'{eid:06d}'
    plan = json.loads((DATA/'plans_joint_candidates_v2'/f'{eid:06d}.json').read_text())
    answer = json.loads(plan['raw_answer'])
    teacher_path = next((ROOT/'outputs/mainline_20261214/terminal_teacher').glob(f'shard_*/{eid}_candidates.json'))
    teacher = json.loads(teacher_path.read_text())
    for name, key in (('object','target_id'),('destination','destination_id')):
        a = np.asarray(plan['plan'][name+'_box'])*[.64,.48,.64,.48]
        b = np.asarray(next(c['box'] for c in teacher['candidates'] if c['id'] == teacher[key]))
        overlap = np.prod(np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0))
        union = np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-overlap
        if not union or overlap/union < .5:
            raise ValueError(f'Episode {eid}: independent detection differs from Qwen {name}')
    quality = json.loads((episode/'quality.json').read_text())['updates']
    evaluation = json.loads(EVAL.read_text())
    metrics = {x['frame']: x for x in evaluation['rows'] if x['episode'] == index}
    with np.load(episode/'masks.npz', allow_pickle=False) as data:
        indices = data['source_frame_indices'].copy()
        packed = data['packed'].copy()
        shape = tuple(data['shape'])
    if shape != (2,480,640) or len(indices) != len(quality) or list(indices) != list(range(0,mapping['length'],15)):
        raise ValueError(f'Episode {eid}: mask/trajectory mismatch')
    policy_path = DATA/'validation/videos/chunk-000/observation.images.head_left'/f'episode_{index:06d}.mp4'
    policy_video = cv2.VideoCapture(str(policy_path))
    if not policy_video.isOpened():
        raise OSError(policy_path)
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    writer = cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),30,(1440,900))
    if not writer.isOpened():
        raise OSError(output)
    font = ImageFont.truetype(FONT,20)
    small = ImageFont.truetype(FONT,17)
    first = None
    count = 0
    held_overlay = held_policy = None
    mcappath = MCAPS/Path(mapping['source_mcap']).name
    try:
        for i,(head,wrist) in enumerate(camera_frames(mcappath)):
            ok, policy_frame = policy_video.read()
            if not ok:
                raise ValueError('Policy video is shorter than camera recording')
            if first is None:
                first = head.copy()
                intro = Image.new('RGB',(1440,900),(8,17,25)); draw = ImageDraw.Draw(intro)
                draw.text((25,18),f'QSpi  |  Episode {eid}  |  目标选择',font=font,fill=(100,220,235))
                draw.text((25,55),contract['config']['task'],font=font,fill='white')
                scene = cv2.cvtColor(first,cv2.COLOR_BGR2RGB)
                for candidate in teacher['candidates']:
                    x0,y0,x1,y1 = map(int,candidate['box'])
                    cv2.rectangle(scene,(x0,y0),(x1,y1),(170,180,190),1)
                for name,color,key in [('object',(40,220,255),'object_id'),('destination',(220,120,255),'destination_id')]:
                    box = np.asarray(plan['plan'][name+'_box'])*[.64,.48,.64,.48]
                    x0,y0,x1,y1 = box.astype(int)
                    cv2.rectangle(scene,(x0,y0),(x1,y1),color,3)
                    cv2.putText(scene,f"ID {answer[key]}",(x0,max(20,y0-7)),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
                intro.paste(Image.fromarray(scene).resize((960,720)),(20,125))
                draw.text((1010,165),'SAM3 → Qwen3-VL-4B',font=font,fill='white')
                draw.text((1010,215),f"苹果 ID: {answer['object_id']}",font=font,fill=(40,220,255))
                draw.text((1010,255),f"黑盘 ID: {answer['destination_id']}",font=font,fill=(220,120,255))
                draw.text((1010,320),'灰框：另一次 SAM 候选检测',font=small,fill=(180,190,200))
                draw.text((1010,345),'彩框：记录的 Qwen 选择',font=small,fill=(180,190,200))
                draw.text((1010,390),'Qwen 原始输出：',font=small,fill=(180,190,200))
                draw.text((1010,420),plan['raw_answer'],font=small,fill='white')
                draw.text((20,865),'示范轨迹  ·  已记录的 Qwen / SAM3 结果  ·  π0.5 验证误差',font=small,fill=(180,190,200))
                frame=cv2.cvtColor(np.asarray(intro),cv2.COLOR_RGB2BGR)
                for _ in range(75): writer.write(frame)
            if i % 15 == 0:
                k = i//15
                bits = np.unpackbits(packed[k],count=2*480*640).reshape(shape).astype(bool)
                held_overlay=head.copy()
                for mask,color in zip(bits,[(255,220,40),(255,120,220)],strict=True):
                    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(held_overlay,contours,-1,color,2)
                held_policy=policy_frame.copy()
            canvas=Image.new('RGB',(1440,900),(8,17,25));draw=ImageDraw.Draw(canvas)
            draw.text((20,12),f'QSpi  |  Episode {eid}  |  SAM3 跟踪 → π0.5',font=font,fill=(100,220,235))
            draw.text((20,47),f"苹果 ID {answer['object_id']}   ·   黑盘 ID {answer['destination_id']}   ·   轨迹 {i/30:.2f}s",font=small,fill='white')
            panels=[(head,'头部相机 · 连续轨迹'),(wrist,'腕部相机 · 原始图像'),(held_overlay,'SAM3 · 源帧轮廓'),(held_policy,'π0.5 头部输入 · 背景 ×0.1')]
            for j,(img,label) in enumerate(panels):
                x,y=(j%2)*720,(j//2)*390+92
                draw.text((x+18,y),label,font=small,fill=(100,220,235))
                pic=Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)).resize((464,348))
                canvas.paste(pic,(x+130,y+30))
            metric=metrics.get((i//15)*15)
            error=f"关节 RMSE {math.sqrt(metric['joint_mse']):.4f} rad" if metric else '无该帧评估记录'
            draw.text((20,878),f'视觉观测每 15 帧更新  |  源帧间隔 {(i%15)/30:.2f}s  |  π0.5 checkpoint 95000  |  {error}',font=small,fill=(240,210,140))
            writer.write(cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR)); count+=1
        if count != mapping['length'] or policy_video.read()[0]:
            raise ValueError(f'Frame count mismatch: {count} != {mapping["length"]}')
    finally:
        writer.release();policy_video.release()
    report=dict(episode=eid,source_mcap=str(mcappath),source_frames=count,fps=30,
        selection=answer,reference_candidates=str(teacher_path),policy_checkpoint=evaluation['checkpoint'],evaluation_frames=len(metrics),
        observation_stride=15,source='recorded human demonstration; saved selector/tracker artifacts; separate offline policy evaluation',
        note='Gray candidate boxes are from a separate SAM detection. Policy validation errors do not control the demonstrated motion. Masks and processed frames are held until the next 15-frame update.')
    output.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return report


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episodes',nargs='+',type=int,default=[99,100,114,125,160])
    p.add_argument('--output',type=Path,default=ROOT/'outputs/showcase_20261221')
    args=p.parse_args()
    for eid in args.episodes:
        print(json.dumps(render(eid,args.output/f'episode_{eid:03d}.mp4'),ensure_ascii=False),flush=True)
