"""Render synchronized QSpi diagnostics after deployment; never runs on the control loop."""
import argparse
import bisect
import json
import textwrap
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from qspi.frontend import ROOT


def read_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def available_at(row):
    return row.get('completed_monotonic', row.get('request_monotonic', float('inf')))


def latest(rows, stamps, at):
    index = bisect.bisect_right(stamps, at)-1
    return rows[index] if index >= 0 else None


def infer_tiles(folder, row):
    blank = np.zeros((480,640,3), np.uint8)
    if row is None:
        return [blank]*4
    name = row['arrays']
    if Path(name).name != name:
        raise ValueError('Invalid inference artifact path')
    with np.load(folder/name, allow_pickle=False) as archive:
        raw = archive['raw']
        if 'policy' not in archive:
            overlay = raw.copy()
            for candidate in row.get('candidates', []):
                x0,y0,x1,y1 = map(int,candidate['box'])
                cv2.rectangle(overlay,(x0,y0),(x1,y1),(165,173,185),2)
                cv2.putText(overlay,f"ID {candidate['id']} / {candidate['prompt']}",
                            (x0,max(20,y0-8)),cv2.FONT_HERSHEY_SIMPLEX,.5,(165,173,185),2)
            return [raw, blank, overlay if row.get('candidates') else blank, blank]
        enhanced = archive['policy']
        overlay, masks = raw.copy(), np.zeros_like(raw)
        for key, color, label in (('object', (40,220,255), 'small red apple'),
                                  ('destination', (220,120,255), 'black plate')):
            mask = archive[key].astype(bool)
            masks[mask] = color
            overlay[mask] = (overlay[mask]*.55 + np.array(color)*.45).astype(np.uint8)
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, color, 2)
            if mask.any():
                ys,xs = np.where(mask)
                x,y = int(xs.min()), max(20,int(ys.min())-8)
                oid = row.get('objects',{}).get(key,{}).get('id','?')
                cv2.putText(overlay,f'{label} ID{oid}',(x,y),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
        return [raw, enhanced, overlay, masks]


def opening_slides(folder, snapshots, font):
    """Editorial recap from recorded evidence; separate from the wall-clock replay."""
    candidate = next((r for r in snapshots if r.get('status') == 'candidates'), None)
    selected = next((r for r in snapshots if r.get('status') == 'selected'), None)
    tracking = next((r for r in snapshots if r.get('status') == 'tracking'), None)
    source = candidate or selected or tracking or snapshots[0]
    raw = infer_tiles(folder, source)[0]
    answer = (selected or tracking or {}).get('raw_answer', '')
    try:
        ids = json.loads(answer)
    except (ValueError, TypeError):
        ids = {}
    if not isinstance(ids, dict):
        ids = {}
    montage = reference = None
    if candidate:
        with np.load(folder/candidate['arrays'], allow_pickle=False) as archive:
            montage = archive.get('selector_montage')
            reference = archive.get('selector_reference')

    def image_at(canvas, image, box):
        picture = Image.fromarray(image)
        scale = min(box[2]/picture.width,box[3]/picture.height)
        picture = picture.resize((max(1,round(picture.width*scale)),max(1,round(picture.height*scale))))
        canvas.paste(picture, (box[0]+(box[2]-picture.width)//2, box[1]+(box[3]-picture.height)//2))

    slides = []
    stages = ['任务与现场', 'SAM3 候选', 'Qwen 选择', '交给 π0.5']
    for stage, title in enumerate(stages):
        canvas = Image.new('RGB', (1440, 900), (8, 17, 25)); draw = ImageDraw.Draw(canvas)
        draw.text((24,16), 'QSpi / 初始化回顾 · 非实时回放', font=font, fill=(240,210,140))
        for i, name in enumerate(stages):
            x = 24+i*350
            draw.rounded_rectangle((x,55,x+330,98), radius=9,
                                   fill=(25,98,110) if i == stage else (24,36,49))
            draw.text((x+12,65), f'0{i+1}  {name}', font=font, fill='white')
        draw.text((24,112), source.get('task', 'Task not recorded'), font=font, fill='white')
        scene = Image.fromarray(raw.copy()); ink = ImageDraw.Draw(scene)
        if stage in (1,2):
            for c in (candidate or {}).get('candidates', []):
                chosen = stage == 2 and c['id'] in (ids.get('object_id'), ids.get('destination_id'))
                color = (40,220,255) if chosen else (165,173,185)
                if chosen and c['id'] == ids.get('destination_id'):
                    color = (220,120,255)
                x0,y0,x1,y1 = c['box']
                ink.rectangle((x0,y0,x1,y1), outline=color, width=4 if chosen else 2)
                ink.text((x0,max(0,y0-24)), f"ID {c['id']} / {c['prompt']}", font=font, fill=color)
        if stage == 3 and tracking:
            tiles = infer_tiles(folder,tracking)
            image_at(canvas,tiles[1],(20,175,880,660))
            image_at(canvas,tiles[2],(920,175,500,375))
            notes = ['头部：目标与黑盘保留原像素，背景 ×0.1',
                     '腕部：原始 RGB → π0.5（见后续同步录像）',
                     '动作序列 30 Hz / 视觉输入约 2 Hz',
                     'Qwen 开局选择完成；SAM3 持续跟踪']
        else:
            image_at(canvas,np.asarray(scene),(20,175,880,660))
            if stage in (1,2) and montage is not None:
                image_at(canvas,montage,(920,175,500,220))
            elif reference is not None:
                image_at(canvas,reference,(920,175,500,220))
            if stage == 0:
                notes = ['任务目标：small red apple', '放置位置：black plate',
                         '右侧：实际 Qwen 参考图' if reference is not None else '旧录制未保存 Qwen 参考图']
            elif stage == 1:
                notes = ['查询：apple / black plate', '候选编号对应左侧框与右侧裁剪',
                         '裁剪来自实际 Qwen 输入，保持相对大小'] if candidate else ['旧录制未保存候选，无法还原此阶段']
            else:
                notes = [f"模型：{(selected or candidate or {}).get('qwen_model','未记录')}",
                         f"目标 ID：{ids.get('object_id','未记录')}",
                         f"黑盘 ID：{ids.get('destination_id','未记录')}",
                         '实际输出：'+answer]
                if selected:
                    notes.append(f"选择阶段耗时：{selected['selection_elapsed_s']:.2f} s（含模型切换）")
                if not candidate:
                    notes.append('候选未记录：仅展示已保存的最终 ID')
        y = 565 if stage == 3 else 425
        for note in notes:
            for line in textwrap.wrap(note, width=40):
                draw.text((925,y),line,font=font,fill=(180,220,235)); y += 29
        draw.text((24,864),'展示真实输入与结构化选择；无补写思维链、概率或机器人成功判定。',font=font,fill=(150,160,175))
        slides.append((title,canvas))
    return slides


def render(run, frontend, output, intro_seconds=3):
    if not np.isfinite(intro_seconds) or not 0 <= intro_seconds <= 30:
        raise ValueError('Intro seconds per chapter must be between 0 and 30')
    run, frontend, output = Path(run), Path(frontend), Path(output)
    rows = read_rows(run/'qspi/camera_frames.jsonl')
    if not rows:
        raise ValueError('No camera frames; inspect sampling_summary.json')
    snapshots = sorted([json.loads(p.read_text()) for p in frontend.glob('[0-9]*.json')], key=available_at)
    snapshot_times = [available_at(r) for r in snapshots]
    actions = sorted(read_rows(run/'policy_steps.jsonl'), key=lambda r:r['monotonic_time'])
    action_times = [r['monotonic_time'] for r in actions]
    events = sorted(read_rows(run/'events.jsonl'), key=lambda r:r['monotonic_time'])
    controls = [r for r in events if r.get('event') == 'qspi_control']
    control_times = [r['monotonic_time'] for r in controls]
    fps = json.loads((run/'qspi/recording.json').read_text())['fps']
    times = [r['monotonic_time'] for r in rows]
    if any(b < a for a,b in zip(times,times[1:])):
        raise ValueError('Camera timestamps out of order')
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    partial = output.with_name(output.stem+'.partial'+output.suffix)
    if partial.exists():
        raise FileExistsError(partial)
    cv2.setNumThreads(1)
    capture = cv2.VideoCapture(str(run/'qspi/cameras.mp4'))
    writer = cv2.VideoWriter(str(partial), cv2.VideoWriter_fourcc(*'mp4v'), fps, (1440,900))
    if not capture.isOpened() or not writer.isOpened():
        capture.release(); writer.release()
        raise OSError('Cannot open diagnostic video input/output')
    font_file = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    font = ImageFont.truetype(str(font_file),18) if font_file.exists() else ImageFont.load_default()
    labels = ['头部相机 · 实时采样', '腕部相机 · 原图', '推理源帧 · 历史快照',
              '实际策略输入 · 约 2 Hz 更新', 'SAM3 · 同源帧候选 / 轮廓', '目标 / 黑盘 · 独立 mask']
    index, decoded = -1, None
    prior_snapshot, tiles = object(), None
    count = int(np.ceil((times[-1]-times[0])*fps))+1
    print(f'[QSpi video] Encoding {count} replay frames plus recap; wait for completion. Temporary: {partial}',flush=True)
    intro_count = 0
    chapters = []
    try:
        if snapshots and intro_seconds:
            for title, slide in opening_slides(frontend,snapshots,font):
                chapters.append(dict(title=title,start_seconds=intro_count/fps))
                frame = cv2.cvtColor(np.asarray(slide),cv2.COLOR_RGB2BGR)
                for _ in range(round(intro_seconds*fps)):
                    writer.write(frame); intro_count += 1
        for frame_number in range(count):
            at = times[0]+frame_number/fps
            wanted = max(0,bisect.bisect_right(times,at)-1)
            while index < wanted:
                ok, decoded = capture.read(); index += 1
                if not ok:
                    raise ValueError(f'Camera video truncated at frame {index}')
            rgb = cv2.cvtColor(decoded,cv2.COLOR_BGR2RGB)
            snapshot = latest(snapshots,snapshot_times,at)
            if snapshot is not prior_snapshot:
                tiles = infer_tiles(frontend,snapshot)
                prior_snapshot = snapshot
            images = [rgb[:,:640],rgb[:,640:]] + tiles
            canvas = Image.new('RGB',(1440,900),(8,17,25)); draw = ImageDraw.Draw(canvas)
            for cell,(image,label) in enumerate(zip(images,labels,strict=True)):
                x,y = cell%3*480,cell//3*396
                canvas.paste(Image.fromarray(image).resize((472,354)),(x+4,y+36))
                draw.text((x+10,y+7),label,font=font,fill=(100,220,235))
            camera = rows[wanted]
            status = snapshot.get('status','waiting') if snapshot else 'waiting'
            source = (snapshot or {}).get('capture',{}).get('head_timestamp')
            age = f'{at-source:.3f}s' if source is not None else 'n/a'
            control = latest(controls,control_times,at)
            state = control.get('control','unknown') if control else '等待 / home'
            draw.text((12,795),f"t={at-times[0]:.2f}s  control={state}  SAM={status}  推理帧龄={age}  相机帧龄={at-camera['head_timestamp']:.3f}s  偏差={camera['camera_skew_seconds']:.3f}s",font=font,fill='white')
            pending = '候选已记录，Qwen 正在开局选择' if status == 'candidates' else '等待 Qwen 开局判断'
            answer = (snapshot or {}).get('raw_answer',(snapshot or {}).get('error',pending))
            draw.text((12,823),'Qwen · 小红苹果 → 黑盘: '+str(answer).replace('\n',' ')[:130],font=font,fill=(180,160,255))
            action = latest(actions,action_times,at)
            target = np.round(action['target'],4).tolist() if action else '尚未输出策略动作'
            stamp = f" @{action['monotonic_time']-times[0]:.2f}s" if action else ''
            draw.text((12,851),'最近策略目标'+stamp+': '+str(target),font=font,fill=(240,210,140))
            writer.write(cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR))
            if (frame_number+1) % 300 == 0:
                print(f'[QSpi video] {frame_number+1}/{count} replay frames',flush=True)
    finally:
        capture.release(); writer.release()
    summaries = {}
    for name,path in [('camera',run/'qspi/recording_summary.json'),('sampling',run/'qspi/sampling_summary.json'),
                      ('inference',frontend/'recording_summary.json'),('robot',run/'summary.json')]:
        summaries[name] = json.loads(path.read_text()) if path.exists() else {'status':'missing; run may not be finished'}
    report = dict(video=str(output),frames=count+intro_count,fps=fps,duration_seconds=(count+intro_count)/fps,
        chapters=chapters, synchronized_replay_start_seconds=intro_count/fps,
        initialization_evidence=dict(candidates=any(r.get('status')=='candidates' for r in snapshots),
                                     selected=any(r.get('status')=='selected' for r in snapshots)),
        camera_samples=len(rows),inference_snapshots=len(snapshots),recording=summaries,
        recording_complete=bool(summaries['camera'].get('complete') and summaries['inference'].get('complete')
                                and summaries['sampling'].get('frames',0)>0 and not summaries['sampling'].get('errors')
                                and 'records_written' in summaries['robot']
                                and not any(summaries['robot'].get('records_dropped',{}).values())
                                and not summaries['robot'].get('writer_errors')),
        note='Live camera tiles and historical inference tiles are deliberately separate; only past completed results are shown. Output is resampled to wall-clock time at 30 FPS, holding the latest recorded camera frame across sampling gaps. Camera video is lossy display recording; NPZ policy pixels/masks are lossless.')
    partial.replace(output)
    output.with_suffix('.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True,help='Robot run folder containing qspi/cameras.mp4')
    p.add_argument('--frontend',type=Path,help='Defaults to outputs/live_mainline/recordings/<run ID>')
    p.add_argument('--output',type=Path)
    p.add_argument('--intro-seconds',type=float,default=3,help='Editorial recap seconds per chapter; 0 for synchronized replay only')
    a=p.parse_args()
    render(a.run,a.frontend or ROOT/'outputs/live_mainline/recordings'/a.run.name,
           a.output or a.run/'qspi_deployment.mp4', a.intro_seconds)


if __name__=='__main__':
    main()
