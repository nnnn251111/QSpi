"""Summarize teacher diagnostics without treating pseudo-labels as verified truth."""
import json,sys
from collections import Counter
from pathlib import Path
from PIL import Image,ImageDraw
root=Path(sys.argv[1]);rows=[]
for shard in (0,1):rows.extend(json.loads((root/f'shard_{shard}/report.json').read_text()))
assert rows and len({r['episode'] for r in rows})==len(rows)
rows.sort(key=lambda r:r['episode'])
summary={'episodes':len(rows),'splits':{},'failed':[],'partial':[],'verified_ground_truth':False,'ready_for_training':False}
for split in sorted({r['split'] for r in rows}):
    group=[r for r in rows if r['split']==split]
    summary['splits'][split]=dict(Counter(r['status'] for r in group))
for row in rows:
    if row['status']!='anchored':summary['failed'].append(row)
    elif row['nonempty_updates']!=row['updates']:summary['partial'].append(row)
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for page,start in enumerate(range(0,len(rows),20)):
    canvas=Image.new('RGB',(1600,1300),'white');draw=ImageDraw.Draw(canvas)
    for slot,row in enumerate(rows[start:start+20]):
        x,y=(slot%4)*400,(slot//4)*260;eid=row['episode']
        draw.text((x+4,y+2),f"{eid} {row['split']} {row['status']}",fill='black')
        matches=list(root.glob(f'shard_*/{eid}.jpg'))
        if matches:
            im=Image.open(matches[0]);first=im.crop((0,20,640,500)).resize((200,150));last=im.crop((2560,20,3200,500)).resize((200,150))
            canvas.paste(first,(x,y+20));canvas.paste(last,(x+200,y+20))
            cp=matches[0].with_name(f'{eid}_candidates.json');data=json.loads(cp.read_text())
            target=next(c for c in data['candidates'] if c['id']==data['target_id'])
            assert target['score']>=0 and len(target['box'])==4
            src=Image.open(matches[0].with_name(f'{eid}_first.png'));b=target['box'];crop=src.crop((b[0]-4,b[1]-4,b[2]+4,b[3]+4));crop.thumbnail((80,80));canvas.paste(crop,(x+150,y+175))
    canvas.save(root/f'review_{page}.jpg')
print(json.dumps(summary,indent=2))
