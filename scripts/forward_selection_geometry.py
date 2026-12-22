"""Causal joint-selection probe, sharing production prompt, inputs and answer checks."""
import json
from pathlib import Path
from PIL import Image
import numpy as np
from qspi.frontend import ROOT, load_config, load_qwen, qwen_plan
from qspi.prepare import write

r=ROOT/'outputs/mainline_20261214'
out=r/'forward_selection_geometry'
out.mkdir(exist_ok=False)
config=load_config()
loaded=load_qwen(ROOT/'models'/config['qwen_model'],'cuda:1')
selection=json.loads((r/'selection.json').read_text())
report=[]
for eid in selection['splits']['validation']:
    label_path=next((r/'terminal_teacher').glob(f'shard_*/{eid}_candidates.json'))
    label=json.loads(label_path.read_text())
    image=np.asarray(Image.open(label_path.with_name(f'{eid}_first.png')).convert('RGB'))
    candidates=[dict(id=c['id'],box=c['box'],prompt=c['prompts'][0]) for c in label['candidates']]
    row=dict(episode=eid,teacher_target_id=label['target_id'],teacher_destination_id=label['destination_id'])
    try:
        plan,answer=qwen_plan(image,ROOT/'models'/config['qwen_model'],'cuda:1',config['task'],candidates,loaded)
        parsed=json.loads(answer.strip().split('```json')[-1].split('```')[0].strip())
        row.update(answer=answer,plan=plan,object_agrees_teacher=parsed['object_id']==label['target_id'],destination_agrees_teacher=parsed['destination_id']==label['destination_id'])
    except Exception as exc:
        row.update(error=str(exc),object_agrees_teacher=False,destination_agrees_teacher=False)
    report.append(row);write(out/'report.json',report);print(json.dumps(row),flush=True)
assert len(report)==10
write(out/'summary.json',dict(episodes=10,object_matches=sum(x['object_agrees_teacher'] for x in report),destination_matches=sum(x['destination_agrees_teacher'] for x in report),joint_matches=sum(x['object_agrees_teacher'] and x['destination_agrees_teacher'] for x in report),weights_trained=False))
