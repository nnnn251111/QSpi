"""Replace failed selector training episodes with complete terminal-anchored reserve tracks."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'outputs/mainline_20261214'

def reports(root):
    rows=[]
    for shard in (0,1):
        rows.extend(json.loads((root/f'shard_{shard}/report.json').read_text()))
    return {row['episode']:row for row in rows}

def candidates_for(root,eid):
    files=list(root.glob(f'shard_*/{eid}_candidates.json'))
    if len(files)!=1:return False
    label=json.loads(files[0].read_text())
    first=files[0].with_name(f'{eid}_first.png')
    ids={c['id'] for c in label['candidates'] if c['score']>=.5}
    return first.is_file() and label['target_id'] in ids and label['destination_id'] in ids and any(
        'apple' in c['prompts'] and c['score']>=.5 for c in label['candidates'])

def main():
    selected_path=RUN/'selection.json';selected=json.loads(selected_path.read_text())
    train=reports(RUN/'terminal_teacher_apple');reserve=reports(RUN/'terminal_teacher_reserve_apple')
    train_root=RUN/'terminal_teacher_apple';reserve_root=RUN/'terminal_teacher_reserve_apple'
    failed=[eid for eid in selected['splits']['train'] if train.get(eid,{}).get('status')!='anchored'
            or not candidates_for(train_root,eid)]
    eligible=[eid for eid in selected['splits']['reserve'] if reserve.get(eid,{}).get('status')=='anchored'
              and reserve[eid].get('track_complete') and candidates_for(reserve_root,eid)]
    if len(eligible)<len(failed):raise SystemExit(f'Need {len(failed)} complete reserve replacements; found {len(eligible)}. Selection unchanged.')
    if not failed:
        print(json.dumps({'replaced':[],'training_episodes':len(selected['splits']['train'])},indent=2));return
    backup=RUN/'selection_before_apple_teacher_replacements.json'
    if not backup.exists():backup.write_text(selected_path.read_text())
    replacements=list(zip(failed,eligible[:len(failed)]))
    train_ids=set(selected['splits']['train']);reserve_ids=set(selected['splits']['reserve'])
    for old,new in replacements:
        train_ids.remove(old);train_ids.add(new);reserve_ids.remove(new);reserve_ids.add(old)
        next(row for row in selected['rows'] if row['episode_index']==old)['split']='reserve'
        next(row for row in selected['rows'] if row['episode_index']==new)['split']='train'
    selected['splits']['train']=sorted(train_ids)
    selected['splits']['reserve']=sorted(reserve_ids)
    manifest={'replacements':[{'failed_training_episode':old,'complete_reserve_episode':new}
                              for old,new in replacements],
              'selection_backup':str(backup),'criterion':'anchored terminal target, target and plate among first-frame apple/plate candidates, complete forward track'}
    (RUN/'apple_teacher_replacement_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    tmp=selected_path.with_suffix('.json.tmp');tmp.write_text(json.dumps(selected,indent=2)+'\n');tmp.replace(selected_path)
    print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
