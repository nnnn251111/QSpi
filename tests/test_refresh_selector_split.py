import json
from pathlib import Path

from scripts import refresh_selector_split as refresh


def test_failed_train_replaced_only_by_complete_reserve(tmp_path, monkeypatch):
    monkeypatch.setattr(refresh, 'RUN', tmp_path)
    (tmp_path/'terminal_teacher_apple/shard_0').mkdir(parents=True)
    (tmp_path/'terminal_teacher_apple/shard_1').mkdir()
    (tmp_path/'terminal_teacher_reserve_apple/shard_0').mkdir(parents=True)
    (tmp_path/'terminal_teacher_reserve_apple/shard_1').mkdir()
    selection={'splits':{'train':[1],'validation':[3],'reserve':[2],'exclude':[]},'rows':[
        {'episode_index':1,'split':'train'},{'episode_index':2,'split':'reserve'},
        {'episode_index':3,'split':'validation'}]}
    (tmp_path/'selection.json').write_text(json.dumps(selection))
    (tmp_path/'terminal_teacher_apple/shard_0/report.json').write_text(json.dumps([
        {'episode':1,'status':'failed'}]))
    (tmp_path/'terminal_teacher_apple/shard_1/report.json').write_text('[]')
    (tmp_path/'terminal_teacher_reserve_apple/shard_0/report.json').write_text(json.dumps([
        {'episode':2,'status':'anchored','track_complete':True}]))
    (tmp_path/'terminal_teacher_reserve_apple/shard_1/report.json').write_text('[]')
    for root,eid in ((tmp_path/'terminal_teacher_apple/shard_0',1),
                     (tmp_path/'terminal_teacher_reserve_apple/shard_0',2)):
        (root/f'{eid}_first.png').write_bytes(b'frame')
        (root/f'{eid}_candidates.json').write_text(json.dumps({'target_id':4,'destination_id':7,
            'candidates':[{'id':4,'score':.9,'prompts':['apple']},
                          {'id':7,'score':.9,'prompts':['black plate']}]}))
    refresh.main()
    result=json.loads((tmp_path/'selection.json').read_text())
    assert result['splits']['train']==[2] and result['splits']['reserve']==[1]
    assert (tmp_path/'selection_before_apple_teacher_replacements.json').is_file()
    assert json.loads((tmp_path/'apple_teacher_replacement_manifest.json').read_text())['replacements']==[
        {'failed_training_episode':1,'complete_reserve_episode':2}]
