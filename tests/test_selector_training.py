"""Selector split isolation and checkpoint/acceptance rules."""
import json
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from selector_splits import HARD, check_disjoint, build_manifest
from selector_training import development_metrics, evaluation_report


def test_split_rejects_duplicate_group_leakage():
    selection={'rows':[{'episode_index':i,'duplicate_group':i,'content_sha256':str(i)} for i in range(3)]}
    splits={'train':[0],'development':[1],'test':[2]}
    check_disjoint(selection,splits)
    selection['rows'][2]['duplicate_group']=0
    with pytest.raises(ValueError,match='leakage'):
        check_disjoint(selection,splits)


def test_hard_correctness_beats_loss_and_easy_accuracy():
    rows=[dict(episode=e,target_correct=True,destination_correct=True) for e in HARD+list(range(10))]
    perfect=development_metrics(rows,10)['selection_score']
    rows[0]['target_correct']=False
    assert perfect>development_metrics(rows,0)['selection_score']
    rows[0]['target_correct']=True
    rows[-1]['destination_correct']=False
    assert perfect>development_metrics(rows,0)['selection_score']


def test_acceptance_rejects_one_wrong_destination(monkeypatch):
    import selector_training as training
    def fake_evaluate(model,processor,records,device):
        return [dict(episode=e,target_correct=True,destination_correct=e!=200) for e in records]
    monkeypatch.setattr(training,'evaluate',fake_evaluate)
    report=evaluation_report(None,None,HARD,[199,200],'cpu')
    assert report['summary']['acceptance']=={
        'total':7,'passed':False,
        'scope':'final selector test: target and destination IDs; excludes robot execution and mask quality'}
    assert report['summary']['reserve_test']['failed_episodes']==[200]


def test_manifest_keeps_hard_cases_and_excludes_missing_labels(tmp_path,monkeypatch):
    import selector_training
    train=list(range(70));dev=list(range(70,80));reserve=list(range(200,212))+[299]+HARD
    selection={'splits':{'train':train,'validation':dev,'reserve':reserve},
        'rows':[dict(episode_index=e,duplicate_group=e,content_sha256=str(e)) for e in train+dev+reserve]}
    (tmp_path/'selection.json').write_text(json.dumps(selection))
    shard=tmp_path/'terminal_teacher_reserve_apple/shard_0';shard.mkdir(parents=True)
    (shard/'report.json').write_text(json.dumps([{'episode':e,'status':'anchored'} for e in reserve]))
    def records(ids,roots):
        if ids==[299]:raise ValueError('missing label')
        return [dict(episode=e) for e in ids]
    monkeypatch.setattr(selector_training,'records_for',records)
    manifest=build_manifest(tmp_path)
    assert len(manifest['splits']['development'])==15
    assert len(manifest['splits']['test'])==12
    assert manifest['excluded_unlabeled']==[{'episode':299,'reason':'missing label'}]
    assert not set(HARD)&set(manifest['splits']['train'])


def test_launcher_runs_foreground_and_resumes_safely(tmp_path):
    import shutil
    import subprocess
    script=tmp_path/'scripts/run_selector_training.sh';script.parent.mkdir()
    shutil.copy(SCRIPTS/'run_selector_training.sh',script)
    py=tmp_path/'.venv-perception/bin/python';py.parent.mkdir(parents=True)
    py.write_text('#!/usr/bin/env python3\nimport json,sys\n'
        'if "audit" in sys.argv: print(json.dumps({"training_ready":True}))\n'
        'elif "-c" in sys.argv: exec(sys.argv[sys.argv.index("-c")+1])\n'
        'else: print(json.dumps(sys.argv[1:]))\n')
    py.chmod(0o755)
    run=tmp_path/'outputs/mainline_20261214';run.mkdir(parents=True)
    (run/'selector_training_benchmark.json').write_text('{}')
    baseline=run/'selector_qwen3vl4b_lora/adapter-best';baseline.mkdir(parents=True)
    (baseline/'adapter_model.safetensors').write_text('fixture')
    (tmp_path/'models/Qwen3-VL-4B-Instruct').mkdir(parents=True)
    result=subprocess.run(['bash',str(script),'train'],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    args=json.loads(result.stdout.splitlines()[-1])
    assert args[:2]==['-m','torch.distributed.run']
    assert args[args.index('--epochs')+1]=='100'
    assert args[args.index('--gradient-accumulation-steps')+1]=='1'
    assert '--resume-from-checkpoint' not in args
    checkpoint=run/'selector_qwen3vl4b_lora_hard_eval/checkpoint-18';checkpoint.mkdir()
    for name in ['trainer_state.json','optimizer.pt','scheduler.pt']:(checkpoint/name).write_text('fixture')
    resumed=subprocess.run(['bash',str(script),'train'],capture_output=True,text=True)
    args=json.loads(resumed.stdout.splitlines()[-1])
    assert args[args.index('--resume-from-checkpoint')+1]==str(checkpoint)
    (run/'selector_qwen3vl4b_lora_hard_eval/adapter-best').mkdir()
    assert subprocess.run(['bash',str(script),'train'],capture_output=True).returncode!=0
    assert 'tmux' not in script.read_text()


def test_epoch_evaluation_gathers_both_ranks_before_checkpoint_selection(tmp_path):
    import ast
    from types import SimpleNamespace
    source=ast.parse((SCRIPTS/'selector_training.py').read_text())
    definition=next(n for n in ast.walk(source) if isinstance(n,ast.ClassDef) and n.name=='SelectorTrainer')
    all_records=[dict(episode=e) for e in HARD+list(range(10))]
    seen=[]
    def fake_evaluate(model,processor,records,device):
        seen.extend(r['episode'] for r in records)
        return [dict(episode=r['episode'],target_correct=True,destination_correct=True) for r in records]
    def gather(output,rows):
        output[0]=rows
        output[1]=[dict(episode=r['episode'],target_correct=True,destination_correct=True) for r in all_records[1::2]]
    class BaseTrainer:
        def evaluation_loop(self,*args,**kwargs):
            return SimpleNamespace(metrics={'eval_loss':.5})
    namespace={'Trainer':BaseTrainer,'evaluate':fake_evaluate,'processor':None,'validation':all_records,
        'development_metrics':development_metrics,'Path':Path,'json':json,
        'torch':SimpleNamespace(distributed=SimpleNamespace(all_gather_object=gather))}
    exec(compile(ast.Module(body=[definition],type_ignores=[]),'<evaluation-loop>','exec'),namespace)
    trainer=namespace['SelectorTrainer']()
    trainer.args=SimpleNamespace(process_index=0,world_size=2,device='cpu',output_dir=str(tmp_path))
    trainer.accelerator=SimpleNamespace(unwrap_model=lambda model:model)
    trainer.model=None;trainer.state=SimpleNamespace(global_step=18)
    trainer.is_world_process_zero=lambda:True
    result=trainer.evaluation_loop()
    assert seen==[r['episode'] for r in all_records[::2]]
    assert result.metrics['eval_hard_joint_accuracy']==1
    assert result.metrics['eval_joint_accuracy']==1
    assert 'eval_selection_score' in result.metrics
    assert len(json.loads((tmp_path/'development-step-18.json').read_text())['rows'])==15


def test_validation_loss_stopping_ignores_train_loss_and_survives_history_resume():
    from selector_training import loss_stalled
    history=[{'eval_loss':1.0}]+[{'loss':0.1},{'eval_loss':.5}]
    history += [{'eval_loss':.50001}]*9
    assert not loss_stalled(history,10)
    history += [{'eval_loss':.50001}]
    assert loss_stalled(history,10)
    history += [{'eval_loss':.499}]
    assert not loss_stalled(history,10)
    with pytest.raises(ValueError,match='Non-finite'):
        loss_stalled([{'eval_loss':float('nan')}],10)


def test_final_report_keeps_development_and_test_separate(monkeypatch):
    import selector_training as training
    monkeypatch.setattr(training,'evaluate',lambda model,processor,records,device:[
        dict(episode=e,target_correct=True,destination_correct=True) for e in records])
    report=evaluation_report(None,None,HARD+list(range(10)),list(range(200,212)),'cpu')
    assert report['summary']['development_validation']['total']==15
    assert report['summary']['reserve_test']['total']==12
    assert report['summary']['acceptance']['total']==27
    assert report['summary']['acceptance']['passed'] is True


def test_resume_adapter_disables_bitsandbytes_before_peft_load(monkeypatch,tmp_path):
    import sys,types
    import selector_training as training
    calls=[]
    lora_model=types.SimpleNamespace(is_bnb_available=lambda:True,is_bnb_4bit_available=lambda:True)
    peft=types.ModuleType('peft');peft.__path__=[]
    peft.LoraConfig=object;peft.get_peft_model=lambda model,config:model
    class PeftModel:
        @staticmethod
        def from_pretrained(model,adapter,is_trainable):
            calls.append((lora_model.is_bnb_available(),lora_model.is_bnb_4bit_available(),is_trainable))
            return model
    peft.PeftModel=PeftModel
    tuners=types.ModuleType('peft.tuners');tuners.__path__=[]
    lora=types.ModuleType('peft.tuners.lora');lora.__path__=[]
    lora.model=lora_model
    transformers=types.ModuleType('transformers')
    class Processor:
        tokenizer=types.SimpleNamespace(padding_side=None)
        @classmethod
        def from_pretrained(cls,*args,**kwargs): return cls()
        def save_pretrained(self,*args): pass
    class Model:
        @classmethod
        def from_pretrained(cls,*args,**kwargs): return cls()
        def named_parameters(self): return []
        def gradient_checkpointing_enable(self,**kwargs): pass
        def enable_input_require_grads(self): pass
    transformers.AutoProcessor=Processor;transformers.AutoModelForImageTextToText=Model
    monkeypatch.setitem(sys.modules,'transformers',transformers)
    monkeypatch.setitem(sys.modules,'peft',peft)
    monkeypatch.setitem(sys.modules,'peft.tuners',tuners)
    monkeypatch.setitem(sys.modules,'peft.tuners.lora',lora)
    monkeypatch.setattr(training.torch,'bfloat16',training.torch.bfloat16)
    training.get_model_and_processor(tmp_path,train=True,adapter=tmp_path/'adapter')
    assert calls==[(False,False,True)]
