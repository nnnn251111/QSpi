import json
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from qspi.frontend import paint, fingerprint, load_config, rank_reacquisition, _appearance
from qspi.mainline_train import cadence_indices, validate_mask_archive
from qspi.selection import select


def test_exact_foreground_and_dark_background():
    rgb=np.arange(4*6*3,dtype=np.uint8).reshape(4,6,3)
    a=np.zeros((4,6),bool);b=a.copy();a[1:3,2:4]=True;b[0,0]=True
    result=paint(rgb,a,b,.1)
    np.testing.assert_array_equal(result[a|b],rgb[a|b])
    np.testing.assert_array_equal(result[~(a|b)],np.floor(rgb[~(a|b)].astype(np.float32)*.1).astype(np.uint8))
    with pytest.raises(ValueError):paint(rgb,a.astype(np.uint8),b)
    with pytest.raises(ValueError):paint(rgb,a,b,np.nan)


def test_cadence_restarts_at_episode_boundary():
    assert cadence_indices([17,31],15)==[0,15,17,32,47]
    with pytest.raises(ValueError):cadence_indices([0],15)


def test_training_hyperparameters_do_not_change_image_contract():
    recipe=load_config()
    changed=json.loads(json.dumps(recipe))
    changed['training']['steps']+=1
    changed['training']['batch_size']=8
    assert fingerprint(recipe)==fingerprint(changed)
    changed['background_scale']=.2
    assert fingerprint(recipe)!=fingerprint(changed)


def test_mask_archive_rejects_empty_masks_and_wrong_cadence():
    masks=np.ones((2,2,480,640),dtype=np.uint8)
    packed=np.packbits(masks.reshape(2,-1),axis=1)
    validate_mask_archive(packed,[2,480,640],np.array([0,15]),30,15)
    masks[1,0]=0
    with pytest.raises(ValueError,match='empty'):
        validate_mask_archive(np.packbits(masks.reshape(2,-1),axis=1),[2,480,640],np.array([0,15]),30,15)
    with pytest.raises(ValueError,match='cadence'):
        validate_mask_archive(packed,[2,480,640],np.array([0,14]),30,15)


def test_selection_keeps_duplicate_groups_out_of_validation():
    rows=[dict(episode_index=i,duplicate_group=i//2,numeric_issues=[],visual_review='keyframes_pass',tracking_rmse_rad=.01+i*.001) for i in range(12)]
    distance=np.abs(np.arange(12)[:,None]-np.arange(12)[None,:])
    result=select({'rows':rows},{'distance':distance},3,1)
    groups={s:{r['duplicate_group'] for r in rows if r['split']==s} for s in ('train','validation')}
    assert not groups['train']&groups['validation']
    assert len(result['splits']['train'])==3 and len(result['splits']['validation'])==1


def test_initialization_never_emits_stale_actions(monkeypatch):
    from qspi import mainline_serve as live
    recipe=load_config()
    class Policy:
        metadata={}
        calls=0
        def reset(self):pass
        def infer(self,obs,**kwargs):
            self.calls+=1
            assert obs['images']['head_left'][0,0,0]==7
            assert obs['images']['wrist_right'] is wrist
            np.testing.assert_array_equal(obs['images']['wrist_right'],original_wrist)
            return {'actions':np.zeros((50,8))}
    image=np.zeros((480,640,3),np.uint8)
    wrist=np.random.default_rng(42).integers(0,256,(480,640,3),dtype=np.uint8)
    original_wrist=wrist.copy()
    def request(url,rgb,index,reset):
        return np.full_like(rgb,7),fingerprint(recipe)
    monkeypatch.setattr(live,'frontend_request',request)
    base=Policy();policy=live.SegmentedPolicy(base,'http://127.0.0.1:8780',recipe)
    obs=dict(state=np.zeros(8),images=dict(head_left=image,wrist_right=wrist),prompt=recipe['task'])
    assert policy.infer(obs)=={'qspi_initialized':True}
    assert base.calls==0
    assert policy.infer(obs)['actions'].shape==(50,8)
    assert base.calls==1
    np.testing.assert_array_equal(obs['images']['head_left'],image)
    assert policy.infer(dict(obs,_qspi_reset=True))=={'qspi_initialized':True}
    assert base.calls==1
    monkeypatch.setattr(live,'frontend_request',lambda *a: (image,'different'))
    with pytest.raises(ValueError):policy.infer(obs)
    assert policy.index==0


def test_async_initialization_ack_does_not_accept_old_observation(monkeypatch):
    import importlib.util
    from concurrent.futures import Future
    from types import SimpleNamespace
    path=Path(__file__).resolve().parents[1]/'deploy_pi05/unitree_lerobot/unitree_lerobot/eval_robot/r1arm_pi05_player.py'
    spec=importlib.util.spec_from_file_location('qspi_player_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    policy=SimpleNamespace(args=SimpleNamespace(frequency=30,max_action_age=1),connection=SimpleNamespace(metadata={'qspi_contract':{ 'version':1 }}))
    player=module.AsyncPolicyPlayer(policy)
    future=Future();future.set_result({'qspi_initialized':True})
    player.pending=(0,0,0,{},future,False)
    assert player.select({}) is None
    assert player.origin is None and not player.actions
    player.close()


def test_streaming_keeps_backend_frame_history():
    from types import SimpleNamespace
    from qspi.frontend import Frontend
    class Tensor:
        def __init__(self,value):self.value=np.asarray(value)
        def cpu(self):return self
        def numpy(self):return self.value
        def tolist(self):return self.value.tolist()
    f=Frontend.__new__(Frontend)
    f.config=load_config();f.next_index=1;f.session_offset=0;f.plan={};f.raw_answer='{}'
    f.ids={'object':2,'destination':3};f.missing={'object':0,'destination':0}
    f.track_history={'object':[],'destination':[]}
    image=np.zeros((4,6,3),np.uint8)
    f.session=SimpleNamespace(processed_frames={0:image.copy()})
    def segment(rgb,index):
        assert index-1 in f.session.processed_frames
        f.session.processed_frames[index]=rgb.copy()
        return {'object_ids':Tensor([2,3]),'masks':Tensor(np.ones((2,4,6),dtype=bool)),
                'boxes':Tensor([[0,0,2,2],[2,2,4,4]]),'scores':Tensor([.9,.9]),
                'prompt_to_obj_ids':{'apple':[2],'black plate':[3]}}
    f.segment=segment
    f.process(image,1)
    f.process(image,2)
    assert f.next_index==3
    previous_segment=f.segment
    def empty_segment(rgb,index):
        result=previous_segment(rgb,index)
        result['masks'].value[0]=False
        return result
    f.segment=empty_segment
    with pytest.raises(ValueError,match='Empty object mask'):
        f.process(image,3)
    assert f.session is None


def test_reacquisition_uses_motion_and_appearance_and_rejects_ties():
    image=np.zeros((100,120,3),dtype=np.uint8)
    image[25:45,45:65]=[220,20,20]
    image[60:80,80:100]=[20,20,220]
    target=dict(id=7,prompt='apple',box=[45,25,65,45])
    distractor=dict(id=9,prompt='apple',box=[80,60,100,80])
    history=[dict(frame=0,box=[35,25,55,45],appearance=_appearance(image,[45,25,65,45]))]
    result=rank_reacquisition(image,[distractor,target],history,1)
    assert result[0]['id']==7
    assert rank_reacquisition(image,[target,dict(id=8,prompt='apple',box=target['box'])],history,1) is None


def test_inference_adapter_load_skips_unused_bitsandbytes(monkeypatch,tmp_path):
    import types
    calls=[]
    lora_model=types.SimpleNamespace(is_bnb_available=lambda:True,is_bnb_4bit_available=lambda:True)
    peft=types.ModuleType('peft');peft.__path__=[]
    class PeftModel:
        @staticmethod
        def from_pretrained(model,adapter_path,is_trainable):
            calls.append((lora_model.is_bnb_available(),lora_model.is_bnb_4bit_available(),is_trainable))
            return model
    peft.PeftModel=PeftModel
    tuners=types.ModuleType('peft.tuners');tuners.__path__=[]
    lora=types.ModuleType('peft.tuners.lora');lora.__path__=[];lora.model=lora_model
    transformers=types.ModuleType('transformers')
    class Processor:
        tokenizer=types.SimpleNamespace(padding_side=None)
        @classmethod
        def from_pretrained(cls,*args,**kwargs):return cls()
    class Model:
        @classmethod
        def from_pretrained(cls,*args,**kwargs):return cls()
        def to(self,device):return self
        def eval(self):return self
    transformers.AutoProcessor=Processor;transformers.AutoModelForImageTextToText=Model
    monkeypatch.setitem(sys.modules,'transformers',transformers)
    monkeypatch.setitem(sys.modules,'peft',peft)
    monkeypatch.setitem(sys.modules,'peft.tuners',tuners)
    monkeypatch.setitem(sys.modules,'peft.tuners.lora',lora)
    from qspi.frontend import load_qwen
    load_qwen(tmp_path,'cpu',tmp_path/'adapter')
    assert calls==[(False,False,False)]


def test_joint_selector_preserves_relative_scale_and_rejects_bad_ids():
    from qspi.frontend import selector_inputs, candidate_plan
    rgb=np.zeros((480,640,3),np.uint8)
    rgb[20:40,10:30]=[250,10,20]
    candidates=[dict(id=4,prompt='apple',box=[10,20,30,40]),
                dict(id=7,prompt='black plate',box=[100,100,200,200])]
    images,prompt=selector_inputs(rgb,'pick the small red apple',candidates)
    assert len(images)==3 and '"box_area": 400.0' in prompt
    montage=np.asarray(images[1])
    assert ((montage[:,:240,0]>200)&(montage[:,:240,1]<80)&(montage[:,:240,2]<80)).sum()>1000
    plan=candidate_plan('{"object_id":4,"destination_id":7}',candidates,640,480)
    plan_reasoned=candidate_plan('Reasoning...\n```json\n{\n  "object_id": 4,\n  "destination_id": 7\n}\n```',candidates,640,480)
    assert plan_reasoned==plan
    np.testing.assert_allclose(plan['object_box'],[10/640*1000,20/480*1000,30/640*1000,40/480*1000])
    for answer in ['[]','{"object_id":7,"destination_id":4}',
                   '{"object_id":-1,"destination_id":7}',
                   '{"object_id":true,"destination_id":7}']:
        with pytest.raises(ValueError):candidate_plan(answer,candidates,640,480)
    with pytest.raises(ValueError):selector_inputs(rgb,'task',candidates+[candidates[0]])
    with pytest.raises(ValueError):selector_inputs(rgb,'task',[dict(id=1,prompt='red apple',box=[-1,0,20,20])])
    assert load_config()['qwen_model']=='Qwen3-VL-4B-Instruct'
    assert load_config()['qwen_adapter'].endswith('selector_qwen3vl4b_lora_hard_eval/adapter-best')


def test_perception_rejection_returns_no_actions(monkeypatch):
    import urllib.error
    from types import SimpleNamespace
    from qspi import mainline_serve as live
    def reject(*args):
        raise urllib.error.HTTPError('http://frontend/process',422,'Lost object identity',None,None)
    monkeypatch.setattr(live,'frontend_request',reject)
    policy=SimpleNamespace(infer=lambda *a:pytest.fail('Policy must not run on rejected masks'))
    wrapper=live.SegmentedPolicy(policy,'http://frontend',load_config())
    image=np.zeros((480,640,3),np.uint8)
    result=wrapper.infer(dict(prompt=load_config()['task'],state=np.zeros(8),
                              images=dict(head_left=image,wrist_right=image)))
    assert result=={'qspi_error':dict(code='perception_rejected',message='Lost object identity')}
    assert wrapper.index==0 and 'actions' not in result


def test_resume_extension_preserves_optimizer_and_learning_rate_schedule():
    import dataclasses
    from qspi.mainline_train import extend_training_budget
    @dataclasses.dataclass(frozen=True)
    class Config:
        resume: bool
        num_train_steps: int
        lr_schedule: object
        optimizer: object
    schedule,optimizer=object(),object()
    original=Config(True,100000,schedule,optimizer)
    extended=extend_training_budget(original,200000)
    assert extended.num_train_steps==200000 and original.num_train_steps==100000
    assert extended.lr_schedule is schedule and extended.optimizer is optimizer
    assert extend_training_budget(original,None) is original
    for cfg,steps in [(original,100000),(original,-1),(dataclasses.replace(original,resume=False),200000)]:
        with pytest.raises(ValueError,match='requires --resume'):
            extend_training_budget(cfg,steps)
