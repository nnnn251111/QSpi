import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from qspi.render_deployment import infer_tiles


def test_showcase_preserves_mask_colors_and_model_action_validation(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('render_inference_showcase')
    raw=np.full((480,640,3),80,np.uint8)
    obj=np.zeros((480,640),bool);obj[100:140,100:140]=True
    plate=np.zeros_like(obj);plate[200:260,300:360]=True
    np.savez(tmp_path/'frame.npz',raw=raw,policy=raw,object=obj,destination=plate)
    tiles=infer_tiles(tmp_path,dict(arrays='frame.npz'))
    assert tiles[2][120,120].tolist()==[62,143,158]
    assert tiles[3][120,120].tolist()==[40,220,255]
    assert tiles[3][230,330].tolist()==[220,120,255]
    assert not tiles[3][0,0].any()
    candidates=dict(candidates=[dict(id=1,prompt='apple',box=[100,100,140,140]),
                                dict(id=2,prompt='black plate',box=[300,200,360,260])])
    selected=dict(raw_answer=json.dumps(dict(object_id=1,destination_id=2)),selection_elapsed_s=1.)
    frames=module.opening_frames(1,'pick up the small red apple',candidates,selected,
                                 raw,raw,raw,tiles)
    assert [title for title,_ in frames]==module.STAGES
    assert all(frame.size==(1920,1080) for _,frame in frames)
    assert np.all(raw==80)
    actions=np.zeros((50,8))
    assert module.action_plot(actions,14).shape==(480,640,3)
    with pytest.raises(ValueError):module.action_plot(actions,15)
    actions[0,0]=np.nan
    with pytest.raises(ValueError):module.action_plot(actions,0)
