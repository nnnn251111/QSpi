import importlib.util
from pathlib import Path
import numpy as np
import pytest
spec=importlib.util.spec_from_file_location('ranker',Path(__file__).resolve().parents[1]/'scripts/candidate_ranker_probe.py')
ranker=importlib.util.module_from_spec(spec);spec.loader.exec_module(ranker)


def test_ranker_learns_causal_features_without_candidate_order_shortcut():
    rows=[(np.array([[1.,0.],[3.,0.]]),0),(np.array([[4.,0.],[2.,0.]]),1)]
    model=ranker.fit(rows,42)
    assert ranker.predict(model,np.array([[5.,0.],[1.,0.]]))[0]==1
    assert ranker.predict(model,np.array([[1.,0.],[5.,0.]]))[0]==0
    assert np.isfinite(model['weights']).all()
    image=np.zeros((20,20,3),np.uint8)
    with pytest.raises(ValueError):ranker.features([dict(box=[-1,0,10,10],score=1)],image)


def test_qwen_comparison_parses_a_json_object_after_reasoning():
    import ast
    source=(Path(__file__).resolve().parents[1]/'scripts/compare_qwen_selectors.py').read_text()
    module=ast.parse(source)
    function=next(node for node in module.body if isinstance(node,ast.FunctionDef) and node.name=='parse_candidate_ids')
    import json
    namespace={'json':json};exec(compile(ast.Module(body=[function],type_ignores=[]),'compare_qwen_selectors.py','exec'),namespace)
    parse=namespace['parse_candidate_ids']
    assert parse('Reasoning... {"object_id": 2, "destination_id": 3}') == {'object_id':2,'destination_id':3}
    assert parse('object_id=4; destination_id=1') == {'object_id':4,'destination_id':1}
    assert parse('object_id=not-an-id') is None
