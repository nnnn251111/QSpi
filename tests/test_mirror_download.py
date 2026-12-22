import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('mirror',Path(__file__).resolve().parents[1]/'scripts/download_modelscope_verified.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_mirror_range_must_match_offset_length_and_total():
    assert module.content_range_ok('bytes 32-63/128',32,63,128)
    assert not module.content_range_ok('bytes 0-31/128',32,63,128)
    assert not module.content_range_ok('bytes 32-64/128',32,63,128)
    assert not module.content_range_ok('bytes 32-63/256',32,63,128)
    assert not module.content_range_ok(None,32,63,128)
