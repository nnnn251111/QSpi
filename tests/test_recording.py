import io
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import urllib.request
import urllib.error

import cv2
import numpy as np
import pytest

from qspi.frontend import paint, load_config, fingerprint
from qspi.recording import Writer, InferenceRecorder, CameraRecorder, run_id
from qspi.render_deployment import latest, render


def test_bounded_writer_reports_overload_without_waiting(tmp_path):
    started, release = threading.Event(), threading.Event()
    def slow(value):
        started.set(); release.wait(3)
    w = Writer(tmp_path, slow, capacity=1)
    try:
        assert w.submit(1)
        assert started.wait(1)
        assert w.submit(2)
        assert not w.submit(3)
    finally:
        release.set(); w.close()
    s = json.loads((tmp_path/'recording_summary.json').read_text())
    assert s['written']==2 and s['dropped']==1 and not s['complete']
    with pytest.raises(ValueError): run_id('../escape')


def test_recording_rejects_wrong_policy_before_hardware():
    from unitree_lerobot.eval_robot import eval_r1_arm_pi05 as live
    args=live.build_parser().parse_args(['--arm-mode','single','--qspi-record'])
    policy=SimpleNamespace(connection=SimpleNamespace(metadata={}))
    with pytest.raises(ValueError,match='logged, live'):
        live.deploy(args,policy,None)


def test_camera_recording_and_offline_composite(tmp_path,monkeypatch):
    run=tmp_path/'robot_run'; folder=tmp_path/'inference'
    head=np.full((480,640,3),80,np.uint8); wrist=np.full_like(head,160)
    def provider():
        now=time.monotonic();return head,now,wrist,now-.005
    camera=CameraRecorder(run/'qspi',provider)
    camera.start();time.sleep(.16);camera.close()
    rows=[json.loads(s) for s in (run/'qspi/camera_frames.jsonl').read_text().splitlines()]
    assert len(rows)>=2 and all(r['camera_skew_seconds']==pytest.approx(.005) for r in rows)
    mask=np.zeros((480,640),bool);mask[100:150,100:150]=True
    enhanced=paint(head,mask,mask)
    recorder=InferenceRecorder(folder)
    recorder.submit(head,enhanced,{'object':mask,'destination':mask},dict(status='tracking',
        completed_monotonic=rows[-1]['monotonic_time'],raw_answer='{"object_id":1,"destination_id":2}',
        capture={'head_timestamp':rows[0]['head_timestamp']}))
    head[:]=0;enhanced[:]=0;recorder.close()
    (run/'summary.json').write_text(json.dumps(dict(records_written={},records_dropped={},writer_errors=[])))
    with np.load(folder/'00000000.npz') as a:
        assert a['policy'][110,110,0]==80 and a['policy'][0,0,0]==8
    assert latest([{'value':1}],[10.],9.) is None
    report=render(run,folder,run/'composite.mp4',intro_seconds=0)
    assert report['frames']>=2 and report['recording']['camera']['dropped']==0 and report['recording_complete']
    cap=cv2.VideoCapture(str(run/'composite.mp4'))
    ok,first=cap.read();cap.release()
    assert ok and first.shape==(900,1440,3)
    # The completed segmentation is in the future at the first camera frame.
    assert first[500,100].max()<20
    with pytest.raises(FileExistsError):render(run,folder,run/'composite.mp4')
    recap=render(run,folder,run/'recap.mp4',intro_seconds=.1)
    assert len(recap['chapters'])==4
    assert recap['frames']==report['frames']+12
    assert recap['synchronized_replay_start_seconds']==pytest.approx(.4)
    assert recap['initialization_evidence']==dict(candidates=False,selected=False)
    with pytest.raises(ValueError):render(run,folder,run/'bad.mp4',intro_seconds=-1)
    def fail(*args):raise RuntimeError('injected rendering failure')
    monkeypatch.setattr('qspi.render_deployment.infer_tiles',fail)
    with pytest.raises(RuntimeError,match='injected'):
        render(run,folder,run/'interrupted.mp4',intro_seconds=0)
    assert not (run/'interrupted.mp4').exists()
    assert (run/'interrupted.partial.mp4').exists()


def test_frontend_returns_before_disk_writer_and_records_errors(tmp_path,monkeypatch):
    from qspi import frontend
    from http.server import ThreadingHTTPServer
    ready=threading.Event();gate=threading.Event();servers=[]
    class Fake:
        def __init__(self,*args): self.session=None
        def reset(self,image,observe=None):
            self.session=True
            observe('candidates',dict(candidates=[dict(id=1,prompt='apple',box=[10,10,30,30])],
                selector_prompt='actual prompt'),dict(selector_montage=image,selector_reference=image))
            observe('selected',dict(raw_answer='{"object_id":1,"destination_id":2}',
                selection_elapsed_s=.1),{})
        def process(self,image,index):
            if index==1:raise ValueError('test lost mask')
            masks={k:np.ones(image.shape[:2],bool) for k in ('object','destination')}
            return image.copy(),masks,dict(status='tracking',unix_time=time.time())
    class Slow(InferenceRecorder):
        def _write(self,value):
            gate.wait(3);super()._write(value)
    def server(*args):
        s=ThreadingHTTPServer(*args);servers.append(s);ready.set();return s
    monkeypatch.setattr(frontend,'Frontend',Fake)
    monkeypatch.setattr('qspi.recording.InferenceRecorder',Slow)
    monkeypatch.setattr(frontend,'ThreadingHTTPServer',server)
    args=SimpleNamespace(config=frontend.ROOT/'configs/mainline.json',models=tmp_path,device='cpu',
                         output=tmp_path/'out',port=0,ui=False)
    worker=threading.Thread(target=frontend.serve,args=(args,),daemon=True);worker.start()
    assert ready.wait(2)
    base=f'http://127.0.0.1:{servers[0].server_port}'
    def post(path,index):
        body=io.BytesIO();np.savez(body,head=np.ones((480,640,3),np.uint8),index=index,
                                 context=json.dumps(dict(run_id='test_run',head_timestamp=12.)))
        return urllib.request.urlopen(urllib.request.Request(base+path,data=body.getvalue()),timeout=2)
    try:
        with post('/reset',0) as response:
            assert np.load(io.BytesIO(response.read())).shape==(480,640,3)
        # Slow writer is still gated: HTTP success proves encoding isn't awaited.
        assert not (tmp_path/'out/recordings/test_run/00000000.npz').exists()
        with pytest.raises(urllib.error.HTTPError) as exc: post('/process',1)
        assert exc.value.code==422
        gate.set()
        with urllib.request.urlopen(urllib.request.Request(base+'/finish',data=b'{"run_id":"test_run"}')) as r:
            assert r.status==204
        records=[json.loads(p.read_text()) for p in sorted((tmp_path/'out/recordings/test_run').glob('[0-9]*.json'))]
        assert [r['status'] for r in records]==['initializing','candidates','selected','tracking','error']
        assert all(r['capture']['head_timestamp']==12 for r in records)
        with np.load(tmp_path/'out/recordings/test_run/00000001.npz') as archive:
            assert 'selector_montage' in archive and 'selector_reference' in archive
        from qspi.render_deployment import opening_slides
        from PIL import ImageFont
        slides=opening_slides(tmp_path/'out/recordings/test_run',records,ImageFont.truetype(
            '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',18))
        assert len(slides)==4 and all(image.size==(1440,900) for _,image in slides)
        with pytest.raises(urllib.error.HTTPError):urllib.request.urlopen(base+'/')
    finally:
        gate.set();servers[0].shutdown();worker.join(3)
