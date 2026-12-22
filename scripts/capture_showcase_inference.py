"""Request real QSpi predictions on saved camera inputs; no robot interface is imported."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace
import urllib.request

import numpy as np
import pyarrow.parquet as pq

from render_validation_showcase import ROOT, DATA, MCAPS, camera_frames
from unitree_lerobot.eval_robot.r1arm_openpi_client import OpenPIConnection


def capture(eid, output):
    contract = json.loads((DATA/'validation/meta/qspi_contract.json').read_text())
    mapping = next(m for m in contract['source_mapping'] if m['source_episode_index'] == eid)
    states = np.asarray(pq.read_table(DATA/'validation/data/chunk-000'/f"episode_{mapping['episode_index']:06d}.parquet",
                                    columns=['observation.state']).to_pydict()['observation.state'],dtype=np.float32)
    if states.shape != (mapping['length'],8) or not np.isfinite(states).all():
        raise ValueError('Invalid episode states')
    folder = output/f'episode_{eid:03d}'
    folder.mkdir(parents=True, exist_ok=False)
    name = f'showcase_{eid}_{time.time_ns()}'
    client = OpenPIConnection(SimpleNamespace(openpi_client_src=None,request_timeout=30.,connect_timeout=5.,
                                             policy_host='127.0.0.1',policy_port=8001))
    frontend = client.metadata['qspi_frontend']
    report = dict(episode=eid,run_id=name,metadata=client.metadata,rows=[],complete=False,
                  frontend=str(ROOT/'outputs/live_mainline/recordings'/name),
                  source_mcap=str(MCAPS/Path(mapping['source_mcap']).name),
                  scope='Recorded camera inputs drive real inference. No generated actions are sent to hardware.')
    try:
        for i, (head,wrist) in enumerate(camera_frames(Path(report['source_mcap']))):
            if i%15:
                continue
            observation = dict(state=states[i],images=dict(head_left=cv_rgb(head),wrist_right=cv_rgb(wrist)),
                prompt=contract['config']['task'],_qspi_capture=dict(run_id=name,source_frame_index=i))
            if i == 0:
                started = time.monotonic()
                result = client.infer(dict(observation,_qspi_reset=True))
                if result.get('qspi_initialized') is not True or 'actions' in result:
                    raise ValueError('Initialization unexpectedly returned actions')
                report['initialization_seconds'] = time.monotonic()-started
            started = time.monotonic()
            result = client.infer(observation)
            seconds = time.monotonic()-started
            actions = np.asarray(result['actions'])
            if actions.shape != (50,8) or not np.isfinite(actions).all():
                raise ValueError('Invalid model prediction')
            np.savez_compressed(folder/f'{i:06d}.npz',actions=actions,state=states[i])
            report['rows'].append(dict(source_frame=i,request_seconds=seconds,
                                       model_infer_ms=result.get('policy_timing',{}).get('infer_ms')))
            print(f'episode={eid} frame={i} request={seconds:.3f}s',flush=True)
        expected = list(range(0,mapping['length'],15))
        if [r['source_frame'] for r in report['rows']] != expected:
            raise ValueError('Inference samples do not cover the episode')
        report['complete'] = True
    finally:
        client.close()
        try:
            body=json.dumps(dict(run_id=name)).encode()
            with urllib.request.urlopen(urllib.request.Request(frontend+'/finish',data=body),timeout=30) as response:
                assert response.status == 204
        finally:
            (folder/'inference.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    return report


def cv_rgb(bgr):
    return np.ascontiguousarray(bgr[:,:,::-1])


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episodes',nargs='+',type=int,default=[99,100,114,125,160])
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    for episode in a.episodes:
        capture(episode,a.output)
