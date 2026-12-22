"""Serve the segmented single-arm checkpoint through the existing robot wire contract."""
import argparse
import io
import json
from pathlib import Path
import sys
import urllib.request
import urllib.error
import numpy as np
from qspi.frontend import ROOT,load_config,fingerprint


def frontend_request(url,image,index,reset=False,context=None):
    body=io.BytesIO();np.savez(body,head=image,index=np.array(index),
        context=np.array(json.dumps(context or {})))
    req=urllib.request.Request(url+('/reset' if reset else '/process'),data=body.getvalue(),
        headers={'Content-Type':'application/octet-stream'},method='POST')
    # Initialization is deliberately completed before action inference; failures produce no actions.
    with urllib.request.urlopen(req,timeout=120 if reset else 10) as response:
        return np.load(io.BytesIO(response.read()),allow_pickle=False),response.headers.get('X-QSpi-Contract')


class SegmentedPolicy:
    def __init__(self,policy,url,recipe):
        self.policy,self.url,self.recipe=policy,url,recipe
        self.index=0
    @property
    def metadata(self):return self.policy.metadata
    def reset(self):
        self.index=0
        self.policy.reset()
    def infer(self,observation,**kwargs):
        if observation.get('prompt')!=self.recipe['task']:
            raise ValueError('Task differs from segmented training task')
        state=np.asarray(observation['state'])
        if state.shape!=(8,) or not np.isfinite(state).all():raise ValueError('Expected finite 8-D state')
        for camera in ('head_left','wrist_right'):
            image=np.asarray(observation['images'][camera])
            if image.shape!=(480,640,3) or image.dtype!=np.uint8:raise ValueError('Expected uint8 RGB cameras')
        if observation.get('_qspi_reset') is True:
            self.index=0
        initializing=self.index==0
        try:
            context=observation.get('_qspi_capture')
            if context is None:
                enhanced,digest=frontend_request(self.url,observation['images']['head_left'],self.index,self.index==0)
            else:
                enhanced,digest=frontend_request(self.url,observation['images']['head_left'],self.index,self.index==0,context)
            if digest!=fingerprint(self.recipe):raise ValueError('Frontend recipe mismatch')
            if enhanced.shape!=(480,640,3) or enhanced.dtype!=np.uint8:raise ValueError('Invalid enhanced image')
            if initializing:
                self.index=1
                return {'qspi_initialized':True}
            updated={**observation,'images':{**observation['images'],'head_left':enhanced}}
            result=self.policy.infer(updated,**kwargs)
            actions=np.asarray(result['actions'])
            if actions.shape!=(50,8) or not np.isfinite(actions).all():raise ValueError('Invalid policy actions')
            self.index+=1
            return result
        except urllib.error.HTTPError as exc:
            self.index=0
            if exc.code == 422:
                return {'qspi_error': {'code': 'perception_rejected', 'message': str(exc.reason)}}
            raise
        except Exception:
            self.index=0
            raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/mainline.json')
    p.add_argument('--frontend',default='http://127.0.0.1:8780')
    p.add_argument('--port',type=int,default=8000)
    p.add_argument('--gpu',default='0')
    args=p.parse_args();recipe=load_config(args.config)
    deploy=ROOT/'deploy_pi05'
    sys.path[:0]=[str(deploy/'unitree_lerobot/unitree_lerobot/eval_robot')]
    import serve_r1arm_pi05 as original
    import r1arm_pi05_contract as wire
    ckpt,stats,contract=wire.load_contract(args.checkpoint,recipe['repo_id'],'single')
    saved=json.loads((ckpt/'assets'/recipe['repo_id']/'qspi_contract.json').read_text())
    if saved['sha256']!=fingerprint(recipe):raise ValueError('Checkpoint preprocessing mismatch')
    with urllib.request.urlopen(args.frontend+'/contract',timeout=5) as r:current=json.load(r)
    if current['sha256']!=saved['sha256']:raise ValueError('Live frontend mismatch')
    options=original.build_parser().parse_args(['--checkpoint',str(ckpt),'--arm-mode','single',
        '--asset-id',recipe['repo_id'],'--prompt',recipe['task'],'--gpu',args.gpu])
    policy,source=original.load_policy(options)
    rgb=np.zeros((480,640,3),np.uint8)
    # Warm only pi0.5; synthetic black images must never initialize Qwen/SAM.
    wire.absolute_actions(policy.infer(wire.observation(np.array(stats['state']['mean']),rgb,rgb,recipe['task'])))
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    wrapped=SegmentedPolicy(policy,args.frontend,recipe)
    metadata=dict(policy.metadata,r1arm_contract=contract,qspi_contract=saved,config_source=source,
                  qspi_frontend=args.frontend)
    WebsocketPolicyServer(wrapped,host='127.0.0.1',port=args.port,metadata=metadata).serve_forever()


if __name__=='__main__':main()
