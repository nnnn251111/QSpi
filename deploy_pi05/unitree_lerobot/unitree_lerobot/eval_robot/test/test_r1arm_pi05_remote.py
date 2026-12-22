"""Remote deployment checks with synthetic images/actions; no physical devices."""
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from openpi_client import msgpack_numpy as codec
from websockets.sync.server import serve

from unitree_lerobot.eval_robot import eval_r1_arm_pi05 as runner
from unitree_lerobot.eval_robot import r1arm_hardware as hw
from unitree_lerobot.eval_robot import r1arm_pi05_contract as wire
from unitree_lerobot.eval_robot import serve_r1arm_pi05 as server
from unitree_lerobot.eval_robot.r1arm_openpi_client import OpenPIConnection


def checkpoint(tmp_path):
    p = tmp_path / 'weights/29999'
    (p / 'params').mkdir(parents=True)
    (p / 'params/_METADATA').write_text('{}')
    (p / 'params/manifest.ocdbt').write_bytes(b'test index')
    a = p / 'assets/local/tea_culture'
    a.mkdir(parents=True)
    fields = dict(mean=[0.] * 16, std=[1.] * 16, q01=[-.1] * 16, q99=[.1] * 16)
    (a / 'norm_stats.json').write_text(json.dumps({'norm_stats':dict(state=fields, actions=fields)}))
    return p


def test_export_contains_only_contract_files_and_preserves_fingerprint(tmp_path, monkeypatch):
    p = checkpoint(tmp_path)
    monkeypatch.setattr('sys.argv', ['serve', '--checkpoint', str(p), '--asset-id', 'local/tea_culture',
                                    '--arm-mode', 'dual', '--export-client-bundle', str(tmp_path/'bundle')])
    monkeypatch.setattr(server, 'load_policy', lambda *a: pytest.fail('Model loaded during export'))
    server.main()
    bundle = tmp_path/'bundle/29999'
    assert len([f for f in bundle.rglob('*') if f.is_file()]) == 3
    assert wire.load_contract(bundle, 'local/tea_culture', 'dual')[2] == wire.load_contract(p, 'local/tea_culture', 'dual')[2]


def test_real_websocket_transports_three_rgb_views_and_16d_actions():
    received = []
    def handle(ws):
        ws.send(codec.packb({'r1arm_contract': {'test': True}}))
        data = codec.unpackb(ws.recv())
        received.append(data)
        ws.send(codec.packb({'actions': np.ones((50, 16))}))
    with serve(handle, '127.0.0.1', 0, max_size=16*1024*1024) as service:
        worker = threading.Thread(target=service.serve_forever, daemon=True)
        worker.start()
        args = SimpleNamespace(policy_host='127.0.0.1', policy_port=service.socket.getsockname()[1],
                               request_timeout=1., connect_timeout=1., openpi_client_src=None)
        client = OpenPIConnection(args)
        try:
            image = np.zeros((480,640,3), np.uint8)
            response = client.infer(wire.observation(np.zeros(16), image, image+33, 'tea',
                                                    wrist_left=image+22, arm_mode='dual'))
            assert wire.absolute_actions(response, 'dual').shape == (50,16)
            assert np.all(received[0]['images']['wrist_left']==22)
            assert np.all(received[0]['images']['wrist_right']==33)
            assert received[0]['state'].shape == (16,)
        finally:
            client.close()
            service.shutdown()
            worker.join(2)


def test_late_reply_closes_transport_instead_of_reusing_stale_reply():
    client = OpenPIConnection.__new__(OpenPIConnection)
    client.ws = Mock()
    client.packer = Mock()
    client._receive = Mock(side_effect=TimeoutError('late reply'))
    with pytest.raises(TimeoutError): client.infer({})
    client.ws.close.assert_called_once()


def test_qspi_initialization_has_separate_timeout():
    client = OpenPIConnection.__new__(OpenPIConnection)
    client.ws = Mock()
    client.packer = Mock()
    client.metadata = {'qspi_contract': {'version': 1}}
    client._receive = Mock(return_value={'qspi_initialized': True})
    client.infer({'_qspi_reset': True})
    client._receive.assert_called_once_with(timeout=180.)
    client._receive.reset_mock()
    client.infer({})
    client._receive.assert_called_once_with()


def test_stale_response_and_queued_chunk_never_reach_execution(tmp_path):
    p = checkpoint(tmp_path)
    args = runner.build_parser().parse_args(['--arm-mode','dual','--checkpoint',str(p),
                                            '--asset-id','local/tea_culture'])
    _, _, contract = wire.load_contract(p, 'local/tea_culture', 'dual')
    connection = SimpleNamespace(metadata={'r1arm_contract':contract}, close=lambda:None,
                                 infer=Mock(return_value={'actions':np.zeros((50,16))}))
    config = SimpleNamespace(ARM_LIMITS={n:(-2.,2.) for n in wire.ARM_JOINT_NAMES[:7]})
    policy = runner.R1ArmPi05(args, config, connection)
    image=np.zeros((480,640,3),np.uint8)
    frame=dict(state=np.zeros(16),head=image,wrist=image,wrist_left=image,task='tea',
               observation_monotonic=time.monotonic()-2.)
    with pytest.raises(TimeoutError): policy.select(frame)
    assert not policy.queue
    frame['observation_monotonic']=time.monotonic()
    policy.select(frame)
    assert policy.queue
    policy.chunk_observed_at=time.monotonic()-2.
    with pytest.raises(TimeoutError): policy.select(frame)
    assert not policy.queue


def test_watchdog_latches_last_issued_command_instead_of_measured_pose():
    robot=hw.R1ArmHardware.__new__(hw.R1ArmHardware)
    robot.args=SimpleNamespace(arm_rate=90.,action_timeout=.5,shape_policy_actions=False)
    robot._lock=threading.Lock()
    robot._running=True
    robot._target_updated=time.monotonic()-2.
    robot._target_model=np.ones(7)
    robot._command_sdk=np.full(7,.2)
    robot._target_context=(1,3)
    robot._last_command_time=None
    robot._trajectory=None
    robot.run_log=None
    robot.sdk=SimpleNamespace(sdk_to_model_q=lambda q:q.copy(),model_to_sdk_q=lambda q:q.copy())
    state=SimpleNamespace(q=np.zeros(7))
    robot.bus=SimpleNamespace(read_state=lambda:state)
    robot._validate_state=lambda *a,**kw:None
    robot._publish_gripper_target=lambda:None
    targets=[]
    def advance(trajectory, target, state, dt, *, shape=True):
        assert shape is False
        targets.append(target.copy())
        robot._running=False
        return target,target,np.zeros(7),None
    robot._advance_command=advance
    robot._control_loop()
    assert getattr(robot, '_error', None) is None
    np.testing.assert_allclose(targets[0],.2)
    assert robot._target_updated==0.


def test_teleop_camera_adapter_preserves_rgb_and_rejects_stale_frames(monkeypatch):
    bgr = np.zeros((480,640,3),np.uint8)
    bgr[:]=[11,22,33]
    stamp=[time.monotonic_ns()]
    worker=SimpleNamespace(snapshot=lambda:(bgr,1,0,stamp[0],0))
    camera=SimpleNamespace(start=Mock(),resolve_active=Mock(),close=Mock(),
                           active_keys=('color_0_head_left',),inactive=[],workers=[worker])
    spec=SimpleNamespace(key='color_0_head_left',width=640,height=480,fps=30,backend='v4l2',device='fake')
    module=SimpleNamespace(parse_camera_spec=lambda _:spec,LocalCameraSubscriber=lambda _:camera)
    monkeypatch.setattr(hw,'_load_file_module',lambda *args:module)
    adapter=hw.LatestTeleopCamera('.', 'fake',width=640,height=480,fps=30,rotate=0,
                                 flip_horizontal=False,flip_vertical=False,fourcc='YUYV')
    adapter.wait(2.)
    rgb,timestamp=adapter.latest_with_timestamp(.5)
    np.testing.assert_array_equal(rgb[0,0],[33,22,11])
    stamp[0]-=2_000_000_000
    with pytest.raises(RuntimeError,match='fresh'):adapter.latest_with_timestamp(.5)
    adapter.close()
    camera.close.assert_called_once()


def test_lan_connection_disables_environment_proxy(monkeypatch):
    seen = {}
    socket = Mock()
    socket.recv.return_value = codec.packb({'r1arm_contract': {}})
    def connect(uri, *, proxy=True, **kwargs):
        seen['proxy'] = proxy
        return socket
    monkeypatch.setattr('websockets.sync.client.connect', connect)
    monkeypatch.setenv('HTTP_PROXY', 'http://127.0.0.1:7890')
    monkeypatch.setenv('HTTPS_PROXY', 'http://127.0.0.1:7890')
    args = SimpleNamespace(openpi_client_src=None, policy_host='192.168.123.119',
                           policy_port=8000, request_timeout=1., connect_timeout=5.)
    connection = OpenPIConnection(args)
    try:
        assert seen['proxy'] is None
    finally:
        connection.close()


def test_live_head_defaults_follow_teleop_but_explicit_camera_is_preserved(monkeypatch, tmp_path):
    args = runner.build_parser().parse_args(['--arm-mode', 'dual', '--mode', 'observe'])
    spec = 'key=color_0_head_left,backend=realsense,device=260322274582,size=640x480,fps=30'
    monkeypatch.setattr(hw, '_load_file_module', lambda *a: SimpleNamespace(DEFAULT_CAMERAS=(spec,)))
    camera = tmp_path/'camera'
    camera.touch()
    monkeypatch.setattr(runner, 'camera_path', lambda device: camera)
    runner.validate_args(args)
    assert args.head_camera_spec == spec
    assert args.left_j3_convention == 'mirrored'
    assert args.left_wrist_fourcc == args.right_wrist_fourcc == 'MJPG'
    args = runner.build_parser().parse_args(['--arm-mode', 'dual', '--mode', 'observe', '--head-camera', str(camera)])
    runner.validate_args(args)
    assert args.head_camera_spec is None


@pytest.mark.parametrize('serial', ['260423073085', '260622274295'])
def test_realsense_checks_sdk_serial_before_start(monkeypatch, serial):
    import sys
    device=SimpleNamespace(get_info=lambda _: '260622274295')
    monkeypatch.setitem(sys.modules, 'pyrealsense2', SimpleNamespace(
        context=lambda:SimpleNamespace(query_devices=lambda:[device]),
        camera_info=SimpleNamespace(serial_number='serial')))
    camera=SimpleNamespace(start=Mock())
    spec=SimpleNamespace(key='head',width=640,height=480,fps=30,
                         backend='realsense',device=serial)
    module=SimpleNamespace(parse_camera_spec=lambda _:spec,LocalCameraSubscriber=lambda _:camera)
    monkeypatch.setattr(hw,'_load_file_module',lambda *args:module)
    kwargs=dict(width=640,height=480,fps=30,rotate=0,
                flip_horizontal=False,flip_vertical=False,fourcc='MJPG')
    if serial=='260423073085':
        with pytest.raises(ValueError,match='available SDK serials.*260622274295'):
            hw.LatestTeleopCamera('.', 'fake', **kwargs)
        camera.start.assert_not_called()
    else:
        hw.LatestTeleopCamera('.', 'fake', **kwargs)
        camera.start.assert_called_once()


def test_perception_rejection_closes_transport_before_actions():
    from unitree_lerobot.eval_robot.r1arm_openpi_client import QSpiPerceptionError
    c=object.__new__(OpenPIConnection)
    c.codec=codec;c.packer=codec.Packer();c.timeout=1.;c.metadata={}
    c.ws=Mock()
    c.ws.recv.return_value=codec.packb({'qspi_error':{'code':'perception_rejected','message':'ambiguous'}})
    with pytest.raises(QSpiPerceptionError,match='ambiguous'):c.infer({})
    c.ws.close.assert_called_once()
