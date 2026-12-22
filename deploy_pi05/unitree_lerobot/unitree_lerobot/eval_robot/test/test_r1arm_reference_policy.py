"""Real reference math and barriers with fake serial/DDS; never enable hardware."""
from dataclasses import replace
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from unitree_lerobot.eval_robot import eval_r1_arm_pi05 as runner
from unitree_lerobot.eval_robot import r1arm_pi05_hardware as adapter


REFERENCE = Path(os.environ.get('R1ARM_TELEOP_ROOT', str(Path(__file__).resolve().parents[4] / 'R1-7A')))


@pytest.fixture
def reference():
    if not REFERENCE.is_dir():
        pytest.skip('Set R1ARM_TELEOP_ROOT to the separately installed R1-7A reference')
    return adapter.load_reference(REFERENCE)


def test_defaults_match_reference_and_reject_changed_time_axis(reference, tmp_path):
    args = runner.build_parser().parse_args(['--teleop-root', str(REFERENCE)])
    assert args.arm_mode == 'dual'
    assert (args.frequency, args.arm_rate, args.kp, args.kd) == (30., 90., 60., 10.)
    assert args.gravity_ff and args.max_command_lead == .15 and args.max_joint_speed == 1.
    assert args.right_home_q == args.left_home_q == (0., .2, 0., -.2, 0., 0., 0.)
    assert args.home_joint_speed == args.max_joint_speed == 1.
    assert tuple(reference[1].ARM_INIT) == args.right_home_q
    assert args.reset_blend_frames == 60 and args.home_recovery_margin == .25
    assert args.task == 'pick up the small red apple and place it on the black plate'
    runner.validate_args(args)
    assert args.asset_id == 'local/red_apple_black_plate_dual_20261127'
    for values in ({'frequency': 90.}, {'arm_rate': 50.}, {'left_j3_convention': 'sdk'},
                   {'home_recovery_margin': .3}):
        bad = SimpleNamespace(**(vars(args) | values))
        with pytest.raises(ValueError):
            runner.validate_args(bad)


def test_direct_policy_keeps_real_reference_home_limits_gravity_and_pair_barrier(reference, monkeypatch, tmp_path):
    pair, config, _, _ = reference
    sdk = __import__('robot.r1arm_sdk', fromlist=['R1ArmSdkState'])
    home = config.ARM_INIT
    commands = []
    fail_feedback = threading.Event()
    dex_commands = []
    command_lock = threading.Lock()

    class FakeBus:
        def __init__(self, library=None):
            self.is_open = False
            self.side = None
        def open(self, port, baud, calibration):
            self.side = Path(port).name
            q = sdk.model_to_sdk_q(home)
            if self.side == 'left':
                q = q * pair.LEFT_BUS_SIGN
            self.state = sdk.R1ArmSdkState(
                q=q, dq=np.zeros(7), tau_est=np.zeros(7), mode=np.ones(7),
                timeout=np.zeros(7), error_code=np.zeros(7), ready=np.ones(7, dtype=bool),
                feedback_count=np.ones(7, dtype=np.uint64), missed_response_count=np.zeros(7),
                last_step_feedback=np.ones(7, dtype=bool))
            self.is_open = True
        def probe_once(self):
            pass
        def read_state(self):
            return self.state
        def command_position(self, q, kp, kd, tau=None, dq=None):
            if self.side == 'right' and fail_feedback.is_set():
                fail_feedback.clear()
                raise RuntimeError('R1Arm command cycle missing fresh feedback from J1')
            with command_lock:
                commands.append((self.side, np.array(q), kp, kd,
                                 None if tau is None else np.array(tau),
                                 None if dq is None else np.array(dq)))
            self.state = replace(self.state, q=np.asarray(q).copy(), feedback_count=self.state.feedback_count + 1)
        def stop(self):
            pass
        def close(self):
            self.is_open = False

    class FakeDex:
        open_q, closed_q, side = 5., 0., ''
        def __init__(self, side):
            self.side = side
        def set_gripper_ratios(self, left, right):
            dex_commands.append((self.side, time.monotonic(), left if self.side == 'left' else right))
        def get_record_data(self):
            return {'hand_state': [.5], 'hand_cmd': [.5], 'hand_torque': [0.], 'feedback_valid': True}
        def stop(self):
            pass

    original_arm = pair.ArmController
    class FakeLeftBus:
        def __init__(self, library=None, *, sign=pair.LEFT_BUS_SIGN):
            self.bus, self.sign = FakeBus(library), np.asarray(sign)
        def __getattr__(self, name):
            return getattr(self.bus, name)
        def read_state(self):
            return replace(self.bus.read_state(), q=self.bus.state.q * self.sign,
                           dq=self.bus.state.dq * self.sign, tau_est=self.bus.state.tau_est * self.sign)
        def command_position(self, q, kp, kd, tau=None, dq=None):
            self.bus.command_position(np.asarray(q) * self.sign, kp, kd,
                tau=None if tau is None else np.asarray(tau) * self.sign,
                dq=None if dq is None else np.asarray(dq) * self.sign)
    monkeypatch.setattr(pair, 'LeftArmBus', FakeLeftBus)
    def arm_factory(cfg, **kwargs):
        side = cfg.control_side
        kwargs['bus_factory'] = FakeBus if side == 'right' else lambda lib: FakeLeftBus(lib, sign=pair.LEFT_BUS_SIGN)
        arm = original_arm(cfg, **kwargs)
        arm._initialize_gripper = lambda: setattr(arm, 'hand_ctrl', FakeDex(side))
        return arm
    monkeypatch.setattr(pair, 'ArmController', arm_factory)
    args = runner.build_parser().parse_args(['--teleop-root', str(REFERENCE)])
    args.home_timeout = 5.
    args.action_timeout = .08
    options = {}
    for side in ('right', 'left'):
        port = tmp_path / side
        port.touch()
        options[side] = SimpleNamespace(**(vars(args) | {'port': str(port), 'calib': tmp_path / (side + '.txt')}))
    rows = []
    robot = adapter.DualArmHardware(None, None, options, execute=True,
                                   run_log=SimpleNamespace(record=lambda stream, **data: rows.append(data)))
    try:
        robot.start()
        assert robot.observation().shape == (16,)
        # Both home states completed via the unchanged reference state machine.
        assert not any(arm._reset_blending for arm in robot.controller.arms.values())
        assert dex_commands
        for arm in robot.controller.arms.values():
            arm._trajectory_step = lambda *a, **k: (_ for _ in ()).throw(AssertionError('Policy must bypass shaper'))
        target = np.r_[home, -.02, home, -.02]
        target[[0, 8]] += .1
        robot.set_policy_target(target, chunk_id=4, chunk_step=0)
        time.sleep(.04)
        robot._raise_error()
        selected = [r for r in rows if r.get('chunk_id') == 4]
        assert {r['arm_side'] for r in selected} == {'left', 'right'}
        for row in selected:
            assert row['q_purpose'][0] == pytest.approx(.1)
            assert row['pair_cycle_dt_s'] > 0
            assert abs(row['dq_target'][0]) <= 1. + 1e-9
            arm = robot.controller.arms[row['arm_side']]
            q = np.zeros(arm.model.nq)
            q[arm.arm_q_indices] = row['q_motor_target']
            import pinocchio as pin
            tau_model = pin.computeGeneralizedGravity(arm.model, arm.model.createData(), q)[:7]
            assert np.isfinite(tau_model).all()
        cycles = {}
        for row in selected:
            cycles.setdefault(row['pair_cycle_time_monotonic_ns'], []).append(row)
        assert any(len(v) == 2 and v[0]['pair_cycle_dt_s'] == v[1]['pair_cycle_dt_s'] for v in cycles.values())
        assert all(c[2:4] == (60., 10.) for c in commands)
        assert all(c[4] is not None for c in commands)
        for side, command, _, _, torque, _ in list(commands):
            arm = robot.controller.arms[side]
            signs = pair.LEFT_BUS_SIGN if side == 'left' else np.ones(7)
            q = np.zeros(arm.model.nq)
            q[arm.arm_q_indices] = sdk.sdk_to_model_q(command * signs)
            expected = pin.computeGeneralizedGravity(arm.model, arm.model.createData(), q)[:7]
            expected = np.clip(sdk.model_to_sdk_q(expected), -12.3, 12.3) * signs
            np.testing.assert_allclose(torque, expected, atol=1e-10)
        # A timeout freezes the issued target, never chases measured gravity sag.
        time.sleep(.1)
        robot._raise_error()
        assert robot._updated == 0.
        with robot._lock:
            np.testing.assert_allclose(robot._target, robot._issued_target(), atol=1e-8)
        robot.hold()
        time.sleep(.02)
        robot._raise_error()
        fail_feedback.set()
        assert robot._feedback_recovering.wait(.5)
        with pytest.raises(RuntimeError, match='discard policy queue'):
            robot.set_policy_target(target)
    finally:
        robot.close()
    assert not robot._thread


def test_reference_rejects_stalled_dt(reference):
    interval = reference[3]
    for dt in (0, -.1, .100001, np.nan, np.inf):
        with pytest.raises(RuntimeError, match='Unsafe command interval'):
            interval(dt)


def test_profiles_follow_reference_and_never_fall_back_to_old_calibration(reference, tmp_path):
    args = runner.build_parser().parse_args(['--teleop-root', str(REFERENCE)])
    args.sdk_root = tmp_path / 'sdk'
    args.bridge_lib = tmp_path / 'bridge.so'
    args.bridge_lib.touch()
    motor = args.sdk_root / 'thirdparty/motor_controller/lib/libmotor_controller.so.0'
    motor.parent.mkdir(parents=True)
    motor.touch()
    calibs = {}
    for side, label in (('right', '右臂'), ('left', '左臂')):
        port = tmp_path / (side + '_port')
        port.touch()
        setattr(args, side + '_port', str(port))
        calib = args.sdk_root / 'config' / f'joint_calib_zero_{label}.candidate_new_set_20261116_01.txt'
        calib.parent.mkdir(exist_ok=True)
        calib.touch()
        calibs[side] = calib
    profiles, layouts = runner.dual_arm_profiles(args)
    assert profiles['left'].calib == calibs['left']
    assert profiles['right'].calib == calibs['right']
    calibs['left'].unlink()
    with pytest.raises(FileNotFoundError, match='calibration'):
        runner.dual_arm_profiles(args)
