"""Joint-level execution invariants for Pi0.5 and current MIT teleop control."""
from types import SimpleNamespace

import numpy as np
import pytest

from unitree_lerobot.eval_robot import r1arm_hardware as hw
from unitree_lerobot.eval_robot.eval_r1_arm_pi05 import build_parser, validate_args


def trajectory(initial=None, speed=1.):
    return hw.JointTrajectory(
        np.zeros(7) if initial is None else initial, np.full(7, -10.), np.full(7, 10.),
        speed=speed, acceleration=6., jerk=80., position_gain=64., velocity_gain=16.,
    )


def test_follower_obeys_speed_acceleration_and_converges_after_reversal():
    follower = trajectory(speed=.5)
    rng = np.random.default_rng(12)
    for target in (np.ones(7), -np.ones(7), np.zeros(7)):
        for _ in range(1200):
            dt = rng.uniform(.008, .015)
            previous_q, previous_v = follower.q.copy(), follower.v.copy()
            q = follower.step(target, dt)
            assert np.max(np.abs(follower.v)) <= .5 + 1e-12
            assert np.max(np.abs(follower.a)) <= 6. + 1e-12
            assert np.max(np.abs(q - previous_q)) <= .5 * dt + 1e-12
            np.testing.assert_allclose(follower.v - previous_v, follower.a * dt, atol=1e-4)
        np.testing.assert_allclose(follower.q, target, atol=1e-3)
        assert np.max(np.abs(follower.v)) < .02


def test_speed_boundary_relaxes_jerk_instead_of_exceeding_speed():
    follower = trajectory()
    follower.v[:] = .99
    follower.a[:] = 6.
    follower.step(np.ones(7), 1 / 90)
    np.testing.assert_allclose(follower.v, np.ones(7))
    np.testing.assert_allclose(follower.a, np.full(7, .9))


def test_joint_projection_stops_outward_trajectory_state():
    follower = trajectory()
    follower.upper[:] = .001
    for _ in range(100):
        follower.step(np.ones(7), 1 / 90)
    np.testing.assert_allclose(follower.q, np.full(7, .001))
    np.testing.assert_array_equal(follower.v, np.zeros(7))
    np.testing.assert_array_equal(follower.a, np.zeros(7))


def test_lead_conflict_preserves_joint_limits_and_slew():
    result = hw.limit_sdk_position_command(
        np.ones(7), np.zeros(7), np.full(7, 2.), np.full(7, -1.), np.ones(7),
        max_delta=.01, max_lead=.15,
    )
    np.testing.assert_allclose(result, np.full(7, .01))


def test_command_feedforwards_use_final_limited_command():
    robot = hw.R1ArmHardware.__new__(hw.R1ArmHardware)
    robot.args = SimpleNamespace(kp=60., kd=10., max_command_lead=.15)
    robot.sdk = SimpleNamespace(model_to_sdk_q=lambda q: q.copy())
    robot._command_sdk = np.zeros(7)
    robot.sdk_lower, robot.sdk_upper = np.full(7, -2.), np.full(7, 2.)
    received = []
    robot.bus = SimpleNamespace(command_position=lambda *args, **kwargs: received.append((args, kwargs)))
    robot._gravity = lambda command: command * 2
    state = SimpleNamespace(q=np.zeros(7))
    purpose, command, velocity, torque = robot._advance_command(trajectory(), np.ones(7), state, 1 / 90)
    np.testing.assert_allclose(received[0][0][0], command)
    np.testing.assert_array_equal(received[0][1]['dq'], np.zeros(7))
    np.testing.assert_array_equal(velocity, np.zeros(7))
    np.testing.assert_allclose(received[0][1]['tau'], command * 2)
    np.testing.assert_array_equal(robot._command_sdk, command)

    follower = trajectory()
    follower.step = lambda *args: pytest.fail('Final policy targets must bypass the shaper')
    previous = robot._command_sdk.copy()
    purpose, command, velocity, _ = robot._advance_command(follower, np.ones(7), state, 1 / 90, shape=False)
    np.testing.assert_array_equal(purpose, np.ones(7))
    np.testing.assert_array_equal(velocity, np.zeros(7))
    assert 0 < np.max(np.abs(command - previous)) <= 1 / 90 + 1e-12
    assert np.max(np.abs(command - state.q)) <= .15


@pytest.mark.parametrize('failure', ['transient', 'persistent', 'other'])
def test_command_requires_fresh_feedback_after_one_bounded_retry(failure):
    robot = hw.R1ArmHardware.__new__(hw.R1ArmHardware)
    robot.args = SimpleNamespace(kp=60., kd=10., arm_side='right')
    robot._command_sdk = np.zeros(7)
    robot._gravity = None
    robot.run_log = SimpleNamespace(record=lambda *args, **kwargs: events.append(kwargs))
    calls, events = [], []

    def command_position(command, kp, kd, *, dq, tau):
        calls.append((command.copy(), dq.copy()))
        if failure == 'other':
            raise RuntimeError('serial device disconnected')
        if failure == 'persistent' or len(calls) == 1:
            raise RuntimeError('R1Arm command cycle missing fresh feedback from J6')

    robot.bus = SimpleNamespace(command_position=command_position)
    target = np.full(7, .01)
    if failure == 'transient':
        robot._send_command(target, 1 / 90)
        assert len(calls) == 2 and len(events) == 1
        np.testing.assert_array_equal(calls[0][0], calls[1][0])
        np.testing.assert_array_equal(calls[0][1], calls[1][1])
        np.testing.assert_array_equal(robot._command_sdk, target)
    else:
        with pytest.raises(RuntimeError, match='fresh feedback' if failure == 'persistent' else 'disconnected'):
            robot._send_command(target, 1 / 90)
        assert len(calls) == (2 if failure == 'persistent' else 1)
        np.testing.assert_array_equal(robot._command_sdk, np.zeros(7))


def test_gravity_uses_model_coordinates_and_clips_sdk_torque():
    gravity = hw.GravityFeedforward.__new__(hw.GravityFeedforward)
    signs = np.array([1., 1., 1., -1., 1., 1., 1.])
    gravity.sdk = SimpleNamespace(sdk_to_model_q=lambda q: q * signs,
                                  model_to_sdk_q=lambda q: q * signs)
    gravity.model, gravity.data = SimpleNamespace(nq=8), None
    gravity.q_indices = gravity.v_indices = list(range(7))
    gravity.torque_limit = 8.
    configurations = []
    def compute(model, data, q):
        configurations.append(q.copy())
        return np.arange(1., 9.) * 3
    gravity.pin = SimpleNamespace(computeGeneralizedGravity=compute)
    result = gravity(np.ones(7))
    np.testing.assert_array_equal(configurations[0], np.r_[signs, 0.])
    np.testing.assert_array_equal(result, [3., 6., 8., -8., 8., 8., 8.])


@pytest.mark.parametrize('moving, sag', [(True, False), (False, True), (False, False)])
def test_home_requires_measured_position_and_velocity_to_settle(tmp_path, monkeypatch, moving, sag):
    robot = hw.R1ArmHardware.__new__(hw.R1ArmHardware)
    robot.args = build_parser().parse_args(['--checkpoint', str(tmp_path), '--arm-mode', 'single',
                                           '--home-timeout', '.5'])
    robot.model_lower, robot.model_upper = np.full(7, -2.), np.full(7, 2.)
    robot.sdk_lower, robot.sdk_upper = robot.model_lower, robot.model_upper
    robot.sdk = SimpleNamespace(model_to_sdk_q=lambda q: q.copy(), sdk_to_model_q=lambda q: q.copy())
    robot.config = SimpleNamespace(ARM_INIT=np.zeros(7))
    robot._command_sdk = np.zeros(7)
    robot._gravity, robot.run_log = None, None
    robot.dex1 = SimpleNamespace(set_closed_ratio=lambda ratio: None,
                                 get_record_data=lambda: {'hand_state': [1.], 'feedback_valid': True})
    clock, commands = [0.], []
    monkeypatch.setattr(hw.time, 'monotonic', lambda: clock[0])
    def sleep(seconds):
        clock[0] += max(seconds, 1e-6)
    monkeypatch.setattr(hw.time, 'sleep', sleep)
    def state():
        return SimpleNamespace(q=np.full(7, .08 if sag else 0.),
                               dq=np.full(7, .1 if moving or clock[0] < .25 else 0.))
    robot.bus = SimpleNamespace(read_state=state,
                               command_position=lambda *args, **kwargs: commands.append(args[0]))
    robot._validate_state = lambda *args, **kwargs: None
    if moving or sag:
        with pytest.raises(TimeoutError, match='did not settle'):
            robot._move_to_arm_init()
    else:
        robot._move_to_arm_init()
        assert .33 <= clock[0] < .5
        np.testing.assert_array_equal(robot._target_model, np.zeros(7))
    assert commands


@pytest.mark.parametrize('flag', ['--tau-clip', '--trajectory-position-gain', '--trajectory-velocity-gain',
                                  '--trajectory-max-acceleration', '--trajectory-max-jerk', '--home-velocity-tolerance'])
def test_invalid_controller_parameters_fail_before_hardware(tmp_path, flag):
    args = build_parser().parse_args(['--checkpoint', str(tmp_path), '--arm-mode', 'single',
                                     flag, '0'])
    with pytest.raises(ValueError, match='Invalid'):
        validate_args(args)
