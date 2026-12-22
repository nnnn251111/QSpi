"""RTC scheduling, transport and metric checks without hardware."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from unitree_lerobot.eval_robot.r1arm_rtc import RTCPolicy, validate_context
from unitree_lerobot.eval_robot.r1arm_rtc_dashboard import Dashboard, LogTail, trajectory, responsiveness
from unitree_lerobot.eval_robot.test.test_r1arm_policy_player import fixture


def context(dim=8):
    return dict(prefix=np.zeros((50, dim)), delay=10, horizon=20, max_guidance=10.)


@pytest.mark.parametrize('bad', [dict(prefix=np.zeros((50, 7))), dict(delay=-1),
                                  dict(horizon=9), dict(max_guidance=float('nan')),
                                  dict(prefix=np.full((50, 8), np.nan))])
def test_invalid_prefix_rejected(bad):
    with pytest.raises(ValueError):
        validate_context({**context(), **bad}, 8)


def test_transport_does_not_change_plain_inference_and_requires_validated_rtc():
    calls = []
    policy = SimpleNamespace(metadata={}, infer=lambda obs, **kw: calls.append((obs, kw)) or {'actions': np.zeros((50, 8))})
    wrapped = RTCPolicy(policy, 8)
    wrapped.infer({'state': np.ones(8)})
    assert calls[-1][1] == {}
    obs = dict(state=np.ones(8), _r1arm_rtc=context())
    result = wrapped.infer(obs)
    assert '_r1arm_rtc' in obs and '_r1arm_rtc' not in calls[-1][0]
    assert result['r1arm_rtc']['horizon'] == 20
    assert calls[-1][1]['rtc']['prefix'].shape == (50, 8)


def test_rtc_prefix_uses_issued_targets_and_discards_old_timeline(monkeypatch):
    player, now, frame = fixture(monkeypatch)
    player.rtc = True
    player.args.rtc_delay_steps, player.args.rtc_prefix_horizon = 10, 20
    player.args.rtc_max_guidance = 10.
    player.select(frame)
    assert '_r1arm_rtc' not in player.pool.calls[-1][1]
    raw = np.repeat(np.arange(50)[:, None], 16, axis=1)
    player.pool.calls[-1][0].set_result(dict(actions=raw, r1arm_rtc=dict(version=1, mode='guided', horizon=0)))
    for step in range(3, 11):
        now[0] = 100 + step/30
        frame['observation_monotonic'] = now[0] - 1/30
        selected = player.select(frame)
        assert selected['chunk_step'] == step
    prefix = player.pool.calls[-1][1]['_r1arm_rtc']
    assert prefix['horizon'] == 20
    np.testing.assert_array_equal(prefix['prefix'][0], raw[9])
    player.reset()
    assert not player.history and not player.actions
    player.close()


def test_unacknowledged_server_never_reaches_execution(monkeypatch):
    player, now, frame = fixture(monkeypatch)
    player.rtc = True
    player.args.rtc_delay_steps, player.args.rtc_prefix_horizon, player.args.rtc_max_guidance = 10, 20, 10.
    player.select(frame)
    generation, requested, observed, saved, future, _ = player.pending
    player.pending = (generation, requested, observed, saved, future, True)
    player.pool.calls[-1][0].set_result({'actions': np.ones((50, 16))})
    now[0] += .1
    with pytest.raises(RuntimeError, match='acknowledge'):
        player.select(frame)
    assert not player.actions
    player.close()


def test_metrics_constant_velocity_omit_gripper_home_and_pauses():
    rows = [dict(monotonic_time=i/90, unix_time=i/90, chunk_id=i//30,
                 command_model=[i/90]*7 + [(-1)**i * 100]) for i in range(270)]
    result = trajectory(rows, 'command_model', 90)
    assert result['samples'] == 270
    assert result['metrics']['velocity_rms'] == pytest.approx(1)
    assert result['metrics']['jerk_rms'] < 1e-7
    assert result['boundaries'] == 8
    for r in rows[90:180]:
        r['control_mode'] = 'home'
    result = trajectory(rows, 'command_model', 90)
    assert result['samples'] == 180
    assert result['metrics']['velocity_rms'] == pytest.approx(1)
    assert result['metrics']['jerk_rms'] < 1e-7


def test_tail_waits_for_complete_record_and_dashboard_rejects_traversal(tmp_path):
    path = tmp_path / 'events.jsonl'
    path.write_text('{"a":')
    tail = LogTail(path)
    assert len(tail.read()) == 0
    with path.open('a') as stream:
        stream.write('1}\n')
    assert list(tail.read()) == [{'a': 1}]
    assert len(tail.read()) == 1
    dashboard = Dashboard(tmp_path)
    with pytest.raises(ValueError):
        dashboard.snapshot('../../etc/passwd')


def test_response_metrics_separate_inference_command_delay_and_cycle_gaps():
    events = [dict(event='inference', inference_seconds=v) for v in (.1, .2, .4)]
    events += [dict(event='exception', message='RTC action buffer underrun')]
    rows = [dict(monotonic_time=t, chunk_id=i//2, policy_command_enabled=True,
                 observation_monotonic=t-.15) for i, t in enumerate((0., 1/30, .1, .1+1/30))]
    motors = [dict(monotonic_time=t, chunk_id=0) for t in (0., 1/90, 4/90)]
    r = responsiveness(events, rows, motors, events, dict(frequency=30, arm_rate=90, execute_chunk_steps=10))
    assert r['inference_over_interval'] == 1
    assert r['first_action_samples'] == 2
    assert r['observation_to_command_p95'] == pytest.approx(.15)
    assert r['policy_gap_count'] == 1
    assert r['motor_overrun_count'] == 1
    assert r['underrun_count'] == 1
    empty = responsiveness([], [], [], [], {})
    assert empty['inference_p95'] is None
    assert empty['motor_interval_p95'] is None
    assert empty['observation_to_command_p95'] is None


def test_skipped_tick_remains_in_old_plan_for_camera_aligned_prefix(monkeypatch):
    player, now, frame = fixture(monkeypatch)
    player.rtc = True
    player.args.rtc_delay_steps, player.args.rtc_prefix_horizon, player.args.rtc_max_guidance = 5, 20, 10.
    player.delay_steps = 5
    player.select(frame)
    raw = np.repeat(np.arange(50)[:, None], 16, axis=1)
    player.pool.calls[-1][0].set_result({'actions': raw})
    for step in (3, 4, 5, 6, 7, 8, 10):
        now[0] = 100 + step/30
        frame['observation_monotonic'] = now[0] - 1/30
        assert player.select(frame) is not None
    prefix = player.pool.calls[-1][1]['_r1arm_rtc']
    np.testing.assert_array_equal(prefix['prefix'][0], raw[9])
    assert prefix['horizon'] == 20
    player.close()


def test_rtc_continues_with_camera_age_scheduler_jitter_and_variable_latency(monkeypatch):
    player, now, frame = fixture(monkeypatch)
    player.rtc = True
    player.args.rtc_delay_steps, player.args.rtc_prefix_horizon, player.args.rtc_max_guidance = 5, 20, 10.
    player.delay_steps = 5
    due, completed, selected_count, peak_delay = {}, 0, 0, 0
    for tick in range(15000):
        for future, obs in player.pool.calls[-2:]:
            if future not in due:
                due[future] = now[0] + (.11, .16, .24)[len(due) % 3]
            if not future.done() and now[0] >= due[future]:
                ack = obs.get('_r1arm_rtc')
                future.set_result(dict(actions=np.zeros((50, 16)),
                                       r1arm_rtc=dict(version=1, mode='guided', delay=ack['delay'], horizon=ack['horizon']) if ack else None))
                completed += 1
        frame['observation_monotonic'] = now[0] - .02
        selected = player.select(frame)
        selected_count += selected is not None
        peak_delay = max(peak_delay, player.delay_steps)
        now[0] += 1/30 + .0002 + (.02 if tick % 97 == 0 else 0)
    assert completed > 1000
    assert selected_count > 14900
    assert len(player.history) < 55
    assert peak_delay > 5
    player.close()


def test_finished_run_report_preserves_errors_and_metrics(tmp_path):
    from unitree_lerobot.eval_robot.r1arm_rtc_report import save_report
    (tmp_path / 'run.json').write_text(json.dumps(dict(args=dict(frequency=30, arm_rate=90, mode='execute'))))
    (tmp_path / 'events.jsonl').write_text(json.dumps(dict(event='exception', message='test failure'))+'\n')
    report = save_report(tmp_path)
    assert report['responsiveness']['run_errors'] == ['test failure']
    assert report['policy']['samples'] == 0
    assert report['logging']['status'] == 'incomplete'
    assert json.loads((tmp_path / 'rtc_metrics.json').read_text()) == report


def test_response_beyond_guided_prefix_still_stops_without_issuing_actions(monkeypatch):
    player, now, frame = fixture(monkeypatch)
    player.rtc = True
    player.args.rtc_delay_steps, player.args.rtc_prefix_horizon, player.args.rtc_max_guidance = 5, 20, 10.
    player.select(frame)
    generation, requested, observed, saved, future, _ = player.pending
    player.pending = (generation, requested, observed, saved, future, True)
    future.set_result(dict(actions=np.ones((50, 16)), r1arm_rtc=dict(version=1, mode='guided', delay=5, horizon=20)))
    now[0] += .71
    with pytest.raises(TimeoutError, match='beyond its guided prefix'):
        player.select(frame)
    assert not player.actions
    player.close()


def test_three_way_report_compares_same_contract_and_keeps_raw_runs(tmp_path):
    from unitree_lerobot.eval_robot.r1arm_rtc_report import save_report
    paths = {}
    for mode, latency, scale in [('legacy', .1, 3.), ('async', .12, 2.), ('rtc', .15, 1.)]:
        path = tmp_path / mode
        path.mkdir()
        paths[mode] = path
        args = dict(chunk_mode=mode, checkpoint='same', frequency=30, offline_counterfactual=True)
        (path / 'run.json').write_text(json.dumps(dict(args=args)))
        (path / 'events.jsonl').write_text(json.dumps(dict(event='inference', inference_seconds=latency))+'\n')
        rows = [dict(chunk_id=i//10, monotonic_time=i/30, unix_time=i/30, target=[scale*np.sin(i/30)]*8) for i in range(120)]
        (path / 'policy_steps.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
        (path / 'summary.json').write_text(json.dumps(dict(status='completed', records_dropped={})))
    result = save_report(paths['rtc'], [paths['legacy'], paths['async']])
    assert set(result['baselines']) == {'legacy', 'async'}
    assert result['smoothness_reduction_percent']['async']['policy']['jerk_rms'] == pytest.approx(50)
    assert result['smoothness_reduction_percent']['legacy']['policy']['jerk_rms'] == pytest.approx(200/3)
    text = (paths['rtc'] / 'rtc_comparison.md').read_text()
    assert '| 指标 | legacy | async | rtc |' in text
    assert '| inference_p50（ms） | 100.0000 | 120.0000 | 150.0000 |' in text
    assert len((paths['legacy'] / 'policy_steps.jsonl').read_text().splitlines()) == 120
    meta = json.loads((paths['legacy'] / 'run.json').read_text())
    meta['args']['checkpoint'] = 'different'
    (paths['legacy'] / 'run.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='checkpoint'):
        save_report(paths['rtc'], paths['legacy'])


def test_qspi_run_report_is_named_for_actual_pipeline(tmp_path,capsys):
    from unitree_lerobot.eval_robot.r1arm_rtc_report import save_report
    (tmp_path/'run.json').write_text(json.dumps(dict(args=dict(qspi_record=True,chunk_mode='async'))))
    save_report(tmp_path)
    assert (tmp_path/'qspi_metrics.json').exists()
    assert not (tmp_path/'rtc_metrics.json').exists()
    assert '[QSpi metrics]' in capsys.readouterr().out
