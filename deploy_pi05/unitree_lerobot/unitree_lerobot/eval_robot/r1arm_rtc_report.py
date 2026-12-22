#!/usr/bin/env python3
"""Summarize a finished run without a UI or robot connection."""
import argparse
import json
from pathlib import Path

try:
    from .r1arm_rtc_dashboard import responsiveness, trajectory
except ImportError:
    from r1arm_rtc_dashboard import responsiveness, trajectory


def summarize(path):
    path = Path(path).expanduser().resolve()
    args = json.loads((path / 'run.json').read_text())['args']
    def rows(name):
        file = path / name
        return [json.loads(line) for line in file.read_text().splitlines() if line.strip()] if file.exists() else []
    policy, motor, events = (rows(name) for name in ('policy_steps.jsonl', 'motor_steps.jsonl', 'events.jsonl'))
    def smooth(data, field, rate):
        result = trajectory(data, field, rate, window=float('inf'))
        return {k: result[k] for k in ('metrics', 'samples', 'seconds', 'boundaries') if k in result}
    sides = {}
    for side in ('right', 'left'):
        data = [r for r in motor if r.get('arm_side', 'right') == side]
        if data:
            fields = [('command', ('q_motor_target', 'command_model')), ('measured', ('q_measured', 'measured_model'))]
            sides[side] = {kind: smooth(data, next((f for f in names if f in data[-1]), names[0]), args.get('arm_rate', 90))
                           for kind, names in fields}
    result = dict(run=str(path), args=args, scope='Entire recorded policy-active run; J1-J7, gripper excluded.',
                  policy=smooth(policy, 'target', args.get('frequency', 30)), motor=sides,
                  responsiveness=responsiveness(events, policy, motor, events, args),
                  limitations=['Inference latency includes client transport and polling.',
                               'Observation-to-command does not measure physical motion onset.',
                               'Cycle overruns may include missing log records; compare equal durations and task phases.'])
    summary = path / 'summary.json'
    result['logging'] = json.loads(summary.read_text()) if summary.exists() else {'status': 'incomplete'}
    return result


def save_report(path, baseline=None):
    result = summarize(path)
    paths = [baseline] if isinstance(baseline, (str, Path)) else (baseline or [])
    baselines = {}
    for source in paths:
        old = summarize(source)
        keys = ('checkpoint', 'asset_id', 'task', 'frequency', 'arm_rate', 'kp', 'kd', 'gravity_ff',
                'shape_policy_actions', 'execute_chunk_steps', 'offline_counterfactual', 'mode',
                'arm_mode', 'observation_source', 'state_source', 'calib', 'right_home_q')
        mismatch = [k for k in keys if result['args'].get(k) != old['args'].get(k)]
        if mismatch:
            raise ValueError('Baseline configuration differs: ' + ', '.join(mismatch))
        name = old['args'].get('chunk_mode', 'legacy')
        if name in baselines or name == result['args'].get('chunk_mode', 'legacy'):
            raise ValueError('Comparison requires distinct chunk modes')
        baselines[name] = old
    if baselines:
        result['baselines'] = baselines
        result['smoothness_reduction_percent'] = {}
        for name, old in baselines.items():
            groups = {'policy': (result['policy'], old['policy'])}
            for side in ('right', 'left'):
                for kind in ('command', 'measured'):
                    groups[side + '_' + kind] = (result['motor'].get(side, {}).get(kind, {}),
                                                old['motor'].get(side, {}).get(kind, {}))
            result['smoothness_reduction_percent'][name] = {
                group: {key: 100 * (value - current['metrics'][key]) / value
                        for key, value in previous.get('metrics', {}).items()
                        if value is not None and value > 0 and current.get('metrics', {}).get(key) is not None}
                for group, (current, previous) in groups.items()}
    qspi = result['args'].get('qspi_record') and result['args'].get('chunk_mode') != 'rtc'
    output = Path(path) / ('rtc_comparison.json' if baseline else 'qspi_metrics.json' if qspi else 'rtc_metrics.json')
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    if baselines:
        write_comparison_table(Path(path) / 'rtc_comparison.md', [*baselines.values(), result])
    print(f'[{"QSpi" if qspi else "RTC"} metrics] {output}', flush=True)
    return result


def write_comparison_table(output, runs):
    order = {'legacy': 0, 'async': 1, 'rtc': 2}
    runs = sorted(runs, key=lambda r: order.get(r['args'].get('chunk_mode', 'legacy'), 3))
    rows = []
    def row(label, values):
        rows.append('| ' + ' | '.join([label, *[str(v) for v in values]]) + ' |')
    def value(v):
        return '—' if v is None else f'{v:.4f}'
    row('指标', [r['args'].get('chunk_mode', 'legacy') for r in runs])
    row('---', ['---'] * len(runs))
    row('日志目录', ['`' + r['run'] + '`' for r in runs])
    row('结束状态', [r['logging'].get('status', 'unknown') for r in runs])
    row('策略有效时长（s）', [value(r['policy'].get('seconds')) for r in runs])
    row('策略记录数', [r['policy']['samples'] for r in runs])
    for group in ('policy', 'command', 'measured'):
        data = [r['policy'] if group == 'policy' else r['motor'].get('right', {}).get(group, {}) for r in runs]
        for key, unit in [('jerk_rms', 'rad/s³'), ('acceleration_rms', 'rad/s²'), ('boundary_jump', 'rad')]:
            row(group + ' ' + key + '（' + unit + '）', [value(d.get('metrics', {}).get(key)) for d in data])
    for key in ('inference_p50', 'inference_p95', 'observation_to_command_p95', 'policy_interval_p95', 'motor_interval_p95', 'motor_max_gap'):
        row(key + '（ms）', [value(r['responsiveness'][key] * 1000) if r['responsiveness'].get(key) is not None else '—' for r in runs])
    for key in ('policy_gap_count', 'motor_overrun_count', 'underrun_count'):
        row(key, [r['responsiveness'][key] for r in runs])
    row('丢失记录', [json.dumps(r['logging'].get('records_dropped', {})) for r in runs])
    row('异常', [str(r['responsiveness']['run_errors']).replace('|', '/') for r in runs])
    output.write_text('# 部署策略对比\n\n' + '\n'.join(rows) +
                      '\n\n整段日志统计；比较相同场景、运行时长、任务阶段。推理耗时包含传输和客户端调度，首个 chunk 可能包含编译。'
                      '目标下发时延不等于实际运动响应；周期超时不直接等于可见卡顿。离线记录没有真机执行证据。'
                      '同时检查结束状态、丢帧和异常；两组独立运行不能单凭指标证明任务成功率或因果改善。\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--baseline', type=Path, action='append', help='Repeat for legacy and async run directories')
    args = parser.parse_args()
    save_report(args.run, args.baseline)
