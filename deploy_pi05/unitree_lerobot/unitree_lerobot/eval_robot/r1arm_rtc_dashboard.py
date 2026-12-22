#!/usr/bin/env python3
"""Read-only deployment dashboard; incremental log reading runs outside robot control."""
import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


class LogTail:
    def __init__(self, path):
        self.path, self.offset = path, 0
        self.rows = deque(maxlen=20000)

    def read(self):
        if not self.path.exists():
            return self.rows
        if self.path.stat().st_size < self.offset:
            self.offset = 0
            self.rows.clear()
        with self.path.open('rb') as stream:
            stream.seek(self.offset)
            while line := stream.readline():
                if not line.endswith(b'\n'):
                    break
                self.offset = stream.tell()
                try:
                    self.rows.append(json.loads(line))
                except (ValueError, UnicodeDecodeError):
                    continue
        return self.rows


def trajectory(rows, field, rate, window=30.):
    usable = [r for r in rows if r.get(field) is not None and r.get('chunk_id') is not None
              and r.get('control_mode') != 'home']
    if not usable:
        return dict(points=[], metrics={}, samples=0)
    end = usable[-1]['monotonic_time']
    usable = [r for r in usable if r['monotonic_time'] >= end - window]
    times = np.asarray([r['monotonic_time'] for r in usable])
    q = np.asarray([r[field] for r in usable], dtype=float)[:, :7]
    if not np.isfinite(q).all():
        return dict(points=[], metrics={}, samples=0, error='non-finite log data')
    metric = {}
    derivatives = {}
    t, values = times, q
    # Differentiate only contiguous samples; NaNs propagate across pauses and dropped records.
    for order, name in enumerate(('velocity_rms', 'acceleration_rms', 'jerk_rms'), 1):
        dt = np.diff(t)
        good = (dt > .25 / rate) & (dt < 2.5 / rate)
        values = np.diff(values, axis=0) / np.where(good, dt, np.nan)[:, None]
        t = (t[:-1] + t[1:]) / 2
        finite = values[np.isfinite(values)]
        metric[name] = float(np.sqrt(np.mean(finite**2))) if finite.size else None
        stride = max(1, len(t) // 900)
        derivatives[name] = [[float(t[i]-times[0]),
                              *[float(v) if np.isfinite(v) else None for v in values[i]]]
                             for i in range(0, len(t), stride)]
    metric['peak_step'] = float(np.max(np.abs(np.diff(q, axis=0)))) if len(q) > 1 else None
    # Boundary jump is the actual action displacement when the chunk id changes.
    seam = [float(np.linalg.norm(q[i] - q[i-1])) for i in range(1, len(q))
            if usable[i]['chunk_id'] != usable[i-1]['chunk_id'] and times[i] - times[i-1] < .5]
    metric['boundary_jump'] = float(np.mean(seam)) if seam else None
    stride = max(1, len(q) // 900)
    points = [[float(times[i]-times[0]), *q[i].tolist()] for i in range(0, len(q), stride)]
    return dict(points=points, derivatives=derivatives, metrics=metric, samples=len(q), boundaries=len(seam),
                seconds=float(times[-1]-times[0]), unix_time=usable[-1]['unix_time'])


def responsiveness(chunks, policy_rows, motor_rows, events, args):
    hz = float(args.get('frequency', 30))
    interval = float(args.get('execute_chunk_steps', 10)) / hz
    latency = np.asarray([float(r['inference_seconds']) for r in chunks
                          if isinstance(r.get('inference_seconds'), (int, float))
                          and np.isfinite(r['inference_seconds']) and r['inference_seconds'] >= 0])
    p50 = float(np.percentile(latency, 50)) if latency.size else None
    p95 = float(np.percentile(latency, 95)) if latency.size else None
    latency_misses = int(np.count_nonzero(latency > interval)) if latency.size else None
    policy_times = np.asarray([r['monotonic_time'] for r in policy_rows
                               if isinstance(r.get('monotonic_time'), (int, float))
                               and r.get('chunk_id') is not None and r.get('control_mode') != 'home'])
    action_gaps = np.diff(policy_times) if len(policy_times) > 1 else np.asarray([])
    action_gaps = action_gaps[np.isfinite(action_gaps) & (action_gaps > 0)]
    arm_hz = float(args.get('arm_rate', 90))
    arm_period = 1 / arm_hz
    motor_times = np.asarray([r['monotonic_time'] for r in motor_rows
                              if r.get('arm_side', 'right') == 'right'
                              and r.get('chunk_id') is not None
                              and isinstance(r.get('monotonic_time'), (int, float))])
    motor_gaps = np.diff(motor_times) if len(motor_times) > 1 else np.asarray([])
    motor_gaps = motor_gaps[np.isfinite(motor_gaps) & (motor_gaps > 0)]
    first_actions, seen = [], set()
    for row in policy_rows:
        chunk = row.get('chunk_id')
        if chunk is None or chunk in seen or not row.get('policy_command_enabled'):
            continue
        seen.add(chunk)
        observed, sent = row.get('observation_monotonic'), row.get('monotonic_time')
        if isinstance(observed, (int, float)) and isinstance(sent, (int, float)) and sent >= observed:
            first_actions.append(sent - observed)
    failed = [str(r.get('message', '')) for r in events
              if r.get('event') in ('exception', 'motor_worker_error')]

    return dict(first_action_samples=len(first_actions),
                observation_to_command_p95=float(np.percentile(first_actions, 95)) if first_actions else None,
                inference_samples=int(latency.size), inference_p50=p50, inference_p95=p95,
                estimated_p95_delay_ticks=int(np.ceil(p95 * hz)) if p95 is not None else None,
                replan_interval_seconds=interval, replan_margin_seconds=interval-p95 if p95 is not None else None,
                inference_over_interval=int(latency_misses) if latency_misses is not None else None,
                policy_gap_count=int(np.count_nonzero(action_gaps > 1.5/hz)),
                policy_gap_seconds=float(np.sum(np.maximum(action_gaps-1/hz, 0))) if len(action_gaps) else 0.,
                policy_interval_p95=float(np.percentile(action_gaps, 95)) if len(action_gaps) else None,
                motor_samples=int(len(motor_gaps)), motor_interval_p95=float(np.percentile(motor_gaps, 95)) if len(motor_gaps) else None,
                motor_overrun_count=int(np.count_nonzero(motor_gaps > 1.5*arm_period)),
                motor_overrun_seconds=float(np.sum(np.maximum(motor_gaps-arm_period, 0))) if len(motor_gaps) else 0.,
                motor_max_gap=float(np.max(motor_gaps)) if len(motor_gaps) else None,
                underrun_count=sum('underrun' in m.lower() for m in failed),
                rtc_delay_reject_count=sum('RTC delay changed' in m for m in failed),
                run_errors=failed[-5:])


class Dashboard:
    def __init__(self, root):
        self.root = root.resolve()
        self.cache = {}
        self.paths = {}
        self.scanned = 0.
        self.lock = threading.Lock()

    def runs(self):
        if time.monotonic() - self.scanned > 2:
            self.paths = {str(p.parent.relative_to(self.root)): p.parent
                          for p in self.root.rglob('run.json')}
            self.scanned = time.monotonic()
        result = []
        for key, path in sorted(self.paths.items(), reverse=True):
            try:
                meta = json.loads((path / 'run.json').read_text())
            except (OSError, ValueError):
                continue
            args = meta.get('args', {})
            if args.get('mode') not in ('observe', 'execute'):
                continue
            result.append(dict(id=key, mode=args.get('chunk_mode', 'legacy'),
                               started_at=meta.get('started_at'), arm_mode=args.get('arm_mode'),
                               execution='离线预测' if args.get('offline_counterfactual') else args.get('mode'),
                               checkpoint=args.get('checkpoint'),
                               task=args.get('task')))
        return result

    def snapshot(self, key):
        path = self.paths.get(key)
        if path is None or not path.is_relative_to(self.root):
            raise ValueError('Unknown run')
        if key not in self.cache:
            self.cache[key] = {name: LogTail(path / name) for name in
                               ('policy_steps.jsonl', 'motor_steps.jsonl', 'events.jsonl')}
        streams = {name: list(tail.read()) for name, tail in self.cache[key].items()}
        args = json.loads((path / 'run.json').read_text()).get('args', {})
        policy = streams['policy_steps.jsonl']
        motor = streams['motor_steps.jsonl']
        event = streams['events.jsonl']
        latest = policy[-1] if policy else {}
        sides = {}
        for side in ('right', 'left'):
            rr = [r for r in motor if r.get('arm_side', 'right') == side]
            if rr:
                # Both the reference controller and older single-arm logger use model-frame arrays.
                command = next((f for f in ('q_motor_target', 'command_model') if f in rr[-1]), 'q_motor_target')
                measured = next((f for f in ('q_measured', 'measured_model') if f in rr[-1]), 'q_measured')
                sides[side] = dict(command=trajectory(rr, command, args.get('arm_rate', 90)),
                                   measured=trajectory(rr, measured, args.get('arm_rate', 90)))
        chunks = [r for r in event if r.get('event') == 'inference'][-20:]
        slim = [{k: r.get(k) for k in ('chunk_id', 'inference_seconds', 'unix_time', 'rtc',
                                     'chunk_mode', 'raw_ptp')} for r in chunks]
        status = '等待动作'
        if latest:
            status = '执行中' if time.time() - latest['unix_time'] < 2 else '保持 / 已停止'
        return dict(id=key, args=args, status=status, latest=latest, chunks=slim, sides=sides,
                    responsiveness=responsiveness(event, policy, motor, event, args),
                    policy=trajectory(policy, 'target', args.get('frequency', 30)),
                    events=[{k: r.get(k) for k in ('event', 'message', 'unix_time')}
                            for r in event if r.get('event') in ('exception', 'run_end')][-5:])


def serve(args):
    dashboard = Dashboard(args.log_root)
    html = Path(__file__).with_name('r1arm_rtc_dashboard.html').read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            try:
                url = urlparse(self.path)
                if url.path == '/':
                    payload, content = html, 'text/html; charset=utf-8'
                elif url.path == '/api/runs':
                    with dashboard.lock:
                        payload = json.dumps(dashboard.runs()).encode()
                    content = 'application/json'
                elif url.path == '/api/run':
                    with dashboard.lock:
                        dashboard.runs()
                        value = dashboard.snapshot(parse_qs(url.query).get('id', [''])[0])
                    payload, content = json.dumps(value, allow_nan=False).encode(), 'application/json'
                elif url.path == '/api/image':
                    query = parse_qs(url.query)
                    with dashboard.lock:
                        dashboard.runs()
                        key = query.get('id', [''])[0]
                        value = dashboard.snapshot(key)
                        path = dashboard.paths[key]
                        events = dashboard.cache[key]['events.jsonl'].rows
                        last = next((r for r in reversed(events) if r.get('event') == 'inference'), None)
                        if last is None:
                            raise ValueError('No inference image yet')
                        role = query.get('role', ['head'])[0]
                        if role not in ('head', 'wrist'):
                            raise ValueError('Unknown image role')
                        image = (path / last[role + '_image']).resolve()
                        if not image.is_relative_to(path):
                            raise ValueError('Invalid image path')
                        payload = image.read_bytes()
                    content = 'image/png'
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type', content)
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except (ValueError, OSError, KeyError) as exc:
                self.send_error(400, str(exc))

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'RTC dashboard: http://127.0.0.1:{server.server_port} (read-only)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log-root', type=Path, default=ROOT / 'logs')
    parser.add_argument('--port', type=int, default=8766)
    serve(parser.parse_args())
