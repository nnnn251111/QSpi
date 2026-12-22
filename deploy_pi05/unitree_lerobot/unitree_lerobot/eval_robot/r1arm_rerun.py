"""R1Arm diagnostics: live async logger sink and hardware-free JSONL conversion."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


class R1ArmRerun:
    def __init__(self, output, *, spawn=False, dual=False, image_keys=None):
        import rerun as rr
        import rerun.blueprint as bp
        self.rr = rr
        self.dual = dual
        self.origin = None
        self.rec = rr.RecordingStream('r1arm_act_diagnostics')
        if spawn:
            self.rec.spawn(connect=False, memory_limit='500MB')
        sinks = [rr.FileSink(str(output))]
        if spawn:
            sinks.append(rr.GrpcSink())
        self.rec.set_sinks(*sinks)
        sides = ('right', 'left') if dual else ('',)
        views = [bp.TimeSeriesView(origin=f'/{side}/joints/J{i}' if side else f'/joints/J{i}',
                                  name=f'{side} J{i} (rad)') for side in sides for i in range(1, 8)]
        image_roles = [key.rsplit('.', 1)[-1] for key in image_keys] if image_keys else ['head', 'wrist']
        self.rec.send_blueprint(bp.Blueprint(bp.Vertical(
            bp.Horizontal(*(bp.Spatial2DView(origin='/images/' + role) for role in image_roles)),
            bp.Grid(*views, grid_columns=2),
            bp.Horizontal(*(bp.TimeSeriesView(origin=f'/{side}/gripper' if side else '/gripper',
                                              name=f'{side} Gripper (model units)') for side in sides),
                          bp.TimeSeriesView(origin='/diagnostics', name='Timing / errors')),
            row_shares=[2, 5, 2])))
        self.rec.log('/notes', rr.TextDocument(
            'All curves use the same monotonic clock. GT = dataset action; ACT = prediction; '
            'command = limited motor command; feedback = measured joint position. '
            'Images are the actual inference inputs, updated once per chunk. '
            'Gripper values are model units, not radians. No FK/end-effector position is inferred.'), static=True)

    def scalar(self, path, value):
        self.rec.log(path, self.rr.Scalars(float(value)))

    def vector(self, name, values, side=None):
        if values is None:
            return
        for i, value in enumerate(values):
            current_side = ('right' if i < 8 else 'left') if len(values) == 16 else side
            index = i % 8
            path = f'/joints/J{index+1}' if index < 7 else '/gripper'
            if current_side and (getattr(self, 'dual', False) or len(values) == 16):
                path = '/' + current_side + path
            self.scalar(f'{path}/{name}', value)

    def record(self, kind, p):
        if kind == 'console':
            return
        t = p.get('monotonic_time')
        if t is None:
            return
        if self.origin is None:
            self.origin = t
        self.rec.set_time('elapsed', duration=t-self.origin)
        if kind == 'policy':
            for name, key in [('GT', 'gt'), ('ACT_raw', 'raw_action'), ('ACT', 'target'),
                              ('input_state', 'state'), ('feedback_policy', 'robot_state')]:
                self.vector(name, p.get(key))
            if p.get('gt') is not None:
                self.vector('prediction_error', np.asarray(p['target'])-np.asarray(p['gt']))
            for key in ('select_seconds', 'loop_work_seconds', 'overrun_seconds', 'chunk_id', 'chunk_step'):
                if p.get(key) is not None:
                    self.scalar('/diagnostics/'+key, p[key])
        elif kind == 'control':
            for name, key in [('command', 'command_model'), ('feedback', 'measured_model'), ('motor_target', 'target_model')]:
                self.vector(name, p.get(key), p.get('arm_side'))
            self.vector('tracking_error', np.asarray(p['target_model'])-np.asarray(p['measured_model']), p.get('arm_side'))
            self.vector('limit_error', np.asarray(p['command_model'])-np.asarray(p['target_model']), p.get('arm_side'))
        elif kind == 'chunk':
            images = p.get('images') or {role: p[role+'_rgb'] for role in ('head', 'wrist')}
            for role, rgb in images.items():
                self.rec.log('/images/'+role.rsplit('.', 1)[-1], self.rr.Image(rgb))
        elif kind == 'events':
            self.rec.log('/events', self.rr.TextLog(str(p.get('event', 'event'))))

    def close(self):
        self.rec.flush()
        self.rec.disconnect()


def convert(folder, output, *, spawn=False):
    records = []
    for kind, filename in [('policy', 'policy_steps.jsonl'), ('control', 'motor_steps.jsonl'), ('events', 'events.jsonl')]:
        path = folder / filename
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            try:
                p = json.loads(line)
            except json.JSONDecodeError:
                continue  # An interrupted run can leave a partial final line.
            records.append((p.get('monotonic_time', 0), kind, p))
    metadata = json.loads((folder / 'run.json').read_text()) if (folder / 'run.json').exists() else {}
    sink = R1ArmRerun(output, spawn=spawn, dual=len(metadata.get('joint_names', ())) == 16,
                      image_keys=metadata.get('image_keys'))
    try:
        for _, kind, p in sorted(records, key=lambda item: item[0]):
            sink.record(kind, p)
            if kind == 'events' and p.get('event') == 'inference':
                images = {}
                for role, relative in (p.get('image_files') or {role: p.get(role+'_image') for role in ('head', 'wrist')}).items():
                    bgr = cv2.imread(str(folder / relative)) if relative else None
                    if bgr is not None:
                        images[role] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if images:
                    sink.record('chunk', {**p, 'images': images})
    finally:
        sink.close()
    print(f'[rerun] saved {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize existing R1Arm logs without opening hardware')
    parser.add_argument('--log-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--spawn', action='store_true')
    args = parser.parse_args()
    convert(args.log_dir, args.output or args.log_dir / 'diagnostics.rrd', spawn=args.spawn)
