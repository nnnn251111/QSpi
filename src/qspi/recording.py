"""Bounded CPU-only recording; no encoding or disk I/O on inference/control threads."""
import json
from pathlib import Path
import queue
import re
import threading
import time

import numpy as np


def run_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,96}', value):
        raise ValueError('Invalid recording run ID')
    return value


class Writer:
    def __init__(self, root, write, capacity=8):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.write = write
        self.queue = queue.Queue(capacity)
        self.accepted = self.written = self.dropped = 0
        self.errors = []
        self.closed = False
        self.thread = threading.Thread(target=self._loop, name='qspi-disk-writer', daemon=True)
        self.thread.start()

    def submit(self, value):
        if self.closed:
            self.dropped += 1
            return False
        try:
            self.queue.put_nowait(value)
            self.accepted += 1
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _loop(self):
        while True:
            value = self.queue.get()
            if value is None:
                break
            try:
                self.write(value)
                self.written += 1
            except Exception as exc:
                if len(self.errors) < 10:
                    self.errors.append(f'{type(exc).__name__}: {exc}')
        self._summary()

    def _summary(self):
        try:
            (self.root/'recording_summary.json').write_text(json.dumps(dict(
                accepted=self.accepted, written=self.written, dropped=self.dropped,
                errors=self.errors, complete=self.closed and not self.errors and not self.dropped), indent=2))
        except OSError as exc:
            print(f'[QSpi recording] Cannot save summary: {exc}', flush=True)

    def close(self):
        if not self.closed:
            self.closed = True
            self.queue.put(None)  # Drain only after inference/control has stopped.
            self.thread.join()


class InferenceRecorder:
    def __init__(self, root, ui_root=None):
        self.root = Path(root)
        self.ui_root = ui_root
        self.sequence = 0
        self.writer = Writer(root, self._write)

    def submit(self, rgb, enhanced, masks, metadata):
        value = (self.sequence, rgb.copy(), None if enhanced is None else enhanced.copy(),
                 {k: v.copy() for k, v in masks.items()}, json.loads(json.dumps(metadata)))
        self.sequence += 1
        return self.writer.submit(value)

    def _write(self, value):
        index, rgb, enhanced, masks, metadata = value
        stem = f'{index:08d}'
        payload = dict(raw=rgb, **masks)
        if enhanced is not None:
            payload['policy'] = enhanced
        np.savez_compressed(self.root/f'{stem}.npz', **payload)
        metadata['arrays'] = f'{stem}.npz'
        (self.root/f'{stem}.json').write_text(json.dumps(metadata, ensure_ascii=False))
        if self.ui_root is not None and enhanced is not None:
            from qspi.frontend import publish
            publish(self.ui_root, rgb, enhanced, masks, metadata)
        elif self.ui_root is not None:
            self.ui_root.mkdir(parents=True, exist_ok=True)
            temporary = self.ui_root/'status.tmp.json'
            temporary.write_text(json.dumps(metadata, ensure_ascii=False))
            temporary.replace(self.ui_root/'status.json')

    def close(self):
        self.writer.close()


class CameraRecorder:
    """Sample both existing camera readers on a separate thread, encode on another."""
    def __init__(self, root, provider, fps=30):
        if fps <= 0:
            raise ValueError('Recording FPS must be positive')
        self.root, self.provider, self.fps = Path(root), provider, fps
        self.video = self.timestamps = None
        self.index = 0
        self.last_head = None
        self.sampling_errors = []
        self.sampling_error_count = 0
        self.stop = threading.Event()
        self.writer = Writer(root, self._write)
        self.thread = threading.Thread(target=self._sample, name='qspi-camera-sampler', daemon=True)
        (self.root/'recording.json').write_text(json.dumps(dict(fps=fps, started_monotonic=time.monotonic(),
            time_basis='camera monotonic timestamps; same-host inference only',
            video='cameras.mp4', layout='head_left | wrist_right', codec='mp4v, display recording')))

    def start(self):
        self.thread.start()

    def _sample(self):
        deadline = time.monotonic()
        while not self.stop.is_set():
            try:
                head, head_time, wrist, wrist_time = self.provider()
                for image in (head, wrist):
                    if image.shape != (480,640,3) or image.dtype != np.uint8:
                        raise ValueError('Expected 640x480 RGB cameras')
                meta = dict(monotonic_time=time.monotonic(), head_timestamp=float(head_time),
                    wrist_timestamp=float(wrist_time), camera_skew_seconds=abs(head_time-wrist_time),
                    repeated_head=head_time == self.last_head)
                self.writer.submit((head.copy(), wrist.copy(), meta))
                self.last_head = head_time
            except Exception as exc:
                self.sampling_error_count += 1
                if len(self.sampling_errors) < 10:
                    self.sampling_errors.append(str(exc))
            deadline += 1/self.fps
            if deadline < time.monotonic()-1/self.fps:
                deadline = time.monotonic()
            self.stop.wait(max(0., deadline-time.monotonic()))

    def _write(self, value):
        import cv2
        head, wrist, metadata = value
        if self.video is None:
            cv2.setNumThreads(1)  # Small camera conversions must not create a competing CPU thread pool.
            self.video = cv2.VideoWriter(str(self.root/'cameras.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                         self.fps, (1280,480))
            if not self.video.isOpened():
                raise OSError('Cannot open camera video encoder')
            self.timestamps = (self.root/'camera_frames.jsonl').open('x')
        self.video.write(cv2.cvtColor(np.hstack((head,wrist)), cv2.COLOR_RGB2BGR))
        metadata['video_frame'] = self.index
        self.timestamps.write(json.dumps(metadata)+'\n')
        self.timestamps.flush()
        self.index += 1

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join()
        self.writer.close()
        if self.video is not None:
            self.video.release()
        if self.timestamps is not None:
            self.timestamps.close()
        (self.root/'sampling_summary.json').write_text(json.dumps(dict(frames=self.index,
            errors=self.sampling_errors, error_count=self.sampling_error_count,
            complete=self.index > 0 and self.sampling_error_count == 0,
            ended_monotonic=time.monotonic()), indent=2))
