"""Asynchronous diagnostic recording for real R1Arm ACT deployment."""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _snapshot(value: Any) -> Any:
    """Freeze mutable arrays before handing them to the writer thread."""
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: _snapshot(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_snapshot(item) for item in value]
    return value


class _Tee:
    def __init__(self, stream: Any, recorder: RunLog) -> None:
        self.stream = stream
        self.recorder = recorder

    def write(self, text: str) -> int:
        result = self.stream.write(text)
        if text:
            self.recorder._enqueue("console", text)
        return result

    def flush(self) -> None:
        self.stream.flush()

    def __getattr__(self, name: str) -> Any:
        # Preserve isatty/fileno/encoding for interactive hardware confirmation.
        return getattr(self.stream, name)


class RunLog:
    """Record observations, predictions and motor commands without disk I/O in control loops.

    The bounded queue never blocks producers. Any dropped records or writer
    errors are explicitly reported in summary.json and on the terminal.
    JSONL/console files are flushed every second so incomplete runs remain useful.
    """

    def __init__(self, root: Path, metadata: dict[str, Any], *, queue_size: int = 4096, rerun: bool = False, rerun_spawn: bool = True) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.path = root.expanduser().resolve() / f"{stamp}_{os.getpid()}"
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / "chunks").mkdir()
        self._rerun = None
        self._rerun_errors = []
        if rerun:
            import importlib.util
            spec = importlib.util.spec_from_file_location("r1arm_rerun", Path(__file__).with_name("r1arm_rerun.py"))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._rerun = module.R1ArmRerun(self.path / "diagnostics.rrd", spawn=rerun_spawn,
                                           dual=len(metadata.get("joint_names", ())) == 16,
                                           image_keys=metadata.get("image_keys"))
        (self.path / "run.json").write_text(
            json.dumps(
                {"schema_version": 1, "started_at": datetime.now().astimezone().isoformat(),
                 "time_basis": "unix_time and monotonic_time are seconds; camera timestamps use monotonic_time",
                 "arm_units": "positions: radians; velocity: radians/second",
                 **metadata},
                default=_json_default, indent=2, ensure_ascii=False,
            ) + "\n", encoding="utf-8",
        )
        (self.path / "README.txt").write_text(
            "R1Arm ACT 部署诊断日志\n"
            "run.json: 启动参数、命令、关节顺序和时间单位。\n"
            "console.log: 终端输出及异常堆栈。\n"
            "events.jsonl: 启动、按键、推理耗时、相机时间戳、模型统计及标定内容。\n"
            "policy_steps.jsonl: 每个策略周期的观测、原始预测、裁剪后目标、跟随误差。\n"
            "motor_steps.jsonl: 回初始姿态后，每个电机控制周期的目标、限速后的实际下发指令、反馈。\n"
            "chunks/chunk_XXXXXX.npz: state(D)、raw(chunk_size,D)、clipped(chunk_size,D)，D=8或16。\n"
            "chunks/*.png: 本次推理实际使用的全部相机 RGB 图像；events.jsonl 的 image_files 给出对应关系。\n"
            "summary.json: 正常退出时的记录数量、丢失记录和写盘错误；缺失时可能未正常结束。\n"
            "chunk_id 从 0 开始，每次推理递增；chunk_step 从 0 开始。\n"
            "使用 monotonic_time 对齐数据；电机反馈是下发本周期指令前读到的状态。\n"
            "observe 模式不会执行策略目标；实际电机指令以 motor_steps.jsonl 为准。\n"
            "机械臂关节角度单位为 rad；夹爪数值使用模型坐标，不能按角度解释。\n",
            encoding="utf-8",
        )
        self._files = {
            name: (self.path / filename).open("w", encoding="utf-8")
            for name, filename in {
                "console": "console.log", "events": "events.jsonl",
                "policy": "policy_steps.jsonl", "control": "motor_steps.jsonl",
            }.items()
        }
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._counts: Counter = Counter()
        self._dropped: Counter = Counter()
        self._errors: list[str] = []
        self._lock = threading.Lock()
        self._closed = False
        self._failed = False
        self._stdout = sys.stdout
        self._stderr = sys.stderr
        self._thread = threading.Thread(target=self._writer, name="r1arm-run-log", daemon=True)
        self._thread.start()

    def __enter__(self) -> RunLog:
        sys.stdout = _Tee(self._stdout, self)
        sys.stderr = _Tee(self._stderr, self)
        print(f"[log] recording to {self.path}", flush=True)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc is not None:
            self.record("events", event="exception", exception_type=type(exc).__name__, message=str(exc))
            self._enqueue("console", "".join(traceback.format_exception(exc_type, exc, tb)))
        status = "completed" if exc is None else "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
        self.record("events", event="run_end", status=status)
        sys.stdout, sys.stderr = self._stdout, self._stderr
        self.close(status=status)
        print(f"[log] saved to {self.path}", flush=True)

    def _enqueue(self, kind: str, payload: Any) -> None:
        with self._lock:
            if self._closed or self._failed:
                self._dropped[kind] += 1
                return
        try:
            self._queue.put_nowait((kind, payload))
        except queue.Full:
            with self._lock:
                self._dropped[kind] += 1

    def record(self, stream: str, **payload: Any) -> None:
        self._enqueue(stream, _snapshot({
            "unix_time": time.time(), "monotonic_time": time.monotonic(), **payload,
        }))

    def save_chunk(
        self, chunk_id: int, *, state: np.ndarray, head_rgb: np.ndarray,
        wrist_rgb: np.ndarray, raw: np.ndarray, clipped: np.ndarray,
        **details: Any,
    ) -> None:
        self._enqueue("chunk", _snapshot({
            "chunk_id": chunk_id, "unix_time": time.time(), "monotonic_time": time.monotonic(),
            "state": state, "head_rgb": head_rgb, "wrist_rgb": wrist_rgb,
            "raw": raw, "clipped": clipped, **details,
        }))

    def _write_chunk(self, payload: dict[str, Any]) -> None:
        stem = f"chunk_{payload['chunk_id']:06d}"
        folder = self.path / "chunks"
        np.savez_compressed(
            folder / f"{stem}.npz", state=payload["state"],
            raw=payload["raw"], clipped=payload["clipped"],
        )
        images = payload.get("images") or {"head": payload["head_rgb"], "wrist": payload["wrist_rgb"]}
        image_files = {}
        for key, rgb in images.items():
            role = key.rsplit(".", 1)[-1]
            role = "head" if role == "head_left" else "wrist" if len(images) == 2 and role.startswith("wrist_") else role
            if not cv2.imwrite(str(folder / f"{stem}_{role}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Cannot save {role} image for {stem}")
            image_files[key] = f"chunks/{stem}_{role}.png"
        info = {key: value for key, value in payload.items()
                if key not in {"state", "raw", "clipped", "head_rgb", "wrist_rgb", "images"}}
        info.update(
            event="inference", arrays=f"chunks/{stem}.npz",
            image_files=image_files,
            head_image=next(iter(image_files.values())), wrist_image=list(image_files.values())[-1],
            raw_ptp=np.ptp(payload["raw"], axis=0),
            clipped_ptp=np.ptp(payload["clipped"], axis=0),
            clipped_first20_ptp=np.ptp(payload["clipped"][:20], axis=0),
            clipped_last_first=payload["clipped"][-1] - payload["clipped"][0],
            clipped_elements=int(np.count_nonzero(np.abs(payload["raw"] - payload["clipped"]) > 1e-7)),
        )
        self._files["events"].write(json.dumps(info, default=_json_default, ensure_ascii=False) + "\n")

    def _writer_error(self, exc: Exception) -> None:
        with self._lock:
            if self._failed:
                return
            self._failed = True
            self._errors.append(f"{type(exc).__name__}: {exc}")
        print(f"[log] writer failed: {exc}; see log summary", file=self._stderr, flush=True)

    def _writer(self) -> None:
        last_flush = time.monotonic()
        while True:
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                item = "flush"
            if item is None:
                break
            if item != "flush":
                kind, payload = item
                if self._failed:
                    with self._lock:
                        self._dropped[kind] += 1
                else:
                    try:
                        if kind == "chunk":
                            self._write_chunk(payload)
                        elif kind == "console":
                            self._files[kind].write(payload)
                        else:
                            self._files[kind].write(json.dumps(payload, default=_json_default, ensure_ascii=False) + "\n")
                        self._counts[kind] += 1
                        if self._rerun is not None:
                            try:
                                self._rerun.record(kind, payload)
                            except Exception as exc:
                                self._rerun_errors.append(str(exc))
                                print(f"[rerun] visualization disabled: {exc}; JSONL recording continues", file=self._stderr)
                                try:
                                    self._rerun.close()
                                except Exception as close_exc:
                                    self._rerun_errors.append(str(close_exc))
                                self._rerun = None
                    except Exception as exc:
                        with self._lock:
                            self._dropped[kind] += 1
                        self._writer_error(exc)
            if time.monotonic() - last_flush >= 1.0:
                try:
                    for handle in self._files.values():
                        handle.flush()
                except Exception as exc:
                    self._writer_error(exc)
                last_flush = time.monotonic()

    def close(self, *, status: str = "completed") -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        # Hardware has already stopped before the context manager drains the queue.
        self._queue.put(None)
        self._thread.join()
        if self._rerun is not None:
            try:
                self._rerun.close()
            except Exception as exc:
                self._rerun_errors.append(str(exc))
        for handle in self._files.values():
            try:
                handle.close()
            except Exception as exc:
                self._writer_error(exc)
        summary = {"status": status, "ended_at": datetime.now().astimezone().isoformat(),
                   "records_written": dict(self._counts), "records_dropped": dict(self._dropped),
                   "writer_errors": self._errors, "rerun_errors": self._rerun_errors}
        try:
            (self.path / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
        except Exception as exc:
            self._writer_error(exc)
        if self._dropped:
            print(f"[log] records dropped: {dict(self._dropped)}", file=self._stderr, flush=True)
