"""Nonblocking 30 Hz player; infer at intervals, expire actions on their original timeline."""
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np


class AsyncPolicyPlayer:
    def __init__(self, policy):
        self.policy = policy
        self.args = policy.args
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='r1-pi05-inference')
        self.pending = None
        self.generation = 0
        self.origin = None
        self.next_request = 0
        self.actions = {}
        self.history = {}
        self.rtc = getattr(self.args, 'chunk_mode', 'legacy') == 'rtc'
        self.started_playback = False
        self.delay_steps = getattr(self.args, 'rtc_delay_steps', 5)

    def reset(self):
        self.generation += 1
        self.origin = None
        self.next_request = 0
        self.actions.clear()
        self.history.clear()
        self.started_playback = False
        self.delay_steps = getattr(self.args, 'rtc_delay_steps', 5)

    def select(self, frame):
        now = time.monotonic()
        if self.origin is None:
            self.origin = now
        step = int((now - self.origin) * self.args.frequency + 1e-6)
        for key in list(self.actions):
            if key < step:
                # Keep the previous plan even when scheduling skips a playback tick.
                self.history[key] = self.actions.pop(key)
        if self.pending is not None and self.pending[4].done():
            generation, requested, observed, source_frame, future, rtc_requested = self.pending
            self.pending = None
            result = future.result()  # Transport failures reach the caller; no stale retry.
            if generation == self.generation:
                if result.get('qspi_initialized') is True:
                    if not self.policy.connection.metadata.get('qspi_contract') or self.started_playback or 'actions' in result:
                        raise ValueError('Unexpected QSpi initialization acknowledgement')
                    # No old initialization image may produce a motor command; capture a fresh frame next tick.
                    self.origin=None
                    self.next_request=0
                    self.actions.clear()
                    return None
                age = now - observed
                if age > self.args.max_action_age:
                    raise TimeoutError('Inference response exceeded --max-action-age')
                raw = self.policy.wire_actions(result)
                if rtc_requested:
                    ack = result.get('r1arm_rtc', {})
                    if ack.get('version') != 1 or ack.get('mode') != 'guided':
                        raise RuntimeError('Server did not acknowledge guided RTC')
                    actual_delay = max(0, step - requested)
                    if actual_delay >= ack['horizon']:
                        raise TimeoutError('RTC response arrived beyond its guided prefix; holding')
                    self.delay_steps = max(self.args.rtc_delay_steps, actual_delay)
                    result['r1arm_rtc'] = dict(ack, actual_delay=actual_delay)
                self.policy.chunk_id += 1
                first = True
                for index, action in enumerate(raw):
                    key = requested + index
                    if key < step:
                        continue
                    self.actions[key] = dict(
                        raw=action.copy(), target=np.clip(action, self.policy.action_lower, self.policy.action_upper),
                        raw_chunk=raw if first else None, chunk_id=self.policy.chunk_id, chunk_step=index,
                        select_seconds=age, inference_started=observed,
                        server_timing=result.get('server_timing', result.get('policy_timing')),
                        rtc=result.get('r1arm_rtc'),
                        observed_at=observed, source_frame=source_frame)
                    first = False
        if self.pending is None and step >= self.next_request:
            observed = frame.get('observation_monotonic', now)
            # Copy arrays before the camera buffers or caller can mutate them.
            saved = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in frame.items()}
            obs = self.policy.wire_observation(saved)
            observation_step = int(np.floor((observed - self.origin) * self.args.frequency + 1e-6))
            rtc_requested = False
            if self.rtc:
                prefix = np.tile(saved['state'], (50, 1))
                valid = 0
                for index in range(50):
                    old = self.actions.get(observation_step + index) or self.history.get(observation_step + index)
                    if old is None:
                        break
                    prefix[index] = old['target']
                    valid += 1
                if self.started_playback and valid < self.args.rtc_prefix_horizon:
                    raise TimeoutError('RTC previous plan no longer covers the prefix horizon; holding')
                horizon = min(valid, self.args.rtc_prefix_horizon)
                if horizon:
                    if horizon <= self.delay_steps:
                        raise TimeoutError('RTC prefix must extend beyond its delay; holding')
                    obs['_r1arm_rtc'] = dict(prefix=prefix, delay=self.delay_steps,
                                             horizon=horizon, max_guidance=self.args.rtc_max_guidance)
                    rtc_requested = True
            self.pending = (self.generation, observation_step, observed, saved,
                            self.pool.submit(self.policy.connection.infer, obs), rtc_requested)
            self.next_request = step + self.args.execute_chunk_steps
        selected = self.actions.pop(step, None)
        if selected is not None and now - selected['observed_at'] > self.args.max_action_age:
            self.actions.clear()
            raise TimeoutError('Queued action expired')
        if selected is not None:
            self.started_playback = True
            self.history[step] = selected
        elif self.rtc and self.started_playback:
            raise TimeoutError('RTC action buffer underrun; no stale action replayed')
        for key in list(self.history):
            if key < step - 50:
                del self.history[key]
        return selected

    def close(self):
        self.reset()
        self.pool.shutdown(wait=True, cancel_futures=True)
