"""Validated RTC websocket extension. Prefixes use absolute physical model units."""
import time

import numpy as np

RTC_CONTRACT = dict(version=1, mode='guided', action_space='absolute_model', schedule='exp')


def validate_context(context, dim):
    prefix = np.asarray(context['prefix'], dtype=np.float32)
    if prefix.shape != (50, dim) or not np.isfinite(prefix).all():
        raise ValueError(f'RTC prefix must be finite (50,{dim}) absolute targets')
    delay, horizon = context['delay'], context['horizon']
    guidance = context['max_guidance']
    if (type(delay) is not int or type(horizon) is not int
            or not 0 <= delay <= horizon <= 50):
        raise ValueError('RTC requires integer 0 <= delay <= horizon <= 50')
    if not np.isfinite(guidance) or not 0 < guidance <= 100:
        raise ValueError('RTC max guidance must be in (0,100]')
    return dict(prefix=prefix, delay=delay, horizon=horizon, max_guidance=float(guidance))


class RTCPolicy:
    def __init__(self, policy, dim):
        self.policy, self.dim = policy, dim

    @property
    def metadata(self):
        return {**self.policy.metadata, 'r1arm_rtc': RTC_CONTRACT}

    def infer(self, obs):
        obs = dict(obs)
        context = obs.pop('_r1arm_rtc', None)
        started = time.monotonic()
        if context is None:
            return self.policy.infer(obs)
        context = validate_context(context, self.dim)
        result = self.policy.infer(obs, rtc=context)
        result['r1arm_rtc'] = dict(version=1, mode='guided', delay=context['delay'],
                                 horizon=context['horizon'], seconds=time.monotonic() - started)
        return result
