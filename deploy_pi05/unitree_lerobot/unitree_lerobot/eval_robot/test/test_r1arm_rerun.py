"""Verify diagnostic channels distinguish prediction, limits and physical feedback."""
import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location('r1arm_rerun_test', Path(__file__).parents[1] / 'r1arm_rerun.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_motor_and_policy_use_shared_clock_and_distinct_values():
    class Recording:
        def __init__(self):
            self.times = []
        def set_time(self, timeline, **kwargs):
            self.times.append((timeline, kwargs['duration']))
    sink = module.R1ArmRerun.__new__(module.R1ArmRerun)
    sink.origin = None
    sink.rec = Recording()
    values = {}
    sink.scalar = lambda path, value: values.__setitem__(path, float(value))
    sink.record('policy', dict(monotonic_time=10, target=np.ones(8), raw_action=np.ones(8), gt=np.zeros(8)))
    sink.record('control', dict(monotonic_time=10.02, target_model=np.ones(7),
                              command_model=np.full(7, .8), measured_model=np.full(7, .6)))
    assert values['/joints/J2/GT'] == 0
    assert values['/joints/J2/ACT'] == 1
    assert values['/joints/J2/command'] == .8
    assert values['/joints/J2/feedback'] == .6
    assert np.isclose(values['/joints/J2/tracking_error'], .4)
    assert np.isclose(values['/joints/J2/limit_error'], -.2)
    assert np.isclose(sink.rec.times[1][1], .02)
