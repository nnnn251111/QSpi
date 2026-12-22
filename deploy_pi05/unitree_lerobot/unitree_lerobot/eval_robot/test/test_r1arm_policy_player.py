"""Deterministic delayed replies: no robot and no network."""
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

from unitree_lerobot.eval_robot import r1arm_pi05_player as module


class Pool:
    def __init__(self, **kwargs):
        self.calls = []
    def submit(self, fn, obs):
        future = Future()
        self.calls.append((future, obs))
        return future
    def shutdown(self, **kwargs):
        pass


def fixture(monkeypatch):
    now = [100.]
    monkeypatch.setattr(module.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(module, 'ThreadPoolExecutor', Pool)
    policy = SimpleNamespace(args=SimpleNamespace(frequency=30., execute_chunk_steps=10, max_action_age=1.),
        chunk_id=-1, action_lower=np.full(16, -100.), action_upper=np.full(16, 100.),
        wire_actions=lambda result: result['actions'], wire_observation=lambda frame: frame,
        connection=SimpleNamespace(infer=lambda obs: None))
    frame = dict(state=np.zeros(16), observation_monotonic=now[0])
    return module.AsyncPolicyPlayer(policy), now, frame


def test_delayed_reply_discards_elapsed_actions_without_blocking(monkeypatch):
    player, now, frame = fixture(monkeypatch)
    assert player.select(frame) is None
    frame['state'][:] = 99
    assert not player.pool.calls[0][1]['state'].any()
    player.pool.calls[0][0].set_result({'actions': np.repeat(np.arange(50)[:, None], 16, axis=1)})
    now[0] += .1
    selected = player.select(frame)
    assert selected['chunk_step'] == 3
    np.testing.assert_array_equal(selected['target'], np.full(16, 3))
    assert all(k >= 4 for k in player.actions)
    player.reset()
    assert not player.actions
    player.close()


def test_pause_generation_never_replays_pre_pause_reply(monkeypatch):
    player, now, frame = fixture(monkeypatch)
    assert player.select(frame) is None
    old_future = player.pool.calls[0][0]
    player.reset()
    old_future.set_result({'actions': np.ones((50, 16))})
    now[0] += .2
    assert player.select(frame) is None
    assert not player.actions
    assert len(player.pool.calls) == 2
    player.close()


def test_expired_reply_is_not_reused(monkeypatch):
    player, now, frame = fixture(monkeypatch)
    player.select(frame)
    player.pool.calls[0][0].set_result({'actions': np.ones((50, 16))})
    now[0] += 1.1
    with pytest.raises(TimeoutError):
        player.select(frame)
    player.close()


def test_replan_interval_keeps_future_actions_available_while_next_reply_is_pending(monkeypatch):
    player, now, frame = fixture(monkeypatch)
    player.select(frame)
    player.pool.calls[0][0].set_result({'actions': np.ones((50, 16))})
    now[0] += .34
    selected = player.select(frame)
    assert selected['chunk_step'] == 10
    assert len(player.pool.calls) == 2  # Replan every ten ticks, without an empty queue gap.
    assert len(player.actions) <= 50
    player.close()
