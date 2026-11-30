"""PPOLiveStd: the std parameter never dies at its clamp, and the lr ceiling holds."""

import sys
from pathlib import Path

import pytest
import torch
from rsl_rl.modules.distribution import GaussianDistribution
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.scripts.live_std import INIT_STD, MAX_LR, PPOLiveStd


class _Actor(nn.Module):
    """The two attributes PPO's constructor reads from an actor, plus a std."""

    is_recurrent = False

    def __init__(self, init_std=INIT_STD, std_range=(0.1, 1.0)):
        super().__init__()
        self.distribution = GaussianDistribution(
            2, init_std=init_std, std_range=std_range
        )
        self.head = nn.Linear(3, 2)


def _alg(lr=5e-3, **actor_kw):
    critic = nn.Linear(3, 1)
    critic.is_recurrent = False
    return PPOLiveStd(_Actor(**actor_kw), critic, storage=None, learning_rate=lr)


def _push(alg, grad, steps):
    """Optimizer steps with a constant gradient on std_param (as PPO's would be)."""
    param = alg.actor.distribution.std_param
    for _ in range(steps):
        alg.optimizer.zero_grad()
        param.grad = torch.full_like(param, grad)
        alg.optimizer.step()
    return param


def test_init_std_is_off_the_cap():
    assert INIT_STD == 0.6
    assert _alg().actor.distribution.std_param.tolist() == pytest.approx([0.6, 0.6])


def test_std_param_never_leaves_the_range_and_stays_trainable():
    alg = _alg()
    lo, hi = alg.std_bounds
    param = _push(alg, -1.0, 2000)  # descent on -1 pushes the std UP, into the cap
    assert param.tolist() == [hi, hi]
    # rsl-rl's clamp passes gradient at the bound (inclusive), so it can come back
    param.grad = None
    std = param.clamp(lo, hi)
    std.sum().backward()
    assert param.grad.tolist() == [1.0, 1.0]
    param = _push(alg, +1.0, 2000)  # and now DOWN, into the floor
    assert param.tolist() == pytest.approx([lo, lo])
    assert lo <= min(param.tolist()) and max(param.tolist()) <= hi
    param = _push(alg, -1.0, 300)  # off the floor again: not dead there either
    assert min(param.tolist()) > lo


def test_a_plain_clamp_would_have_died_at_the_cap():
    """The failure PPOLiveStd exists for: rsl-rl's own std_param above the cap."""
    dist = GaussianDistribution(2, init_std=1.0, std_range=(0.1, 1.0))
    with torch.no_grad():
        dist.std_param.add_(1e-3)  # one Adam step up from init 1.0
    dist.std_param.clamp(0.1, 1.0).sum().backward()
    assert dist.std_param.grad.tolist() == [0.0, 0.0]


def test_an_out_of_range_parameter_is_brought_back_at_construction():
    alg = _alg(init_std=1.0)
    with torch.no_grad():
        alg.actor.distribution.std_param.fill_(1.0038)  # B's dead steering value
    alg = PPOLiveStd(alg.actor, alg.critic, storage=None, learning_rate=1e-4)
    assert alg.actor.distribution.std_param.tolist() == [1.0, 1.0]


def test_the_adaptive_lr_ceiling_holds():
    alg = _alg(lr=1.5e-4)
    # what rsl-rl's KL schedule does when the KL is small: x1.5 per minibatch, max 1e-2
    for _ in range(40):
        alg.learning_rate = min(1e-2, alg.learning_rate * 1.5)
        for group in alg.optimizer.param_groups:
            group["lr"] = alg.learning_rate
        _push(alg, 0.0, 1)
        assert alg.learning_rate <= MAX_LR
        assert all(g["lr"] <= MAX_LR for g in alg.optimizer.param_groups)
    assert alg.learning_rate == MAX_LR
    # below the ceiling the schedule is untouched
    alg.learning_rate = 2e-4
    for group in alg.optimizer.param_groups:
        group["lr"] = 2e-4
    _push(alg, 0.0, 1)
    assert alg.learning_rate == 2e-4


def test_a_non_gaussian_distribution_is_refused():
    class _NoStd(nn.Module):
        is_recurrent = False

        def __init__(self):
            super().__init__()
            self.distribution = nn.Identity()
            self.head = nn.Linear(3, 2)

    critic = nn.Linear(3, 1)
    critic.is_recurrent = False
    with pytest.raises(TypeError, match="std_param"):
        PPOLiveStd(_NoStd(), critic, storage=None)
