"""PPO whose action-std parameter stays trainable, with a lower adaptive-lr ceiling.

Why (maintenance report 2026-10-14-steering-std): rsl-rl's ``GaussianDistribution``
computes ``std = std_param.clamp(lo, hi)``. Outside ``[lo, hi]`` the clamp passes no
gradient, so once ``std_param`` crosses a bound it never comes back. The camera specs
start it *on* the 1.0 cap (``init_std`` 1.0, ``std_range`` (0.1, 1.0)). One net-upward
Adam step in the first update is therefore enough to pin it for the whole run: the
steering std is dead at the cap in 74 of 81 camera runs, and in final_d1, A and B.
B's speed std is dead at the 0.1 floor.

Separately, rsl-rl's KL-adaptive schedule multiplies the lr by 1.5 per minibatch up to a
hardcoded 1e-2. In the first updates that ramp lets the action means jump past +-1. The
policy then drives at full lock and full throttle, every sample is clipped, and the
gradient goes flat (a failed take-off).

:class:`PPOLiveStd` changes three things and copies no rsl-rl code:

- the camera specs that use it set ``init_std`` = :data:`INIT_STD` (0.6), off the cap;
- an optimizer post-step hook clamps ``std_param`` back into ``std_range`` after every
  step, so the parameter always sits where the clamp passes gradient
  (``lo <= p <= hi``) and can never die at either bound;
- an optimizer pre-step hook caps the adaptive lr at :data:`MAX_LR` (1e-3).

Use it with ``Algo(cls=PPOLiveStd, ...)`` and
``distribution={"std_range": (0.1, 1.0), "init_std": INIT_STD}``.
"""

from __future__ import annotations

import torch
from rsl_rl.algorithms import PPO

#: initial action std (both dims): off the 1.0 cap, where the first update decides
INIT_STD = 0.6
#: ceiling for rsl-rl's KL-adaptive lr (rsl-rl hardcodes 1e-2)
MAX_LR = 1e-3


class PPOLiveStd(PPO):
    """rsl-rl PPO with a never-dead std parameter and a lower adaptive-lr ceiling.

    The forward clamp is rsl-rl's own. The two hooks only act around
    ``optimizer.step()``, so the PPO maths, the checkpoint layout and the export path
    are unchanged.

    Attributes:
        max_lr: Ceiling applied to the adaptive learning rate before every step.
    """

    max_lr: float = MAX_LR

    def __init__(self, actor, critic, storage, **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        dist = self.actor.distribution
        param = getattr(dist, "std_param", None)
        if param is None:
            raise TypeError(
                "PPOLiveStd needs rsl-rl's GaussianDistribution with std_type='scalar' "
                f"(a learnable std_param); got {type(dist).__name__}"
            )
        lo, hi = dist.std_range
        self.std_bounds = (float(lo), float(hi))

        def cap_lr(optimizer, args, kwargs) -> None:
            self.learning_rate = min(self.learning_rate, self.max_lr)
            for group in optimizer.param_groups:
                group["lr"] = min(group["lr"], self.max_lr)

        def keep_std_in_range(optimizer, args, kwargs) -> None:
            with torch.no_grad():
                param.clamp_(lo, hi)

        self.optimizer.register_step_pre_hook(cap_lr)
        self.optimizer.register_step_post_hook(keep_std_in_range)
        # a resumed or hand-set parameter outside the range is brought back at once
        keep_std_in_range(self.optimizer, (), {})
