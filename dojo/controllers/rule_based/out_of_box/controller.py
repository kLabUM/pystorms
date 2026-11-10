"""Rule based control: each valve follows the level of its own basin.

Out of the box this is the rule from Rimer et al. (2023): a basin's outlet is
opened as far as the basin is full, so a half full basin has a half open valve.

Parameters
----------
start : float
    filling degree at which a valve starts to open
full : float
    filling degree at which a valve is fully open
"""
import numpy as np

from dojo.contract import Controller as Base


class Controller(Base):
    tier = "A"

    def reset(self, spec, params):
        self.n_valves = len(spec["actions"])
        self.max_depths = np.array(
            [state["max_depth"] for state in spec["states"][: self.n_valves]], dtype=float
        )
        self.start = float(params.get("start", 0.0))
        self.full = float(params.get("full", 1.0))

    def act(self, observation, time):
        filling = np.asarray(observation[: self.n_valves], dtype=float) / self.max_depths
        span = max(self.full - self.start, 1e-6)
        return np.clip((filling - self.start) / span, 0.0, 1.0)
