"""Equal filling degree, as published in Rimer et al. (2023), Algorithm 1.

The basins share a total release. A basin that is fuller than the average
gets a share in proportion to how far above the average it is, a basin that
is emptier than the average holds its water, and basins within a tolerance of
the average share the release equally. Each share is turned into a valve
opening with the orifice equation.

Parameters
----------
release : float
    total flow to release across the basins, in the network's flow unit
tolerance : float
    band of filling degree around the average within which basins count as
    balanced
"""
import numpy as np

from dojo.contract import Controller as Base

GRAVITY = {"SI": 9.81, "US": 32.2}


class Controller(Base):
    tier = "A"

    def reset(self, spec, params):
        self.n_valves = len(spec["actions"])
        self.max_depths = np.array(
            [state["max_depth"] for state in spec["states"][: self.n_valves]], dtype=float
        )
        self.release = float(params["release"])
        self.tolerance = float(params["tolerance"])
        self.gravity = GRAVITY[spec["units"]["system"]]

    def act(self, observation, time):
        depths = np.asarray(observation[: self.n_valves], dtype=float)
        filling = depths / self.max_depths
        average = filling.mean()

        # how much of the release each basin claims
        claim = filling - average
        balanced = np.abs(claim) <= self.tolerance
        claim[claim < -self.tolerance] = 0.0
        claim[balanced] = average

        openings = np.zeros(self.n_valves)
        total = claim.sum()
        if total <= 0.0:
            return openings
        wet = depths > 0.0
        flows = self.release * claim / total
        openings[wet] = flows[wet] / np.sqrt(2.0 * self.gravity * depths[wet])
        return np.clip(openings, 0.0, 1.0)
