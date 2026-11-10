"""Equal filling degree, as tuned for the pystorms 2.0 baselines.

Starts from the constant flow openings and then opens the valves of basins
that are fuller than average and closes those that are emptier:

    opening = constant_flow_opening + gain * (filling - mean(filling))

where filling is the observed depth over the basin's maximum depth. The 2.0
baseline read the true depth from the simulator for the filling degree; here
it comes from the observation, like everything else the controller knows.

Parameters
----------
flows : list of float
    target release of each valve, in the network's flow unit
gain : float
    how strongly a valve responds to its basin's filling imbalance
cd, area : float
    orifice discharge coefficient and area, default 1
"""
import numpy as np

from dojo.contract import Controller as Base

GRAVITY = {"SI": 9.81, "US": 32.2}


class Controller(Base):
    tier = "A"

    def reset(self, spec, params):
        n_valves = len(spec["actions"])
        if len(spec["states"]) < n_valves:
            raise ValueError("equal filling needs one depth state per valve")
        self.n_valves = n_valves
        self.flows = np.asarray(params["flows"], dtype=float)
        if self.flows.shape != (n_valves,):
            raise ValueError("flows needs {0} entries".format(n_valves))
        self.gain = float(params["gain"])
        self.cd = float(params.get("cd", 1.0))
        self.area = float(params.get("area", 1.0))
        self.gravity = GRAVITY[spec["units"]["system"]]
        self.max_depths = np.array(
            [state["max_depth"] for state in spec["states"][:n_valves]], dtype=float
        )

    def act(self, observation, time):
        depths = np.asarray(observation[: self.n_valves], dtype=float)

        openings = np.ones(self.n_valves)
        wet = depths >= 1e-3
        openings[wet] = self.flows[wet] / (
            self.cd * self.area * np.sqrt(2.0 * self.gravity * depths[wet])
        )
        openings = np.clip(openings, 0.0, 1.0)

        filling = depths / self.max_depths
        openings = openings + self.gain * (filling - filling.mean())
        return np.clip(openings, 0.0, 1.0)
