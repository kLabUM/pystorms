"""Constant flow: hold each outlet at a target release.

Ported from the pystorms 2.0 baseline controllers. Each valve is opened just
far enough that the orifice equation gives its target flow at the depth
observed behind it:

    opening = Q_target / (Cd * A * sqrt(2 * g * depth))

Parameters
----------
flows : list of float
    target release of each valve, in the network's flow unit
cd : float
    orifice discharge coefficient, default 1
area : float
    orifice area, default 1
"""
import numpy as np

from dojo.contract import Controller as Base

GRAVITY = {"SI": 9.81, "US": 32.2}


def orifice_openings(depths, flows, cd, area, gravity):
    r"""Opening of each valve that releases its target flow at the given depth."""
    depths = np.asarray(depths, dtype=float)
    openings = np.ones(len(flows))
    wet = depths >= 1e-3
    openings[wet] = flows[wet] / (cd * area * np.sqrt(2.0 * gravity * depths[wet]))
    return np.clip(openings, 0.0, 1.0)


class Controller(Base):
    tier = "A"

    def reset(self, spec, params):
        n_valves = len(spec["actions"])
        # valve i drains the storage node observed by state i
        if len(spec["states"]) < n_valves:
            raise ValueError("constant flow needs one depth state per valve")
        self.n_valves = n_valves
        self.flows = np.asarray(params["flows"], dtype=float)
        if self.flows.shape != (n_valves,):
            raise ValueError("flows needs {0} entries".format(n_valves))
        self.cd = float(params.get("cd", 1.0))
        self.area = float(params.get("area", 1.0))
        self.gravity = GRAVITY[spec["units"]["system"]]

    def act(self, observation, time):
        depths = observation[: self.n_valves]
        return orifice_openings(depths, self.flows, self.cd, self.area, self.gravity)
