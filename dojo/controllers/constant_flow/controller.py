"""Constant flow: hold each outlet at a target release.

Ported from the pystorms 2.0 baseline controllers. Each valve is opened just
far enough that the orifice equation gives its target flow at the depth
observed behind it:

    opening = Q_target / (Cd * A * sqrt(2 * g * depth))

A valve's target is piecewise constant in the depth of its own basin, with at
most three bands, so that a basin can release more when it is nearly full.

Parameters
----------
bands : list, one entry per valve
    each entry is a list of at most three ``[lower_depth, target_flow]``
    pairs in rising order of depth. The target of a valve is that of the
    highest band whose lower depth its own basin has reached
cd : float or list of float
    orifice discharge coefficient of each valve, default 1
area : float or list of float
    orifice area of each valve, default 1
"""
import numpy as np

from dojo.contract import Controller as Base

GRAVITY = {"SI": 9.81, "US": 32.2}
MAX_BANDS = 3


def orifice_openings(depths, flows, cd, area, gravity):
    r"""Opening of each valve that releases its target flow at the given depth."""
    depths = np.asarray(depths, dtype=float)
    openings = np.ones(len(flows))
    wet = depths >= 1e-3
    openings[wet] = flows[wet] / (
        cd[wet] * area[wet] * np.sqrt(2.0 * gravity * depths[wet])
    )
    return np.clip(openings, 0.0, 1.0)


def per_valve(value, n_valves):
    r"""A scalar or a list of n_valves numbers, as an array of n_valves."""
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.full(n_valves, float(array))
    if array.shape != (n_valves,):
        raise ValueError("expected one value per valve")
    return array


class Controller(Base):
    tier = "A"

    def reset(self, spec, params):
        n_valves = len(spec["actions"])
        # valve i drains the storage node observed by state i
        if len(spec["states"]) < n_valves:
            raise ValueError("constant flow needs one depth state per valve")
        self.n_valves = n_valves
        bands = params["bands"]
        if len(bands) != n_valves:
            raise ValueError("bands needs {0} entries".format(n_valves))
        self.edges = []
        self.targets = []
        for valve_bands in bands:
            if not 1 <= len(valve_bands) <= MAX_BANDS:
                raise ValueError("a valve takes one to three bands")
            edges = np.asarray([band[0] for band in valve_bands], dtype=float)
            if np.any(np.diff(edges) <= 0.0):
                raise ValueError("bands must be in rising order of depth")
            self.edges.append(edges)
            self.targets.append(
                np.asarray([band[1] for band in valve_bands], dtype=float)
            )
        self.cd = per_valve(params.get("cd", 1.0), n_valves)
        self.area = per_valve(params.get("area", 1.0), n_valves)
        self.gravity = GRAVITY[spec["units"]["system"]]

    def act(self, observation, time):
        depths = np.asarray(observation[: self.n_valves], dtype=float)
        flows = np.empty(self.n_valves)
        for i in range(self.n_valves):
            # the band this valve's own basin is in
            band = np.searchsorted(self.edges[i], depths[i], side="right") - 1
            flows[i] = self.targets[i][max(band, 0)]
        return orifice_openings(depths, flows, self.cd, self.area, self.gravity)
