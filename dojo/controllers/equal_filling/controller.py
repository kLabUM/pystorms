"""Equal filling degree, after Rimer et al. (2023), Algorithm 1.

The basins share a total release. Each basin starts from an equal share and
gains or loses release in proportion to how far its filling degree is above
or below the average, so a fuller basin releases more and an emptier basin
holds back. The shift grows with the average filling degree: balance matters
as the basins near full and little while they are nearly empty. The total
release is a static function of the average filling
degree: a base release while the system has room, rising in a straight line
once the system as a whole is nearly full. Each share is turned into a valve
opening with the orifice equation, using the head left after the water
standing downstream of the valve is taken off the basin depth. The same
depth is taken off before the filling degree is worked out, so a basin
counts as empty when it holds only water it cannot release.

Parameters
----------
release : float
    total flow to release across the basins while the system has room, in
    the network's flow unit
knee : float
    average filling degree above which the total release starts to rise
full_release : float
    total release when the average filling degree is 1; between the knee and
    full the release rises in a straight line
balance : float
    flow moved towards a basin per unit of filling degree above the average
    when the system is full, in the network's flow unit; the shift is scaled
    by the average filling degree
tailwater : list of float
    depth of water standing downstream of each valve, in the network's
    length unit; 0 for a valve that discharges freely. A basin cannot drain
    below it, so it is taken off both the head and the filling degree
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
        self.knee = float(params["knee"])
        self.full_release = float(params["full_release"])
        self.balance = float(params["balance"])
        self.tailwater = np.array(params["tailwater"], dtype=float)
        self.usable_depths = self.max_depths - self.tailwater
        self.gravity = GRAVITY[spec["units"]["system"]]

    def act(self, observation, time):
        depths = np.asarray(observation[: self.n_valves], dtype=float)
        # filling degree counts only the depth a basin can actually draw down
        filling = np.clip((depths - self.tailwater) / self.usable_depths, 0.0, None)
        average = filling.mean()
        release = self.total_release(average)

        # an equal share, shifted towards the basins fuller than the average
        claim = release / self.n_valves + self.balance * average * (filling - average)
        claim = np.maximum(claim, 0.0)

        openings = np.zeros(self.n_valves)
        total = claim.sum()
        if total <= 0.0:
            return openings
        flows = release * claim / total
        heads = depths - self.tailwater
        driven = heads > 0.0
        openings[driven] = flows[driven] / np.sqrt(2.0 * self.gravity * heads[driven])
        # with no head to spare the valve cannot pass too much: open it fully
        openings[~driven & (flows > 0.0) & (depths > 0.0)] = 1.0
        return np.clip(openings, 0.0, 1.0)

    def total_release(self, average):
        """Static rule: hold the base release until the knee, then release more
        as the system as a whole nears full."""
        if average <= self.knee:
            return self.release
        rise = (average - self.knee) / (1.0 - self.knee)
        return self.release + (self.full_release - self.release) * rise
