"""Rule based control: each valve is looked up from the level of its own basin.

Every valve has its own rule curve, a short table of breakpoints. The setting
is read off the table by straight lines between the breakpoints. The tables
say, in words:

- nearly empty (below the first breakpoint): as wide open as when full, since
  a shallow basin cannot release more than its share whatever the valve does
- filling: close down as the level rises, so the release stays modest
- above the spill point (the third breakpoint): open up again, so the basin
  spills through the valve and not over the top

The gap between the spill point and full is freeboard. It is there for the
moment a basin arrives at its spill point with the valve nearly closed while
a lot of water is coming in. A valve may watch a neighbouring basin to judge
that: both basins get the same rain, so a neighbour standing just above its
own spill point means little is coming in, and a neighbour standing high above
it means a lot is. While the neighbour is spilling, the watching valve moves
its own spill point up by as much as half its freeboard: all of that when the
neighbour is just spilling, none of it once the neighbour stands halfway
between its spill point and full. A latch keeps the raised
spill point after the neighbour stops spilling, until the basin has drained
back below its normal spill point, so the extra water is let go slowly.

Parameters
----------
curves : list, one entry per valve
    each entry has ``filling`` (rising filling degrees, ending at 1 for full)
    and ``setting`` (the valve opening at each of them): four breakpoints, so
    eight numbers per valve. An entry may also name ``neighbour``, the index
    of the valve whose basin it watches.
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
        self.curves = [
            (np.asarray(curve["filling"], dtype=float), np.asarray(curve["setting"], dtype=float))
            for curve in params["curves"]
        ]
        self.neighbour = [curve.get("neighbour") for curve in params["curves"]]
        self.raised = [False] * self.n_valves  # the one latch per valve

    def act(self, observation, time):
        filling = np.asarray(observation[: self.n_valves], dtype=float) / self.max_depths
        settings = []
        for i in range(self.n_valves):
            breakpoints, levels = self.curves[i]
            level = filling[i]
            j = self.neighbour[i]
            if j is not None:
                spill = breakpoints[-2]
                room = 0.5 * (breakpoints[-1] - spill)
                over = filling[j] - self.curves[j][0][-2]
                self.raised[i] = bool(over >= 0.0 or (self.raised[i] and level >= spill))
                if self.raised[i]:
                    # full raise when the neighbour is just spilling, none once it
                    # stands halfway between its own spill point and full
                    halfway = 0.5 * (self.curves[j][0][-1] - self.curves[j][0][-2])
                    shift = room * min(max(1.0 - max(over, 0.0) / halfway, 0.0), 1.0)
                    level = level - min(max(level - spill, 0.0), shift)
            if level < breakpoints[0]:
                settings.append(levels[-1])  # nearly empty: as wide as when full
            else:
                settings.append(np.interp(level, breakpoints, levels))
        return np.clip(settings, 0.0, 1.0)
