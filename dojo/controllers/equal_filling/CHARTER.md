# Charter: equal filling degree

**What it is.** The basins share a total release according to how full each
is relative to the others. Fuller basins release more and emptier basins hold
back, so storage fills evenly across the system.

**Must stay true**

- A total release is divided among the basins, and each basin's share is set
  by its filling degree relative to the average.
- A basin's setting therefore depends on the other basin as well as itself.
- No integrators, no rates of change, no stored history.
- No model, prediction or optimisation inside the controller.

**You may**

- Tune the tolerance and the law that turns filling imbalance into shares.
- Make the total release a static function of the average filling degree,
  with at most four numbers, for example releasing more when the system as a
  whole is nearly full.
- Tune the conversion from a flow share to a valve opening.

**Out of the box.** Algorithm 1 of Rimer et al. (2023), with the total release
set to the outlet threshold.
