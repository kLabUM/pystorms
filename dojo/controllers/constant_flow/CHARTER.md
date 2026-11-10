# Charter: constant flow

**What it is.** Each valve is opened just far enough, by the orifice
equation, to release a fixed target flow at the depth observed behind it.

**Must stay true**

- Every opening comes from the orifice equation and a target flow.
- A valve's target depends only on its own basin, never on the other basin.
  Coordinating basins is equal filling.
- No integrators, no rates of change, no stored history.
- No model, prediction or optimisation inside the controller.

**You may**

- Tune each valve's target, discharge coefficient and area.
- Make a valve's target piecewise constant in its own basin's depth, with at
  most three bands per valve, for example a higher release when nearly full.

**Out of the box.** The outlet threshold split equally between the valves.
