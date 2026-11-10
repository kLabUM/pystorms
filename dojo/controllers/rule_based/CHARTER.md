# Charter: rule based control

**What it is.** A fixed set of if-then rules. Each valve's setting is looked
up from the current depths through thresholds and fixed levels, with no
memory and no calculation of flows.

**Must stay true**

- The setting is a function of the current observation only: piecewise
  constant or piecewise linear in filling degree.
- No integrators, no rates of change, no stored history. One hysteresis latch
  per valve is the only state allowed.
- No orifice equation or other hydraulic formula. That is constant flow.
- No model, prediction or optimisation inside the controller.

**You may**

- Give each basin its own rule.
- Add breakpoints, up to eight numbers per valve.
- Let a rule look at the other basin's depth, for example to hold back while
  the neighbour is releasing.

**Out of the box.** The rule from Rimer et al. (2023): a valve is open as far
as its basin is full.
