# Charter: local PID level control

**What it is.** Each valve runs its own PID loop that holds its basin's
filling degree at a setpoint. The opening is the sum of a proportional, an
integral and a derivative term on the error.

**Must stay true**

- Each valve's opening is a PID function of the error between its own basin's
  measured filling degree and a constant setpoint.
- A valve never uses the other basin's depth.
- No orifice equation or other hydraulic formula, no model, no prediction, no
  optimisation inside the controller.

**You may**

- Give each valve its own gains and setpoint.
- Add anti-windup, a filter on the derivative, an output bias and an error
  deadband.
- Schedule the gains in at most two bands of the valve's own error.

**Out of the box.** Proportional only: closed at half full, open when full.
