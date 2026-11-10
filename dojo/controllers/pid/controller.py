"""Local PID level control: each valve holds its own basin at a setpoint.

The error is how far the basin's filling degree is above its setpoint. Each
valve has its own setpoint, deadband, gains and output bias. The gains are
scheduled in two bands of the valve's own error: one set while the basin is
below its setpoint and another once it is above.

How the terms are used:

- Inside the deadband the proportional term sees no error, so the opening is
  the bias: a small steady release.
- Below the deadband the proportional gain is small and negative, so the valve
  is a little wider when the basin is low and the release stays steady while
  the basin fills.
- Above the deadband the proportional and integral terms open the valve and
  hold the level at the top of the deadband for any inflow. The integral
  unwinds whenever the level is below the top of the deadband.
- The derivative term acts on the measured rate of change and only in the
  upper band, so in the upper half of the deadband it opens the valve in
  proportion to how fast the basin is rising. This slows a fast-rising basin
  before it reaches the level where the hold begins.

Parameters
----------
Every parameter is either one number for all valves or a list with one number
per valve.

setpoint : float
    target filling degree, the middle of the deadband
deadband : float
    half-width of the error deadband, in filling degree
bias : float
    opening while the basin is inside the deadband
kp_low : float
    proportional gain below the setpoint
kp_high : float
    proportional gain above the setpoint
ki : float
    integral gain, opening per unit of filling degree per second. It integrates
    the error measured from the top of the deadband and is kept between zero
    and fully open (anti-windup), so it cannot wind down while a basin fills
    and only ever adds opening
kd_low : float
    derivative gain below the setpoint, in seconds
kd_high : float
    derivative gain above the setpoint, in seconds
d_filter : float
    weight of the newest sample in the first-order filter on the derivative,
    between 0 and 1; 1 is no filter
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
        self.setpoint = self._per_valve(params, "setpoint", 0.5)
        self.deadband = self._per_valve(params, "deadband", 0.0)
        self.bias = self._per_valve(params, "bias", 0.0)
        self.kp_low = self._per_valve(params, "kp_low", 2.0)
        self.kp_high = self._per_valve(params, "kp_high", 2.0)
        self.ki = self._per_valve(params, "ki", 0.0)
        self.kd_low = self._per_valve(params, "kd_low", 0.0)
        self.kd_high = self._per_valve(params, "kd_high", 0.0)
        self.d_filter = self._per_valve(params, "d_filter", 1.0)
        self.integral = np.zeros(self.n_valves)
        self.derivative = np.zeros(self.n_valves)
        self.last_error = None
        self.last_time = None

    def _per_valve(self, params, name, default):
        value = np.asarray(params.get(name, default), dtype=float)
        return np.broadcast_to(value, (self.n_valves,)).copy()

    def act(self, observation, time):
        filling = np.asarray(observation[: self.n_valves], dtype=float) / self.max_depths
        error = filling - self.setpoint
        # error deadband for the proportional term
        acting = np.sign(error) * np.maximum(np.abs(error) - self.deadband, 0.0)

        if self.last_time is not None:
            dt = (time - self.last_time).total_seconds()
            if dt > 0.0:
                # the integral builds above the deadband and unwinds below its top;
                # anti-windup: the integral term stays between 0 and 1 opening
                self.integral = np.clip(
                    self.integral + self.ki * (error - self.deadband) * dt, 0.0, 1.0
                )
                rate = (error - self.last_error) / dt
                self.derivative += self.d_filter * (rate - self.derivative)
        self.last_error = error
        self.last_time = time

        upper = error > 0.0
        kp = np.where(upper, self.kp_high, self.kp_low)
        kd = np.where(upper, self.kd_high, self.kd_low)
        openings = self.bias + kp * acting + self.integral + kd * self.derivative
        return np.clip(openings, 0.0, 1.0)
