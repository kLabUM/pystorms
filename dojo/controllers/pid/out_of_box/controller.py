"""Local PID level control: each valve holds its own basin at a setpoint.

The error is how far the basin's filling degree is above its setpoint. Out of
the box this is proportional only: closed at or below the setpoint and fully
open when the basin is full.

Parameters
----------
setpoint : float
    target filling degree of every basin
kp : float
    proportional gain, opening per unit of filling degree
ki : float
    integral gain, opening per unit of filling degree per second
kd : float
    derivative gain, opening per unit of filling degree per second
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
        self.setpoint = float(params.get("setpoint", 0.5))
        self.kp = float(params.get("kp", 2.0))
        self.ki = float(params.get("ki", 0.0))
        self.kd = float(params.get("kd", 0.0))
        self.integral = np.zeros(self.n_valves)
        self.last_error = None
        self.last_time = None

    def act(self, observation, time):
        filling = np.asarray(observation[: self.n_valves], dtype=float) / self.max_depths
        error = filling - self.setpoint

        derivative = np.zeros(self.n_valves)
        if self.last_time is not None:
            dt = (time - self.last_time).total_seconds()
            if dt > 0.0:
                self.integral += error * dt
                derivative = (error - self.last_error) / dt
        self.last_error = error
        self.last_time = time

        openings = self.kp * error + self.ki * self.integral + self.kd * derivative
        return np.clip(openings, 0.0, 1.0)
