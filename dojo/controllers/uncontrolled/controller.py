"""Uncontrolled reference: every asset stays at the setting the network ships with."""
from dojo.contract import Controller as Base


class Controller(Base):
    tier = "A"

    def act(self, observation, time):
        return None
