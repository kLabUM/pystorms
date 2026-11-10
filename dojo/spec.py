"""Machine readable description of a scenario.

This is what a controller is told before an event starts, and what an agent
reads to orient itself. It holds nothing that changes during the event.
"""
import inspect

import pyswmm

import pystorms

SCENARIOS = ("theta", "alpha", "beta", "gamma", "delta", "epsilon", "zeta")

# seconds between control decisions unless the caller asks otherwise. The 2.0
# baseline controllers act every five minutes.
DEFAULT_CONTROL_INTERVAL = 300.0


def scenario_class(name):
    r"""Return the scenario class called *name*."""
    if name not in SCENARIOS:
        raise ValueError(
            "unknown scenario {0!r}; choose from {1}".format(name, ", ".join(SCENARIOS))
        )
    return getattr(pystorms.scenarios, name)


def _summary(doc):
    r"""The opening lines and the Notes of a scenario docstring."""
    if not doc:
        return ""
    head = doc.split("\nParameters\n")[0].strip()
    notes = ""
    if "\nNotes\n" in doc:
        notes = doc.split("\nNotes\n")[1].lstrip("-\n").strip()
    return "\n\n".join(part for part in (head, notes) if part)


def _link_kind(link):
    for kind in ("orifice", "pump", "weir", "outlet", "conduit"):
        if getattr(link, "is_{0}".format(kind))():
            return kind
    return "link"


def spec_from_env(env, control_interval=DEFAULT_CONTROL_INTERVAL):
    r"""Describe a scenario that is already open.

    Parameters
    ----------
    env : pystorms scenario
        an open scenario
    control_interval : float
        seconds between control decisions

    Returns
    -------
    spec : dict
        JSON serialisable description of the scenario
    """
    sim = env.env.sim
    nodes = pyswmm.Nodes(sim)
    links = pyswmm.Links(sim)

    states = []
    for entry in env.config["states"]:
        state = {"id": entry[0], "attribute": entry[1]}
        if len(entry) > 2:
            state["pollutant"] = entry[2]
        if entry[1] in ("depthN", "volumeN", "flooding", "inflow", "pollutantN"):
            # what an operator knows about the asset the sensor sits on
            state["max_depth"] = float(nodes[entry[0]].full_depth)
        states.append(state)

    actions = [
        {"id": ID, "kind": _link_kind(links[ID]), "low": 0.0, "high": 1.0}
        for ID in env.config["action_space"]
    ]

    return {
        "scenario": env.config["name"],
        "version": env.version,
        "level": env.level,
        "description": _summary(inspect.getdoc(type(env))),
        "units": {"system": sim.system_units, "flow": sim.flow_units},
        "start": sim.start_time.isoformat(),
        "end": sim.end_time.isoformat(),
        "control_interval": float(control_interval),
        "states": states,
        "actions": actions,
        "performance_targets": [
            {"id": entry[0], "attribute": entry[1]}
            for entry in env.config["performance_targets"]
        ],
    }


def describe(scenario, version="1", level="1", control_interval=DEFAULT_CONTROL_INTERVAL):
    r"""Describe a scenario.

    Opens the scenario to read the static properties of its network and closes
    it again, so no other scenario may be open in this process.

    Parameters
    ----------
    scenario : str
        scenario name
    version, level : str
        as for the scenario itself
    control_interval : float
        seconds between control decisions

    Returns
    -------
    spec : dict
    """
    with scenario_class(scenario)(version=version, level=level) as env:
        return spec_from_env(env, control_interval)
