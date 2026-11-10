"""Storm events.

A scenario ships with one event. A storm replaces that event's rainfall, so a
controller can be tuned on some storms and scored on others it has not seen.

Provisional: only scenarios driven by a single rainfall time series are
supported (theta), and the storm is a list of intensities at the rain gauge's
own interval.
"""
import json
import os
import pathlib
import re

import pystorms.networks

# scenario -> name of the rainfall time series in its network
RAIN_SERIES = {"theta": "T"}


def load(path):
    r"""Read a list of storms from a JSON file.

    Each storm is ``{"name": str, "intensities": [float, ...]}``.
    """
    storms = json.loads(pathlib.Path(path).read_text())
    names = [storm["name"] for storm in storms]
    if len(set(names)) != len(names):
        raise ValueError("storm names repeat in {0}".format(path))
    for storm in storms:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", storm["name"]):
            raise ValueError("storm name {0!r} must be letters, digits, - or _".format(storm["name"]))
        if not storm["intensities"] or min(storm["intensities"]) < 0:
            raise ValueError("storm {0!r} needs non negative intensities".format(storm["name"]))
    return storms


def write_network(scenario, storm):
    r"""Write a copy of the scenario's network driven by *storm*.

    Parameters
    ----------
    scenario : str
        scenario name
    storm : dict
        ``{"name": str, "intensities": [float, ...]}``, one intensity per
        rain gauge interval starting when the event starts

    Returns
    -------
    path : str
        the network, in the pystorms cache directory
    """
    if scenario not in RAIN_SERIES:
        raise NotImplementedError(
            "storms are only available for {0} so far".format(", ".join(RAIN_SERIES))
        )
    series = RAIN_SERIES[scenario]
    source = pathlib.Path(pystorms.networks.load_network(scenario)).read_text()

    head, marker, rest = source.partition("[TIMESERIES]")
    if not marker:
        raise ValueError("no [TIMESERIES] section in the {0} network".format(scenario))
    body, bracket, tail = rest.partition("\n[")

    kept = [
        line
        for line in body.splitlines()
        if line.strip() and (line.lstrip().startswith(";") or line.split()[0] != series)
    ]
    rain = [
        "{0}                           {1:02d}:00      {2:.4f}".format(series, hour, value)
        for hour, value in enumerate(storm["intensities"])
    ]
    body = "\n" + "\n".join(kept + rain) + "\n"

    path = os.path.join(
        pystorms.networks.cache_dir(), "{0}_{1}.inp".format(scenario, storm["name"])
    )
    pathlib.Path(path).write_text(head + marker + body + bracket + tail)
    return path
