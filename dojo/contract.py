"""The controller contract.

A controller is a class named ``Controller`` in a file of its own. The harness
builds it, calls ``reset`` once before the event and ``act`` once per control
interval. The observation handed to ``act`` is all a controller learns about
the network while the event runs: it never holds the scenario or the simulator.
"""
import hashlib
import importlib.util
import pathlib

# What a controller is allowed to know. Only the tier A channel (observations)
# exists so far; the tier is recorded with every score so results can be
# ranked within a tier.
#
#   A  observed states only
#   B  A plus a rainfall forecast
#   C  B plus a model of the system
#   D  C plus training episodes (learned policies)
TIERS = ("A", "B", "C", "D")


class Controller:
    r"""Base class for dojo controllers.

    Attributes
    ----------
    tier : str
        the information tier the controller needs, one of ``TIERS``
    """

    tier = "A"

    def reset(self, spec, params):
        r"""Prepare for an event.

        Parameters
        ----------
        spec : dict
            the scenario as :func:`dojo.spec.describe` reports it: states,
            actions, units and the control interval
        params : dict
            the controller's tunable parameters
        """

    def act(self, observation, time):
        r"""Choose the settings for the next control interval.

        Parameters
        ----------
        observation : ndarray
            the observed states, in the order of ``spec["states"]``. At levels
            2 and 3 these are the degraded readings
        time : datetime.datetime
            the simulation clock

        Returns
        -------
        actions : array or None
            one setting per entry of ``spec["actions"]``, each within its
            bounds. None leaves every asset as it is
        """
        raise NotImplementedError


def file_sha256(path):
    r"""Hex digest of a file's contents."""
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def load_controller(path):
    r"""Import the file at *path* and return an instance of its ``Controller``.

    Parameters
    ----------
    path : str or pathlib.Path
        python file defining a class named ``Controller``

    Returns
    -------
    controller : object
        with ``reset``, ``act`` and a ``tier`` in ``TIERS``
    """
    path = pathlib.Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError("no controller file at {0}".format(path))

    name = "dojo_controller_{0}".format(file_sha256(path)[:12])
    module_spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)

    cls = getattr(module, "Controller", None)
    if cls is None:
        raise AttributeError("{0} does not define a class named Controller".format(path))

    controller = cls()
    for method in ("reset", "act"):
        if not callable(getattr(controller, method, None)):
            raise TypeError("the Controller in {0} has no {1} method".format(path, method))

    tier = getattr(controller, "tier", None)
    if tier not in TIERS:
        raise ValueError(
            "the Controller in {0} declares tier {1!r}; it must be one of {2}".format(
                path, tier, ", ".join(TIERS)
            )
        )
    return controller
