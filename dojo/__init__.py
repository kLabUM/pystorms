"""The pystorms dojo.

A harness for evaluating stormwater control algorithms under one contract, so
that every algorithm sees the same information and is scored the same way.
See ``dojo/README.md``.
"""
from dojo.contract import Controller, TIERS, load_controller
from dojo.spec import describe
from dojo.harness import evaluate, run_episode

__all__ = ["Controller", "TIERS", "load_controller", "describe", "evaluate", "run_episode"]
