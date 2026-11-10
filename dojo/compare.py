"""Compare controllers at each stage of tuning.

Every controller folder can hold up to three versions of one algorithm:

    out_of_box/     the controller as first written, before any tuning
    search/         parameters found by a classical search on that code
    controller.py   the controller as the tuning loop left it

``compare`` scores each version on a set of storms, relative to the
uncontrolled network, and ``plot`` draws the result: one row per algorithm,
one mark per stage.
"""
import json
import pathlib

from dojo import harness, loop, storms

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CONTROLLERS = REPO_ROOT / "dojo" / "controllers"

STAGES = ("out_of_box", "search", "tuned")
LABELS = {
    "out_of_box": "Out of the box",
    "search": "Parameter search",
    "tuned": "Agent loop",
}

# a relative cost above this means a basin flooded: one flooding step costs
# more than a whole uncontrolled storm
FLOODED = 50.0


def stage_files(folder, scenario, version):
    r"""Return ``{stage: (controller path, parameter dict)}`` for the stages a folder has."""
    folder = pathlib.Path(folder)
    tag = "{0}_v{1}".format(scenario, version)
    found = {}

    start = folder / "out_of_box"
    if (start / "controller.py").is_file():
        found["out_of_box"] = (
            start / "controller.py",
            json.loads((start / "params.json").read_text()),
        )
        searched = folder / "search" / (tag + ".json")
        if searched.is_file():
            found["search"] = (
                start / "controller.py",
                json.loads(searched.read_text())["params"],
            )

    tuned = folder / "params" / (tag + ".json")
    if (folder / "controller.py").is_file() and tuned.is_file():
        found["tuned"] = (folder / "controller.py", json.loads(tuned.read_text()))
    return found


def score(controller, params, scenario, version, events, reference):
    r"""Score one controller on *events*, relative to the uncontrolled network."""
    episodes = [
        harness.run_episode(controller, scenario, version=version, params=params, event=event)
        for event in events
    ]
    mean, breakdown = loop.relative_cost(episodes, reference)
    return {
        "relative_cost": mean,
        "flooded_storms": sum(
            1 for item in breakdown.values() if item.get("flood_volume", 0.0) > 0.0
        ),
        "storms": {
            name: item.get("relative") for name, item in breakdown.items()
        },
    }


def compare(scenario, version, storms_path, names=None, controllers=CONTROLLERS):
    r"""Score every stage of every controller on a set of storms.

    Parameters
    ----------
    scenario, version : str
        what to score on
    storms_path : str or pathlib.Path
        JSON file of storms, normally ones no tuning run has seen
    names : sequence of str, optional
        controller folders to include. Defaults to every folder that has
        parameters for this scenario and version
    controllers : str or pathlib.Path
        folder holding the controller folders

    Returns
    -------
    result : dict
        ``{"storms": [...], "controllers": {name: {stage: score}}}`` with
        controllers ordered from best to worst final stage
    """
    events = storms.load(storms_path)
    controllers = pathlib.Path(controllers)
    if names is None:
        names = sorted(p.name for p in controllers.iterdir() if p.is_dir())

    reference = {}
    for event in events:
        card = harness.run_episode(loop.UNCONTROLLED, scenario, version=version, event=event)
        reference[event["name"]] = card["score"]

    scored = {}
    for name in names:
        stages = stage_files(controllers / name, scenario, version)
        if not stages:
            continue
        scored[name] = {
            stage: score(path, params, scenario, version, events, reference)
            for stage, (path, params) in stages.items()
        }

    def final(item):
        for stage in reversed(STAGES):
            if stage in item[1] and item[1][stage]["relative_cost"] is not None:
                return item[1][stage]["relative_cost"]
        return float("inf")

    return {
        "scenario": scenario,
        "version": str(version),
        "storms": [event["name"] for event in events],
        "controllers": dict(sorted(scored.items(), key=final)),
    }


def _cell(value):
    if value is None:
        return "failed"
    if value > FLOODED:
        return "flooded ({0:,.0f})".format(value)
    return "{0:.3f}".format(value)


def table(result):
    r"""Format a comparison for the terminal."""
    lines = [
        "relative cost on {0} (1 = uncontrolled, lower is better)".format(
            ", ".join(result["storms"])
        ),
        "{0:<18}{1:>22}{2:>22}{3:>14}".format("controller", *[LABELS[s] for s in STAGES]),
    ]
    for name, stages in result["controllers"].items():
        cells = [_cell(stages[s]["relative_cost"]) if s in stages else "-" for s in STAGES]
        lines.append("{0:<18}{1:>22}{2:>22}{3:>14}".format(name, *cells))
    return "\n".join(lines)


def plot(result, path):
    r"""Draw the comparison: one row per controller, one mark per stage.

    Costs up to about 1 share a linear axis. Flooded results are several
    orders of magnitude larger and sit on a log axis of their own to the
    right. Needs matplotlib.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(result["controllers"])
    rows = {name: len(names) - 1 - i for i, name in enumerate(names)}
    style = {
        "out_of_box": dict(marker="o", mfc="white", mec="#7a8493", mew=2, ms=10),
        "search": dict(marker="o", mfc="#8a93a3", mec="white", mew=1.5, ms=10),
        "tuned": dict(marker="o", mfc="#2a78d6", mec="white", mew=1.5, ms=12),
    }

    fig, (main, lane) = plt.subplots(
        1, 2, sharey=True, figsize=(9, 1.3 + 0.75 * len(names)),
        gridspec_kw={"width_ratios": [3.2, 1], "wspace": 0.04},
    )
    lane.set_xscale("log")
    lane.set_facecolor("#fbecec")

    any_flood = False
    for name, stages in result["controllers"].items():
        y = rows[name]
        values = {s: stages[s]["relative_cost"] for s in STAGES if s in stages}
        values = {s: v for s, v in values.items() if v is not None}
        calm = [v for v in values.values() if v <= FLOODED]
        wet = [v for v in values.values() if v > FLOODED]
        if calm:
            main.plot([min(calm), 1.05 if wet else max(calm)], [y, y], color="#b9c0cb", lw=1.5, zorder=1)
        if wet:
            any_flood = True
            lane.plot([1e3, max(wet)], [y, y], color="#b9c0cb", lw=1.5, ls=":", zorder=1)
        for stage, value in values.items():
            axis = lane if value > FLOODED else main
            axis.plot([value], [y], ls="none", zorder=3, **style[stage])
            text = "{0:,.0f}".format(round(value, -2)) if value > FLOODED else "{0:.2f}".format(value)
            axis.annotate(
                text, (value, y), xytext=(0, 9), textcoords="offset points",
                ha="center", fontsize=9, fontweight="bold" if stage == "tuned" else "normal",
            )

    main.set_xlim(0, 1.05)
    main.axvline(1.0, color="#b9c0cb", ls="--", lw=1)
    main.set_yticks(list(rows.values()))
    main.set_yticklabels([name.replace("_", " ") for name in rows])
    main.set_ylim(-0.6, len(names) - 0.3)
    main.set_xlabel("Relative cost on held-out storms (1.0 = uncontrolled)")
    main.grid(axis="x", color="#e3e7ed", lw=0.8)
    lane.set_xlim(1e3, 1e6)
    lane.set_xlabel("Flooded (log scale)", color="#c0392b")
    lane.tick_params(axis="y", length=0)
    if not any_flood:
        lane.text(0.5, 0.5, "none", transform=lane.transAxes, ha="center", va="center", color="#7a8493")
    for axis in (main, lane):
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.set_axisbelow(True)

    handles = [
        plt.Line2D([], [], ls="none", label=LABELS[stage], **style[stage]) for stage in STAGES
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(top=0.84, bottom=0.2, left=0.16, right=0.98)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
