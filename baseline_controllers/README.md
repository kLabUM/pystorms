# Baseline controllers

Reference controllers for the pystorms scenarios, from
[Dantzer et al. (2026)](https://doi.org/10.1061/JWRMD5.WRENG-7336). Use them to
answer one question: *is my controller better than a simple, well tuned one?*

Each controller is a few lines of arithmetic. Its parameters were tuned by
Bayesian optimization, and the tuned values are stored here, so you can run
every baseline without tuning anything yourself.

New to pystorms? Read the example in the [main README](../README.md#example)
first. A scenario gives you `env.state()` (sensor readings), takes
`env.step(actions)` (openings between 0 and 1) and scores the run with
`env.performance()`. **Lower performance is better.**

In this document an *asset* is anything a controller can move: a valve, an
orifice or a weir.

## The controllers

| Controller | Setting | What it does | Tuned parameters |
| --- | --- | --- | --- |
| Uncontrolled | `"uncontrolled"` | Every asset stays fully open (delta differs, see below). This is the reference the others are compared to. | None |
| Constant flow | `"constant-flow"` | Each asset tries to release a fixed target flow. Every five minutes the opening is set from the measured depth `h` with the orifice equation, `opening = Q_target / (Cd * A * sqrt(2 * g * h))`, limited to 0 to 1. | One target flow per asset |
| Equal filling | `"equal-filling"` | Constant flow plus feedback. A basin that is fuller than the network average opens more, an emptier one closes: `opening += gain * (filling - mean filling)`, where filling is depth divided by full depth. | The target flows and one gain |
| Structural | `"structural"` | alpha only. No real-time control at all: orifices stay fully open and weirs are fixed at their tuned positions. Shows what a one-time design change achieves. | The weir positions |
| Static plus rule | `"static-plus-rule"` | delta only. Weirs are fixed at tuned positions, as in structural, and the infiltration valve follows the depth in basin C: closed below a lower depth, fully open above an upper depth, linear in between. | The weir positions and the two depths |
| Proportional outflow | `"prop-outflow"` | delta only. Static plus rule, and each weir also opens or closes in proportion to the spare capacity at the outlet: `opening = tuned position + gain * (outflow limit - outflow)`. The outflow limit is the one in delta's objective. The adjustment is skipped while a basin is close to its depth limits. | The static plus rule parameters and one gain |

## Which controller runs on which scenario

| Scenario | Controllers | Versions with tuned parameters | Units | Introduction |
| --- | --- | --- | --- | --- |
| [theta](theta) | uncontrolled, constant flow, equal filling | 1 and 2 | m, m³/s | [notebook](../tutorials/Scenario_Theta.ipynb) |
| [alpha](alpha) | uncontrolled, structural, constant flow, equal filling | 2 | ft, cfs | [notebook](../tutorials/Scenario_Alpha.ipynb) |
| [gamma](gamma) | uncontrolled, constant flow, equal filling | 2 | ft, cfs | [notebook](../tutorials/Scenario_Gamma.ipynb) |
| [delta](delta) | uncontrolled, static plus rule, proportional outflow | 2 | ft, cfs | [notebook](../tutorials/Scenario_Delta.ipynb) |
| [epsilon](epsilon) | uncontrolled, constant flow, equal filling | 1 and 2 | ft, cfs | [notebook](../tutorials/Scenario_Epsilon.ipynb) |

The shared controllers are adapted to each network:

- **alpha** has five orifices and five weirs. Constant flow and equal filling
  act on the orifices only; the weirs stay at tuned positions. Filling is
  measured against the depth at which the weir overflows, not the full depth.
- **epsilon** is controlled with weirs. Its constant flow controller holds a
  tuned water depth over each weir instead of a flow, and its equal filling
  controller evens out the weir openings and also reacts to the pollutant
  (TSS) concentration at the outlet. No opening goes below 0.09.
- **delta** acts on a weighted average of the current and previous readings,
  which smooths the sensor noise of difficulty levels 2 and 3. Its
  uncontrolled case is not fully open: the weirs sit at their tuned positions
  and the infiltration valve is held almost closed (0.05).
- For **theta version 2** and **epsilon version 2** the tuned equal filling
  gain is zero. Equal filling then has no feedback and behaves as constant
  flow with its own set of targets.

## Run a baseline in four steps

**1. Get the code.** This folder is in the GitHub repository, not in the
`pip` package.

```bash
git clone https://github.com/kLabUM/pystorms.git
cd pystorms
pip install pystorms matplotlib dill
```

**2. Choose what to run.** Open
`baseline_controllers/<scenario>/evaluate_baseline_controllers.py` and set the
variables at the top. The shipped values differ between scenarios, so set them
every time.

| Variable | Meaning | Values |
| --- | --- | --- |
| `evaluating` (`control_scenario` in theta) | The controller | A setting from the first table, for example `"equal-filling"` |
| `version` | Scenario version | `"1"` or `"2"`, see the table above |
| `level` | Difficulty level: how faulty the sensors and valves are | `"1"`, `"2"` or `"3"` |
| `plot` (not in theta) | Also draw the figures | `True` or `False` |

Versions and levels are explained in the
[main README](../README.md#scenario-versions).

**3. Run it.** The script finds its own folder, so you can start it from
anywhere. Replace `theta` with your scenario.

```bash
python baseline_controllers/theta/evaluate_baseline_controllers.py
```

**4. Read the result.** The script prints a lot while it runs. The score is
the number under one of these labels, near the end of the output:

| Scenario | Label before the score | Results folder |
| --- | --- | --- |
| theta | `performance:` | `theta/v<version>/` |
| alpha, gamma, epsilon | `cost:` | `<scenario>/v<version>/lev<level>/results/` |
| delta | `performance of:  <controller>` | `delta/v<version>/lev<level>/results/` |

For example, theta with `control_scenario = "constant-flow"`, `version = "2"`
and `level = "1"` ends with:

```
performance:
5.4307e+03
```

Uncontrolled and structural runs are written to `<scenario>/v<version>/results/`,
without the level folder. Outside theta, the score is also saved as
`costs_<controller>_a=0.0.csv`. With `plot = True` the recorded states and
actions, a data log (`.pkl`) and the figures are saved next to it. theta saves
its depths, flows, data log and figure.

To judge your own controller, run it on the same scenario, version and level
and compare its `env.performance()` with the baseline's score. At levels 2 and
3 the faults are random, so also use the baseline's seed: build your scenario
with `seed=` set to the script's `rand_seed` (7 in theta and delta, 42 in the
others).

## Use a controller in your own code

The controllers are written inline in the evaluation scripts, not as
importable functions. This is the constant flow controller for theta as a
standalone example. Run from the repository root, it prints the same
`5.4307e+03` as the script does with the settings above.

```python
import numpy as np
import pystorms

# tuned target outflow for each valve, from the optimization runs
target_flows = np.loadtxt("baseline_controllers/theta/v2/optimal_constant_flows.txt")


def constant_flow(depths, target_flows, Cd=1.0, area=1.0, g=9.81):
    """Valve openings (0 to 1) that release target_flows at the measured depths."""
    openings = np.ones(len(depths))  # an empty basin is left open
    wet = depths > 1e-3
    openings[wet] = target_flows[wet] / (Cd * area * np.sqrt(2 * g * depths[wet]))
    return np.clip(openings, 0.0, 1.0)


env = pystorms.scenarios.theta(version="2")
actions = np.ones(2)
done = False
while not done:
    if env.env.sim.current_time.minute % 5 == 0:  # decide every five minutes
        actions = constant_flow(env.state(), target_flows)
    done = env.step(actions)

print(f"{env.performance():.4e}")
```

`Cd`, `area` and `g` above are theta's values. The other scenarios use US
units and their own discharge coefficients and orifice areas, so take those
from the top of that scenario's script. For the other controllers, copy the
matching `if evaluating == ...` branch from the scenario's evaluation script.

## Files

Each scenario folder holds the same four scripts and the tuned parameters:

| File | Purpose |
| --- | --- |
| `evaluate_baseline_controllers.py` | Runs one controller and saves its results. Start here. |
| `optimize_parameters.py` | Tunes the parameters by Bayesian optimization and writes `v<N>/optimal_*.txt` |
| `compare_levels.py` | Plots performance across difficulty levels |
| `compare_timeseries.py` | Plots state and action trajectories |
| `v<N>/optimal_*.txt` | Tuned parameters for scenario version `N`. The evaluation script reads these. |

At the top level, `controller_performance_summary.py` gathers the saved scores
into the `*_performance_summary.csv` tables, `pareto_front.py` draws figures
from them, and `bouc_example.py` produces the Bayesian optimization under
unknown constraints example.

Result logs and figures are not tracked here. Run the scripts to regenerate
them, or see the `dev` branch for the set used in the manuscript.

## Tuning the parameters again

You only need this to change a controller or tune it for a new scenario.
`optimize_parameters.py` has its own settings at the top. `evaluating` takes
`"constant-flow"`, `"efd"` (equal filling) or `"both"`; in delta it takes
`"static-plus-rule"`, `"prop-outflow"` or `"both"`. It runs the scenario many
times, so expect it to take far longer than an evaluation.

## Requirements

Beyond pystorms itself, the evaluation scripts need:

```
matplotlib
dill
```

epsilon's evaluation script also imports `modpods` and `networkx` for its last
figure; set `plot = False` to do without them. The plotting and summary
scripts use `scipy` and `networkx`. `optimize_parameters.py` additionally needs
`trieste` (which pulls in TensorFlow) and `scikit-optimize`.
`theta/benchmarking_dev.py` and `gamma/compare_timeseries.py` import `modpods`
for the network layout plots; install it into the same environment.

On macOS 26, see the note under
[Installation](../README.md#installation) if Python exits without an error.

## Reproducibility

Level 1 runs are deterministic and reproduce exactly. Levels 2 and 3 draw
sensor drift, bias and the stuck sensor and actuator schedules at random. The
evaluation scripts seed numpy with `rand_seed`, set at the top of each script,
so a given seed repeats the same faults. In your own code, pass `seed` when you
build the scenario, for example `pystorms.scenarios.theta(level="3", seed=42)`.

## Citing

If you use these controllers or their tuned parameters, cite
[Dantzer et al. (2026)](https://doi.org/10.1061/JWRMD5.WRENG-7336). The BibTeX
entry is in the [main README](../README.md#citation).
