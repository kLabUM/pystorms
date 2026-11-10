# Start here

For the student running this activity and for her coding agent.

## What the pilot showed

![Four controllers on theta at three stages of tuning](guide/theta_pilot.png)

Four textbook controllers were put on scenario theta (version 2): rule-based,
constant flow, equal filling and local PID. The figure shows each one's cost
on four storms that were held out of all tuning, relative to the uncontrolled
network (1.0 is doing nothing, lower is better).

- **Out of the box** they look impossible to compare. Rule-based and PID
  barely beat doing nothing (1.00 and 0.91). Constant flow and equal filling
  flood, which costs several orders of magnitude more.
- **After a classical parameter search** on the same code (250 trials),
  rule-based and PID reach about 0.8. The other two stop flooding on the
  training storms and flood again on a larger held-out storm.
- **After an agent tuned each one for 25 experiments**, all four land between
  0.43 and 0.46.

An untuned controller says very little about its algorithm. Judged out of the
box, two of these four would have been thrown away.

One caution goes with the result. All four tuned controllers ended up doing
the same thing: release about half the outlet threshold per valve while the
basin fills, then open sharply just below the brim. Either the choice of
algorithm matters little on a system this small, or the charters were loose
enough for four names to end up on one controller. That question is open.

## The activity

1. Recreate the figure.
2. Add a controller from a paper. An agent implements it, tunes it, and the
   new controller joins the figure. See
   [ADDING_A_CONTROLLER.md](ADDING_A_CONTROLLER.md).
3. Read what the agent built and decide whether it is still the algorithm in
   the paper.

## Setup

```bash
git clone https://github.com/kLabUM/pystorms.git
cd pystorms
git checkout dojo
uv venv --python 3.12
uv pip install -e ".[dojo]"
uv run --no-sync pytest -q
```

Plain `python -m venv` and `pip` work as well. On macOS 26, if Python dies
silently on `import pystorms`, apply the `codesign` fix in the top-level
README. All commands below are run from the repository root.

## 1. Recreate the figure

```bash
python -m dojo compare --scenario theta --version 2 --storms dojo/events/theta_heldout.json --plot theta_pilot.png
```

This scores every controller under `dojo/controllers/` at each stage it has
and prints a table that should read:

```
controller                Out of the box      Parameter search    Agent loop
pid                                0.914                 0.782         0.431
equal_filling          flooded (332,356)      flooded (23,265)         0.434
rule_based                         0.996                 0.800         0.444
constant_flow          flooded (350,154)      flooded (20,601)         0.458
```

The three stages live in each controller's folder:

| Stage | Where | How it was made |
| --- | --- | --- |
| Out of the box | `out_of_box/controller.py`, `out_of_box/params.json` | Written from the paper, untuned |
| Parameter search | `search/theta_v2.json` | `python -m dojo search`, Optuna TPE on the out-of-box code |
| Agent loop | `controller.py`, `params/theta_v2.json` | An agent following `dojo/program.md` for 25 experiments |

`experiments/theta_v2.jsonl` in each folder is the agent's log: what it tried
at each experiment, the score, and whether the harness kept it. Reading one
of these from top to bottom is the fastest way to see how the loop behaves.

To rerun a stage yourself:

```bash
python -m dojo search --controller-dir dojo/controllers/pid --scenario theta --version 2 --storms dojo/events/theta_train.json --trials 250
```

To rerun an agent loop from scratch, copy a controller's `out_of_box` files
back over `controller.py` and `params/theta_v2.json`, then follow steps 4 and
6 of [ADDING_A_CONTROLLER.md](ADDING_A_CONTROLLER.md) with a new run name.

## 2. Which controllers to add

| Algorithm | Paper | Why | What it needs here |
| --- | --- | --- | --- |
| Load balancing (market-based) | Troutman et al. 2020, doi:10.1039/C9EW00882A | Coordinates basins toward a downstream setpoint. Uses observed states only | Nothing new. The best first addition |
| Model predictive control | Sun et al. 2020, doi:10.3390/w12041034; Lund et al. 2018, doi:10.1080/10643389.2018.1455484 | The reference "optimal" method in the literature | An internal model of the two basins, written into the controller. There is no forecast channel yet, so a first version estimates inflow from the change in depth and holds it over the horizon |
| Linear feedback (LQR) | Wong and Kerkez 2018, doi:10.1029/2018WR022657 | Feedback control with a linear model of the system | A linear model of the two basins, written into the controller |
| Reinforcement learning (DQN) | Mullapudi et al. 2020, doi:10.1016/j.advwatres.2020.103600 | The most cited learning method | Training episodes. Decide how training is counted against the budget before starting. Do this one last |

Load balancing and model predictive control are the suggested first two.

## What to look for

- **Does the new controller end up in the same place?** If it also lands near
  0.43 to 0.46 and releases about 0.125 m3/s per valve, that is a fifth route
  to the same controller.
- **Did it stay the algorithm?** Read the tuned `controller.py` against its
  `CHARTER.md`. The rule-based and PID controllers here follow the letter of
  their charters and not the intent.
- **What happens with faults?** The pilot tuned on clean sensors. With sensor
  noise and sticking valves each tuned controller flooded in 2 to 7 of 20
  episodes:

  ```bash
  python -m dojo eval --controller dojo/controllers/pid/controller.py --scenario theta --version 2 --storms dojo/events/theta_heldout.json --levels 2 --seeds 0 1 2 3 4
  ```

## Limits to keep in mind

- The held-out storms are a file in this repository. Tuning agents are told
  not to read it, and nothing stops them.
- One agent tuned each algorithm. Differences of a few hundredths between
  controllers may be chance.
- Nothing here says how close 0.43 is to the best possible.
- Only theta has more than one storm so far.
