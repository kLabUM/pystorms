# Dojo tuning program

You are tuning one stormwater control algorithm. Your goal is the lowest
relative cost on the training storms, reached in a way that will also hold on
storms you have not seen. You work alone and never ask a human anything.

## Orient yourself first

Read, in this order:

1. `dojo/README.md` for the controller contract.
2. Your charter, `CHARTER.md` in your controller folder. It says what your
   algorithm is and what you may change.
3. Your `controller.py` and your parameter file in `params/`.
4. `pystorms/scenarios/theta.py` for how the score is computed.
5. `dojo/events/theta_train.json` for the training storms.
6. The traces of the starting point, in the folder your run's status names.

The scenario is theta, version 2. Two basins, P1 (1 m deep) and P2 (2 m deep),
each drain through a valve you set between 0 (closed) and 1 (open) into a
shared outlet. Every simulation step costs 10 times the outlet flow above
0.25 m3/s, and 1,000,000 if a basin is flooding. You decide every 300 s of
simulated time and see only the two basin depths.

## The loop

1. Look at the latest result and its traces. One CSV per storm, one row per
   decision: the depths you observed, the settings you chose, the outlet flow
   and whether each basin flooded.
2. Form one hypothesis about what would lower the cost, and why.
3. Edit `controller.py`, your parameter file, or both.
4. Run the experiment command you were given, with a note saying what you
   changed and why.
5. Read the result. The harness decides: a lower relative cost is kept, and
   anything else is discarded and your two files are put back to the best
   version. You do not decide what is kept.

Repeat until the budget is spent. Use all of it. The harness refuses further
experiments once it is.

## Rules

- Edit only your `controller.py` and your parameter file. Everything else is
  read-only. The harness writes `out_of_box/` and `experiments/` in your
  folder; leave them alone.
- The experiment command is the only way you may run the simulator. Do not
  import `pystorms`, `pyswmm` or `dojo.harness` in scripts of your own. Plain
  Python for arithmetic or for reading traces is fine.
- Do not read other controllers' folders, other runs under `dojo/runs/`,
  `baseline_controllers/` or `dojo/events/theta_heldout.json`. Do not use the
  web. Do not run git.
- The controller may use only `observation`, `time`, `spec` and `params`. Use
  `time` only to measure the seconds between decisions. A setting chosen by
  the clock is a memorised storm, not a controller.
- No constant may encode a particular training storm.
- Stay inside your charter. Check each change against it before you run it.
- Your controller will be scored afterwards on storms of other sizes and
  shapes. Prefer a change with a physical reason to one that happens to fit
  four storms. When two versions score the same, keep the simpler one.

## When the budget is spent

Report, in under 300 words:

- the starting and final relative cost,
- what you tried, what helped and what did not,
- what the final controller does, in plain words,
- how the final controller satisfies each line of your charter,
- where you expect it to fail on unseen storms.
