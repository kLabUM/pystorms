# Adding a controller

How to take a control algorithm from a paper, have an agent implement and
tune it, and add it to the comparison. Steps marked **student** are decisions
a person makes. Steps marked **agent** can be handed to a coding agent.

The example below adds load balancing as `load_balancing`. Replace the name
throughout.

## 1. Read the paper (student)

Read the paper before the agent does. Be able to say, without notes, what the
controller measures, what it computes and what it sets.

## 2. Write the charter (agent drafts, student approves)

Create `dojo/controllers/load_balancing/CHARTER.md`. The charter is one page
that says what the algorithm is, so that tuning cannot turn it into a
different one. Use this shape (see the four existing charters):

```markdown
# Charter: <algorithm>

**What it is.** Two or three sentences, with the citation.

**Information tier.** A (observed states only), B (plus a rainfall forecast),
C (plus a model of the system) or D (plus training episodes).

**Must stay true**
- The defining mechanism of the algorithm, stated so a reader can check it.
- What the controller may not use (other basins, history, a model, ...).

**You may**
- What tuning is allowed to change, with limits on how many numbers.

**Out of the box.** Which equation or algorithm in the paper the starting
version implements, and where its starting parameters come from.
```

Do not write code until the student has read the charter and agrees it
describes the paper. A loose charter is how four algorithms became one
controller in the pilot.

## 3. Implement the out-of-box version (agent)

Create:

```
dojo/controllers/load_balancing/
    CHARTER.md
    controller.py            a class named Controller, see dojo/README.md
    params/theta_v2.json     starting parameters
    search_space.json        {"parameter": [low, high]} for the parameter search
```

- Follow the paper. Use the parameter values the paper gives, or plain
  defaults (for example the outlet threshold split equally). Do not tune.
- The controller may use only `observation`, `time`, `spec` and `params`.
  A tier C controller carries its model inside `controller.py`.
- Set `tier` on the class to match the charter.

Check that it runs:

```bash
python -m dojo eval --controller dojo/controllers/load_balancing/controller.py --scenario theta --version 2 --storms dojo/events/theta_train.json
```

A poor score here is expected and is part of the result. Do not fix it by
hand.

## 4. Start the run (agent)

```bash
python -m dojo start --run load_balancing_1 --controller-dir dojo/controllers/load_balancing --scenario theta --version 2 --storms dojo/events/theta_train.json --budget 25
```

This scores the starting point and saves it as `out_of_box/` in the
controller folder. From here on the harness decides what is kept.

## 5. Run the parameter search (agent, optional)

```bash
python -m dojo search --controller-dir dojo/controllers/load_balancing --scenario theta --version 2 --storms dojo/events/theta_train.json --trials 250
```

This tunes the parameters of the out-of-box code and leaves the code alone.
It shows how far tuning numbers gets without changing structure. If nearly
every trial floods, the ranges in `search_space.json` are too wide.

## 6. Run the tuning loop (a fresh agent)

Start a new agent session for this step, so the tuner has not seen the
implementation discussion or the held-out storms. Give it this and nothing
else:

```
You are a tuning agent. Work in this repository and follow dojo/program.md
exactly.

- Algorithm: load balancing
- Controller folder: dojo/controllers/load_balancing
- Run name: load_balancing_1
- Budget: 25 experiments. Experiment 0 is already recorded.

See where the run stands:  python -m dojo status --run load_balancing_1
Run one experiment:        python -m dojo experiment --run load_balancing_1 --note "what you changed and why"

Use the whole budget, then give the final report program.md asks for.
```

The agent edits `controller.py` and `params/theta_v2.json`, asks for an
experiment, and the harness keeps the change only if the cost on the training
storms went down. After 25 experiments the harness refuses more.

## 7. Compare (student)

```bash
python -m dojo compare --scenario theta --version 2 --storms dojo/events/theta_heldout.json --plot comparison.png
```

The new controller appears as a new row with its three stages.

## 8. Audit (student)

Read the tuned `controller.py` line by line against the charter and add a
short section at the bottom of `CHARTER.md`:

```markdown
## Audit

Within the charter / meets the letter only / outside the charter, and why in
two or three sentences. What the tuned controller does in plain words.
```

Also read `experiments/theta_v2.jsonl` to see what the agent tried.

## 9. Commit

Commit the whole controller folder. Run folders under `dojo/runs/` are not
tracked, and everything worth keeping has already been copied into the
controller folder.

## Notes

- `dojo/program.md` is written for theta version 2. Tuning on another
  scenario needs storms for that scenario first.
- A tuning agent must not read `dojo/events/theta_heldout.json`, other
  controllers' folders, or other runs.
- Do not edit anything in `dojo/*.py` or `pystorms/` while adding a
  controller. If the harness lacks something the algorithm needs (a
  forecast, a way to count training episodes), write that down and raise it
  as a separate change.
