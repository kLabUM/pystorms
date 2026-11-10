# Notes for coding agents

This branch (`dojo`) adds a harness for comparing stormwater control
algorithms on equal terms. Read `dojo/START_HERE.md` first.

- **Setup.** `uv venv --python 3.12`, then `uv pip install -e ".[dojo]"`. Run
  commands from the repository root. Tests: `pytest -q`.
- **Adding a controller.** Follow `dojo/ADDING_A_CONTROLLER.md`. The charter
  is approved by the student before any controller code is written.
- **Acting as a tuning agent.** Follow `dojo/program.md` and nothing else. Do
  not read `dojo/events/theta_heldout.json`.
- **The harness is not yours to change.** While adding or tuning a
  controller, leave `dojo/*.py` and `pystorms/` alone. Controllers are scored
  by the harness and nowhere else.
- **Ask before pushing** or opening a pull request.
