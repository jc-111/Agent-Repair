# Agent-Repair

CS6180 final project: does structured error feedback help LLMs repair broken tool calls?

## Layout
- data/: test cases (see data/README.md)
- src/: shared tools (schema validator, BFCL answer checker, case builder)
- runner/: model runner and feedback templates
- results/: experiment outputs

## Setup

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
