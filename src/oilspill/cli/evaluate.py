"""Entry point for ``evaluate`` jobs.

Not implemented yet: it validates its inputs, records run_info.json and exits
with code 2, so the queue and worker can be tested end to end before any
model code exists. Training code must save checkpoints with
:func:`oilspill.training.checkpoint.save_checkpoint` into ``--checkpoint-dir``,
passing a lease guard (see docs/automation_design.md).
"""

from __future__ import annotations

import sys

from oilspill.cli._common import not_implemented


def main(argv: list[str] | None = None) -> int:
    return not_implemented("evaluate", argv)


if __name__ == "__main__":
    sys.exit(main())
