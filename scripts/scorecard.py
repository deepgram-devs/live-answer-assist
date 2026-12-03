"""Answer-quality scorecard (opt-in, real API calls; never part of pytest).

Usage:
    .venv/bin/python scripts/scorecard.py freeze [FAQ_JSON]
    .venv/bin/python scripts/scorecard.py lock-garbled
    .venv/bin/python scripts/scorecard.py run [options]

`-h` on each subcommand lists the options. The logic lives in live_answer_assist/eval/.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live_answer_assist.eval.scorecard import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
