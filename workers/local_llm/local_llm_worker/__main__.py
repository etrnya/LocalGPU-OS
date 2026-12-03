"""Entrypoint for `python -m local_llm_worker`."""

from __future__ import annotations

import sys

from local_llm_worker.runner import main

if __name__ == "__main__":
    sys.exit(main())
