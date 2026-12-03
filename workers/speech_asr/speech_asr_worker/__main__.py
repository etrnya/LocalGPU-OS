"""Entrypoint for `python -m speech_asr_worker`."""

from __future__ import annotations

import sys

from speech_asr_worker.runner import main

if __name__ == "__main__":
    sys.exit(main())
