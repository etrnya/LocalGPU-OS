"""Entrypoint for `python -m video_nvenc_worker`."""

from __future__ import annotations

import sys

from video_nvenc_worker.runner import main

if __name__ == "__main__":
    sys.exit(main())
