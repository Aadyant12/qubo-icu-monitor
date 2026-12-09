"""Continuous Qubo RTSPS-to-stdout pipe wrapper fixing qubopy's broken DELETE v2 teardown.

Why this wrapper exists:
- `qubopy` 0.3.6 mints streams via `POST /stream-manager/api/v1/...`, but attempts teardown via
  `DELETE /stream-manager/api/v2/...`, which Qubo's cloud rejects with HTTP 500 (ERR_UNKNOWN_001).
  As a result, every stream re-mint leaks a cloud stream session until Qubo returns
  `HTTP 400: ERR_STM_003 - Device stream limit reached`.
- Patching `PATH_STOP_STREAM` to `v1` returns HTTP 200, immediately decrements `streamCount`,
  and transitions the camera shadow's `streamControl.streamState` back to `stopped`.
- Installing a clean SIGTERM/SIGINT handler cancels the active streaming task so the `finally`
  block always invokes `stop_stream()` before exiting.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys

from src.session import patch_qubopy_stop_stream

patch_qubopy_stop_stream()

from qubopy.cli import _cmd_stream  # noqa: E402


async def _run_with_clean_shutdown(args: argparse.Namespace) -> int:
    loop = asyncio.get_running_loop()
    task = asyncio.create_task(_cmd_stream(args))
    cancel_requested = False

    def _request_cancel() -> None:
        nonlocal cancel_requested
        if not cancel_requested and not task.done():
            cancel_requested = True
            task.cancel()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_cancel)
        except (NotImplementedError, RuntimeError):
            pass

    try:
        return await task
    except asyncio.CancelledError:
        return 0


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        stream=sys.stderr,
    )
    parser = argparse.ArgumentParser(
        description="Continuous Qubo stream pipe with working DELETE v1 teardown"
    )
    parser.add_argument("--device-id", required=True, help="Qubo camera device UUID")
    parser.add_argument("--quality", default="high", choices=["high", "low"])
    parser.add_argument("--ffmpeg-bin", default="ffmpeg")
    parser.add_argument("--format", default="mpegts")
    parser.add_argument("--stall-timeout", type=float, default=15.0)
    parser.add_argument("--user-app-id", default=None)
    args = parser.parse_args()
    args.pipe = True

    rc = asyncio.run(_run_with_clean_shutdown(args))
    sys.exit(rc)


if __name__ == "__main__":
    main()
