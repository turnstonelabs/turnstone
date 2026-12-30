"""What the thread-leak guard in conftest.py needs from anyio's worker threads."""

from __future__ import annotations

import threading

import anyio
import anyio.to_thread


def test_an_idle_anyio_worker_leaves_at_once() -> None:
    """A worker that has done its job is gone well inside the guard's grace.

    From anyio 4.17 an idle worker would stay for 10 seconds, and the guard
    would report it as a leak in any test whose request reads a file.
    ``_let_idle_anyio_workers_leave`` in conftest.py shortens that time.
    """

    async def use_a_worker() -> threading.Thread:
        return await anyio.to_thread.run_sync(threading.current_thread)

    worker = anyio.run(use_a_worker)
    worker.join(timeout=2.0)
    assert not worker.is_alive(), (
        "an idle anyio worker thread is still there after 2 seconds; "
        "see _let_idle_anyio_workers_leave in conftest.py"
    )
