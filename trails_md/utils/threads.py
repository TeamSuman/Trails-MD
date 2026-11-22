"""Keep the process's thread counts intact across calls that reset them.

deeptime's clustering kernels (k-means fit/transform, regular-space) call
``omp_set_num_threads(n_jobs)`` with ``n_jobs=None -> 1``. That sets the calling
thread's OpenMP default, which torch reads for its intra-op pool, so one k-means
call left every later torch operation of the run on one thread. TRAILS-MD keeps
``n_jobs`` at deeptime's default on purpose: deeptime's ``fixed_seed`` is only
reproducible with one thread. :func:`preserve_thread_counts` runs the call
unchanged and only undoes the thread-count setting it leaves behind.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager


@contextmanager
def preserve_thread_counts():
    """Restore OpenMP/BLAS (and torch's) thread counts on exit, also on error.

    Enter it *after* importing the library being called, so that its OpenMP
    runtime is already loaded when the counts are recorded.
    """
    torch = sys.modules.get("torch")
    torch_before = torch.get_num_threads() if torch is not None else None
    try:
        from threadpoolctl import threadpool_limits

        limiter = threadpool_limits(limits=None)  # records the counts, sets nothing
    except Exception:  # noqa: BLE001 - threadpoolctl missing or unusable
        limiter = None
    try:
        yield
    finally:
        if limiter is not None:
            limiter.restore_original_limits()
        if torch_before is not None and torch.get_num_threads() != torch_before:
            torch.set_num_threads(torch_before)
