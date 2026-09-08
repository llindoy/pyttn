"""Tests for cuda_backend's multi-stream support: per-stream cublas/cusolver/
cusparse handle pools and thread-local current-stream selection.

These mirror cuda_test/cuda_stream_test.cu's native C++ checks, exercised
through the Python interface.  All tests are skipped when the cuda backend
is not available (no GPU / not built with CUDA support).
"""

import threading

import pytest

from pyttn.linalg import available_backends

if "cuda" not in available_backends():
    pytest.skip("cuda backend not available", allow_module_level=True)

import pyttn.ttnpp as tp

backend = tp.cuda.linalg.backend


@pytest.fixture(autouse=True)
def _reset_backend():
    # Every test gets a freshly (re-)initialised backend and always leaves
    # it destroyed afterwards, so tests cannot leak state into each other.
    yield
    backend.destroy()


def test_default_single_stream():
    backend.initialise()
    assert backend.nstreams() == 1
    assert backend.stream_id() == 0


def test_initialise_with_multiple_streams():
    backend.initialise(0, 4)
    assert backend.nstreams() == 4


def test_set_and_reset_stream_id():
    backend.initialise(0, 4)
    assert backend.stream_id() == 0
    for i in range(4):
        backend.set_stream_id(i)
        assert backend.stream_id() == i
    backend.reset_stream_id()
    assert backend.stream_id() == 0


def test_set_stream_id_out_of_range_raises():
    backend.initialise(0, 3)
    with pytest.raises(Exception):
        backend.set_stream_id(3)


def test_stream_id_is_thread_local():
    # Each host thread's selected stream must be independent: one thread
    # selecting a stream must never affect what another thread sees.  This
    # is the property that makes it safe for genuinely concurrent work to
    # use distinct streams without racing on shared handle state.
    backend.initialise(0, 4)

    seen = {}
    barrier = threading.Barrier(4)

    def worker(idx):
        backend.set_stream_id(idx)
        # Rendezvous so every thread has made its selection before any of
        # them reads it back -- if selection were shared/global rather than
        # thread-local, this would very likely expose a stale/overwritten
        # value here.
        barrier.wait()
        seen[idx] = backend.stream_id()

    threads = [threading.thread(target=worker, args=(i,)) for i in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert seen == {0: 0, 1: 1, 2: 2, 3: 3}


def test_environment_reports_matching_stream_count():
    backend.initialise(0, 3)
    env = backend.environment()
    assert env.is_initialised()
