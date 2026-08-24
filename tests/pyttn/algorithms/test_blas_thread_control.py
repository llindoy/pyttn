"""Coverage for the process-wide BLAS thread-count knob and the separate
internal-utility dispatch width.

Two distinct global settings are exercised here, and the point of most of
these tests is that they are genuinely independent of one another:

* ``pyttn.set_blas_num_threads`` / ``get_blas_num_threads`` control how many
  threads the *linked BLAS library* uses inside a single gemm/geqrf/gesvd
  call.  This defaults to 1 deliberately.  Before this knob existed nothing
  ever called the vendor's thread-count setter at all, so the linked BLAS
  (OpenBLAS in particular) ran at whatever thread count it chose for itself,
  on top of pyTTN's own openmp dispatch - measurably slower in wall-clock
  time than simply leaving BLAS serial.

* ``pyttn.set_internal_dispatch_num_threads`` / the matching getter control
  the openmp dispatch width of the handful of low level utility routines
  that parallelise internally but have no thread-count argument threaded
  down to them (the fallback batched gemm, and the sum-of-product ttn
  contraction's per-node loop).  These two sites used to read the BLAS
  thread count as their dispatch width, conflating two unrelated
  quantities; they now have their own value.

Deliberately no timing assertions: the performance motivation is real but
wall-clock thresholds are far too flaky to encode in the suite.
"""

import pytest

import pyttn


DEFAULT_BLAS_NUM_THREADS = 1
DEFAULT_INTERNAL_DISPATCH_NUM_THREADS = 1


@pytest.fixture(autouse=True)
def restore_thread_counts():
    """Both settings are process-wide, so a test that changes one must put it
    back or it leaks into every test that runs afterwards."""
    blas = pyttn.get_blas_num_threads()
    internal = pyttn.get_internal_dispatch_num_threads()
    yield
    pyttn.set_blas_num_threads(blas)
    pyttn.set_internal_dispatch_num_threads(internal)


def test_blas_num_threads_defaults_to_one():
    # Importing pyttn must have pushed this down to the linked BLAS; a value
    # of 0 here would mean the vendor setter was never called and BLAS is
    # running uncoordinated.
    assert pyttn.get_blas_num_threads() == DEFAULT_BLAS_NUM_THREADS


def test_internal_dispatch_num_threads_defaults_to_one():
    assert (
        pyttn.get_internal_dispatch_num_threads()
        == DEFAULT_INTERNAL_DISPATCH_NUM_THREADS
    )


@pytest.mark.parametrize("nthreads", [1, 2, 4, 8])
def test_blas_num_threads_round_trips(nthreads):
    pyttn.set_blas_num_threads(nthreads)
    assert pyttn.get_blas_num_threads() == nthreads


@pytest.mark.parametrize("nthreads", [1, 2, 4, 8])
def test_internal_dispatch_num_threads_round_trips(nthreads):
    pyttn.set_internal_dispatch_num_threads(nthreads)
    assert pyttn.get_internal_dispatch_num_threads() == nthreads


@pytest.mark.parametrize("nthreads", [0, -1, -16])
def test_non_positive_thread_counts_are_clamped_to_one(nthreads):
    # A request of 0 threads is meaningless for both settings; it must never
    # reach the vendor or the dispatch width as-is.
    pyttn.set_blas_num_threads(nthreads)
    assert pyttn.get_blas_num_threads() == 1

    pyttn.set_internal_dispatch_num_threads(nthreads)
    assert pyttn.get_internal_dispatch_num_threads() == 1


def test_blas_and_internal_dispatch_counts_are_independent():
    # The whole point of the split: these two used to be one shared value, so
    # raising the BLAS count silently widened the internal dispatch regions
    # too (and vice versa).
    pyttn.set_blas_num_threads(8)
    assert pyttn.get_internal_dispatch_num_threads() == 1

    pyttn.set_internal_dispatch_num_threads(4)
    assert pyttn.get_blas_num_threads() == 8

    pyttn.set_blas_num_threads(2)
    assert pyttn.get_internal_dispatch_num_threads() == 4


def test_backend_initialise_sets_the_blas_count_only():
    # linalg.backend.initialise(nthreads=...) is the older spelling of the
    # same vendor-facing setting; it must not disturb the dispatch width.
    pyttn.set_internal_dispatch_num_threads(4)
    pyttn.ttnpp.linalg.backend.initialise(nthreads=3, batch_par=False)
    assert pyttn.get_blas_num_threads() == 3
    assert pyttn.get_internal_dispatch_num_threads() == 4
