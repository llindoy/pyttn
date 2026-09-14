/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2025 NPL Management Limited
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License
 */

/*
 * Standalone tests of the residency registry (linalg/backends/cuda/residency.cuh).
 *
 * Every claim about the transfer rules is asserted through a delta of
 * registry::stats(), so that a change of the rules that still "works" but moves
 * more data (or takes the registry lock more often) fails here.
 */

#include <linalg/backends/cuda/cuda_backend.hpp>
#include <linalg/backends/cuda/residency.cuh>
#include <linalg/utils/memory_helper.cuh>

#include <cuda_runtime.h>

#ifdef USE_OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using backend = linalg::cuda_backend;
namespace residency = linalg::residency;
using registry = residency::registry;
using side = residency::side;
using preference = residency::preference;
using stats_type = residency::transfer_stats;
using dev_allocator = linalg::memory::allocator<double, backend>;
using alloc_cache = linalg::memory::allocator_cache;

namespace
{
    // in the anonymous namespace: <unistd.h>, pulled in by the memory helper's
    // include chain, declares ::access(const char *, int) at global scope
    using access = residency::access;

    void require(bool condition, const std::string &message)
    {
        if (!condition){throw std::runtime_error(message);}
    }

    void require_eq(std::uint64_t observed, std::uint64_t expected, const std::string &message)
    {
        if (observed != expected)
        {
            throw std::runtime_error(message + " (expected " + std::to_string(expected) + ", observed " + std::to_string(observed) + ")");
        }
    }

    unsigned popcount(unsigned m)
    {
        unsigned n = 0;
        for (; m != 0; m >>= 1){n += (m & 1u);}
        return n;
    }

    void check_cuda(cudaError_t status, const char *message)
    {
        if (status != cudaSuccess){throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(status));}
    }

    //a device allocation registered with the residency registry
    struct allocation
    {
        int *ptr = nullptr;
        std::size_t n = 0;

        explicit allocation(std::size_t count) : n(count)
        {
            check_cuda(cudaMalloc(&ptr, n * sizeof(int)), "cudaMalloc failed");
            registry::add(ptr, n * sizeof(int));
        }

        allocation(const allocation &) = delete;
        allocation &operator=(const allocation &) = delete;

        ~allocation()
        {
            if (ptr != nullptr)
            {
                registry::remove(ptr);
                cudaFree(ptr);
            }
        }

        std::size_t bytes() const { return n * sizeof(int); }
    };

    //write to the device behind the registry's back (stands in for a kernel)
    void write_device(int *dev, const std::vector<int> &values)
    {
        check_cuda(cudaMemcpy(dev, values.data(), values.size() * sizeof(int), cudaMemcpyHostToDevice), "device write failed");
    }

    void fill_device(allocation &a, int value)
    {
        std::vector<int> host(a.n, value);
        write_device(a.ptr, host);
        registry::mark_written(a.ptr, side::device);
    }

    //read the device behind the registry's back
    std::vector<int> read_device(const int *dev, std::size_t count)
    {
        std::vector<int> host(count, 0);
        check_cuda(cudaMemcpy(host.data(), dev, count * sizeof(int), cudaMemcpyDeviceToHost), "device read failed");
        return host;
    }

    struct delta
    {
        stats_type before;

        delta() : before(registry::stats()) {}

        stats_type now() const { return registry::stats(); }
        std::uint64_t h2d() const { return now().bytes_host_to_device - before.bytes_host_to_device; }
        std::uint64_t d2h() const { return now().bytes_device_to_host - before.bytes_device_to_host; }
        std::uint64_t syncs() const { return now().n_syncs - before.n_syncs; }
        std::uint64_t crossings() const { return now().scratch_crossings - before.scratch_crossings; }
        std::uint64_t slow() const { return now().slow_resolutions - before.slow_resolutions; }
        std::uint64_t hits() const { return now().cache_hits - before.cache_hits; }
        void reset() { before = registry::stats(); }
    };

    /*
     * 10. The pure device path.  MUST RUN FIRST: heterogeneous_enabled is sticky,
     * so once any host scope has been entered scratch tagging is live for the
     * remainder of the process.  Before that, and with no host mirror anywhere,
     * a device side acquire must not touch the registry at all and mark_scratch
     * must be a no-op.
     */
    void test_pure_device_path_and_scratch_noop()
    {
        require(registry::host_state_count() == 0, "a host mirror existed before the first host scope");
        allocation a(32);
        fill_device(a, 7);

        delta d;
        for (int i = 0; i < 8; ++i)
        {
            void *p = residency::acquire(a.ptr, a.bytes(), side::device, access::read);
            require(p == static_cast<void *>(a.ptr), "the device acquire did not return the device pointer");
            void *q = residency::acquire(a.ptr, a.bytes(), side::device, access::write);
            require(q == static_cast<void *>(a.ptr), "the device write acquire did not return the device pointer");
        }
        require_eq(d.slow(), 0, "a device access took the registry lock with no host state");
        require_eq(d.hits(), 0, "a device access consulted the cache with no host state");
        require_eq(d.h2d() + d.d2h(), 0, "a device access transferred data with no host state");

        //mark_scratch before any host scope is a no-op: were the tag applied the
        //cross side read below would be counted as a scratch crossing
        registry::mark_scratch(a.ptr);
        residency::policy<backend>::mark_scratch(a.ptr);

        residency::current_side_scope<backend> host_scope(preference::host);
        d.reset();
        const int *h = static_cast<const int *>(residency::acquire(a.ptr, a.bytes(), side::host, access::read));
        require(h != nullptr && h[0] == 7 && h[31] == 7, "the first host read returned incorrect data");
        require_eq(d.crossings(), 0, "mark_scratch outside a host scope was not a no-op");
        require_eq(d.d2h(), a.bytes(), "the coherent cross side read did not copy the live extent");
    }

    /*
     * 1. The first access on a side resolves through the registry; every later
     * access on the same side is answered from the thread local cache.
     */
    void test_first_access_then_warm_reads()
    {
        allocation a(32);
        fill_device(a, 7);

        residency::current_side_scope<backend> host_scope(preference::host);
        delta d;
        const int *first = static_cast<const int *>(residency::acquire(a.ptr, a.bytes(), side::host, access::read));
        require(first != nullptr, "the first host read did not resolve the allocation");
        require(first != reinterpret_cast<const int *>(a.ptr), "the host read returned the device pointer");
        require(first[0] == 7 && first[31] == 7, "the first host read returned incorrect data");
        require_eq(d.slow(), 1, "the first host read did not take the slow path exactly once");
        require_eq(d.d2h(), a.bytes(), "the first host read did not copy [0, hi)");
        require_eq(d.syncs(), 1, "the first host read did not make exactly one transfer");
        require_eq(d.hits(), 0, "the first host read hit the cache");

        d.reset();
        const std::uint64_t nwarm = 64;
        for (std::uint64_t i = 0; i < nwarm; ++i)
        {
            const int *warm = static_cast<const int *>(residency::acquire(a.ptr, a.bytes(), side::host, access::read));
            require(warm == first, "a warm host read returned a different mirror pointer");
            require(warm[0] == 7, "a warm host read returned incorrect data");
        }
        require_eq(d.slow(), 0, "a warm host read took the slow path");
        require_eq(d.hits(), nwarm, "the warm host reads were not answered from the cache");
        require_eq(d.h2d() + d.d2h(), 0, "a warm host read transferred data");
    }

    /*
     * 2. A read -> write upgrade costs exactly one more slow resolution.  The
     * host write leaves the device invalid and, being a fresh fill of the first
     * n bytes, resets the live extent so that the device only pages n bytes back.
     */
    void test_read_write_upgrade_and_page_back()
    {
        allocation a(32);
        fill_device(a, 7);
        const std::size_t nwritten = 8 * sizeof(int);

        residency::current_side_scope<backend> host_scope(preference::host);
        delta d;
        const int *r = static_cast<const int *>(residency::acquire(a.ptr, a.bytes(), side::host, access::read));
        require(r != nullptr && r[0] == 7, "the host read failed");
        require_eq(d.slow(), 1, "the host read did not resolve once");

        d.reset();
        int *w = static_cast<int *>(residency::acquire(a.ptr, nwritten, side::host, access::write));
        require(w != nullptr, "the host write did not resolve");
        require_eq(d.slow(), 1, "the read -> write upgrade did not cost exactly one slow resolution");
        require_eq(d.h2d() + d.d2h(), 0, "a fresh fill at offset 0 transferred data");
        std::fill(w, w + 8, 19);

        d.reset();
        const std::uint64_t nwarm = 16;
        for (std::uint64_t i = 0; i < nwarm; ++i)
        {
            int *warm = static_cast<int *>(residency::acquire(a.ptr, nwritten, side::host, access::write));
            require(warm == w, "a warm host write returned a different mirror pointer");
        }
        require_eq(d.slow(), 0, "a warm host write took the slow path");
        require_eq(d.hits(), nwarm, "the warm host writes were not answered from the cache");

        require(!registry::is_valid_on(a.ptr, side::device), "the device stayed valid after a host write");
        require(registry::is_valid_on(a.ptr, side::host), "the host is not valid after a host write");

        d.reset();
        void *back = residency::acquire(a.ptr, nwritten, side::device, access::read);
        require(back == static_cast<void *>(a.ptr), "the device read did not return the device pointer");
        require_eq(d.h2d(), nwritten, "the device read did not page back exactly the live extent");
        require_eq(d.d2h(), 0, "the device read copied to the host");
        require(registry::is_valid_on(a.ptr, side::device), "the device is not valid after paging back");

        const std::vector<int> observed = read_device(a.ptr, 8);
        require(std::all_of(observed.begin(), observed.end(), [](int v){return v == 19;}), "the device did not observe the host write");
    }

    /*
     * 3. A host write that does not start at offset 0 is not a fresh fill: the
     * live extent is paged in first so that the data outside the written window
     * survives.
     */
    void test_non_prefix_write_pages_in_first()
    {
        allocation a(32);
        std::vector<int> initial(32);
        for (std::size_t i = 0; i < initial.size(); ++i){initial[i] = static_cast<int>(100 + i);}
        write_device(a.ptr, initial);
        registry::mark_written(a.ptr, side::device);

        residency::current_side_scope<backend> host_scope(preference::host);
        delta d;
        int *w = static_cast<int *>(residency::acquire(a.ptr + 16, 16 * sizeof(int), side::host, access::write));
        require(w != nullptr, "the non prefix host write did not resolve");
        require_eq(d.d2h(), a.bytes(), "the non prefix host write did not page the live extent in");
        require_eq(d.h2d(), 0, "the non prefix host write copied to the device");
        std::fill(w, w + 16, 99);

        require(!registry::is_valid_on(a.ptr, side::device), "the device stayed valid after a non prefix host write");

        d.reset();
        void *back = residency::acquire(a.ptr, a.bytes(), side::device, access::read);
        require(back == static_cast<void *>(a.ptr), "the device read back did not return the device pointer");
        require_eq(d.h2d(), a.bytes(), "the device read back did not page the live extent back");

        const std::vector<int> observed = read_device(a.ptr, 32);
        for (std::size_t i = 0; i < 16; ++i)
        {
            require(observed[i] == static_cast<int>(100 + i), "data outside the written window did not survive");
        }
        for (std::size_t i = 16; i < 32; ++i)
        {
            require(observed[i] == 99, "the written window was not visible on the device");
        }
    }

    /*
     * 4. Re-registering the same address retires the old record and bumps the
     * serial, so a cached entry describing the old incarnation can never be used.
     */
    void test_reregistration_invalidates_cache()
    {
        allocation a(16);
        fill_device(a, 13);

        residency::current_side_scope<backend> host_scope(preference::host);
        const int *old = static_cast<const int *>(residency::acquire(a.ptr, a.bytes(), side::host, access::read));
        require(old != nullptr && old[0] == 13, "the host read of the first incarnation failed");
        {
            delta warm;
            require(residency::acquire(a.ptr, a.bytes(), side::host, access::read) == old, "the warm read of the first incarnation failed");
            require_eq(warm.slow(), 0, "the warm read of the first incarnation was not cached");
        }

        registry::remove(a.ptr);
        registry::add(a.ptr, a.bytes());
        std::vector<int> replacement(16, 37);
        write_device(a.ptr, replacement);

        delta d;
        const int *fresh = static_cast<const int *>(residency::acquire(a.ptr, a.bytes(), side::host, access::read));
        require_eq(d.slow(), 1, "the re-registered allocation did not take the slow path");
        require(fresh != nullptr && fresh[0] == 37 && fresh[15] == 37, "the re-registered allocation returned stale data");
    }

    /*
     * 5. Scratch buffers are never transferred on a write and a cross side read
     * copies only the requested window clipped to the written extent.
     */
    void test_scratch_windowed_transfers()
    {
        allocation a(32);
        fill_device(a, 5);
        const std::size_t nwritten = 16 * sizeof(int);

        residency::current_side_scope<backend> host_scope(preference::host);
        registry::mark_scratch(a.ptr);

        delta d;
        int *w = static_cast<int *>(residency::acquire(a.ptr, nwritten, side::host, access::write));
        require(w != nullptr, "the scratch host write did not resolve");
        require_eq(d.h2d() + d.d2h(), 0, "a scratch write transferred data");
        require_eq(d.crossings(), 0, "a scratch write was counted as a crossing");
        for (int i = 0; i < 16; ++i){w[i] = 200 + i;}
        require(!registry::is_valid_on(a.ptr, side::device), "the device stayed valid after a scratch host write");

        // window [32, 96) intersected with the written extent [0, 64) is [32, 64)
        d.reset();
        void *back = residency::acquire(a.ptr + 8, 16 * sizeof(int), side::device, access::read);
        require(back == static_cast<void *>(a.ptr + 8), "the scratch device read did not return the device pointer");
        require_eq(d.h2d(), 8 * sizeof(int), "the scratch cross side read did not clip the window to the written extent");
        require_eq(d.crossings(), 1, "the scratch cross side read was not counted");

        const std::vector<int> observed = read_device(a.ptr, 32);
        for (std::size_t i = 0; i < 8; ++i){require(observed[i] == 5, "the scratch read copied outside the requested window");}
        for (std::size_t i = 8; i < 16; ++i){require(observed[i] == static_cast<int>(200 + i), "the scratch window was not copied to the device");}

        //a device write of a scratch record transfers nothing
        d.reset();
        void *dw = residency::acquire(a.ptr, nwritten, side::device, access::write);
        require(dw == static_cast<void *>(a.ptr), "the scratch device write did not return the device pointer");
        require_eq(d.h2d() + d.d2h(), 0, "a device write of a scratch record transferred data");
        require_eq(d.syncs(), 0, "a device write of a scratch record made a transfer");
        require(!registry::is_valid_on(a.ptr, side::host), "the host stayed valid after a scratch device write");
    }

    /*
     * 6. publish_device_write makes a device written window visible on the host
     * mirror without paging the whole allocation in.
     */
    void test_publish_device_write()
    {
        allocation a(32);
        fill_device(a, 5);

        residency::current_side_scope<backend> host_scope(preference::host);
        delta d;
        int *h = static_cast<int *>(residency::acquire(a.ptr, a.bytes(), side::host, access::write));
        require(h != nullptr, "the fresh host fill did not resolve");
        std::fill(h, h + 32, 1);
        require_eq(d.h2d() + d.d2h(), 0, "the fresh host fill transferred data");
        require(!registry::is_valid_on(a.ptr, side::device), "the device stayed valid after the fresh host fill");

        //a device side write made inside the host scope (the rng fill)
        std::vector<int> window(8, 77);
        check_cuda(cudaMemcpy(a.ptr + 8, window.data(), window.size() * sizeof(int), cudaMemcpyHostToDevice), "the device window write failed");

        d.reset();
        registry::publish_device_write(a.ptr + 8, 8 * sizeof(int));
        require_eq(d.d2h(), 8 * sizeof(int), "publish_device_write did not copy exactly the published window");
        require_eq(d.h2d(), 0, "publish_device_write copied to the device");
        require(registry::is_valid_on(a.ptr, side::host), "the host is not valid after publish_device_write");
        require(registry::is_valid_on(a.ptr, side::device), "the device is not valid after publish_device_write");

        d.reset();
        const int *after = static_cast<const int *>(residency::acquire(a.ptr, a.bytes(), side::host, access::read));
        require_eq(d.h2d() + d.d2h(), 0, "a host read after publish_device_write transferred data");
        for (std::size_t i = 0; i < 8; ++i){require(after[i] == 1, "publish_device_write clobbered the host data outside the window");}
        for (std::size_t i = 8; i < 16; ++i){require(after[i] == 77, "the published window is not visible on the host");}
        for (std::size_t i = 16; i < 32; ++i){require(after[i] == 1, "publish_device_write clobbered the host data outside the window");}
    }

    /*
     * 7. Toggling the page locked mirror drops the mirror; host only data must be
     * copied to the device first and the cached entry must be invalidated.
     */
    void test_pinned_mirror_toggle()
    {
        allocation a(16);
        fill_device(a, 5);

        residency::current_side_scope<backend> host_scope(preference::host);
        int *h = static_cast<int *>(residency::acquire(a.ptr, a.bytes(), side::host, access::write));
        require(h != nullptr, "the fresh host fill did not resolve");
        std::fill(h, h + 16, 21);
        require(!registry::is_valid_on(a.ptr, side::device), "the device stayed valid after the fresh host fill");

        delta d;
        registry::set_pinned_mirror(a.ptr, true);
        require_eq(d.h2d(), a.bytes(), "pinning did not copy the host only data to the device");
        require(registry::is_valid_on(a.ptr, side::device), "the device is not valid after the mirror was dropped");
        {
            const std::vector<int> observed = read_device(a.ptr, 16);
            require(std::all_of(observed.begin(), observed.end(), [](int v){return v == 21;}), "the host only data was lost when the mirror was dropped");
        }

        d.reset();
        const int *pinned = static_cast<const int *>(residency::acquire(a.ptr, a.bytes(), side::host, access::read));
        require_eq(d.slow(), 1, "the cached entry survived the mirror being dropped");
        require(pinned != nullptr && pinned[0] == 21 && pinned[15] == 21, "the repinned mirror does not hold the data");
        require_eq(d.d2h(), a.bytes(), "the repinned mirror was not paged in");

        d.reset();
        registry::set_pinned_mirror(a.ptr, false);
        require_eq(d.h2d(), 0, "unpinning copied a device valid allocation back to the device");
        const int *unpinned = static_cast<const int *>(residency::acquire(a.ptr, a.bytes(), side::host, access::read));
        require_eq(d.slow(), 1, "the cached entry survived unpinning");
        require(unpinned != nullptr && unpinned[0] == 21 && unpinned[15] == 21, "the unpinned mirror does not hold the data");
    }

    /*
     * 8. host_mirror_if_valid serves the mirror only while the host copy is valid
     * and never makes a transfer.
     */
    void test_host_mirror_if_valid()
    {
        allocation a(16);
        fill_device(a, 9);

        require(registry::host_mirror_if_valid(a.ptr, a.bytes()) == nullptr, "a mirror was served before one existed");

        residency::current_side_scope<backend> host_scope(preference::host);
        const int *h = static_cast<const int *>(residency::acquire(a.ptr, a.bytes(), side::host, access::read));
        require(h != nullptr && h[0] == 9, "the host read failed");

        delta d;
        const int *mirror = static_cast<const int *>(registry::host_mirror_if_valid(a.ptr, a.bytes()));
        require(mirror == h, "host_mirror_if_valid did not return the mirror of a host valid allocation");
        const int *offset = static_cast<const int *>(registry::host_mirror_if_valid(a.ptr + 4, 4 * sizeof(int)));
        require(offset == h + 4, "host_mirror_if_valid did not offset into the mirror");
        require(registry::host_mirror_if_valid(a.ptr + 12, 8 * sizeof(int)) == nullptr, "host_mirror_if_valid served a window past the end of the allocation");
        require_eq(d.h2d() + d.d2h(), 0, "host_mirror_if_valid made a transfer");
        require_eq(d.slow(), 0, "host_mirror_if_valid was counted as a slow resolution");

        void *dw = residency::acquire(a.ptr, a.bytes(), side::device, access::write);
        require(dw == static_cast<void *>(a.ptr), "the device write did not return the device pointer");
        require(registry::host_mirror_if_valid(a.ptr, a.bytes()) == nullptr, "host_mirror_if_valid served a stale mirror after a device write");
    }

    /*
     * 9. Host parallel workers inherit the node scope; every worker resolves the
     * pointer once into its own thread local cache and hits from then on.
     */
    void test_parallel_host_workers()
    {
        allocation a(64);
        fill_device(a, 55);

        std::atomic<bool> scope_ok(true);
        std::atomic<bool> data_ok(true);
        std::atomic<unsigned> worker_mask(0);

        residency::current_side_scope<backend> host_scope(preference::host);
        const auto outer = residency::policy<backend>::current_scope();
        const std::uint64_t nitems = 256;
        //dynamic scheduling lets the first thread run away with every item before
        //the second one wakes; hold each item until two workers have arrived (or
        //the deadline passes, so a single threaded team still finishes)
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);

        delta d;
        backend::parallel_for(nitems, 2, 0, [&](backend::size_type i, backend::size_type worker)
        {
            (void)i;
            const auto inner = residency::scope_storage<backend>();
            if (inner.side != preference::host || inner.id != outer.id){scope_ok.store(false);}
            if (residency::current_side() != side::host){scope_ok.store(false);}
            worker_mask.fetch_or(1u << static_cast<unsigned>(worker & 31u));
            while (popcount(worker_mask.load()) < 2u && std::chrono::steady_clock::now() < deadline){std::this_thread::yield();}
            const int *h = static_cast<const int *>(residency::acquire(a.ptr, a.bytes(), side::host, access::read));
            if (h == nullptr || h[0] != 55 || h[63] != 55){data_ok.store(false);}
        });
        require(scope_ok.load(), "a host parallel worker did not inherit the node scope");
        require(data_ok.load(), "a host parallel worker read incorrect data");

        const unsigned nworkers = popcount(worker_mask.load());
        std::cout << "  (parallel workers: " << nworkers << ", slow resolutions: " << d.slow() << ", cache hits: " << d.hits() << ")\n";
        require(nworkers >= 2, "the host parallel dispatch did not run more than one worker");
        require_eq(d.slow(), nworkers, "the number of slow resolutions is not one per host worker");
        require_eq(d.hits(), nitems - nworkers, "the remaining host worker accesses were not answered from the cache");
        require_eq(d.d2h(), a.bytes(), "the host workers paged the allocation in more than once");
    }

    /*
     * current_side() follows the innermost scope and everything outside a scope
     * runs on the device: an unscoped access pages a host only allocation back.
     */
    void test_current_side_and_unscoped_access()
    {
        require(residency::current_side() == side::device, "current_side() outside a scope is not the device");
        {
            residency::current_side_scope<backend> host_scope(preference::host);
            require(residency::current_side() == side::host, "current_side() inside a host scope is not the host");
            {
                residency::current_side_scope<backend> device_scope(preference::device);
                require(residency::current_side() == side::device, "current_side() inside a device scope is not the device");
            }
            require(residency::current_side() == side::host, "the host scope was not restored");
        }
        require(residency::current_side() == side::device, "current_side() was not restored outside every scope");

        allocation a(32);
        fill_device(a, 5);
        const std::size_t nwritten = 8 * sizeof(int);
        {
            residency::current_side_scope<backend> host_scope(preference::host);
            int *h = static_cast<int *>(residency::acquire(a.ptr, nwritten, side::host, access::write));
            require(h != nullptr, "the fresh host fill did not resolve");
            std::fill(h, h + 8, 31);
        }
        require(!registry::is_valid_on(a.ptr, side::device), "the device stayed valid after the host fill");

        delta d;
        require(residency::current_side() == side::device, "the unscoped side is not the device");
        void *p = residency::acquire(a.ptr, nwritten, residency::current_side(), access::read);
        require(p == static_cast<void *>(a.ptr), "the unscoped access did not run on the device");
        require_eq(d.h2d(), nwritten, "the unscoped access did not page the host only allocation back");

        const std::vector<int> observed = read_device(a.ptr, 8);
        require(std::all_of(observed.begin(), observed.end(), [](int v){return v == 31;}), "the unscoped device access did not observe the host data");
    }


    /*
     * 12. The device allocation recycling cache.  Inside a host scope a freed
     * block is parked rather than handed back to the driver and the next
     * allocation of the same size class takes it; outside a host scope nothing
     * is cached at all, so a pure device run allocates exactly as it always
     * did.  A recycled block comes back as a fresh allocation (device valid,
     * no cached lookup of it survives) but keeps its host mirror.
     */
    void test_allocation_cache()
    {
        alloc_cache::clear();
        const auto base = alloc_cache::stats();
        require_eq(base.parked_blocks, 0, "the recycling cache was not empty after clear()");
        require_eq(base.parked_bytes, 0, "the recycling cache reported parked bytes after clear()");

        //size classes: a multiple of 256 below 64 KB, then three mantissa bits
        require_eq(alloc_cache::size_class(1), 256, "a tiny request was not rounded to the small step");
        require_eq(alloc_cache::size_class(256), 256, "an exact small step request was rounded up");
        require_eq(alloc_cache::size_class(257), 512, "a small request was not rounded to the next step");
        require_eq(alloc_cache::size_class(64 * 1024), 64 * 1024, "the small/geometric boundary was rounded up");
        require_eq(alloc_cache::size_class(64 * 1024 + 1), 64 * 1024 + 8192, "a geometric request was not rounded to a 1/8 step");
        require_eq(alloc_cache::size_class((std::size_t(64) << 20) + 1), 0, "an oversized request was given a cache class");
        require(alloc_cache::size_class(3000) >= 3000 && alloc_cache::size_class(3000) - 3000 <= 3000 / 8, "a size class wasted more than 12.5%");

        //(a) outside a host scope nothing is cached
        {
            require(residency::current_side() == side::device, "the test started inside a host scope");
            const auto before = alloc_cache::stats();
            double *p = dev_allocator::allocate(1024);
            require(p != nullptr, "the unscoped allocation failed");
            dev_allocator::deallocate(p);
            require(p == nullptr, "deallocate did not clear the pointer");
            const auto after = alloc_cache::stats();
            require_eq(after.parks, before.parks, "an unscoped deallocation parked a block");
            require_eq(after.hits, before.hits, "an unscoped allocation consulted the cache");
            require_eq(after.misses, before.misses, "an unscoped allocation consulted the cache");
            require_eq(after.parked_blocks, 0, "an unscoped deallocation left a parked block");
        }

        //(b) inside a host scope a freed block comes straight back
        {
            residency::current_side_scope<backend> host_scope(preference::host);
            const std::size_t n = 1024;                 //8192 bytes, already a size class
            const std::size_t nbytes = n * sizeof(double);
            require_eq(alloc_cache::size_class(nbytes), nbytes, "the test size is not its own size class");

            double *p = dev_allocator::allocate(n);
            require(p != nullptr, "the host scope allocation failed");

            //touch it on the host so that the block owns a mirror
            double *h = static_cast<double *>(residency::acquire(p, nbytes, side::host, access::write));
            require(h != nullptr, "the host write did not resolve the fresh allocation");
            h[0] = 1.5;
            h[n - 1] = 2.5;
            const std::size_t mirrors = registry::host_state_count();
            require(mirrors != 0, "the host write did not allocate a mirror");
            const std::size_t nrecords = registry::size();

            const auto before = alloc_cache::stats();
            double *parked_ptr = p;
            dev_allocator::deallocate(p);
            const auto after_park = alloc_cache::stats();
            require_eq(after_park.parks, before.parks + 1, "the host scope deallocation did not park the block");
            require_eq(after_park.parked_blocks, before.parked_blocks + 1, "the parked block was not counted");
            require_eq(after_park.parked_bytes, before.parked_bytes + nbytes, "the parked bytes were not counted");
            require_eq(registry::size(), nrecords, "parking removed the block's registry record");
            require_eq(registry::host_state_count(), mirrors, "parking dropped the block's host mirror");

            double *q = dev_allocator::allocate(n);
            require(q == parked_ptr, "the allocation did not come back from the recycling cache");
            const auto after_take = alloc_cache::stats();
            require_eq(after_take.hits, after_park.hits + 1, "the cache hit was not counted");
            require_eq(after_take.parked_blocks, before.parked_blocks, "the recycled block stayed parked");
            require_eq(registry::host_state_count(), mirrors, "the recycled block did not reuse its host mirror");
            require(registry::is_valid_on(q, side::device), "the recycled block did not come back device valid");
            require(!registry::is_valid_on(q, side::host), "the recycled block came back host valid");

            //the bumped serial makes every cached lookup of the block miss, so
            //the first host access of the recycled block resolves again
            delta d;
            double *h2 = static_cast<double *>(residency::acquire(q, nbytes, side::host, access::write));
            require(h2 != nullptr, "the host write of the recycled block did not resolve");
            require_eq(d.slow(), 1, "the recycled block was resolved from a stale cache entry");
            require(h2 == h, "the recycled block was given a different host mirror");

            //a request that rounds up to the same class also hits
            dev_allocator::deallocate(q);
            double *r = dev_allocator::allocate(n - 1);
            require(r == parked_ptr, "a request rounding to the same class did not hit the cache");
            dev_allocator::deallocate(r);
            require_eq(alloc_cache::stats().parked_blocks, before.parked_blocks + 1, "the block was not parked again");
        }

        //(c) the per class cap: the block over the cap is freed, not parked
        {
            residency::current_side_scope<backend> host_scope(preference::host);
            const std::size_t n = 192;                  //1536 bytes, a class of its own
            const std::size_t nblocks = 64 + 1;         //one more than the per class cap
            const auto before = alloc_cache::stats();
            std::vector<double *> blocks(nblocks, nullptr);
            for (std::size_t i = 0; i < nblocks; ++i){blocks[i] = dev_allocator::allocate(n);}
            for (std::size_t i = 0; i < nblocks; ++i){dev_allocator::deallocate(blocks[i]);}
            const auto after = alloc_cache::stats();
            require_eq(after.parks - before.parks, 64, "the per class cap did not bound the parked blocks");
            require_eq(after.evictions - before.evictions, 1, "the block over the per class cap was not freed");
            require_eq(after.parked_blocks - before.parked_blocks, 64, "the per class cap was exceeded");
        }

        //(d) the total byte cap
        {
            residency::current_side_scope<backend> host_scope(preference::host);
            const std::size_t saved = alloc_cache::limit();
            alloc_cache::set_limit(0);
            const auto before = alloc_cache::stats();
            double *p = dev_allocator::allocate(1024);
            dev_allocator::deallocate(p);
            const auto after = alloc_cache::stats();
            require_eq(after.parks, before.parks, "a block was parked past the total byte cap");
            require_eq(after.evictions, before.evictions + 1, "the block past the total byte cap was not freed");
            alloc_cache::set_limit(saved);
            require_eq(alloc_cache::limit(), saved, "the cache limit was not restored");
        }

        //(e) clear() hands everything back, records included
        {
            const auto before = alloc_cache::stats();
            require(before.parked_blocks != 0, "there was nothing parked to clear");
            const std::size_t nrecords = registry::size();
            alloc_cache::clear();
            const auto after = alloc_cache::stats();
            require_eq(after.parked_blocks, 0, "clear() left parked blocks");
            require_eq(after.parked_bytes, 0, "clear() left parked bytes");
            require_eq(registry::size(), nrecords - before.parked_blocks, "clear() did not unregister the parked blocks");
        }
    }

    /*
     * 13. Re-initialising the backend without destroy() must clear the device
     * allocation recycling cache.  cuda_environment::init destroys and recreates
     * the underlying cuda memory pool, so any block still parked in the
     * allocator cache would otherwise be recycled out from under a pool that no
     * longer owns it (a dangling block).  This must not segfault.
     */
    void test_reinitialise_clears_cache()
    {
        const std::size_t n = 1024;                  //8192 bytes, its own size class
        const std::size_t nbytes = n * sizeof(double);

        {
            residency::current_side_scope<backend> host_scope(preference::host);
            std::vector<double *> blocks;
            for (int i = 0; i < 4; ++i)
            {
                double *p = dev_allocator::allocate(n);
                require(p != nullptr, "a pre-reinitialise allocation failed");
                blocks.push_back(p);
            }
            for (double *p : blocks){dev_allocator::deallocate(p);}
        }

        const auto before = alloc_cache::stats();
        require(before.parked_blocks > 0, "no blocks were parked ahead of the reinitialise");

        //re-initialise without destroy(): this recreates the cuda memory pool
        //that cuda_environment::init owns; any block still parked in the
        //allocator cache would now be dangling
        backend::initialise(0, 2);

        const auto after = alloc_cache::stats();
        require_eq(after.parked_blocks, 0, "reinitialising the backend did not clear the parked blocks");
        require_eq(after.parked_bytes, 0, "reinitialising the backend did not clear the parked bytes");

        //the backend must still be usable: none of this may touch a dangling block
        residency::current_side_scope<backend> host_scope(preference::host);
        double *q = dev_allocator::allocate(n);
        require(q != nullptr, "allocation after the reinitialise failed");

        double *h = static_cast<double *>(residency::acquire(q, nbytes, side::host, access::write));
        require(h != nullptr, "the host acquire after the reinitialise did not resolve");
        h[0] = 1.5;
        h[n - 1] = 2.5;
        require(h[0] == 1.5 && h[n - 1] == 2.5, "the host mirror after the reinitialise did not hold the written data");

        dev_allocator::deallocate(q);
    }

    struct test_case
    {
        const char *name;
        void (*run)();
    };

    const test_case tests[] = {
        //must stay first: heterogeneous_enabled is sticky
        {"pure_device_path_and_scratch_noop", &test_pure_device_path_and_scratch_noop},
        {"first_access_then_warm_reads", &test_first_access_then_warm_reads},
        {"read_write_upgrade_and_page_back", &test_read_write_upgrade_and_page_back},
        {"non_prefix_write_pages_in_first", &test_non_prefix_write_pages_in_first},
        {"reregistration_invalidates_cache", &test_reregistration_invalidates_cache},
        {"scratch_windowed_transfers", &test_scratch_windowed_transfers},
        {"publish_device_write", &test_publish_device_write},
        {"pinned_mirror_toggle", &test_pinned_mirror_toggle},
        {"host_mirror_if_valid", &test_host_mirror_if_valid},
        {"parallel_host_workers", &test_parallel_host_workers},
        {"current_side_and_unscoped_access", &test_current_side_and_unscoped_access},
        {"allocation_cache", &test_allocation_cache},
        {"reinitialise_clears_cache", &test_reinitialise_clears_cache},
    };
} // namespace

int main()
{
    std::size_t nfailed = 0;
    try
    {
        //two streams so that the host parallel_for branch has workers to bind
        backend::initialise(0, 2);
    }
    catch (const std::exception &ex)
    {
        std::cerr << "residency_scope_test: FAIL: could not initialise the cuda backend: " << ex.what() << '\n';
        return 1;
    }

    for (const auto &t : tests)
    {
        try
        {
            registry::reset_stats();
            t.run();
            std::cout << "[ PASS ] " << t.name << '\n';
        }
        catch (const std::exception &ex)
        {
            ++nfailed;
            std::cout << "[ FAIL ] " << t.name << ": " << ex.what() << '\n';
        }
    }

    backend::destroy();
    if (nfailed == 0)
    {
        std::cout << "residency_scope_test: PASS (" << (sizeof(tests) / sizeof(tests[0])) << " tests)\n";
        return 0;
    }
    std::cout << "residency_scope_test: FAIL (" << nfailed << " of " << (sizeof(tests) / sizeof(tests[0])) << " tests)\n";
    return 1;
}
