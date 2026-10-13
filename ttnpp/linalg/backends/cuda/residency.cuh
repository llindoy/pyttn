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

#ifndef PYTTN_LINALG_BACKENDS_CUDA_RESIDENCY_CUH_
#define PYTTN_LINALG_BACKENDS_CUDA_RESIDENCY_CUH_

#include <common/exception_handling.hpp>

#include "cuda_backend.hpp"
#include "cuda_utils.cuh"

#include "../residency_types.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <vector>

namespace linalg
{
    /*
     * Per allocation host/device residency tracking for the cuda backend.
     *
     * The side an operation runs on is decided once per node update by the
     * sweeping algorithm (current_side_scope).  Inside a scope every operation
     * runs on the scope side; outside any scope everything runs on the device.
     * The registry only tracks, per device allocation, which side currently
     * holds valid data and moves data across when an access needs it.  The
     * slow path (registry::resolve, one mutex) is entered once per pointer per
     * validity change; every later access is answered from a thread local
     * cache (residency::acquire).
     */
    namespace residency
    {
        //the state of a single device allocation
        struct record
        {
            void *dev = nullptr;                    //device pointer
            std::size_t bytes = 0;

            void *host = nullptr;                   //host mirror
            std::size_t host_bytes = 0;
            bool host_pinned = false;
            bool pinned_requested = false;          //whether the mirror should be page locked
            bool parked = false;                    //held by the recycling cache: its mirror is not counted

            std::atomic<std::uint8_t> valid{masks::dev};

            //scratch buffers are never transferred on a write and only the
            //requested window on a cross side read.  Atomic so that the hot
            //path can confirm an existing tag without the registry lock.
            std::atomic<bool> scratch{false};

            //a partitioned allocation is shared by several tensors (the sets of
            //a multiset node), each written on its own.  A write of its first
            //block is then not a write of the whole allocation.
            bool partitioned = false;

            //upper bound on the bytes written on the currently authoritative
            //side.  Node and environment tensors are capacity sized, so a
            //transfer only moves [0, hi) rather than the whole allocation.
            std::size_t hi = 0;

            //side of the last write (scratch: hi resets when it changes)
            std::uint8_t written_side = masks::dev;

            //identity of the record as seen by cached lookups.  Bumped when the
            //record is (re)used, when the mirror is (re)allocated and whenever
            //the valid mask changes, so that a cached entry can never describe
            //a stale state.
            std::atomic<std::uint64_t> serial{0};
            std::atomic<bool> live{false};

            std::uint8_t valid_mask() const { return valid.load(std::memory_order_relaxed); }
            bool device_valid() const { return (valid_mask() & masks::dev) != 0; }
            bool host_valid() const { return (valid_mask() & masks::host) != 0; }
            bool valid_on(side s) const { return (valid_mask() & mask_of(s)) != 0; }

            bool current(std::uint64_t s) const { return live.load(std::memory_order_relaxed) && serial.load(std::memory_order_relaxed) == s; }
        };

        //the result of resolving a pointer on a side
        struct handle
        {
            void *ptr;              //the pointer to use on the requested side (nullptr: not registered, host side)
            const record *rec;      //nullptr if the pointer is not a registered device allocation
            std::uint64_t serial;
            std::size_t avail;      //bytes from ptr to the end of the allocation
        };

        namespace detail
        {
            inline std::mutex &registry_mutex()
            {
                static std::mutex m;
                return m;
            }

            //records live in a deque so that pointers to them stay valid for the
            //lifetime of the process; retired records are recycled
            inline std::deque<record> &storage()
            {
                static std::deque<record> s;
                return s;
            }

            inline std::vector<record *> &free_list()
            {
                static std::vector<record *> f;
                return f;
            }

            inline std::map<void *, record *> &records()
            {
                static std::map<void *, record *> m;
                return m;
            }

            inline std::uint64_t next_serial()
            {
                static std::atomic<std::uint64_t> s{1};
                return s.fetch_add(1, std::memory_order_relaxed);
            }

            // Number of live records that own a host mirror.  A host copy can
            // only be the sole valid copy of an allocation if a mirror exists,
            // so zero means every allocation is valid on the device and device
            // side accesses need no registry work at all (the pure device path).
            // The mirror of a parked record is not counted: nobody owns the
            // block, so no access can reach it.
            inline std::atomic<std::size_t> &host_state_count()
            {
                static std::atomic<std::size_t> c{0};
                return c;
            }

            // Set (permanently) the first time a host scope is entered.  Until
            // then scratch tagging is skipped: it only matters once a host
            // scope can run, and the buffers are re-tagged on every reset, so
            // the pure device path pays nothing for it.
            inline std::atomic<bool> &heterogeneous_enabled()
            {
                static std::atomic<bool> e{false};
                return e;
            }

            //counters updated under the registry mutex
            struct counters
            {
                std::uint64_t host_to_device = 0;
                std::uint64_t device_to_host = 0;
                std::uint64_t transfers = 0;
                std::uint64_t scratch_crossings = 0;
                std::uint64_t slow_resolutions = 0;
            };

            inline counters &global_counters()
            {
                static counters c;
                return c;
            }

            //cache hits are counted per thread and summed in stats()
            struct alignas(64) thread_counters
            {
                std::atomic<std::uint64_t> cache_hits{0};
            };

            inline std::mutex &counter_mutex()
            {
                static std::mutex m;
                return m;
            }

            inline std::deque<thread_counters> &all_thread_counters()
            {
                static std::deque<thread_counters> c;
                return c;
            }

            inline thread_counters &local_counters()
            {
                static thread_local thread_counters *mine = []()
                {
                    std::lock_guard<std::mutex> lock(counter_mutex());
                    all_thread_counters().emplace_back();
                    return &all_thread_counters().back();
                }();
                return *mine;
            }

            //Everything the hot path needs per thread, in ONE trivially constructible thread_local (no init guard, a single
            //__tls_get_addr per acquire instead of one for the table and one for the hit counter, each behind a guard).
            struct tls_block
            {
                void *table;
                thread_counters *ctr;
            };

            inline tls_block &tls()
            {
                static thread_local tls_block t{nullptr, nullptr};
                return t;
            }

            __attribute__((noinline)) inline thread_counters *init_counters(tls_block &t)
            {
                t.ctr = &local_counters();
                return t.ctr;
            }

            inline void count_hit(tls_block &t)
            {
                thread_counters *c = t.ctr;
                if (__builtin_expect(c == nullptr, 0)){c = init_counters(t);}
                auto &h = c->cache_hits;
                h.store(h.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
            }

            inline cudaStream_t current_stream()
            {
                return reinterpret_cast<cudaStream_t>(const_cast<void *>(cuda_backend::environment().current_stream()));
            }

            //find the record containing ptr
            inline record *lookup_locked(const void *ptr, std::size_t &offset)
            {
                if (ptr == nullptr){return nullptr;}
                auto &map = records();
                auto it = map.upper_bound(const_cast<void *>(ptr));
                if (it == map.begin()){return nullptr;}
                --it;
                record *r = it->second;
                const char *base = static_cast<const char *>(r->dev);
                const char *q = static_cast<const char *>(ptr);
                if (q < base || q >= base + r->bytes){return nullptr;}
                offset = static_cast<std::size_t>(q - base);
                return r;
            }

            inline void bump(record &r) { r.serial.store(next_serial(), std::memory_order_relaxed); }

            //any change of the valid mask invalidates cached lookups of the record
            inline void set_valid_locked(record &r, std::uint8_t m)
            {
                if (r.valid_mask() == m){return;}
                r.valid.store(m, std::memory_order_relaxed);
                bump(r);
            }

            inline void free_mirror_locked(record &r)
            {
                if (r.host != nullptr)
                {
                    if (r.host_pinned){cuda_safe_call(cudaFreeHost(r.host));}
                    else{std::free(r.host);}
                    if (!r.parked){host_state_count().fetch_sub(1, std::memory_order_relaxed);}
                }
                r.host = nullptr;
                r.host_bytes = 0;
                r.host_pinned = false;
            }

            inline void ensure_mirror_locked(record &r)
            {
                if (r.host != nullptr && r.host_bytes >= r.bytes && r.host_pinned == r.pinned_requested){return;}
                free_mirror_locked(r);
                if (r.pinned_requested)
                {
                    void *p = nullptr;
                    CALL_AND_HANDLE(cuda_safe_call(cudaMallocHost(&p, r.bytes)), "Failed to allocate the page locked host mirror of a device allocation.");
                    r.host = p;
                    r.host_pinned = true;
                }
                else
                {
                    r.host = std::malloc(r.bytes);
                    ASSERT(r.host != nullptr, "Failed to allocate the host mirror of a device allocation.");
                    r.host_pinned = false;
                }
                r.host_bytes = r.bytes;
                host_state_count().fetch_add(1, std::memory_order_relaxed);
                bump(r);
            }

            // Copy [offset, offset+nbytes) of the allocation on to side `to`
            // from the other side.  The device is synchronised first so that
            // every pending kernel on every stream has finished with the
            // buffer, then the copy runs synchronously on the current stream.
            inline void copy_locked(record &r, side to, std::size_t offset, std::size_t nbytes)
            {
                if (to == side::host){CALL_AND_RETHROW(ensure_mirror_locked(r));}
                if (nbytes == 0){return;}
                ASSERT(r.host != nullptr, "Failed to transfer a device allocation.  The host mirror has not been allocated.");
                CALL_AND_HANDLE(cuda_backend::synchronise(), "Failed to synchronise the device before a residency transfer.");
                cudaStream_t stream = current_stream();
                counters &c = global_counters();
                if (to == side::host)
                {
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(static_cast<char *>(r.host) + offset, static_cast<const char *>(r.dev) + offset, nbytes, cudaMemcpyDeviceToHost, stream)), "Failed to page a device allocation in to its host mirror.");
                    c.device_to_host += nbytes;
                }
                else
                {
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(static_cast<char *>(r.dev) + offset, static_cast<const char *>(r.host) + offset, nbytes, cudaMemcpyHostToDevice, stream)), "Failed to page a host mirror back to the device.");
                    c.host_to_device += nbytes;
                }
                CALL_AND_HANDLE(cuda_safe_call(cudaStreamSynchronize(stream)), "Failed to synchronise the stream following a residency transfer.");
                ++c.transfers;
            }

            /*
             * The transfer rules.  [offset, offset+nbytes) of the record is
             * accessed on side s with access a.
             *
             * coherent buffers:
             *   - a read (or read-write) on a side that is not valid pages in
             *     [0, max(hi, offset+nbytes)) once; both sides are then valid.
             *   - a write leaves only s valid.  A write starting at offset 0 is
             *     a fresh fill: nothing is paged in first and hi is reset to the
             *     written range.  A write elsewhere first pages in the live
             *     extent (so the untouched part survives) and grows hi.  In a
             *     partitioned allocation a write at offset 0 is only a fresh
             *     fill if it covers the whole live extent.
             * scratch buffers:
             *   - never transferred on a write; hi resets when the writing side
             *     changes and tracks the written extent.
             *   - a cross side read copies only the requested window clipped to
             *     [0, hi) from the side of the last write (a scratch crossing).
             */
            inline void resolve_locked(record &r, std::size_t offset, std::size_t nbytes, side s, access a)
            {
                const std::uint8_t m = mask_of(s);
                const std::size_t end = offset + nbytes;
                if (s == side::host){CALL_AND_RETHROW(ensure_mirror_locked(r));}

                if (r.scratch.load(std::memory_order_relaxed))
                {
                    if (a != access::write && !r.valid_on(s))
                    {
                        ++global_counters().scratch_crossings;
                        const std::size_t top = std::min(end, r.hi);
                        if (top > offset){CALL_AND_RETHROW(copy_locked(r, s, offset, top - offset));}
                        set_valid_locked(r, static_cast<std::uint8_t>(r.valid_mask() | m));
                    }
                    if (a != access::read)
                    {
                        if (r.written_side != m)
                        {
                            r.hi = 0;
                            r.written_side = m;
                        }
                        r.hi = std::max(r.hi, end);
                        set_valid_locked(r, m);
                    }
                    return;
                }

                const bool fresh = (a == access::write && offset == 0 && (!r.partitioned || end >= r.hi));
                if (!fresh && !r.valid_on(s))
                {
                    CALL_AND_RETHROW(copy_locked(r, s, 0, std::max(r.hi, end)));
                    set_valid_locked(r, static_cast<std::uint8_t>(r.valid_mask() | m));
                }
                if (a != access::read)
                {
                    r.hi = (fresh ? end : std::max(r.hi, end));
                    r.written_side = m;
                    set_valid_locked(r, m);
                }
            }

            // Reset a record to the state add() leaves it in, keeping the host
            // mirror (and the page lock request) so that a recycled block does
            // not pay for a mirror malloc/free again.  The data held by either
            // side is discarded: a recycled block is a fresh allocation whose
            // contents are undefined, and the device holds it, exactly as for a
            // block that has just come back from cudaMalloc.
            inline void revive_locked(record &r)
            {
                if (r.parked && r.host != nullptr){host_state_count().fetch_add(1, std::memory_order_relaxed);}
                r.parked = false;
                r.valid.store(masks::dev, std::memory_order_relaxed);
                r.scratch.store(false, std::memory_order_relaxed);
                r.partitioned = false;
                r.hi = r.bytes;
                r.written_side = masks::dev;
                r.live.store(true, std::memory_order_relaxed);
                bump(r);
            }

            inline void retire_locked(record *r)
            {
                free_mirror_locked(*r);
                r->parked = false;
                r->valid.store(masks::dev, std::memory_order_relaxed);
                r->scratch.store(false, std::memory_order_relaxed);
                r->partitioned = false;
                r->dev = nullptr;
                r->bytes = 0;
                r->hi = 0;
                r->written_side = masks::dev;
                r->pinned_requested = false;
                r->live.store(false, std::memory_order_relaxed);
                bump(*r);
            }
        } // namespace detail

        class registry
        {
        public:
            // add device buffer to registry
            static void add(void *dev, std::size_t bytes)
            {
                if (dev == nullptr || bytes == 0){return;}
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                auto &map = detail::records();
                auto existing = map.find(dev);
                if (existing != map.end())
                {
                    detail::retire_locked(existing->second);
                    detail::free_list().push_back(existing->second);
                    map.erase(existing);
                }

                record *r = nullptr;
                auto &fl = detail::free_list();
                if (!fl.empty())
                {
                    r = fl.back();
                    fl.pop_back();
                }
                else
                {
                    detail::storage().emplace_back();
                    r = &detail::storage().back();
                }

                r->dev = dev;
                r->bytes = bytes;
                r->host = nullptr;
                r->host_bytes = 0;
                r->host_pinned = false;
                r->pinned_requested = false;
                r->parked = false;
                r->valid.store(masks::dev, std::memory_order_relaxed);
                r->scratch.store(false, std::memory_order_relaxed);
                r->partitioned = false;
                //the written extent is unknown until a write is recorded
                r->hi = bytes;
                r->written_side = masks::dev;
                r->live.store(true, std::memory_order_relaxed);
                detail::bump(*r);
                map[dev] = r;
            }

            // Remove device buffer from registry
            static void remove(void *dev)
            {
                if (dev == nullptr){return;}
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                auto &map = detail::records();
                auto it = map.find(dev);
                if (it == map.end()){return;}
                detail::retire_locked(it->second);
                detail::free_list().push_back(it->second);
                map.erase(it);
            }

            /*
             * Park a device allocation.  The block keeps its record, its size
             * and its host mirror but is no longer owned by anyone, so the
             * mirror leaves host_state_count() until the block is recycled: the byte
             * count of the allocation is returned (0 if dev is not the base of
             * a registered allocation, in which case nothing has changed and
             * the caller must free it the usual way).
             *
             * Bumping the serial is what makes this safe: every thread local
             * cache entry describing the record is invalidated by the bump, so
             * a stale entry can never resolve to a parked block.  The record
             * stays live and in the map, so remove() works on it exactly as on
             * any other record should the parking cache decide to free it.
             */
            static std::size_t park(void *dev)
            {
                if (dev == nullptr){return 0;}
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                auto &map = detail::records();
                auto it = map.find(dev);
                if (it == map.end()){return 0;}
                record &r = *it->second;
                if (!r.parked && r.host != nullptr){detail::host_state_count().fetch_sub(1, std::memory_order_relaxed);}
                r.parked = true;
                detail::bump(r);
                return r.bytes;
            }

            // Hand a parked block back out as a fresh allocation of bytes bytes.
            static void recycle(void *dev, std::size_t bytes)
            {
                if (dev == nullptr){return;}
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                auto &map = detail::records();
                auto it = map.find(dev);
                if (it == map.end()){RAISE_EXCEPTION("Failed to recycle a parked device allocation.  The block is not registered.");}
                record &r = *it->second;
                if (r.bytes != bytes){RAISE_EXCEPTION("Failed to recycle a parked device allocation.  The block has the wrong size.");}
                detail::revive_locked(r);
            }

            // The slow path: make [ptr, ptr+nbytes) (nbytes == 0: to the end of
            // the allocation) usable on side s with access a, transferring if
            // needed, and return the pointer to use on that side.  A pointer
            // that is not a registered device allocation resolves to itself on
            // the device and to nullptr on the host.
            static handle resolve(const void *ptr, std::size_t nbytes, side s, access a)
            {
                handle h{(s == side::device ? const_cast<void *>(ptr) : nullptr), nullptr, 0, 0};
                if (ptr == nullptr){return h;}
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                ++detail::global_counters().slow_resolutions;
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr){return h;}
                const std::size_t avail = r->bytes - offset;
                const std::size_t n = (nbytes == 0 ? avail : std::min(nbytes, avail));
                CALL_AND_RETHROW(detail::resolve_locked(*r, offset, n, s, a));
                h.ptr = (s == side::host ? static_cast<void *>(static_cast<char *>(r->host) + offset) : const_cast<void *>(ptr));
                h.rec = r;
                h.serial = r->serial.load(std::memory_order_relaxed);
                h.avail = avail;
                return h;
            }

            //tag the allocation containing ptr as scratch.  A no-op until the
            //first host scope has been entered (see heterogeneous_enabled).
            //Tagging sites run once per node update, so an already tagged
            //record is confirmed through the thread local cache without the
            //registry lock (see mark_scratch_cached below).
            static void mark_scratch(const void *ptr)
            {
                if (ptr == nullptr || !detail::heterogeneous_enabled().load(std::memory_order_relaxed)){return;}
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr || r->scratch.load(std::memory_order_relaxed)){return;}
                r->scratch.store(true, std::memory_order_relaxed);
                //the written extent is kept: whichever side is valid now holds it
                r->written_side = (r->host_valid() && !r->device_valid() ? masks::host : masks::dev);
                detail::bump(*r);
            }

            //tag the allocation starting at ptr as partitioned, with its first
            //live_bytes bytes in use.  The owner calls this whenever it lays its
            //blocks out afresh, which is also what keeps hi at the packed extent
            //rather than at the largest extent ever written.
            static void mark_partitioned(const void *ptr, std::size_t live_bytes)
            {
                if (ptr == nullptr){return;}
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                auto it = detail::records().find(const_cast<void *>(ptr));
                if (it == detail::records().end()){return;}
                record &r = *it->second;
                if (r.partitioned && r.hi == live_bytes){return;}
                r.partitioned = true;
                r.hi = std::min(live_bytes, r.bytes);
                detail::bump(r);
            }

            // A device side write made inside a host scope (the rng fill): copy
            // the written window to the mirror so that the host reads which
            // follow see it without paging the whole allocation in.
            static void publish_device_write(const void *ptr, std::size_t nbytes)
            {
                if (ptr == nullptr || nbytes == 0 || scope_storage<cuda_backend>().side != preference::host ||
                    detail::host_state_count().load(std::memory_order_relaxed) == 0){return;}
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr){return;}
                ASSERT(offset + nbytes <= r->bytes, "Failed to publish a device write to the host mirror.  The window runs past the end of the allocation.");
                CALL_AND_RETHROW(detail::copy_locked(*r, side::host, offset, nbytes));
                r->hi = std::max(r->hi, offset + nbytes);
                r->written_side = masks::host;
                r->valid.store(masks::both, std::memory_order_relaxed);
                detail::bump(*r);
            }

            //declare that the allocation containing ptr has been written on s
            //without going through the registry
            static void mark_written(const void *ptr, side s)
            {
                if (s == side::device && detail::host_state_count().load(std::memory_order_relaxed) == 0){return;}
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr){return;}
                CALL_AND_RETHROW(detail::resolve_locked(*r, offset, r->bytes - offset, s, access::write));
            }

            //set page lock status of the mirror
            static void set_pinned_mirror(const void *ptr, bool enable)
            {
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr || r->pinned_requested == enable){return;}
                r->pinned_requested = enable;
                if (r->host != nullptr && r->host_pinned != enable)
                {
                    //the mirror is dropped, so the device must hold the data
                    if (!r->device_valid()){CALL_AND_RETHROW(detail::copy_locked(*r, side::device, 0, r->hi));}
                    detail::free_mirror_locked(*r);
                    r->valid.store(masks::dev, std::memory_order_relaxed);
                    detail::bump(*r);
                }
            }

            static bool is_valid_on(const void *ptr, side s)
            {
                if (detail::host_state_count().load(std::memory_order_relaxed) == 0){return (s == side::device);}
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                return (r == nullptr ? (s == side::device) : r->valid_on(s));
            }

            //the host mirror of [ptr, ptr+nbytes) if the host copy is valid,
            //otherwise nullptr.  No transfer is made.
            static const void *host_mirror_if_valid(const void *ptr, std::size_t nbytes)
            {
                if (detail::host_state_count().load(std::memory_order_relaxed) == 0){return nullptr;}
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr || r->host == nullptr || !r->host_valid() || offset + nbytes > r->bytes){return nullptr;}
                return static_cast<const void *>(static_cast<const char *>(r->host) + offset);
            }

            static std::size_t host_state_count() { return detail::host_state_count().load(std::memory_order_relaxed); }

            static std::size_t size()
            {
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                return detail::records().size();
            }

            static transfer_stats stats()
            {
                transfer_stats s;
                {
                    std::lock_guard<std::mutex> lock(detail::registry_mutex());
                    const detail::counters &c = detail::global_counters();
                    s.bytes_host_to_device = c.host_to_device;
                    s.bytes_device_to_host = c.device_to_host;
                    s.n_syncs = c.transfers;
                    s.scratch_crossings = c.scratch_crossings;
                    s.slow_resolutions = c.slow_resolutions;
                }
                s.cache_hits = 0;
                std::lock_guard<std::mutex> lock(detail::counter_mutex());
                for (const auto &t : detail::all_thread_counters()){s.cache_hits += t.cache_hits.load(std::memory_order_relaxed);}
                return s;
            }

            static void reset_stats()
            {
                {
                    std::lock_guard<std::mutex> lock(detail::registry_mutex());
                    detail::global_counters() = detail::counters{};
                }
                std::lock_guard<std::mutex> lock(detail::counter_mutex());
                for (auto &t : detail::all_thread_counters()){t.cache_hits.store(0, std::memory_order_relaxed);}
            }
        };

        /*
         * The hot path.  A thread local direct mapped cache of resolved
         * pointers.  A hit costs a few compares and one relaxed load of the
         * record serial; the serial changes whenever the record is reused, its
         * mirror moves or its valid mask changes, so a hit can never hand back
         * a stale side.
         */
        namespace detail
        {
            struct cache_entry
            {
                const void *key;
                void *resolved;
                const record *rec;
                std::uint64_t serial;
                std::size_t avail;
                std::size_t nbytes;
                std::uint8_t side_mask;
                bool writable;
            };

            static constexpr std::size_t cache_bits = 13;
            static constexpr std::size_t cache_size = std::size_t(1) << cache_bits;

            __attribute__((noinline)) inline cache_entry *make_cache_table(tls_block &t)
            {
                static thread_local std::vector<cache_entry> table(cache_size, cache_entry{});
                t.table = table.data();
                return table.data();
            }

            inline cache_entry *cache_table(tls_block &t)
            {
                cache_entry *p = static_cast<cache_entry *>(t.table);
                if (__builtin_expect(p == nullptr, 0)){p = make_cache_table(t);}
                return p;
            }

            inline std::size_t cache_slot(const void *ptr)
            {
                std::uint64_t x = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ptr));
                x ^= x >> 17;
                x *= 0x9E3779B97F4A7C15ull;
                return static_cast<std::size_t>(x >> (64 - cache_bits));
            }
        } // namespace detail

        //the side operations run on right now
        inline side current_side() { return (scope_storage<cuda_backend>().side == preference::host ? side::host : side::device); }

        //resolve ptr on side s for access a, through the thread local cache
        inline handle acquire_handle(const void *ptr, std::size_t nbytes, side s, access a)
        {
            if (ptr == nullptr){return handle{nullptr, nullptr, 0, 0};}
            // pure device path: with no host state anywhere every allocation is
            // valid on the device, so a device access needs no registry work
            if (s == side::device && detail::host_state_count().load(std::memory_order_relaxed) == 0){return handle{const_cast<void *>(ptr), nullptr, 0, 0};}
            detail::tls_block &tb = detail::tls();
            detail::cache_entry &e = detail::cache_table(tb)[detail::cache_slot(ptr)];
            const bool need_write = (a != access::read);
            if (e.key == ptr && e.side_mask == mask_of(s) && (!need_write || e.writable) &&
                e.rec != nullptr && e.rec->serial.load(std::memory_order_relaxed) == e.serial)
            {
                const std::size_t n = (nbytes == 0 ? e.avail : nbytes);
                if (n <= e.nbytes)
                {
                    detail::count_hit(tb);
                    return handle{e.resolved, e.rec, e.serial, e.avail};
                }
            }
            handle h;
            CALL_AND_RETHROW(h = registry::resolve(ptr, nbytes, s, a));
            if (h.rec != nullptr)
            {
                e.key = ptr;
                e.resolved = h.ptr;
                e.rec = h.rec;
                e.serial = h.serial;
                e.avail = h.avail;
                e.nbytes = (nbytes == 0 ? h.avail : std::min(nbytes, h.avail));
                e.side_mask = mask_of(s);
                e.writable = need_write;
            }
            return h;
        }

        inline void *acquire(const void *ptr, std::size_t nbytes, side s, access a)
        {
            handle h;
            CALL_AND_RETHROW(h = acquire_handle(ptr, nbytes, s, a));
            return h.ptr;
        }

        //mark_scratch with a lock free confirmation of an existing tag
        inline void mark_scratch_cached(const void *ptr)
        {
            if (ptr == nullptr || !detail::heterogeneous_enabled().load(std::memory_order_relaxed)){return;}
            const detail::cache_entry &e = detail::cache_table(detail::tls())[detail::cache_slot(ptr)];
            if (e.key == ptr && e.rec != nullptr && e.rec->serial.load(std::memory_order_relaxed) == e.serial &&
                e.rec->scratch.load(std::memory_order_relaxed)){return;}
            CALL_AND_RETHROW(registry::mark_scratch(ptr));
        }

        //cuda implementation of the residency policy
        template <>
        struct policy<cuda_backend>
        {
            static inline void mark_scratch(const void *ptr) { CALL_AND_RETHROW(mark_scratch_cached(ptr)); }
            static inline void mark_partitioned(const void *ptr, std::size_t live_bytes) { CALL_AND_RETHROW(registry::mark_partitioned(ptr, live_bytes)); }
            static inline scope_state current_scope() { return scope_storage<cuda_backend>(); }
            static inline void set_current_scope(scope_state st)
            {
                if (st.side == preference::host){detail::heterogeneous_enabled().store(true, std::memory_order_relaxed);}
                scope_storage<cuda_backend>() = st;
            }
            static inline std::uint64_t new_scope_id()
            {
                static std::atomic<std::uint64_t> next{1};
                return next.fetch_add(1, std::memory_order_relaxed);
            }
            static inline transfer_stats stats() { return registry::stats(); }
            static inline void reset_stats() { registry::reset_stats(); }
        };

    } // namespace residency
} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_CUDA_RESIDENCY_CUH_//
