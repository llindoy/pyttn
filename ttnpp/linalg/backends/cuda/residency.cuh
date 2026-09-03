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
     * Per allocation residency tracking for the cuda backend.
     *
     * The backend already gives every cuda tensor a host mirror (see
     * host_access.cuh), but that mirror is a property of the OBJECT rather than
     * of the buffer: a copy of a tensor gets an empty mirror of its own, and a
     * view or a slice of a tensor mirrors its own window independently of the
     * parent.  Two objects referring to the same device memory therefore pay
     * two transfers and, worse, can disagree about whether the memory they
     * share has been written to since it was last read on the host.
     *
     * This file moves that state to where it belongs, the ALLOCATION.  Every
     * buffer handed out by allocator<T, cuda_backend> gets a record here that
     * owns the (lazily allocated, optionally page locked) host mirror of the
     * whole allocation and a two bit validity mask saying which side - device,
     * host, or both - currently holds the truth.  A view, a slice, or a copy of
     * a tensor resolves to the same record and so shares both the mirror and
     * the validity, which is what makes it possible to decide per node whether
     * to run an operation on the device or on the host.
     *
     * P0 SCOPE: the registry only tracks residency.  All compute still runs on
     * the device; nothing here ever moves an operation to the host.  Its job
     * for now is to make the host mirror coherent and shared, and to make the
     * "which side is this buffer on" query cheap enough that the per operation
     * dispatch of the following phase can afford to ask it.
     *
     * Cost: a pure GPU run never marks anything host valid or host preferred,
     * so host_state_count() stays zero and every acquire/choose call on the
     * device side returns after a single relaxed atomic load, without taking
     * the registry lock or performing a lookup.
     */
    namespace residency
    {
        // side, preference, masks::*, mask_of and transfer_stats live in
        // backends/residency_types.hpp: they appear in the signatures of
        // policy<backend> below, which the tensor storage layer and the
        // sweeping algorithms call from translation units that cannot include
        // this (cuda) header.

        /*
         * The state of one device allocation.
         *
         * dev/bytes describe the device buffer exactly as the allocator handed
         * it out.  host is the mirror of the WHOLE allocation, allocated the
         * first time the allocation is acquired on the host and freed with the
         * record; a partial mirror is deliberately not supported, since the
         * point of the record is that every view of the allocation addresses
         * the same host bytes at the same offsets as it addresses the device
         * bytes.
         *
         * valid is a bitmask over masks::dev / masks::host.  At least one bit
         * is always set: a freshly allocated buffer starts device valid (its
         * contents are undefined, but they are undefined ON THE DEVICE, which
         * is exactly the status quo the rest of the library is written
         * against).
         *
         * Records are never destroyed, only recycled (see detail::storage
         * below), so a record pointer handed out to a caller stays safe to
         * dereference for the lifetime of the process.  What it does NOT stay
         * is a pointer to the same allocation: serial is bumped whenever the
         * record is recycled onto a new allocation, and whenever its mirror
         * moves, so a holder can tell in one comparison whether what it cached
         * still describes what it thinks it does.
         */
        struct record
        {
            void *dev;
            std::size_t bytes;

            mutable void *host;
            mutable std::size_t host_bytes;
            mutable bool host_pinned;
            // whether a mirror allocated from now on should be page locked
            mutable bool pinned_requested;

            mutable std::uint8_t valid;
            mutable preference pref;
            /*
             * Whether pref was INHERITED from an operation's inputs rather than
             * asked for by a policy (see registry::choose_impl).
             *
             * An inherited preference may be replaced by a later inherited one,
             * so that a buffer follows the data it is derived from; a preference
             * a policy asked for is never overwritten by inheritance.  Without
             * the distinction an inherited preference would latch, and a scratch
             * buffer that once served a host placed node would keep pulling work
             * to the host after that node had moved.
             */
            mutable bool pref_inherited;

            // bumped on recycling and on any move of the host mirror
            mutable std::uint64_t serial;
            // false while the record sits on the free list
            mutable bool live;

            // per record accounting, in bytes actually transferred
            mutable std::uint64_t bytes_in;
            mutable std::uint64_t bytes_out;

            /*
             * The stream the most recent DEVICE side write to this allocation
             * was issued on, and the stamp epoch that write was made in.
             *
             * Two non-null cuda streams do not synchronise with each other, so
             * a device to host copy issued on this thread's current stream is
             * NOT ordered after a kernel that wrote the buffer on a different
             * one; under nstreams() > 1 that reads back whatever the buffer
             * held before the kernel landed.  transfer_locked uses these two
             * fields to insert an event wait for exactly that case.
             *
             * The epoch is what says whether the stream handle can be trusted.
             * A device write only records its stream while the registry holds
             * some host state (the write path short circuits before the lookup
             * otherwise), so a stamp is only meaningful if no unstamped device
             * write can have happened since: detail::stamp_epoch() is bumped
             * every time the host state count falls back to zero, which is
             * precisely when unstamped writes become possible again.  A stamp
             * from an older epoch, or none at all (epoch 0), means "written on
             * an unknown stream" and is handled with a device synchronise.
             */
            mutable void *last_dev_stream;
            mutable std::uint64_t last_dev_epoch;

            bool device_valid() const { return (valid & masks::dev) != 0; }
            bool host_valid() const { return (valid & masks::host) != 0; }
            bool valid_on(side s) const { return (valid & mask_of(s)) != 0; }

            // does this record still describe the allocation a caller resolved
            // at the given serial
            bool current(std::uint64_t s) const { return live && serial == s; }
        };

        namespace detail
        {
            /*
             * Number of records that are host valid or that carry a preference.
             *
             * This is the fast path guard.  While it is zero every allocation
             * is device-only, so acquiring any allocation for reading or
             * writing on the device is a no-op and choose() can only ever
             * answer "device".  Kept as a relaxed atomic: it is monotone
             * information used to skip work that would be a no-op anyway, and
             * every transition of it is made under the registry lock, so a
             * thread that reads a stale zero either really has no host state to
             * observe or is racing with a host acquire it is not synchronised
             * against in the first place.
             */
            inline std::atomic<std::size_t> &host_state_count()
            {
                static std::atomic<std::size_t> count(0);
                return count;
            }

            // Source of record serials.  Deliberately monotone for the whole
            // process, so a serial captured at any point identifies exactly one
            // (record, allocation, mirror) triple for ever.
            inline std::uint64_t next_serial()
            {
                static std::atomic<std::uint64_t> counter(1);
                return counter.fetch_add(1, std::memory_order_relaxed);
            }

            /*
             * The epoch a record's last_dev_stream stamp belongs to.
             *
             * Bumped (under the registry lock) every time host_state_count()
             * falls back to zero, since from that moment device writes take
             * their fast path and stop recording the stream they ran on.  A
             * stamp whose epoch is not the current one therefore says nothing
             * about where the buffer was last written, and record 0, the value
             * a fresh record carries, never matches.
             */
            inline std::atomic<std::uint64_t> &stamp_epoch()
            {
                static std::atomic<std::uint64_t> e(1);
                return e;
            }

            inline std::mutex &registry_mutex()
            {
                static std::mutex m;
                return m;
            }

            /*
             * Record storage.
             *
             * Records live in a deque that is only ever appended to, and are
             * recycled through a free list rather than destroyed.  A deque does
             * not move the elements it already holds when it grows, so a record
             * pointer handed to a caller - the thread local lookup cache below,
             * or the cache_flag of a host_access object - stays dereferenceable
             * for ever, and the serial on it says whether it still describes
             * the allocation the caller resolved.
             *
             * The alternative, holding records in the map itself, would make
             * every free anywhere in the process invalidate every cached record
             * pointer, which turns a `x.from_host(); for(i) ... x(i) ...` loop
             * that allocates a temporary into one registry probe per element.
             *
             * The deque only ever grows to the peak number of simultaneously
             * live device allocations.
             */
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

            // Ordered by device address so that a pointer into the middle of an
            // allocation can be resolved with one upper_bound.
            inline std::map<void *, record *> &records()
            {
                static std::map<void *, record *> r;
                return r;
            }

            inline std::atomic<std::uint64_t> &stat_h2d()
            {
                static std::atomic<std::uint64_t> v(0);
                return v;
            }
            inline std::atomic<std::uint64_t> &stat_d2h()
            {
                static std::atomic<std::uint64_t> v(0);
                return v;
            }
            inline std::atomic<std::uint64_t> &stat_syncs()
            {
                static std::atomic<std::uint64_t> v(0);
                return v;
            }

            /*
             * Poison stale bytes with a pattern that reads back as NaN in every
             * floating point type the backend instantiates (0xFF... is a quiet
             * NaN for float and double, and therefore for the complex types
             * built out of them).  Without it a residency bug shows up as a
             * plausible looking wrong number computed from whichever copy
             * happened to be stale; with it the result is NaN from the first
             * operation that reads the side it should have acquired.
             *
             * Read once from PYTTN_RESIDENCY_POISON and overridable at runtime
             * through set_poison().
             */
            inline bool &poison_enabled()
            {
                static bool enabled = []() -> bool
                {
                    const char *e = std::getenv("PYTTN_RESIDENCY_POISON");
                    return (e != nullptr && e[0] == '1');
                }();
                return enabled;
            }

            static constexpr int poison_byte = 0xFF;

            // The stream every registry transfer is issued on.  Matches
            // memory::internal::cuda_transfer: the current (thread local)
            // stream rather than the legacy null stream, so that a transfer is
            // ordered after the work that produced the buffer on this thread's
            // stream without fencing every other worker stream.
            inline cudaStream_t current_stream()
            {
                return reinterpret_cast<cudaStream_t>(const_cast<void *>(cuda_backend::environment().current_stream()));
            }

            // Thread local memo of the last successful lookup.  P1 resolves
            // every operand of every backend operation through the registry, so
            // the repeated probes of a single node's buffers must not each cost
            // a map descent.  Guarded by the record's serial, which is what
            // tells a recycled record from the one that was cached.
            struct lookup_cache
            {
                record *rec;
                std::uint64_t serial;
            };

            inline lookup_cache &last_hit()
            {
                static thread_local lookup_cache c{nullptr, 0};
                return c;
            }

            // Locate the record owning ptr and the byte offset of ptr within
            // it.  The registry lock must be held.  Returns nullptr for a
            // pointer that belongs to no registered allocation - foreign
            // memory, scratch buffers obtained by a bare cudaMalloc, and
            // nullptr all take this path and are treated as device resident
            // with no bookkeeping.
            inline record *lookup_locked(const void *ptr, std::size_t &offset)
            {
                if (ptr == nullptr)
                {
                    return nullptr;
                }

                void *p = const_cast<void *>(ptr);
                const char *q = static_cast<const char *>(ptr);

                lookup_cache &cache = last_hit();
                if (cache.rec != nullptr && cache.rec->current(cache.serial))
                {
                    const char *cbase = static_cast<const char *>(cache.rec->dev);
                    if (q >= cbase && q < cbase + cache.rec->bytes)
                    {
                        offset = static_cast<std::size_t>(q - cbase);
                        return cache.rec;
                    }
                }

                auto &map = records();
                auto it = map.upper_bound(p);
                if (it == map.begin())
                {
                    return nullptr;
                }
                --it;

                record *r = it->second;
                const char *base = static_cast<const char *>(r->dev);
                if (q < base || q >= base + r->bytes)
                {
                    return nullptr;
                }

                offset = static_cast<std::size_t>(q - base);
                cache.rec = r;
                cache.serial = r->serial;
                return r;
            }

            // Recompute host_state_count()'s contribution for a record whose
            // validity or preference is about to change.  The lock must be held.
            inline bool has_host_state(const record &r) { return r.host_valid() || r.pref != preference::none; }

            inline void note_state_change(bool before, bool after)
            {
                if (before == after)
                {
                    return;
                }
                if (after)
                {
                    host_state_count().fetch_add(1, std::memory_order_relaxed);
                }
                else
                {
                    // the last piece of host state going away puts every
                    // device write back on its fast path, which does not
                    // record the stream it ran on: invalidate every stamp
                    if (host_state_count().fetch_sub(1, std::memory_order_relaxed) == 1)
                    {
                        stamp_epoch().fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }

            /*
             * One reusable event per process, used to order a device to host
             * copy after a kernel that ran on another stream.  Created lazily
             * (a run that never leaves one stream never makes one) and with
             * timing disabled, since nothing ever reads a duration from it.
             *
             * Only ever recorded and waited on with the registry lock held, so
             * one event is enough: no two registry transfers overlap.  The
             * destructor runs at static destruction, potentially after the
             * cuda context has already gone, so its failure is ignored rather
             * than raised out of a destructor.
             */
            struct ordering_event_holder
            {
                cudaEvent_t ev = nullptr;
                ~ordering_event_holder()
                {
                    if (ev != nullptr)
                    {
                        static_cast<void>(cudaEventDestroy(ev));
                        ev = nullptr;
                    }
                }
            };

            inline cudaEvent_t ordering_event()
            {
                static ordering_event_holder holder;
                if (holder.ev == nullptr)
                {
                    CALL_AND_HANDLE(cuda_safe_call(cudaEventCreateWithFlags(&holder.ev, cudaEventDisableTiming)), "Failed to create the residency transfer ordering event.");
                }
                return holder.ev;
            }

            // Allocate (or reallocate) the record's host mirror.  The lock must
            // be held.  Any change of the mirror pointer bumps the generation,
            // since objects cache a pointer into it.
            inline void ensure_mirror_locked(const record &r)
            {
                if (r.host != nullptr && r.host_bytes >= r.bytes && r.host_pinned == r.pinned_requested)
                {
                    return;
                }

                if (r.host != nullptr)
                {
                    if (r.host_pinned)
                    {
                        cuda_safe_call(cudaFreeHost(r.host));
                    }
                    else
                    {
                        std::free(r.host);
                    }
                    r.host = nullptr;
                    r.host_bytes = 0;
                }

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
                /*
                 * A freshly allocated mirror is poisoned, not left as whatever
                 * the allocator handed back.
                 *
                 * The first host side write to an allocation can be a PREFIX
                 * write - offset zero, not read-modify-write - which by the
                 * prefix rule declares the host side valid without paging
                 * anything in.  The bytes past the written window are then
                 * whatever malloc returned, and if the allocation did have a
                 * live tail on the device that tail is later paged BACK from
                 * this mirror.  Uninitialised heap is very often zeros, so
                 * without this the one class of bug the poisoning exists to
                 * catch - a prefix write that was not in fact a prefix write -
                 * would read back as plausible data rather than as NaN.
                 */
                if (poison_enabled())
                {
                    std::memset(r.host, poison_byte, r.bytes);
                }
                r.host_bytes = r.bytes;
                // the mirror has moved, so anything holding a pointer into the
                // old one has to re-resolve
                r.serial = next_serial();
            }

            inline void free_mirror_locked(const record &r)
            {
                if (r.host != nullptr)
                {
                    if (r.host_pinned)
                    {
                        cuda_safe_call(cudaFreeHost(r.host));
                    }
                    else
                    {
                        std::free(r.host);
                    }
                }
                r.host = nullptr;
                r.host_bytes = 0;
                r.host_pinned = false;
            }

            // Record where (and when) the device side of a record was last
            // written, so that a later device to host copy on another stream
            // can be ordered after it.  The lock must be held.
            inline void stamp_device_write_locked(const record &r)
            {
                r.last_dev_stream = const_cast<void *>(cuda_backend::environment().current_stream());
                r.last_dev_epoch = stamp_epoch().load(std::memory_order_relaxed);
            }

            /*
             * Make a device to host copy on `stream` see the writes that
             * produced the buffer.
             *
             * With one stream there is nothing to do: everything the backend
             * issues is already ordered.  The single stream fast path is one
             * load of nstreams() and, in the common case, one pointer
             * comparison - the same cost the copy paid before.
             *
             * With several, a kernel that wrote the buffer on another stream
             * has no ordering against this one, so the copy waits on an event
             * recorded there.  If the buffer's stamp is missing or stale (see
             * record::last_dev_epoch) the writing stream is simply not known,
             * and the only sound answer is a device wide synchronise; that can
             * only happen for the first paging out of a buffer after a period
             * in which the whole registry was device only, never in the middle
             * of a residency policy's run.  The lock must be held.
             */
            inline void order_device_to_host_locked(const record &r, cudaStream_t stream)
            {
                if (cuda_backend::environment().nstreams() <= 1)
                {
                    return;
                }
                const bool stamp_current = (r.last_dev_epoch != 0 && r.last_dev_epoch == stamp_epoch().load(std::memory_order_relaxed));
                if (stamp_current && static_cast<cudaStream_t>(r.last_dev_stream) == stream)
                {
                    return;
                }
                if (!stamp_current || r.last_dev_stream == nullptr)
                {
                    CALL_AND_HANDLE(cuda_safe_call(cudaDeviceSynchronize()), "Failed to synchronise the device before paging an allocation out to its host mirror.");
                    return;
                }
                cudaEvent_t ev = nullptr;
                CALL_AND_RETHROW(ev = ordering_event());
                CALL_AND_HANDLE(cuda_safe_call(cudaEventRecord(ev, static_cast<cudaStream_t>(r.last_dev_stream))), "Failed to record the residency transfer ordering event.");
                CALL_AND_HANDLE(cuda_safe_call(cudaStreamWaitEvent(stream, ev, 0)), "Failed to order a residency transfer after the stream that last wrote the allocation.");
            }

            // Whole allocation transfer.  The lock must be held.
            inline void transfer_locked(const record &r, side to)
            {
                cudaStream_t stream = current_stream();
                if (to == side::host)
                {
                    ensure_mirror_locked(r);
                    CALL_AND_RETHROW(order_device_to_host_locked(r, stream));
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(r.host, r.dev, r.bytes, cudaMemcpyDeviceToHost, stream)), "Failed to page a device allocation in to its host mirror.");
                    stat_d2h().fetch_add(r.bytes, std::memory_order_relaxed);
                    r.bytes_out += r.bytes;
                }
                else
                {
                    ASSERT(r.host != nullptr, "Failed to page a host mirror back to the device.  The mirror has not been allocated.");
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(r.dev, r.host, r.bytes, cudaMemcpyHostToDevice, stream)), "Failed to page a host mirror back to the device.");
                    stat_h2d().fetch_add(r.bytes, std::memory_order_relaxed);
                    r.bytes_in += r.bytes;
                    // the device side of the allocation has just been written,
                    // on this stream
                    stamp_device_write_locked(r);
                }
                // Synchronous semantics, exactly as memory::internal::cuda_transfer
                // gives a host <-> device copy: the caller may read (or overwrite)
                // either buffer as soon as this returns.
                CALL_AND_HANDLE(cuda_safe_call(cudaStreamSynchronize(stream)), "Failed to synchronise the stream following a residency transfer.");
                stat_syncs().fetch_add(1, std::memory_order_relaxed);
            }

            // Fill the side that has just been invalidated with the poison
            // pattern.  The lock must be held.
            inline void poison_locked(const record &r, side stale)
            {
                if (!poison_enabled())
                {
                    return;
                }
                if (stale == side::host)
                {
                    if (r.host != nullptr)
                    {
                        std::memset(r.host, poison_byte, r.bytes);
                    }
                }
                else
                {
                    cudaStream_t stream = current_stream();
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemsetAsync(r.dev, poison_byte, r.bytes, stream)), "Failed to poison the stale device side of an allocation.");
                }
            }

            // Retire a record: release its mirror, drop its contribution to the
            // host state count, and invalidate every cached pointer to it by
            // giving it a new serial.  The record itself is recycled rather than
            // destroyed, so stale pointers stay safe to dereference.  The lock
            // must be held; the caller erases the map entry and returns the
            // record to the free list.
            inline void retire_locked(record *r)
            {
                note_state_change(has_host_state(*r), false);
                free_mirror_locked(*r);
                r->valid = masks::dev;
                r->pref = preference::none;
                r->pref_inherited = false;
                r->dev = nullptr;
                r->bytes = 0;
                r->last_dev_stream = nullptr;
                r->last_dev_epoch = 0;
                r->live = false;
                r->serial = next_serial();
            }

            inline void acquire_read_locked(record &r, side s)
            {
                if (r.valid_on(s))
                {
                    return;
                }
                CALL_AND_RETHROW(transfer_locked(r, s));
                const bool before = has_host_state(r);
                // the other side was valid by precondition, so both are now
                r.valid |= mask_of(s);
                note_state_change(before, has_host_state(r));
            }
        } // namespace detail

        /*
         * The registry proper.  Every entry point is a static member; there is
         * one registry per process, matching the one cuda_environment the
         * backend supports.
         */
        class registry
        {
        public:
            // Take ownership of the residency state of a freshly allocated
            // device buffer.  Called by allocator<T, cuda_backend>::allocate.
            static void add(void *dev, std::size_t bytes)
            {
                if (dev == nullptr || bytes == 0)
                {
                    return;
                }
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                auto &map = detail::records();
                auto existing = map.find(dev);
                if (existing != map.end())
                {
                    // The pool can hand the same address back out again without
                    // the previous record having been removed only if a free was
                    // missed; do not leak its mirror if that ever happens.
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
                // undefined contents, but undefined on the device
                r->valid = masks::dev;
                r->pref = preference::none;
                r->pref_inherited = false;
                r->bytes_in = 0;
                r->bytes_out = 0;
                // no device write has been stamped on this allocation yet
                r->last_dev_stream = nullptr;
                r->last_dev_epoch = 0;
                r->live = true;
                // a fresh identity, so nothing that cached this record while it
                // described its previous allocation can mistake it for current
                r->serial = detail::next_serial();
                map[dev] = r;
            }

            // Drop the residency state of a device buffer that is about to be
            // freed, releasing its host mirror.  Called by
            // allocator<T, cuda_backend>::deallocate.
            //
            // The mirror is freed here unconditionally.  A host_cache_scope may
            // still be open around a mirror of this allocation, but a scope
            // only ever caches reads of a buffer, and reading a buffer whose
            // device memory has just been handed back to the pool is already
            // undefined; the new serial means such an object re-resolves rather
            // than dereferencing the freed mirror.
            static void remove(void *dev)
            {
                if (dev == nullptr)
                {
                    return;
                }
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                auto &map = detail::records();
                auto it = map.find(dev);
                if (it == map.end())
                {
                    return;
                }
                detail::retire_locked(it->second);
                detail::free_list().push_back(it->second);
                map.erase(it);
            }

            /*
             * Make ptr's allocation readable on side s.
             *
             * nbytes describes the caller's window and is accepted for
             * symmetry with acquire_write (and so that a future partial
             * transfer policy has it available); the transfer itself always
             * moves the whole allocation, because the mirror mirrors the whole
             * allocation and a partial fill would leave the rest of it
             * silently stale.  On return both sides are valid.
             */
            static void acquire_read(const void *ptr, std::size_t nbytes, side s)
            {
                (void)nbytes;
                if (s == side::device && detail::host_state_count().load(std::memory_order_relaxed) == 0)
                {
                    return;
                }
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr)
                {
                    return;
                }
                CALL_AND_RETHROW(detail::acquire_read_locked(*r, s));
            }

            /*
             * Declare that the caller is about to write nbytes at ptr from side s.
             *
             * Prefix-write rule: a write that covers the whole allocation, or
             * that starts at its base, is treated as write-only - the bytes it
             * does not touch are either absent or (for a prefix) beyond the
             * region the library ever reads back, which is how the tensor
             * classes use an oversized buffer after a shrinking resize.  Any
             * other partial write has live bytes around it, so the allocation
             * is first paged in on the writing side, otherwise those bytes
             * would be lost the moment the other side is invalidated below.
             *
             * On return only side s is valid.
             *
             * poison_stale=false defers the debug poisoning of the invalidated
             * side; a caller whose write READS the side it is invalidating (a
             * host to device copy out of the allocation's own mirror) uses it
             * and calls poison_stale() once the copy has landed.
             */
            static void acquire_write(const void *ptr, std::size_t nbytes, side s, bool poison_stale = true)
            {
                if (s == side::device && detail::host_state_count().load(std::memory_order_relaxed) == 0)
                {
                    return;
                }
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr)
                {
                    return;
                }

                if (offset != 0)
                {
                    // not a prefix of the allocation, so bytes the caller is not
                    // writing sit on either side of the window
                    CALL_AND_RETHROW(detail::acquire_read_locked(*r, s));
                }
                (void)nbytes;

                const bool before = detail::has_host_state(*r);
                r->valid = mask_of(s);
                if (s == side::device)
                {
                    detail::stamp_device_write_locked(*r);
                }
                detail::note_state_change(before, detail::has_host_state(*r));
                if (poison_stale)
                {
                    detail::poison_locked(*r, (s == side::host ? side::device : side::host));
                }
            }

            /*
             * acquire_read followed by acquire_write on the same side, under
             * ONE lock: an operand that is read as well as written.
             *
             * Equivalent to the two calls in sequence (an acquire_write of a
             * side that is already valid pages nothing in), and the form every
             * in/out device operand takes, so it is worth the entry point: it
             * halves the number of lock acquisitions the dispatch layer pays
             * per operation.
             */
            static void acquire_rmw(const void *ptr, std::size_t nbytes, side s)
            {
                (void)nbytes;
                if (s == side::device && detail::host_state_count().load(std::memory_order_relaxed) == 0)
                {
                    return;
                }
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr)
                {
                    return;
                }
                CALL_AND_RETHROW(detail::acquire_read_locked(*r, s));
                const bool before = detail::has_host_state(*r);
                r->valid = mask_of(s);
                if (s == side::device)
                {
                    detail::stamp_device_write_locked(*r);
                }
                detail::note_state_change(before, detail::has_host_state(*r));
                detail::poison_locked(*r, (s == side::host ? side::device : side::host));
            }

            // Deferred half of acquire_write(..., poison_stale=false): poison
            // the side that is (still) invalid.  A no-op unless poisoning is on
            // or the side is in fact valid.
            static void poison_stale(const void *ptr, side stale)
            {
                if (!detail::poison_enabled())
                {
                    return;
                }
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr || r->valid_on(stale))
                {
                    return;
                }
                detail::poison_locked(*r, stale);
            }

            // Convenience overloads for the common whole-buffer case.
            static void acquire_read(const void *ptr, side s) { CALL_AND_RETHROW(acquire_read(ptr, 0, s)); }

            /*
             * Declare that ptr's allocation has ALREADY been written on side s
             * by something that did not go through acquire_write - a kernel
             * launched behind the registry's back, or a caller that filled the
             * host mirror by hand.
             *
             * Unlike acquire_write this never pages anything in: the write has
             * happened, so a read-acquire of the writing side could only
             * overwrite it with the stale copy.  It is therefore the caller's
             * job to be sure the write really did cover everything of the
             * allocation that is still live.
             */
            static void mark_written(const void *ptr, side s)
            {
                if (s == side::device && detail::host_state_count().load(std::memory_order_relaxed) == 0)
                {
                    return;
                }
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr)
                {
                    return;
                }
                const bool before = detail::has_host_state(*r);
                r->valid = mask_of(s);
                if (s == side::device)
                {
                    detail::stamp_device_write_locked(*r);
                }
                detail::note_state_change(before, detail::has_host_state(*r));
                detail::poison_locked(*r, (s == side::host ? side::device : side::host));
            }

            /*
             * Which side should an operation writing out and reading ins run on.
             *
             * In order:
             *   - an explicit preference on the output,
             *   - a preference on an input, the largest allocation winning if
             *     two inputs disagree (moving the big operand is what dominates
             *     the transfer cost).  The output INHERITS that preference, so
             *     that a placement spreads along the chain of buffers the
             *     placed data flows through instead of stopping at the first
             *     allocation the policy did not name - see the rule itself for
             *     why an unstable placement is not merely slower,
             *   - the side on which the most operand bytes are already valid,
             *   - the device.
             *
             * P0 never acts on the answer; it exists so that the dispatch layer
             * of P1 has one place to ask, and so that the rule can be tested
             * before anything depends on it.
             *
             * all_registered, when supplied, additionally reports whether every
             * operand resolved to a registered allocation.  The dispatch layer
             * needs that (an operand with no record has no host mirror to run
             * against) and asking for it here rather than with a find() per
             * operand afterwards is what keeps a dispatch decision to a single
             * lock acquisition instead of one plus one per operand.
             */
            template <typename... Ptrs>
            static side choose(const void *out, Ptrs... ins)
            {
                if (detail::host_state_count().load(std::memory_order_relaxed) == 0)
                {
                    return side::device;
                }
                const void *operands[] = {out, static_cast<const void *>(ins)...};
                return choose_impl(operands, sizeof...(Ptrs) + 1, nullptr);
            }

            /*
             * choose() for a set of operands that is only known at run time -
             * the leaves of an expression tree, say.  operands[0] is the
             * output, exactly as in choose(); the rule applied is identical.
             */
            static side choose_n(const void *const *operands, std::size_t n, bool *all_registered = nullptr)
            {
                if (n == 0 || detail::host_state_count().load(std::memory_order_relaxed) == 0)
                {
                    if (all_registered != nullptr)
                    {
                        // nothing was looked up, so the caller cannot conclude
                        // anything about the operands; it does not need to,
                        // since the answer is the device either way
                        *all_registered = false;
                    }
                    return side::device;
                }
                return choose_impl(operands, n, all_registered);
            }

            // Express a standing wish that an allocation be worked on from a
            // given side.  Clearing it again (preference::none) is what a
            // policy does when a node stops being worth moving.  An explicit
            // preference outranks one inherited through choose(): it is
            // recorded as such, and inheritance never overwrites it.
            static void set_preference(const void *ptr, preference p)
            {
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr)
                {
                    return;
                }
                const bool before = detail::has_host_state(*r);
                r->pref = p;
                r->pref_inherited = false;
                detail::note_state_change(before, detail::has_host_state(*r));
            }

            /*
             * Give `to`'s allocation the preference `from`'s allocation
             * carries.
             *
             * For the allocate-copy-free shape of a growing buffer, where the
             * two allocations are live at the same time (tensor's
             * shrink_to_fit).  Deallocate-then-allocate cannot use this - the
             * source record is erased by the free - and reads the preference
             * out with get_preference() before the free instead, which is why
             * this is deliberately a no-op rather than a clear when `from` has
             * no preference or no longer exists: an inherit must never be able
             * to REMOVE a preference the caller has already applied.
             */
            static void inherit_preference(const void *to, const void *from)
            {
                if (to == nullptr || from == nullptr || detail::host_state_count().load(std::memory_order_relaxed) == 0)
                {
                    return;
                }
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *src = detail::lookup_locked(from, offset);
                if (src == nullptr || src->pref == preference::none)
                {
                    return;
                }
                const preference p = src->pref;
                record *dest = detail::lookup_locked(to, offset);
                if (dest == nullptr)
                {
                    return;
                }
                const bool before = detail::has_host_state(*dest);
                dest->pref = p;
                dest->pref_inherited = src->pref_inherited;
                detail::note_state_change(before, detail::has_host_state(*dest));
            }

            static preference get_preference(const void *ptr)
            {
                if (detail::host_state_count().load(std::memory_order_relaxed) == 0)
                {
                    return preference::none;
                }
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                return (r == nullptr ? preference::none : r->pref);
            }

            /*
             * Page ptr's allocation in on the host and return a pointer to the
             * host mirror OF PTR - that is, the mirror's base advanced by ptr's
             * own offset within the allocation, so that a caller which indexes
             * the result from zero addresses the same elements it would have
             * addressed through ptr on the device.
             *
             * avail_bytes, when supplied, receives the number of bytes of
             * mirror available from the returned pointer, and rec_serial the
             * serial the record carried when the result was resolved - hold on
             * to that alongside the record and the returned pointer, since it
             * is what says whether they still describe this allocation.
             * Returns nullptr if ptr belongs to no registered allocation, in
             * which case the caller must fall back to a mirror of its own.
             */
            static void *acquire_host_mirror(const void *ptr, std::size_t *avail_bytes = nullptr, const record **rec = nullptr, std::uint64_t *rec_serial = nullptr)
            {
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr)
                {
                    return nullptr;
                }
                CALL_AND_RETHROW(detail::acquire_read_locked(*r, side::host));
                if (avail_bytes != nullptr)
                {
                    *avail_bytes = r->bytes - offset;
                }
                if (rec != nullptr)
                {
                    *rec = r;
                }
                if (rec_serial != nullptr)
                {
                    *rec_serial = r->serial;
                }
                return static_cast<void *>(static_cast<char *>(r->host) + offset);
            }

            /*
             * The write side counterpart of acquire_host_mirror: declare that
             * the caller is about to write nbytes at ptr ON THE HOST, and hand
             * back the mirror of ptr to write into.
             *
             * acquire_write(..., side::host) on its own is not enough for a
             * host side writer, because a write that starts at the base of the
             * allocation is treated as write-only and therefore never allocates
             * the mirror it is supposed to be writing into.  This does the two
             * things together, under one lock: make sure the mirror exists,
             * page the allocation in if the write has live bytes around it, and
             * then leave only the host valid.
             *
             * rmw asks for the page in unconditionally.  Pass it for an operand
             * that is read as well as written, and for a write that is strided
             * or otherwise does not cover the window it spans - the prefix rule
             * that acquire_write applies to an offset of zero is about a write
             * that runs to the end of the live region, which a strided write
             * does not.
             *
             * Returns nullptr for a pointer that belongs to no registered
             * allocation; such a pointer has no mirror and the caller cannot
             * run on the host at all.
             */
            static void *acquire_host_mirror_write(const void *ptr, std::size_t nbytes, bool rmw = false, std::size_t *avail_bytes = nullptr)
            {
                (void)nbytes;
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr)
                {
                    return nullptr;
                }
                CALL_AND_RETHROW(detail::ensure_mirror_locked(*r));
                if (rmw || offset != 0)
                {
                    CALL_AND_RETHROW(detail::acquire_read_locked(*r, side::host));
                }
                const bool before = detail::has_host_state(*r);
                r->valid = masks::host;
                detail::note_state_change(before, detail::has_host_state(*r));
                detail::poison_locked(*r, side::device);
                if (avail_bytes != nullptr)
                {
                    *avail_bytes = r->bytes - offset;
                }
                return static_cast<void *>(static_cast<char *>(r->host) + offset);
            }

            // Ask that the mirror of ptr's allocation be page locked (or not).
            // Page locked mirrors are what make a stream ordered transfer of a
            // paged out node genuinely overlap with compute; they are a scarce
            // resource, so this is opt in per allocation.
            static void set_pinned_mirror(const void *ptr, bool enable)
            {
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr || r->pinned_requested == enable)
                {
                    return;
                }
                r->pinned_requested = enable;
                if (r->host != nullptr && r->host_pinned != enable)
                {
                    // the mirror is reallocated under the new policy on the next
                    // acquire; its current contents are not worth keeping since
                    // the device side is valid whenever the mirror is.
                    const bool before = detail::has_host_state(*r);
                    detail::free_mirror_locked(*r);
                    r->valid = masks::dev;
                    detail::note_state_change(before, detail::has_host_state(*r));
                    // the mirror has gone, so nothing may keep pointing into it
                    r->serial = detail::next_serial();
                }
            }

            // Non-allocating query of an allocation's state.  Returns nullptr
            // for an unregistered pointer.
            static const record *find(const void *ptr, std::size_t *offset = nullptr)
            {
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t off = 0;
                record *r = detail::lookup_locked(ptr, off);
                if (r != nullptr && offset != nullptr)
                {
                    *offset = off;
                }
                return r;
            }

            static bool is_valid_on(const void *ptr, side s)
            {
                if (s == side::device && detail::host_state_count().load(std::memory_order_relaxed) == 0)
                {
                    return true;
                }
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                return (r == nullptr ? (s == side::device) : r->valid_on(s));
            }

            static transfer_stats stats()
            {
                transfer_stats s;
                s.bytes_h2d = detail::stat_h2d().load(std::memory_order_relaxed);
                s.bytes_d2h = detail::stat_d2h().load(std::memory_order_relaxed);
                s.n_syncs = detail::stat_syncs().load(std::memory_order_relaxed);
                return s;
            }

            static void reset_stats()
            {
                detail::stat_h2d().store(0, std::memory_order_relaxed);
                detail::stat_d2h().store(0, std::memory_order_relaxed);
                detail::stat_syncs().store(0, std::memory_order_relaxed);
            }

            static void set_poison(bool enable) { detail::poison_enabled() = enable; }
            static bool poison() { return detail::poison_enabled(); }

            static std::size_t size()
            {
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                return detail::records().size();
            }

            // Number of allocations currently host valid or host/device
            // preferred.  Zero means the whole run is device only and every
            // device side query short circuits.
            static std::size_t host_state_count() { return detail::host_state_count().load(std::memory_order_relaxed); }

        private:
            static side choose_impl(const void *const *operands, std::size_t n, bool *all_registered)
            {
                std::lock_guard<std::mutex> lock(detail::registry_mutex());

                std::size_t offset = 0;
                preference out_pref = preference::none;

                // 2. an input's preference, the largest allocation deciding
                preference best = preference::none;
                std::size_t best_bytes = 0;
                std::size_t dev_bytes = 0;
                std::size_t host_bytes = 0;
                // every operand resolved to a registered allocation; a null
                // pointer counts as unresolved, matching the dispatch layer's
                // own rule (it cannot run on the host against a mirror that
                // does not exist, whatever the reason)
                bool all = true;
                for (std::size_t i = 0; i < n; ++i)
                {
                    record *r = detail::lookup_locked(operands[i], offset);
                    if (r == nullptr)
                    {
                        all = false;
                        continue;
                    }
                    if (i == 0)
                    {
                        out_pref = r->pref;
                        if (out_pref != preference::none && all_registered == nullptr)
                        {
                            // nobody is asking about the operands, so the
                            // output's preference settles it here
                            return (out_pref == preference::host ? side::host : side::device);
                        }
                    }
                    else if (r->pref != preference::none && r->bytes > best_bytes)
                    {
                        best = r->pref;
                        best_bytes = r->bytes;
                    }
                    if (r->device_valid())
                    {
                        dev_bytes += r->bytes;
                    }
                    if (r->host_valid())
                    {
                        host_bytes += r->bytes;
                    }
                }
                if (all_registered != nullptr)
                {
                    *all_registered = all;
                }

                // 1. the output's own preference
                if (out_pref != preference::none)
                {
                    return (out_pref == preference::host ? side::host : side::device);
                }
                if (best != preference::none)
                {
                    /*
                     * The output INHERITS the preference that placed the
                     * operation.
                     *
                     * Without this a placement stops at the first allocation a
                     * policy did not name.  A policy places the state's NODES;
                     * everything derived from them - the Krylov vectors, the
                     * linear solver's work rows, the environment scratch - has
                     * no preference of its own and falls through to the last
                     * rule below, "wherever the most operand bytes already
                     * are".  That rule is not stable: it answers from a
                     * validity mask that the previous operation just changed,
                     * so consecutive applications of the SAME operation to the
                     * same buffers can land on different sides.  The arithmetic
                     * of the two sides agrees to an ulp (measured), which is
                     * harmless for an algorithm that applies an operator a
                     * fixed number of times and fatal for one whose recurrences
                     * need the operator to be a FUNCTION of its argument: a
                     * shift-invert BiCGSTAB solve on a nearly singular
                     * (H_eff + shift) stalls a decade above its floor when the
                     * operator is not reproducible.
                     *
                     * Inheriting instead spreads the placement along the chain
                     * of buffers the placed data flows through, which is what
                     * makes an "all host" threshold actually run on the host -
                     * with it, the shift-invert solve reaches the same
                     * tolerances a pure host (blas) run does.
                     *
                     * Only an allocation with no preference, or one whose
                     * preference was itself inherited, is updated: a preference
                     * a policy asked for outranks the data flow, and an
                     * inherited one has to be able to change when the data it
                     * came from moves.
                     */
                    if (n > 0)
                    {
                        std::size_t out_offset = 0;
                        record *o = detail::lookup_locked(operands[0], out_offset);
                        if (o != nullptr && (o->pref == preference::none || o->pref_inherited) && o->pref != best)
                        {
                            const bool before = detail::has_host_state(*o);
                            o->pref = best;
                            o->pref_inherited = true;
                            detail::note_state_change(before, detail::has_host_state(*o));
                        }
                    }
                    return (best == preference::host ? side::host : side::device);
                }

                // 3. wherever the most operand bytes already are, 4. failing that the device
                return (host_bytes > dev_bytes ? side::host : side::device);
            }
        };

        /*
         * Scoped preference, so that a policy can steer one operation without
         * having to remember to clear the preference on every exit path.
         */
        class preference_scope
        {
        public:
            preference_scope(const void *ptr, preference p) : m_ptr(ptr), m_previous(registry::get_preference(ptr))
            {
                registry::set_preference(ptr, p);
            }
            preference_scope(const preference_scope &) = delete;
            preference_scope &operator=(const preference_scope &) = delete;
            ~preference_scope() { registry::set_preference(m_ptr, m_previous); }

        private:
            const void *m_ptr;
            preference m_previous;
        };

        /*
         * The cuda side of the backend independent hook declared in
         * backends/residency_types.hpp.  Every entry point is a straight
         * forward to the registry; it exists purely so that code compiled for
         * every backend from one header - the tensor storage layer, the
         * sweeping algorithms - can reach the registry without naming it.
         */
        template <>
        struct policy<cuda_backend>
        {
            static inline void set_preference(const void *ptr, preference p) { CALL_AND_RETHROW(registry::set_preference(ptr, p)); }
            static inline preference get_preference(const void *ptr) { return registry::get_preference(ptr); }
            static inline void inherit_preference(const void *to, const void *from) { CALL_AND_RETHROW(registry::inherit_preference(to, from)); }

            /*
             * The side an operation on this allocation alone would run on:
             *
             *   - a host preference is honoured, and so is a device one;
             *   - with no preference the allocation follows its validity - it
             *     is on the host only if the host holds the only valid copy
             *     (choose()'s "wherever the most operand bytes already are"
             *     rule, for the single operand case);
             *   - a pointer belonging to no registered allocation is on the
             *     device, which is where the dispatch layer sends it.
             */
            static inline side effective_side(const void *ptr)
            {
                const record *r = registry::find(ptr);
                if (r == nullptr)
                {
                    return side::device;
                }
                if (r->pref == preference::host)
                {
                    return side::host;
                }
                if (r->pref == preference::device)
                {
                    return side::device;
                }
                return ((r->host_valid() && !r->device_valid()) ? side::host : side::device);
            }

            static inline transfer_stats stats() { return registry::stats(); }
            static inline void reset_stats() { registry::reset_stats(); }
        };

    } // namespace residency
} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_CUDA_RESIDENCY_CUH_//
