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
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <vector>

// backtrace()/dladdr(), for the diagnostic transfer trace below.  Both are
// glibc, and the trace is the only thing in this header that uses them.
#include <dlfcn.h>
#include <execinfo.h>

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

            /*
             * valid / pref / written / last_written_side / last_write_scope
             * are atomic for the same reason serial and live are: the lock-free
             * HOST FAST PATH (see detail::host_fast_enabled and the block
             * comment above it) reads all five without the registry lock, to
             * decide whether an access needs the record's state changed at all.
             *
             * Every WRITE of them is made under the registry lock, so the
             * load/store pairs the relaxed accessors below compile to are as
             * good as read-modify-writes; relaxed is enough because none of
             * them publishes any other memory - the fast path's own pointer and
             * range come from a thread local snapshot guarded by serial - and a
             * stale read can only send an access down the locked path it would
             * have taken anyway.  See the fast path's soundness argument for
             * why a stale read cannot go the other way.
             */
            mutable std::atomic<std::uint8_t> valid;
            mutable std::atomic<preference> pref;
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

            /*
             * Bumped on recycling and on any move of the host mirror, and
             * false while the record sits on the free list.
             *
             * These two are the ONLY fields the lock-free memo probe of
             * detail::memo_probe reads out of a shared record, so they are
             * atomic and everything else it needs (the address range) is taken
             * from the thread local snapshot the memo made under the lock.
             * Relaxed is enough: a stale serial can only make the probe accept
             * a record that has since been recycled, and the range it then
             * tests against is the snapshot, so the answer is still "this
             * pointer belongs to a registered allocation" - which is all the
             * probe is asked, and which cannot become false for a pointer the
             * caller itself still owns.
             */
            mutable std::atomic<std::uint64_t> serial;
            mutable std::atomic<bool> live;


            /*
             * For a record in the `either` (scratch) mode: the mask of the side
             * the most recent write to it was made from, or 0 if none.
             *
             * `either` says that content never crosses sides THROUGH this
             * buffer, so a read of it from a side other than the one that last
             * wrote it is a violation of the contract, not a slow path.
             * PYTTN_RESIDENCY_STRICT_SCRATCH turns that into a loud failure with the
             * offending stack; without it the field is written and never read,
             * which is one store on paths that already take the registry lock.
             */
            mutable std::atomic<std::uint8_t> last_written_side;

            // the identity of the node update that made that write, so that a
            // page-in caused by a write inside the SAME update - a contract
            // violation - can be told from one caused by an earlier node's
            // (a boundary crossing).  See detail::strict_scratch_enabled.
            mutable std::atomic<std::uint64_t> last_write_scope;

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

            /*
             * Whether ANY registry visible write has landed in this allocation
             * since it was handed out, and the stamp epoch it was handed out
             * in (0 when the registry held no host state at the time).
             *
             * A freshly allocated buffer holds no content on either side, so
             * paging it in is a cudaMemcpy plus a stream synchronise that
             * copies nothing anybody can legitimately read.  The tensor classes
             * allocate and free heavily inside a sweep - 10,838 allocations in
             * one all-host sbm chi = 4 step - and each one's first host use was
             * costing exactly that (11,429 page-ins, 0.27 s of a 0.54 s step).
             *
             * The epoch is what makes "never written" trustworthy.  A device
             * write only reaches the registry while some host state exists (the
             * write entry points short circuit on host_state_count() == 0), so
             * an allocation created before any host state, or one that outlived
             * a return to none, may have been written without the registry
             * seeing it - exactly the condition stamp_epoch() already tracks
             * for last_dev_epoch.  Only an allocation born in the CURRENT epoch,
             * with a nonzero birth epoch, may skip the page in.
             */
            mutable std::atomic<bool> written;
            mutable std::uint64_t birth_epoch;

            /*
             * TRANSFER GRANULARITY (P4g), coherent records: the high water mark
             * of the bytes written into this allocation since the last write
             * that started at its base, and the stamp epoch that mark belongs
             * to.
             *
             * A page-in only has to move the bytes that are LIVE, and the
             * prefix-write rule of acquire_write already says which those are:
             * a write starting at offset zero declares everything past its
             * window dead (that is the assumption the rule makes when it skips
             * the page-in that would otherwise preserve the tail).  dirty_hi
             * carries that same statement forward to the transfer, so a chi = 5
             * use of a buffer sized for chi = 64 pays chi = 5.
             *
             * The epoch is what makes the mark trustworthy, for exactly the
             * reason birth_epoch is: writes only reach the registry while it
             * holds host state, so a mark from an earlier epoch says nothing
             * about what has since been written.  detail::dirty_extent() reads
             * these two and answers r.bytes - the old whole-allocation
             * behaviour - whenever the mark cannot be trusted.
             *
             * Written and read only under the registry lock.  The lock-free
             * host fast path does not consult them; it carries a SNAPSHOT of
             * the extent in its thread local memo instead, and refuses a write
             * that would run past it (see detail::ptr_cache_entry::extent),
             * which is what keeps the mark complete without an atomic.
             */
            mutable std::size_t dirty_hi;
            mutable std::uint64_t dirty_epoch;

            /*
             * TRANSFER GRANULARITY (P4g), scratch (`either`) records: the
             * extent [0, hi) written by the CURRENT use, and the node update
             * scope id that use is.
             *
             * A scratch buffer is dead between uses, so the only bytes a
             * cross-side read of it can legitimately want are the ones the
             * current use put there.  hi_scope is what says whether hi still
             * describes the current use: a write made in a different scope
             * starts the extent again.
             *
             * Written and read only under the registry lock; see dirty_hi for
             * how the host fast path stays consistent with them.
             */
            mutable std::size_t hi;
            mutable std::uint64_t hi_scope;

            /*
             * Relaxed accessors for the five atomic state fields.
             *
             * They exist so that the locked code reads as it did before the
             * fields became atomic AND so that nothing on the locked paths -
             * acquire_read_locked alone runs some 700,000 times a step - pays
             * for the sequentially consistent stores that std::atomic's
             * assignment operator would have given it.
             */
            std::uint8_t valid_mask() const { return valid.load(std::memory_order_relaxed); }
            void set_valid(std::uint8_t m) const { valid.store(m, std::memory_order_relaxed); }
            void add_valid(std::uint8_t m) const { valid.store(static_cast<std::uint8_t>(valid_mask() | m), std::memory_order_relaxed); }

            preference pref_value() const { return pref.load(std::memory_order_relaxed); }
            void set_pref(preference p) const { pref.store(p, std::memory_order_relaxed); }

            bool is_written() const { return written.load(std::memory_order_relaxed); }
            void set_written(bool w) const { written.store(w, std::memory_order_relaxed); }

            std::uint8_t written_side() const { return last_written_side.load(std::memory_order_relaxed); }
            void set_written_side(std::uint8_t m) const { last_written_side.store(m, std::memory_order_relaxed); }

            std::uint64_t write_scope() const { return last_write_scope.load(std::memory_order_relaxed); }
            void set_write_scope(std::uint64_t s) const { last_write_scope.store(s, std::memory_order_relaxed); }

            bool device_valid() const { return (valid_mask() & masks::dev) != 0; }
            bool host_valid() const { return (valid_mask() & masks::host) != 0; }
            bool valid_on(side s) const { return (valid_mask() & mask_of(s)) != 0; }

            // does this record still describe the allocation a caller resolved
            // at the given serial
            bool current(std::uint64_t s) const
            {
                return live.load(std::memory_order_relaxed) && serial.load(std::memory_order_relaxed) == s;
            }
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

            // The identity of the node update in progress; 0 outside one.  See
            // residency::scope_state.  (Defined below; declared here because
            // the scratch extent rules are needed before it.)
            inline std::uint64_t &current_scope_id();

            ///////////////////////////////////////////////////////////////////
            //          transfer granularity: the live extents (P4g)         //
            ///////////////////////////////////////////////////////////////////
            /*
             * The bytes of a COHERENT record that a page-in has to move.
             *
             * record::dirty_hi if the mark belongs to the current stamp epoch,
             * and the whole allocation otherwise: an allocation older than the
             * current epoch may have taken writes the registry never saw, so
             * nothing smaller can be justified.  A record born with no host
             * state therefore starts at r.bytes, which is exactly the
             * conservative answer the whole-allocation transfer used to give.
             *
             * The registry lock must be held.
             */
            inline std::size_t dirty_extent(const record &r)
            {
                return (r.dirty_epoch != 0 && r.dirty_epoch == stamp_epoch().load(std::memory_order_relaxed)
                            ? r.dirty_hi
                            : r.bytes);
            }

            /*
             * Note a registry-visible write of [offset, offset + nbytes) into a
             * COHERENT record.  The registry lock must be held.
             *
             * A write at offset zero is a prefix write: acquire_write treats
             * the bytes past its window as dead (that is what lets it skip the
             * page-in), so the dirty extent becomes the window itself.  Any
             * other write has been preceded by a page-in of the whole live
             * extent on the writing side, so the mark is the max of the two.
             *
             * nbytes == 0 means the caller did not know its window; the extent
             * then has to stay at the whole allocation.
             *
             * prefix=false withholds the prefix rule, for a caller that has
             * declared its window as read-AND-write rather than write-only: an
             * in/out operand says nothing about whether the bytes past it are
             * still wanted, so its extent may only grow.
             */
            inline void note_coherent_write(const record &r, std::size_t offset, std::size_t nbytes, bool prefix = true)
            {
                const std::size_t want = (offset + nbytes > r.bytes ? r.bytes : offset + nbytes);
                if (nbytes == 0)
                {
                    r.dirty_hi = r.bytes;
                }
                else if (offset == 0 && prefix)
                {
                    r.dirty_hi = want;
                }
                else
                {
                    const std::size_t d = dirty_extent(r);
                    r.dirty_hi = (want > d ? want : d);
                }
                r.dirty_epoch = stamp_epoch().load(std::memory_order_relaxed);
            }

            /*
             * The bytes of a SCRATCH record that the CURRENT use has written,
             * or 0 when the extent belongs to an earlier use (whose bytes are
             * dead by the `either` contract).  The registry lock must be held.
             */
            inline std::size_t scratch_extent(const record &r)
            {
                return (r.hi_scope == current_scope_id() ? r.hi : 0);
            }

            /*
             * Note a write of [offset, offset + nbytes) into a SCRATCH record.
             * The registry lock must be held.
             *
             * A write from a new use, or one from the base of the buffer,
             * starts the extent again - the same prefix rule the coherent
             * records use, and sound here for the stronger reason that nothing
             * in a scratch buffer outlives the use that wrote it.  Anything
             * else extends it.  An unknown window (nbytes == 0) has to be
             * assumed to cover the whole buffer.
             */
            inline void note_scratch_write(const record &r, std::size_t offset, std::size_t nbytes)
            {
                const std::size_t want = (offset + nbytes > r.bytes ? r.bytes : offset + nbytes);
                if (nbytes == 0)
                {
                    r.hi = r.bytes;
                }
                else if (r.hi_scope != current_scope_id() || offset == 0)
                {
                    r.hi = want;
                }
                else
                {
                    r.hi = (want > r.hi ? want : r.hi);
                }
                r.hi_scope = current_scope_id();
            }

            /*
             * The extent of a record that the HOST side is known to hold, for
             * the lock-free fast path's memo.  The registry lock must be held.
             *
             * A host write that runs past this has to take the locked path, so
             * that the extent it establishes is recorded; see
             * detail::host_fast_writable.
             */
            inline std::size_t known_extent(const record &r)
            {
                return (r.pref_value() == preference::either ? scratch_extent(r) : dirty_extent(r));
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

            // Boundary crossings of a scratch buffer.  Always on, like the
            // three above: it only ever increments on a transfer that has
            // already been decided, and it is the number a placement gate
            // reads per step (it must be zero when a whole run is on one
            // side), so it cannot live behind the diagnostic trace.
            inline std::atomic<std::uint64_t> &stat_scratch_crossings()
            {
                static std::atomic<std::uint64_t> v(0);
                return v;
            }

            // Dispatch decisions answered by registry::scoped_choose without
            // taking the registry lock.  Always on, and the only way to see the
            // fast path working: it stands down while the diagnostic trace is
            // armed, so a traced run reports zero here by construction.
            inline std::atomic<std::uint64_t> &stat_scoped_fast()
            {
                static std::atomic<std::uint64_t> v(0);
                return v;
            }

            // Host mirror acquisitions answered by the lock-free host fast path
            // (see host_fast_enabled).  Always on, and, like scoped_fast, zero
            // by construction in a traced run.
            inline std::atomic<std::uint64_t> &stat_host_fast()
            {
                static std::atomic<std::uint64_t> v(0);
                return v;
            }

            ///////////////////////////////////////////////////////////////////
            //                       diagnostic trace                        //
            ///////////////////////////////////////////////////////////////////
            /*
             * Where the registry's transfers and its dispatch decisions
             * actually come from.
             *
             * The transfer counters above say HOW MUCH moves; they say nothing
             * about which call site moved it, and with the whole library
             * funnelling through half a dozen acquire entry points that is the
             * only question worth asking of a run that moves a terabyte.  With
             * the trace on, every transfer captures its call stack and is
             * aggregated into a per stack histogram of count and bytes, and
             * every choose() records which of its rules decided; dump() prints
             * the two together.
             *
             * Read once from PYTTN_RESIDENCY_TRACE and overridable at run time
             * through set_trace().  Kept behind ONE relaxed atomic load on
             * every path that touches it, so a run with the trace off pays a
             * predictable-branch load per transfer and per choose - both of
             * which already take the registry lock - and nothing at all on the
             * device fast paths, which return before reaching it.
             */
            inline std::atomic<bool> &trace_enabled()
            {
                static std::atomic<bool> enabled([]() -> bool
                                                 {
                    const char *e = std::getenv("PYTTN_RESIDENCY_TRACE");
                    return (e != nullptr && e[0] == '1'); }());
                return enabled;
            }

            // 24 frames is enough to get from the memcpy out through the
            // acquire, the backend entry point and the algebra layer to the
            // sweep routine that asked for the operation; the first two are
            // always transfer_locked and its caller and carry no information.
            static constexpr int trace_nframes = 24;
            static constexpr int trace_nskip = 1;

            /*
             * One aggregated call site.  The frames are kept raw: the .so is
             * built -O3 and many of the interesting frames are template
             * instantiations with local linkage, so dladdr()'s nearest exported
             * symbol is a hint at best.  The file relative offset printed
             * alongside it is the one that can be fed to addr2line.
             */
            struct trace_site
            {
                void *frames[trace_nframes];
                int nframes;
                std::uint64_t count_h2d;
                std::uint64_t count_d2h;
                std::uint64_t bytes_h2d;
                std::uint64_t bytes_d2h;
                std::size_t min_alloc;
                std::size_t max_alloc;
                // bytes the CALLER asked for (offset + window), summed over the
                // transfers whose entry point knew the window, and how many of
                // them there were.  See detail::request_window.
                std::uint64_t bytes_requested;
                std::uint64_t bytes_transferred_known;
                std::uint64_t count_known;
            };

            inline std::map<std::uint64_t, trace_site> &trace_sites()
            {
                static std::map<std::uint64_t, trace_site> s;
                return s;
            }

            /*
             * DIAGNOSTIC (P4d).  Call sites that write on one side while the
             * node update in progress is scoped to the OTHER one.
             *
             * Inside a side_scope every operation is supposed to run on the
             * scope's side; an operation that does not is either an entry point
             * whose element type has no blas analogue (the int/size_t index
             * buffers - see heterogeneous::is_host_value), an operation with an
             * operand outside the registry, or a raw memcpy that never reached
             * the dispatch layer at all.  Each such write is what later forces
             * a page-in when the same allocation is read back on the scope's
             * side, so this histogram attributes the transfers of an all-host
             * run to the writers that caused them.
             */
            struct offside_site
            {
                void *frames[trace_nframes];
                int nframes;
                std::uint64_t count;
                std::uint64_t bytes;
                std::size_t min_alloc;
                std::size_t max_alloc;
            };

            inline std::map<std::uint64_t, offside_site> &offside_sites()
            {
                static std::map<std::uint64_t, offside_site> s;
                return s;
            }

            /*
             * DIAGNOSTIC (P4d).  The stack that last wrote each SCRATCH
             * allocation, so that the scratch contract violation can name the
             * writer as well as the reader.  Kept out of the record (192 bytes
             * a piece over every allocation in the run) and only filled while
             * the strict check or the trace is armed.
             */
            struct write_site
            {
                void *frames[trace_nframes];
                int nframes;
            };

            inline std::map<const void *, write_site> &scratch_write_sites()
            {
                static std::map<const void *, write_site> s;
                return s;
            }

            /*
             * DIAGNOSTIC (P4f3).  The stack of the DEVICE side write that last
             * put content into each allocation, with the scope it was made in.
             *
             * transfer_locked moves the WHOLE allocation, so a page-in says
             * nothing about who put the bytes there; this is the other half of
             * that question.  Recorded by stamp_device_write_locked, which
             * every device write path funnels through, and consumed by
             * acquire_read_locked immediately before it pages an allocation in
             * to the host.  Trace only, and keyed on r.dev like
             * scratch_write_sites.
             */
            struct device_writer
            {
                void *frames[trace_nframes];
                int nframes;
                // current_side() and current_scope_id() AT THE WRITE
                preference side;
                std::uint64_t scope;
                // the record's serial at the write, so that a stack left behind
                // by an allocation that has since been recycled onto the same
                // device address is not mistaken for this one's writer
                std::uint64_t serial;
            };

            inline std::map<const void *, device_writer> &device_write_sites()
            {
                static std::map<const void *, device_writer> s;
                return s;
            }

            /*
             * DIAGNOSTIC (P4f3).  Where each live allocation was MADE, and the
             * epoch it was born in.
             *
             * The page-ins of an all-host run turned out to be of records the
             * registry never saw written, refused the never-written skip
             * because their birth epoch did not match.  Two quite different
             * things produce that - a buffer allocated while the registry held
             * no host state at all (birth_epoch 0), and a long lived buffer
             * that straddled a later bump of stamp_epoch() - and they have
             * different fixes, so the refusal has to name the allocation site
             * as well as the reason.  Captured at registry::add, trace only.
             */
            struct alloc_site
            {
                void *frames[trace_nframes];
                int nframes;
                std::uint64_t serial;
            };

            inline std::map<const void *, alloc_site> &alloc_sites()
            {
                static std::map<const void *, alloc_site> s;
                return s;
            }

            /*
             * DIAGNOSTIC (P4f3).  One ALLOCATION site, aggregated over every
             * epoch-refused page-in of the buffers it made, with the reason.
             */
            struct alloc_refusal_site
            {
                void *frames[trace_nframes];
                int nframes;
                std::uint64_t count;
                std::uint64_t bytes;
                std::size_t min_alloc;
                std::size_t max_alloc;
                // born while host_state_count() was zero
                std::uint64_t n_birth_zero;
                // born in an epoch that has since been bumped
                std::uint64_t n_epoch_stale;
                // the birth epochs seen among the stale ones, and the epochs
                // current when they were refused
                std::uint64_t birth_min;
                std::uint64_t birth_max;
                std::uint64_t cur_min;
                std::uint64_t cur_max;
            };

            inline std::map<std::uint64_t, alloc_refusal_site> &alloc_refusal_sites()
            {
                static std::map<std::uint64_t, alloc_refusal_site> s;
                return s;
            }

            /*
             * DIAGNOSTIC (P4f3).  Every bump of stamp_epoch(), i.e. every time
             * host_state_count() fell back to zero.
             *
             * A bump is what invalidates the never-written skip for every
             * allocation alive at the time, so the number of them per step and
             * the code that causes them is the other half of the refusal
             * question.
             */
            struct epoch_bump_site
            {
                void *frames[trace_nframes];
                int nframes;
                std::uint64_t count;
                std::uint64_t epoch_first;
                std::uint64_t epoch_last;
            };

            inline std::map<std::uint64_t, epoch_bump_site> &epoch_bump_sites()
            {
                static std::map<std::uint64_t, epoch_bump_site> s;
                return s;
            }

            inline std::uint64_t &epoch_bump_total()
            {
                static std::uint64_t n = 0;
                return n;
            }

            /*
             * Timed steps the caller has marked since the trace was reset, so
             * that a count in the dump can be reported per step.  Marked by
             * registry::trace_mark_step from the benchmark's step loop; zero
             * when nobody marks, in which case the dump prints totals only.
             */
            inline std::uint64_t &trace_steps()
            {
                static std::uint64_t n = 0;
                return n;
            }

            /*
             * DIAGNOSTIC (P4f3).  One device writer, aggregated over every
             * page-in its allocation later cost.
             *
             * The split by the scope the WRITE was made in is the whole point:
             * a write made inside a host scoped node update is a dispatch that
             * escaped its scope, a write made with no scope open at all is code
             * running between node updates (the orthogonalisation, the
             * environment rebuild) that the placement never reached, and a
             * page-in of a record with no recorded write at all is the epoch
             * refused unwritten skip of acquire_read_locked.
             */
            struct pagein_writer_site
            {
                void *frames[trace_nframes];
                int nframes;
                std::uint64_t count;
                std::uint64_t bytes;
                std::size_t min_alloc;
                std::size_t max_alloc;
                std::uint64_t n_unscoped;
                std::uint64_t n_host_scope;
                std::uint64_t n_device_scope;
                std::uint64_t n_unwritten;
                // of the n_unwritten, the two reasons the skip was refused
                std::uint64_t n_birth_zero;
                std::uint64_t n_epoch_stale;
            };

            inline std::map<std::uint64_t, pagein_writer_site> &pagein_writer_sites()
            {
                static std::map<std::uint64_t, pagein_writer_site> s;
                return s;
            }

            /*
             * DIAGNOSTIC (P4f3, kept through P4g).  The window the CALLER asked
             * for, as opposed to what the registry then moved.
             *
             * Every entry point that can transfer now passes its (offset,
             * nbytes) window down to acquire_read_locked as a real argument,
             * and the transfer moves the LIVE EXTENT rather than the whole
             * allocation, so the ratio of transferred to requested is what says
             * how much of the remaining traffic is capacity rather than
             * content.  nbytes == 0 means the entry point does not know the
             * window, and those transfers are counted separately rather than
             * folded into the ratio.
             */
            struct request_window
            {
                std::size_t offset;
                std::size_t nbytes;
            };

            // Which rule of choose_impl answered.  Indexes trace_choose_counts.
            enum class choose_reason : int
            {
                out_pref = 0,
                in_pref,
                validity,
                fallback_device,
                count_
            };

            struct choose_counters
            {
                // [reason][0] = answered device, [reason][1] = answered host
                std::uint64_t by_reason[static_cast<int>(choose_reason::count_)][2];
                // decisions taken by the node update's own side rather than by
                // any operand rule
                std::uint64_t by_current_side[2];
                // calls in which at least one operand belonged to no
                // registered allocation (the dispatch layer vetoes a host
                // answer for these)
                std::uint64_t unregistered_operand;
            };

            inline choose_counters &trace_choose()
            {
                static choose_counters c{};
                return c;
            }

            // Registry level activity, for attributing the overhead that is not
            // transfer bytes: every one of these is counted under the lock.
            struct activity_counters
            {
                std::uint64_t adds;
                std::uint64_t removes;
                std::uint64_t acquire_read;
                std::uint64_t acquire_write;
                std::uint64_t acquire_rmw;
                std::uint64_t host_mirror_read;
                std::uint64_t host_mirror_write;
                std::uint64_t lookup_cache_hits;
                std::uint64_t lookup_map_descents;
                std::uint64_t mirror_allocs;
                std::uint64_t mirror_alloc_bytes;
                std::uint64_t mirror_frees;
                // elements written by the host branch of the expression tree
                // evaluators, so that its cost can be read per element rather
                // than per call
                std::uint64_t host_expr_elements;
                // page-ins of a SCRATCH allocation whose live copy was on the
                // other side: one per boundary crossing of that buffer
                std::uint64_t scratch_crossings;
                /*
                 * The same crossings split by WHOSE bytes are on the other
                 * side.  A scratch buffer is dead between uses, so a crossing
                 * whose live copy was written by the CURRENT use (the scope
                 * ids match, which includes 0 == 0, i.e. work outside any node
                 * update) has to be served with the whole extent that use has
                 * written, while one written by an EARLIER use is reading
                 * bytes that are dead by contract and needs only the window
                 * the caller asked for.  The split says which of the two the
                 * transfer granularity has to be designed around.
                 */
                std::uint64_t scratch_cross_same_use;
                std::uint64_t scratch_cross_diff_use;
                // of the same-use ones, those with no node update open at all
                // (the orthogonalisation, the environment rebuild)
                std::uint64_t scratch_cross_unscoped;
                // mark_scratch calls
                std::uint64_t scratch_tags;
                // host acquires of an allocation that has never been written,
                // answered without a transfer
                std::uint64_t unwritten_skips;
                // device writes copied to the host mirror by
                // registry::publish_device_write, and the bytes they moved
                std::uint64_t published_writes;
                std::uint64_t published_bytes;
                // page-ins of an allocation the registry never saw written -
                // the never-written skip of acquire_read_locked refused because
                // the birth epoch did not match
                std::uint64_t pagein_unwritten;
                /*
                 * Requested against transferred bytes (see request_window),
                 * split by whether the record is SCRATCH.  The two behave quite
                 * differently: a scratch buffer is tree wide and sized for the
                 * whole sweep, a coherent one is a node's own tensor or
                 * environment block sized for its capacity.
                 */
                std::uint64_t xfer_n_scratch;
                std::uint64_t xfer_requested_scratch;
                std::uint64_t xfer_transferred_scratch;
                std::uint64_t xfer_n_coherent;
                std::uint64_t xfer_requested_coherent;
                std::uint64_t xfer_transferred_coherent;
                // transfers whose entry point did not know the caller's window
                std::uint64_t xfer_n_unknown;
                std::uint64_t xfer_transferred_unknown;
            };

            inline activity_counters &trace_activity()
            {
                static activity_counters a{};
                return a;
            }

            /*
             * Where the WALL TIME of a host placed run goes.
             *
             * There is no perf and no nsys on the GPU nodes, so the alternative
             * to guessing at the overhead of a heterogeneous run is to measure
             * it from the inside.  Each slot below accumulates the time spent
             * in one phase, in nanoseconds; a caller brackets the phases it
             * cares about with trace_phase and compares the totals against the
             * step time the benchmark reports.  The slots are deliberately
             * coarse and nested (registry contains transfer contains nothing),
             * so a sum over them overcounts - read each against the whole, not
             * against each other.
             *
             * Off, a scope is one relaxed atomic load and a branch.
             */
            enum class phase : int
            {
                // the cudaMemcpyAsync plus its stream synchronise
                transfer = 0,
                // allocating (and poisoning) a host mirror
                mirror,
                // every registry entry point, INCLUDING waiting for its lock
                registry,
                // choose_impl, including waiting for its lock
                choose,
                // the host branch of the expression tree evaluators
                host_expression,
                // the host LAPACK shims of host_dispatch.cuh, workspace query
                // and all
                host_lapack,
                count_
            };

            inline std::uint64_t *phase_ns()
            {
                static std::uint64_t v[static_cast<int>(phase::count_)] = {};
                return v;
            }

            inline std::uint64_t *phase_calls()
            {
                static std::uint64_t v[static_cast<int>(phase::count_)] = {};
                return v;
            }

            /*
             * Scoped accumulation into one phase slot.
             *
             * The slots are updated without synchronisation.  Every phase but
             * host_expression and host_lapack runs under the registry lock, and
             * those two are only ever entered from the sweep's own thread; a
             * multi threaded host run would blur the two, which is a diagnostic
             * inaccuracy and not a correctness problem.
             */
            class trace_phase
            {
            public:
                explicit trace_phase(phase p) : m_on(trace_enabled().load(std::memory_order_relaxed)), m_phase(p)
                {
                    if (m_on)
                    {
                        m_start = std::chrono::steady_clock::now();
                    }
                }
                trace_phase(const trace_phase &) = delete;
                trace_phase &operator=(const trace_phase &) = delete;
                ~trace_phase()
                {
                    if (m_on)
                    {
                        const auto dt = std::chrono::steady_clock::now() - m_start;
                        const int i = static_cast<int>(m_phase);
                        phase_ns()[i] += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count());
                        ++phase_calls()[i];
                    }
                }

            private:
                bool m_on;
                phase m_phase;
                std::chrono::steady_clock::time_point m_start;
            };

            // FNV-1a over a captured stack.  A collision would merge two call
            // sites in a histogram, which is a cosmetic risk in a diagnostic.
            inline std::uint64_t hash_frames(void *const *frames, int n)
            {
                std::uint64_t h = 1469598103934665603ULL;
                for (int i = 0; i < n; ++i)
                {
                    std::uintptr_t v = reinterpret_cast<std::uintptr_t>(frames[i]);
                    for (int b = 0; b < 8; ++b)
                    {
                        h ^= static_cast<std::uint64_t>((v >> (8 * b)) & 0xFF);
                        h *= 1099511628211ULL;
                    }
                }
                return h;
            }

            // Capture the current stack (minus this frame) into frames_out and
            // return the number of frames kept.
            inline int capture_stack(void **frames_out)
            {
                void *frames[trace_nframes + trace_nskip];
                const int n = ::backtrace(frames, trace_nframes + trace_nskip);
                const int keep = (n > trace_nskip ? n - trace_nskip : 0);
                for (int i = 0; i < keep; ++i)
                {
                    frames_out[i] = frames[i + trace_nskip];
                }
                return keep;
            }

            // Capture and aggregate the current call stack.  The registry lock
            // must be held (the histogram is not otherwise synchronised, and
            // every caller already holds it).
            inline void trace_transfer_locked(const record &r, side to, std::size_t moved, const request_window &w)
            {
                void *frames[trace_nframes];
                const int keep = capture_stack(frames);

                trace_site &s = trace_sites()[hash_frames(frames, keep)];
                if (s.nframes == 0)
                {
                    s.nframes = keep;
                    for (int i = 0; i < keep; ++i)
                    {
                        s.frames[i] = frames[i];
                    }
                    s.min_alloc = ~std::size_t(0);
                }
                if (to == side::host)
                {
                    ++s.count_d2h;
                    s.bytes_d2h += moved;
                }
                else
                {
                    ++s.count_h2d;
                    s.bytes_h2d += moved;
                }
                s.min_alloc = (r.bytes < s.min_alloc ? r.bytes : s.min_alloc);
                s.max_alloc = (r.bytes > s.max_alloc ? r.bytes : s.max_alloc);

                /*
                 * What the caller asked for against what moved.  The window is
                 * offset + nbytes for a transfer filled from the base of the
                 * allocation (a read of the last row of a matrix cannot be
                 * served by moving that row alone) and nbytes for a windowed
                 * one; both are bounded by what actually moved.
                 */
                activity_counters &a = trace_activity();
                if (w.nbytes == 0)
                {
                    ++a.xfer_n_unknown;
                    a.xfer_transferred_unknown += moved;
                }
                else
                {
                    std::uint64_t req = static_cast<std::uint64_t>(w.offset + w.nbytes > r.bytes ? r.bytes : w.offset + w.nbytes);
                    if (req > moved)
                    {
                        req = moved;
                    }
                    s.bytes_requested += req;
                    s.bytes_transferred_known += moved;
                    ++s.count_known;
                    if (r.pref_value() == preference::either)
                    {
                        ++a.xfer_n_scratch;
                        a.xfer_requested_scratch += req;
                        a.xfer_transferred_scratch += moved;
                    }
                    else
                    {
                        ++a.xfer_n_coherent;
                        a.xfer_requested_coherent += req;
                        a.xfer_transferred_coherent += moved;
                    }
                }
            }

            /*
             * DIAGNOSTIC (P4d).  Aggregate the current call stack into the
             * off-side write histogram.  The registry lock must be held.
             */
            inline void trace_offside_locked(const record &r)
            {
                void *frames[trace_nframes];
                const int keep = capture_stack(frames);

                offside_site &s = offside_sites()[hash_frames(frames, keep)];
                if (s.nframes == 0)
                {
                    s.nframes = keep;
                    for (int i = 0; i < keep; ++i)
                    {
                        s.frames[i] = frames[i];
                    }
                    s.min_alloc = ~std::size_t(0);
                }
                ++s.count;
                s.bytes += r.bytes;
                s.min_alloc = (r.bytes < s.min_alloc ? r.bytes : s.min_alloc);
                s.max_alloc = (r.bytes > s.max_alloc ? r.bytes : s.max_alloc);
            }

            // DIAGNOSTIC (P4d).  Remember the stack that wrote a scratch
            // allocation.  The registry lock must be held.
            inline void record_scratch_write_locked(const record &r)
            {
                write_site &w = scratch_write_sites()[r.dev];
                w.nframes = capture_stack(w.frames);
            }

            inline void trace_print_frame(std::FILE *f, void *addr)
            {
                Dl_info info;
                if (::dladdr(addr, &info) != 0 && info.dli_fname != nullptr)
                {
                    const std::size_t off = static_cast<std::size_t>(static_cast<const char *>(addr) - static_cast<const char *>(info.dli_fbase));
                    const char *slash = std::strrchr(info.dli_fname, '/');
                    const char *base = (slash != nullptr ? slash + 1 : info.dli_fname);
                    if (info.dli_sname != nullptr)
                    {
                        std::fprintf(f, "      %s+0x%zx   [%s 0x%zx]\n", info.dli_sname,
                                     static_cast<std::size_t>(static_cast<const char *>(addr) - static_cast<const char *>(info.dli_saddr)), base, off);
                    }
                    else
                    {
                        std::fprintf(f, "      ??   [%s 0x%zx]\n", base, off);
                    }
                }
                else
                {
                    std::fprintf(f, "      %p\n", addr);
                }
            }

            // The current stack, symbolised as far as an -O3 shared object
            // allows.  Used by the scratch contract check to say where the
            // offending access came from.
            inline void print_backtrace(std::FILE *f, int nframes)
            {
                void *frames[trace_nframes + trace_nskip];
                const int cap = (nframes < trace_nframes ? nframes : trace_nframes) + trace_nskip;
                const int n = ::backtrace(frames, cap);
                for (int i = trace_nskip; i < n; ++i)
                {
                    trace_print_frame(f, frames[i]);
                }
            }

            // A stack captured earlier, symbolised the same way.
            inline void print_frames(std::FILE *f, void *const *frames, int n, int nframes_shown)
            {
                const int k = (n < nframes_shown ? n : nframes_shown);
                for (int i = 0; i < k; ++i)
                {
                    trace_print_frame(f, frames[i]);
                }
            }

            inline void trace_dump_locked(int top, int nframes_shown)
            {
                std::FILE *f = stderr;
                auto &sites = trace_sites();
                std::vector<const trace_site *> v;
                v.reserve(sites.size());
                for (const auto &kv : sites)
                {
                    v.push_back(&kv.second);
                }

                std::fprintf(f, "\n===== residency trace =====\n");
                std::fprintf(f, "distinct transfer call sites: %zu\n", sites.size());

                auto by_bytes = [](const trace_site *a, const trace_site *b)
                { return (a->bytes_h2d + a->bytes_d2h) > (b->bytes_h2d + b->bytes_d2h); };
                auto by_count = [](const trace_site *a, const trace_site *b)
                { return (a->count_h2d + a->count_d2h) > (b->count_h2d + b->count_d2h); };

                for (int pass = 0; pass < 2; ++pass)
                {
                    if (pass == 0)
                    {
                        std::sort(v.begin(), v.end(), by_bytes);
                        std::fprintf(f, "\n--- top transfer sites by BYTES ---\n");
                    }
                    else
                    {
                        std::sort(v.begin(), v.end(), by_count);
                        std::fprintf(f, "\n--- top transfer sites by COUNT ---\n");
                    }
                    const int n = (static_cast<int>(v.size()) < top ? static_cast<int>(v.size()) : top);
                    for (int i = 0; i < n; ++i)
                    {
                        const trace_site &s = *v[i];
                        const std::uint64_t nt = s.count_h2d + s.count_d2h;
                        const std::uint64_t nb = s.bytes_h2d + s.bytes_d2h;
                        std::fprintf(f, "  [%2d] n=%llu  bytes=%llu (%.3f GB)  mean=%.1f B\n", i,
                                     static_cast<unsigned long long>(nt), static_cast<unsigned long long>(nb),
                                     static_cast<double>(nb) / 1073741824.0,
                                     (nt == 0 ? 0.0 : static_cast<double>(nb) / static_cast<double>(nt)));
                        std::fprintf(f, "       h2d n=%llu b=%llu | d2h n=%llu b=%llu | alloc %zu..%zu B\n",
                                     static_cast<unsigned long long>(s.count_h2d), static_cast<unsigned long long>(s.bytes_h2d),
                                     static_cast<unsigned long long>(s.count_d2h), static_cast<unsigned long long>(s.bytes_d2h),
                                     (s.min_alloc == ~std::size_t(0) ? std::size_t(0) : s.min_alloc), s.max_alloc);
                        std::fprintf(f, "       requested=%llu  transferred=%llu  amplification=%.1fx  (over %llu of %llu transfers with a known window)\n",
                                     static_cast<unsigned long long>(s.bytes_requested), static_cast<unsigned long long>(s.bytes_transferred_known),
                                     (s.bytes_requested == 0 ? 0.0 : static_cast<double>(s.bytes_transferred_known) / static_cast<double>(s.bytes_requested)),
                                     static_cast<unsigned long long>(s.count_known), static_cast<unsigned long long>(nt));
                        const int nf = (s.nframes < nframes_shown ? s.nframes : nframes_shown);
                        for (int k = 0; k < nf; ++k)
                        {
                            trace_print_frame(f, s.frames[k]);
                        }
                    }
                }

                {
                    auto &osites = offside_sites();
                    std::vector<const offside_site *> ov;
                    ov.reserve(osites.size());
                    std::uint64_t ototal = 0;
                    for (const auto &kv : osites)
                    {
                        ov.push_back(&kv.second);
                        ototal += kv.second.count;
                    }
                    std::sort(ov.begin(), ov.end(), [](const offside_site *a, const offside_site *b)
                              { return a->count > b->count; });
                    std::fprintf(f, "\n--- writes made on the side OPPOSITE the node update's scope ---\n");
                    std::fprintf(f, "  total=%llu over %zu call sites\n", static_cast<unsigned long long>(ototal), osites.size());
                    const int on = (static_cast<int>(ov.size()) < top ? static_cast<int>(ov.size()) : top);
                    for (int i = 0; i < on; ++i)
                    {
                        const offside_site &s = *ov[i];
                        std::fprintf(f, "  [%2d] n=%llu  bytes=%llu  alloc %zu..%zu B\n", i,
                                     static_cast<unsigned long long>(s.count), static_cast<unsigned long long>(s.bytes),
                                     s.min_alloc, s.max_alloc);
                        print_frames(f, s.frames, s.nframes, nframes_shown);
                    }
                }

                {
                    auto &psites = pagein_writer_sites();
                    std::vector<const pagein_writer_site *> pv;
                    pv.reserve(psites.size());
                    std::uint64_t ptotal = 0;
                    std::uint64_t pbytes = 0;
                    for (const auto &kv : psites)
                    {
                        pv.push_back(&kv.second);
                        ptotal += kv.second.count;
                        pbytes += kv.second.bytes;
                    }
                    std::sort(pv.begin(), pv.end(), [](const pagein_writer_site *a, const pagein_writer_site *b)
                              { return a->bytes > b->bytes; });
                    std::fprintf(f, "\n--- device writers whose data was later paged to the host ---\n");
                    std::fprintf(f, "  total=%llu page-ins (%llu bytes, %.3f GB) over %zu writer stacks\n",
                                 static_cast<unsigned long long>(ptotal), static_cast<unsigned long long>(pbytes),
                                 static_cast<double>(pbytes) / 1073741824.0, psites.size());
                    const int pn = (static_cast<int>(pv.size()) < top ? static_cast<int>(pv.size()) : top);
                    for (int i = 0; i < pn; ++i)
                    {
                        const pagein_writer_site &s = *pv[i];
                        std::fprintf(f, "  [%2d] n=%llu  bytes=%llu (%.3f GB)  alloc %zu..%zu B\n", i,
                                     static_cast<unsigned long long>(s.count), static_cast<unsigned long long>(s.bytes),
                                     static_cast<double>(s.bytes) / 1073741824.0,
                                     (s.min_alloc == ~std::size_t(0) ? std::size_t(0) : s.min_alloc), s.max_alloc);
                        std::fprintf(f, "       written unscoped=%llu  in a host scope=%llu  in a device scope=%llu  never written (epoch refused)=%llu\n",
                                     static_cast<unsigned long long>(s.n_unscoped), static_cast<unsigned long long>(s.n_host_scope),
                                     static_cast<unsigned long long>(s.n_device_scope), static_cast<unsigned long long>(s.n_unwritten));
                        std::fprintf(f, "       refusal reason: born with no host state (birth_epoch==0)=%llu  born in an earlier epoch=%llu\n",
                                     static_cast<unsigned long long>(s.n_birth_zero), static_cast<unsigned long long>(s.n_epoch_stale));
                        if (s.nframes == 0)
                        {
                            std::fprintf(f, "      (no device write of this allocation ever reached the registry)\n");
                        }
                        else
                        {
                            print_frames(f, s.frames, s.nframes, nframes_shown);
                        }
                    }
                }

                {
                    auto &asites = alloc_refusal_sites();
                    std::vector<const alloc_refusal_site *> av;
                    av.reserve(asites.size());
                    std::uint64_t atotal = 0;
                    std::uint64_t abytes = 0;
                    for (const auto &kv : asites)
                    {
                        av.push_back(&kv.second);
                        atotal += kv.second.count;
                        abytes += kv.second.bytes;
                    }
                    std::sort(av.begin(), av.end(), [](const alloc_refusal_site *a, const alloc_refusal_site *b)
                              { return a->bytes > b->bytes; });
                    std::fprintf(f, "\n--- allocation sites of epoch-refused page-ins ---\n");
                    std::fprintf(f, "  total=%llu page-ins (%llu bytes, %.3f GB) over %zu allocation sites\n",
                                 static_cast<unsigned long long>(atotal), static_cast<unsigned long long>(abytes),
                                 static_cast<double>(abytes) / 1073741824.0, asites.size());
                    const int an = (static_cast<int>(av.size()) < 6 ? static_cast<int>(av.size()) : 6);
                    for (int i = 0; i < an; ++i)
                    {
                        const alloc_refusal_site &s = *av[i];
                        std::fprintf(f, "  [%2d] n=%llu  bytes=%llu (%.3f GB)  alloc %zu..%zu B\n", i,
                                     static_cast<unsigned long long>(s.count), static_cast<unsigned long long>(s.bytes),
                                     static_cast<double>(s.bytes) / 1073741824.0,
                                     (s.min_alloc == ~std::size_t(0) ? std::size_t(0) : s.min_alloc), s.max_alloc);
                        std::fprintf(f, "       born with no host state (birth_epoch==0)=%llu  born in an earlier epoch=%llu",
                                     static_cast<unsigned long long>(s.n_birth_zero), static_cast<unsigned long long>(s.n_epoch_stale));
                        if (s.n_epoch_stale != 0)
                        {
                            std::fprintf(f, "  (birth epochs %llu..%llu)",
                                         static_cast<unsigned long long>(s.birth_min), static_cast<unsigned long long>(s.birth_max));
                        }
                        std::fprintf(f, "  epoch current at the refusal %llu..%llu\n",
                                     static_cast<unsigned long long>(s.cur_min == ~std::uint64_t(0) ? 0 : s.cur_min),
                                     static_cast<unsigned long long>(s.cur_max));
                        if (s.nframes == 0)
                        {
                            std::fprintf(f, "      (no allocation site recorded - the buffer predates the trace reset)\n");
                        }
                        else
                        {
                            print_frames(f, s.frames, s.nframes, nframes_shown);
                        }
                    }
                }

                {
                    auto &bsites = epoch_bump_sites();
                    std::vector<const epoch_bump_site *> bv;
                    bv.reserve(bsites.size());
                    for (const auto &kv : bsites)
                    {
                        bv.push_back(&kv.second);
                    }
                    std::sort(bv.begin(), bv.end(), [](const epoch_bump_site *a, const epoch_bump_site *b)
                              { return a->count > b->count; });
                    const std::uint64_t steps = trace_steps();
                    std::fprintf(f, "\n--- epoch bumps (host_state_count fell to zero) ---\n");
                    std::fprintf(f, "  total=%llu over %zu sites", static_cast<unsigned long long>(epoch_bump_total()), bsites.size());
                    if (steps != 0)
                    {
                        std::fprintf(f, ", %llu traced steps, %.2f bumps per step",
                                     static_cast<unsigned long long>(steps),
                                     static_cast<double>(epoch_bump_total()) / static_cast<double>(steps));
                    }
                    std::fprintf(f, "\n  current epoch = %llu\n",
                                 static_cast<unsigned long long>(stamp_epoch().load(std::memory_order_relaxed)));
                    const int bn = (static_cast<int>(bv.size()) < top ? static_cast<int>(bv.size()) : top);
                    for (int i = 0; i < bn; ++i)
                    {
                        const epoch_bump_site &s = *bv[i];
                        std::fprintf(f, "  [%2d] n=%llu  epochs %llu..%llu\n", i, static_cast<unsigned long long>(s.count),
                                     static_cast<unsigned long long>(s.epoch_first), static_cast<unsigned long long>(s.epoch_last));
                        print_frames(f, s.frames, s.nframes, nframes_shown);
                    }
                }

                const choose_counters &c = trace_choose();
                std::fprintf(f, "\n--- choose() outcomes (device / host) ---\n");
                static const char *names[] = {"1 output preference   ", "2 input preference    ", "3 most valid bytes    ", "4 device fallback     "};
                for (int i = 0; i < static_cast<int>(choose_reason::count_); ++i)
                {
                    std::fprintf(f, "  rule %s dev=%llu  host=%llu\n", names[i],
                                 static_cast<unsigned long long>(c.by_reason[i][0]), static_cast<unsigned long long>(c.by_reason[i][1]));
                }
                std::fprintf(f, "  decided by the node update's side  dev=%llu  host=%llu\n",
                             static_cast<unsigned long long>(c.by_current_side[0]), static_cast<unsigned long long>(c.by_current_side[1]));
                std::fprintf(f, "  calls with an unregistered operand = %llu\n", static_cast<unsigned long long>(c.unregistered_operand));

                const activity_counters &a = trace_activity();
                std::fprintf(f, "\n--- registry activity ---\n");
                std::fprintf(f, "  add=%llu remove=%llu\n", static_cast<unsigned long long>(a.adds), static_cast<unsigned long long>(a.removes));
                std::fprintf(f, "  acquire_read=%llu acquire_write=%llu acquire_rmw=%llu\n",
                             static_cast<unsigned long long>(a.acquire_read), static_cast<unsigned long long>(a.acquire_write), static_cast<unsigned long long>(a.acquire_rmw));
                std::fprintf(f, "  host_mirror_read=%llu host_mirror_write=%llu\n",
                             static_cast<unsigned long long>(a.host_mirror_read), static_cast<unsigned long long>(a.host_mirror_write));
                std::fprintf(f, "  lookup: cache hits=%llu map descents=%llu\n",
                             static_cast<unsigned long long>(a.lookup_cache_hits), static_cast<unsigned long long>(a.lookup_map_descents));
                std::fprintf(f, "  host mirror: allocs=%llu (%.3f GB) frees=%llu\n",
                             static_cast<unsigned long long>(a.mirror_allocs), static_cast<double>(a.mirror_alloc_bytes) / 1073741824.0,
                             static_cast<unsigned long long>(a.mirror_frees));
                {
                    const std::uint64_t el = a.host_expr_elements;
                    const std::uint64_t ns = phase_ns()[static_cast<int>(phase::host_expression)];
                std::fprintf(f, "  scratch cross-side page-ins=%llu  (same use=%llu of which unscoped=%llu | different use=%llu)\n",
                             static_cast<unsigned long long>(a.scratch_crossings),
                             static_cast<unsigned long long>(a.scratch_cross_same_use),
                             static_cast<unsigned long long>(a.scratch_cross_unscoped),
                             static_cast<unsigned long long>(a.scratch_cross_diff_use));
                std::fprintf(f, "  scratch tags=%llu\n", static_cast<unsigned long long>(a.scratch_tags));
                std::fprintf(f, "  never-written host acquires answered without a transfer=%llu\n",
                             static_cast<unsigned long long>(a.unwritten_skips));
                std::fprintf(f, "  device writes published to the host mirror=%llu (%.3f MB)\n",
                             static_cast<unsigned long long>(a.published_writes), static_cast<double>(a.published_bytes) / 1048576.0);
                std::fprintf(f, "  page-ins of an allocation the registry never saw written=%llu\n",
                             static_cast<unsigned long long>(a.pagein_unwritten));
                {
                    /*
                     * What a transfer moved against the window the caller
                     * actually asked for.  Since P4g a page-in moves the LIVE
                     * PREFIX rather than the whole allocation, so what is left
                     * here is the gap between a caller's window and the extent
                     * its buffer is live over.  See detail::request_window.
                     */
                    const std::uint64_t rq = a.xfer_requested_scratch + a.xfer_requested_coherent;
                    const std::uint64_t tr = a.xfer_transferred_scratch + a.xfer_transferred_coherent;
                    std::fprintf(f, "\n--- requested against transferred bytes (live-prefix granularity) ---\n");
                    std::fprintf(f, "  all       n=%llu  requested=%llu (%.3f GB)  transferred=%llu (%.3f GB)  amplification=%.1fx\n",
                                 static_cast<unsigned long long>(a.xfer_n_scratch + a.xfer_n_coherent),
                                 static_cast<unsigned long long>(rq), static_cast<double>(rq) / 1073741824.0,
                                 static_cast<unsigned long long>(tr), static_cast<double>(tr) / 1073741824.0,
                                 (rq == 0 ? 0.0 : static_cast<double>(tr) / static_cast<double>(rq)));
                    std::fprintf(f, "  scratch   n=%llu  requested=%llu (%.3f GB)  transferred=%llu (%.3f GB)  amplification=%.1fx\n",
                                 static_cast<unsigned long long>(a.xfer_n_scratch),
                                 static_cast<unsigned long long>(a.xfer_requested_scratch), static_cast<double>(a.xfer_requested_scratch) / 1073741824.0,
                                 static_cast<unsigned long long>(a.xfer_transferred_scratch), static_cast<double>(a.xfer_transferred_scratch) / 1073741824.0,
                                 (a.xfer_requested_scratch == 0 ? 0.0 : static_cast<double>(a.xfer_transferred_scratch) / static_cast<double>(a.xfer_requested_scratch)));
                    std::fprintf(f, "  coherent  n=%llu  requested=%llu (%.3f GB)  transferred=%llu (%.3f GB)  amplification=%.1fx\n",
                                 static_cast<unsigned long long>(a.xfer_n_coherent),
                                 static_cast<unsigned long long>(a.xfer_requested_coherent), static_cast<double>(a.xfer_requested_coherent) / 1073741824.0,
                                 static_cast<unsigned long long>(a.xfer_transferred_coherent), static_cast<double>(a.xfer_transferred_coherent) / 1073741824.0,
                                 (a.xfer_requested_coherent == 0 ? 0.0 : static_cast<double>(a.xfer_transferred_coherent) / static_cast<double>(a.xfer_requested_coherent)));
                    std::fprintf(f, "  window not known to the entry point: n=%llu  transferred=%llu (%.3f GB)\n",
                                 static_cast<unsigned long long>(a.xfer_n_unknown),
                                 static_cast<unsigned long long>(a.xfer_transferred_unknown), static_cast<double>(a.xfer_transferred_unknown) / 1073741824.0);
                }
                    std::fprintf(f, "  host expression elements=%llu  (%.2f ns/element)\n",
                                 static_cast<unsigned long long>(el), (el == 0 ? 0.0 : static_cast<double>(ns) / static_cast<double>(el)));
                }

                static const char *phase_names[] = {"transfer (memcpy+sync)", "host mirror alloc     ", "registry entry points ",
                                                    "choose()              ", "host expression trees ", "host LAPACK shims     "};
                std::fprintf(f, "\n--- time by phase (nested: registry contains transfer and mirror) ---\n");
                for (int i = 0; i < static_cast<int>(phase::count_); ++i)
                {
                    const std::uint64_t ns = phase_ns()[i];
                    const std::uint64_t nc = phase_calls()[i];
                    std::fprintf(f, "  %s  %10.3f s  n=%llu  mean=%.1f us\n", phase_names[i], static_cast<double>(ns) * 1e-9,
                                 static_cast<unsigned long long>(nc), (nc == 0 ? 0.0 : static_cast<double>(ns) * 1e-3 / static_cast<double>(nc)));
                }
                std::fprintf(f, "===== end residency trace =====\n\n");
                std::fflush(f);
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

            /*
             * A/B switch for the whole of the above, INCLUDING the exact
             * pointer memo that feeds it.
             *
             * PYTTN_RESIDENCY_NO_HOST_FAST=1 puts every host acquire back on
             * the locked path and stops the memo being filled, so one process
             * can be compared against the pre-fast-path registry without a
             * rebuild.  It exists because the first measurement of the fast
             * path did not separate cleanly from the other changes in the same
             * build: read once, so a run that does not set it pays a
             * predictable branch on an already-loaded static.
             */
            /*
             * A/B switch for the memo fill on the paths that never PROBE the
             * memo - the device acquires and choose_impl, which reach
             * lookup_locked but have no fast path of their own.  Those fills
             * are the leading suspect for the fast path's measured cost: 4.6
             * million of them a step, each a 48 byte store into a
             * pseudo-randomly indexed 96 kB thread local table.  The three host
             * entry points refill the memo at their own tails regardless, so
             * with PYTTN_RESIDENCY_NO_MEMO_FILL=1 the fast path still works and
             * only the speculative warming stops.
             */
            inline bool memo_fill_on_lookup()
            {
                static const bool on = []() -> bool
                {
                    const char *e = std::getenv("PYTTN_RESIDENCY_NO_MEMO_FILL");
                    return !(e != nullptr && e[0] == '1');
                }();
                return on;
            }

            inline bool host_fast_allowed()
            {
                static const bool allowed = []() -> bool
                {
                    const char *e = std::getenv("PYTTN_RESIDENCY_NO_HOST_FAST");
                    return !(e != nullptr && e[0] == '1');
                }();
                return allowed;
            }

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
            static constexpr int lookup_cache_ways = 4;

            struct lookup_cache
            {
                record *rec[lookup_cache_ways];
                std::uint64_t serial[lookup_cache_ways];
                /*
                 * The allocation's address range, copied in when the way was
                 * filled.  The memo is thread local and only ever written
                 * under the registry lock, so these two are private to this
                 * thread and can be read without one - which is what lets
                 * memo_probe answer whether a pointer is registered with no
                 * lock at all.  A live record's dev/bytes never change, so a
                 * snapshot that is still `current` is exact.
                 */
                const char *base[lookup_cache_ways];
                std::size_t bytes[lookup_cache_ways];
                // next slot to evict, round robin
                int next;
            };

            inline lookup_cache &last_hit()
            {
                static thread_local lookup_cache c{};
                return c;
            }

            /*
             * An EXACT POINTER memo in front of the four way range memo.
             *
             * The range memo answers "which allocation is this address in",
             * which is the right question but the wrong shape of cache for the
             * traffic it actually sees.  An operation resolves an output, two
             * or three inputs and a scratch buffer; a BATCHED or environment
             * operation resolves a dozen, so four ways are evicted before the
             * operand list is done and the run pays a map descent for the rest
             * - measured over one traced holstein step, 1.4 million descents
             * against 3.2 million hits, each descent an upper_bound over a map
             * of some 37,000 live records, i.e. around sixteen dependent cache
             * misses.
             *
             * What makes a bigger cache possible is that the pointers RECUR
             * EXACTLY.  A node's tensor base, an environment matrix, a
             * buffer's base, a view's offset into one of them: the same
             * addresses come back hundreds of thousands of times within a step,
             * so a direct mapped table keyed on the pointer VALUE hits without
             * a search and without a range test.  It is filled on every
             * successful resolve (memo hit or descent) and, for the three host
             * entry points, refilled once their work is done so that the
             * snapshot of the mirror is the post-acquire one.
             *
             * Both memos stay: the range memo still serves a pointer into a
             * window that was resolved at a different offset (the first probe
             * of every new view), and the map still serves everything else.
             *
             * Read WITHOUT the registry lock, exactly like memo_probe, and
             * sound for the same reason: the table is thread local, every
             * entry is written under the lock by this thread, and record::serial
             * says whether the record still describes the allocation the entry
             * was taken from.  A live record's dev/bytes never change and its
             * mirror cannot move without a serial bump (ensure_mirror_locked,
             * free_mirror_locked's callers and retire_locked all bump), so an
             * entry that is still current is exact - including a null host
             * snapshot, which stays null until an allocation bumps the serial.
             */
            static constexpr std::size_t ptr_cache_bits = 11;
            static constexpr std::size_t ptr_cache_size = std::size_t(1) << ptr_cache_bits;

            struct ptr_cache_entry
            {
                // the exact key; nullptr for an empty slot
                const void *ptr;
                record *rec;
                // snapshots taken under the lock, valid while rec->current(serial)
                std::uint64_t serial;
                std::size_t offset;
                char *host;
                std::size_t bytes;
                /*
                 * TRANSFER GRANULARITY (P4g).  detail::known_extent of the
                 * record when the entry was filled, i.e. how far from the base
                 * of the allocation the registry has RECORDED live content.
                 *
                 * A lock-free write that ran past it would extend the live
                 * extent without the registry seeing it, and the next page-in
                 * would then move too little; host_fast_writable refuses such a
                 * write so that it takes the locked path and is recorded.  The
                 * snapshot is filled under the lock and is thread local, so it
                 * needs no atomic, and it can only be STALE-SMALL under the
                 * accesses the fast path is sound for at all (a record's extent
                 * shrinks only on a locked write through this same pointer,
                 * which refills the entry; concurrent writes of one allocation
                 * from two threads are the application bug the locked path does
                 * not defend against either).  Stale-small is conservative: it
                 * sends the access down the locked path.
                 */
                std::size_t extent;
            };

            inline ptr_cache_entry *ptr_cache()
            {
                static thread_local ptr_cache_entry c[ptr_cache_size] = {};
                return c;
            }

            /*
             * Fibonacci hashing rather than a mask of the low bits: an
             * allocation's base is at least 256 byte aligned and the operands
             * of one operation differ in the middle bits, so masking would pile
             * a whole operand list into a handful of slots.
             */
            inline std::size_t ptr_cache_slot(const void *p)
            {
                const std::uintptr_t v = reinterpret_cast<std::uintptr_t>(p) * 11400714819323198485ULL;
                return static_cast<std::size_t>(v >> (64 - ptr_cache_bits));
            }

            // Remember an exact resolve.  The registry lock must be held.
            inline void ptr_cache_store(const void *ptr, record *r, std::size_t offset)
            {
                if (ptr == nullptr || r == nullptr || !host_fast_allowed())
                {
                    return;
                }
                ptr_cache_entry &e = ptr_cache()[ptr_cache_slot(ptr)];
                e.ptr = ptr;
                e.rec = r;
                e.serial = r->serial.load(std::memory_order_relaxed);
                e.offset = offset;
                e.host = static_cast<char *>(r->host);
                e.bytes = r->bytes;
                e.extent = known_extent(*r);
            }

            // The cached resolve of ptr, or nullptr.  NO LOCK.
            inline const ptr_cache_entry *ptr_cache_probe(const void *ptr)
            {
                if (ptr == nullptr)
                {
                    return nullptr;
                }
                const ptr_cache_entry &e = ptr_cache()[ptr_cache_slot(ptr)];
                if (e.ptr != ptr || e.rec == nullptr || !e.rec->current(e.serial))
                {
                    return nullptr;
                }
                return &e;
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

                /*
                 * A four way memo rather than a single slot.
                 *
                 * Every operation resolves several operands in turn - an
                 * output, two or three inputs, a scratch buffer - so a one slot
                 * cache is evicted by the very next probe and the run pays a
                 * map descent for almost all of them: measured at 1.47 million
                 * descents against 0.61 million hits over one chi = 32 step.
                 * Four ways covers an operand list.
                 */
                lookup_cache &cache = last_hit();
                for (int w = 0; w < lookup_cache_ways; ++w)
                {
                    record *c = cache.rec[w];
                    if (c == nullptr || !c->current(cache.serial[w]))
                    {
                        continue;
                    }
                    const char *cbase = static_cast<const char *>(c->dev);
                    if (q >= cbase && q < cbase + c->bytes)
                    {
                        offset = static_cast<std::size_t>(q - cbase);
                        if (trace_enabled().load(std::memory_order_relaxed))
                        {
                            ++trace_activity().lookup_cache_hits;
                        }
                        if (memo_fill_on_lookup())
                        {
                            ptr_cache_store(ptr, c, offset);
                        }
                        return c;
                    }
                }

                if (trace_enabled().load(std::memory_order_relaxed))
                {
                    ++trace_activity().lookup_map_descents;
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
                cache.rec[cache.next] = r;
                cache.serial[cache.next] = r->serial.load(std::memory_order_relaxed);
                cache.base[cache.next] = static_cast<const char *>(r->dev);
                cache.bytes[cache.next] = r->bytes;
                cache.next = (cache.next + 1) % lookup_cache_ways;
                if (memo_fill_on_lookup())
                {
                    ptr_cache_store(ptr, r, offset);
                }
                return r;
            }

            /*
             * Is ptr known to belong to a registered allocation?  NO LOCK.
             *
             * Answers only from the thread local memo, and only "yes" or "do
             * not know": a miss falls back to the locked lookup.  That is
             * exactly the question heterogeneous::choose has to answer for its
             * unregistered-operand veto, and answering it here is what lets a
             * fully host scoped node update dispatch an operation without
             * descending the registry map at all.
             *
             * See lookup_cache::base / record::serial for why this is sound
             * without synchronisation.
             */
            inline bool memo_probe(const void *ptr)
            {
                if (ptr == nullptr)
                {
                    return false;
                }
                const char *q = static_cast<const char *>(ptr);
                lookup_cache &cache = last_hit();
                for (int w = 0; w < lookup_cache_ways; ++w)
                {
                    record *c = cache.rec[w];
                    if (c == nullptr || !c->current(cache.serial[w]))
                    {
                        continue;
                    }
                    if (q >= cache.base[w] && q < cache.base[w] + cache.bytes[w])
                    {
                        return true;
                    }
                }
                return false;
            }

            // Recompute host_state_count()'s contribution for a record whose
            // validity or preference is about to change.  The lock must be held.
            inline bool has_host_state(const record &r) { return r.host_valid() || r.pref_value() != preference::none; }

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
                        const std::uint64_t e = stamp_epoch().fetch_add(1, std::memory_order_relaxed) + 1;
                        /*
                         * DIAGNOSTIC (P4f3).  A bump invalidates the
                         * never-written skip for every allocation alive at
                         * this moment, so record who caused it.
                         */
                        if (trace_enabled().load(std::memory_order_relaxed))
                        {
                            ++epoch_bump_total();
                            void *frames[trace_nframes];
                            const int keep = capture_stack(frames);
                            epoch_bump_site &b = epoch_bump_sites()[hash_frames(frames, keep)];
                            if (b.count == 0)
                            {
                                b.nframes = keep;
                                for (int i = 0; i < keep; ++i)
                                {
                                    b.frames[i] = frames[i];
                                }
                                b.epoch_first = e;
                            }
                            ++b.count;
                            b.epoch_last = e;
                        }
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
                trace_phase tp(phase::mirror);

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
                    if (trace_enabled().load(std::memory_order_relaxed))
                    {
                        ++trace_activity().mirror_frees;
                    }
                }

                if (trace_enabled().load(std::memory_order_relaxed))
                {
                    ++trace_activity().mirror_allocs;
                    trace_activity().mirror_alloc_bytes += r.bytes;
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
                r.serial.store(next_serial(), std::memory_order_relaxed);
            }

            inline void free_mirror_locked(const record &r)
            {
                if (r.host != nullptr)
                {
                    if (trace_enabled().load(std::memory_order_relaxed))
                    {
                        ++trace_activity().mirror_frees;
                    }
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

            /*
             * The side the node update in progress is being performed on.
             *
             * Set by residency::current_side_scope, which the sweeping
             * algorithm opens around each node's local work.  While it is
             * anything but none, every dispatch decision answers with it: a
             * node's whole update - site tensor, Krylov iteration,
             * decomposition, environment update - happens on one side, which is
             * what collapses the placement thrash the operand rules produced.
             *
             * Thread local because the sweep parallelises over operator terms
             * and over sets; each worker is inside the same node's update.
             */
            inline preference &current_side()
            {
                static thread_local preference p = preference::none;
                return p;
            }

            /*
             * DIAGNOSTIC (P4d).  A write that the residency policy did not ask
             * for: a DEVICE write anywhere other than inside a device scoped
             * node update, or a HOST write inside a device scoped one.
             *
             * A device write outside every scope counts, because the work
             * between node updates (orthogonalisation, environment updates)
             * follows the operand preferences and in an all-host run is
             * supposed to be on the host too.  Nothing here runs at all in a
             * pure device run: the write entry points return before this on
             * host_state_count() == 0.
             */
            inline bool offside_write(side s)
            {
                const preference amb = current_side();
                if (s == side::device)
                {
                    return amb != preference::device;
                }
                return amb == preference::device;
            }

            // The identity of the node update in progress; 0 outside one.  See
            // residency::scope_state.
            inline std::uint64_t &current_scope_id()
            {
                static thread_local std::uint64_t id = 0;
                return id;
            }

            inline std::uint64_t next_scope_id()
            {
                static std::atomic<std::uint64_t> counter(1);
                return counter.fetch_add(1, std::memory_order_relaxed);
            }

            /*
             * Fail loudly when a scratch buffer is written on one side and read
             * on the other WITHIN THE SAME node update.
             *
             * That is the contract the one-side-per-node-update model asserts,
             * and the only case in which a scratch page-in indicates a defect
             * rather than a boundary crossing: a buffer last written by an
             * earlier node's update, on the other side, is simply paged in
             * once, which is expected and cheap.  Off by default; armed with
             * PYTTN_RESIDENCY_STRICT_SCRATCH=1.
             */
            inline std::atomic<bool> &strict_scratch_enabled()
            {
                static std::atomic<bool> enabled([]() -> bool
                                                 {
                    const char *e = std::getenv("PYTTN_RESIDENCY_STRICT_SCRATCH");
                    return (e != nullptr && e[0] == '1'); }());
                return enabled;
            }

            /*
             * A fatal signal handler that prints the registry's own symbolised
             * backtrace before dying.
             *
             * There is no gdb on the GPU nodes and systemd-coredump swallows
             * the core, so a crash inside a sweep otherwise reports nothing but
             * "Segmentation fault".  Installed only when asked for, and it
             * re-raises with the default disposition so the exit status is
             * unchanged.
             */
            inline void fatal_signal_handler(int sig)
            {
                std::fprintf(stderr, "\n===== fatal signal %d - backtrace =====\n", sig);
                print_backtrace(stderr, 40);
                std::fflush(stderr);
                std::signal(sig, SIG_DFL);
                std::raise(sig);
            }

            inline void install_fatal_handler()
            {
                std::signal(SIGSEGV, fatal_signal_handler);
                std::signal(SIGABRT, fatal_signal_handler);
                std::signal(SIGBUS, fatal_signal_handler);
                std::signal(SIGFPE, fatal_signal_handler);
            }

            inline bool install_fatal_handler_if_asked()
            {
                const char *e = std::getenv("PYTTN_RESIDENCY_SEGV");
                if (e != nullptr && e[0] == '1')
                {
                    install_fatal_handler();
                    return true;
                }
                return false;
            }

            // Record where (and when) the device side of a record was last
            // written, so that a later device to host copy on another stream
            // can be ordered after it.  The lock must be held.
            inline void stamp_device_write_locked(const record &r)
            {
                r.last_dev_stream = const_cast<void *>(cuda_backend::environment().current_stream());
                r.last_dev_epoch = stamp_epoch().load(std::memory_order_relaxed);

                /*
                 * DIAGNOSTIC (P4f3).  Remember WHO made the write, so that the
                 * page-in it later causes can name it.  See device_write_sites.
                 *
                 * At most one capture per (allocation, scope): a node update
                 * writes the same buffer many times and a backtrace is several
                 * microseconds, which a traced heterogeneous run - millions of
                 * device writes - cannot afford.  The stack kept is therefore
                 * the FIRST write of the buffer in the scope rather than the
                 * last, which is what attribution wants anyway.
                 */
                if (trace_enabled().load(std::memory_order_relaxed))
                {
                    const std::uint64_t ser = r.serial.load(std::memory_order_relaxed);
                    const std::uint64_t scope = current_scope_id();
                    device_writer &w = device_write_sites()[r.dev];
                    if (w.nframes == 0 || w.serial != ser || w.scope != scope)
                    {
                        w.nframes = capture_stack(w.frames);
                        w.side = current_side();
                        w.scope = scope;
                        w.serial = ser;
                    }
                }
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

            /*
             * Copy [offset, offset + nbytes) of an allocation to side `to`.
             * The lock must be held; `w` is the caller's window, for the trace
             * only.
             *
             * An empty range costs nothing at all - no memcpy AND no stream
             * synchronise - which is what makes the extent rules worth having
             * for the buffers a use never touches.  Everything else about the
             * transfer (the mirror, the cross-stream ordering, the device write
             * stamp, the synchronous semantics) is as it was.
             */
            inline void transfer_range_locked(const record &r, side to, std::size_t offset, std::size_t nbytes, const request_window &w)
            {
                trace_phase tp(phase::transfer);
                if (to == side::host)
                {
                    ensure_mirror_locked(r);
                }
                if (nbytes == 0)
                {
                    if (trace_enabled().load(std::memory_order_relaxed))
                    {
                        trace_transfer_locked(r, to, 0, w);
                    }
                    return;
                }
                if (trace_enabled().load(std::memory_order_relaxed))
                {
                    trace_transfer_locked(r, to, nbytes, w);
                }
                cudaStream_t stream = current_stream();
                if (to == side::host)
                {
                    CALL_AND_RETHROW(order_device_to_host_locked(r, stream));
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(static_cast<char *>(r.host) + offset, static_cast<const char *>(r.dev) + offset, nbytes, cudaMemcpyDeviceToHost, stream)), "Failed to page a device allocation in to its host mirror.");
                    stat_d2h().fetch_add(nbytes, std::memory_order_relaxed);
                    r.bytes_out += nbytes;
                }
                else
                {
                    ASSERT(r.host != nullptr, "Failed to page a host mirror back to the device.  The mirror has not been allocated.");
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(static_cast<char *>(r.dev) + offset, static_cast<const char *>(r.host) + offset, nbytes, cudaMemcpyHostToDevice, stream)), "Failed to page a host mirror back to the device.");
                    stat_h2d().fetch_add(nbytes, std::memory_order_relaxed);
                    r.bytes_in += nbytes;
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

            /*
             * Transfer the LIVE PREFIX [0, extent) of an allocation.  The lock
             * must be held.
             *
             * The mirror addresses the same bytes at the same offsets as the
             * device buffer, so a prefix is the only partial fill that can be
             * described without tracking a set of ranges: a read of the last
             * row of a matrix cannot be served by moving that row alone, but it
             * can be served by moving everything up to the end of it.  What
             * `extent` is comes from the caller - detail::dirty_extent for a
             * coherent record, the current use's extent for a scratch one -
             * widened to include the window the caller asked for.
             */
            inline void transfer_locked(const record &r, side to, std::size_t extent, const request_window &w)
            {
                const std::size_t n = (extent > r.bytes ? r.bytes : extent);
                CALL_AND_RETHROW(transfer_range_locked(r, to, 0, n, w));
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
                r->set_valid(masks::dev);
                r->set_pref(preference::none);
                r->pref_inherited = false;
                r->dev = nullptr;
                r->bytes = 0;
                r->last_dev_stream = nullptr;
                r->last_dev_epoch = 0;
                r->set_written_side(0);
                r->set_write_scope(0);
                r->set_written(false);
                r->birth_epoch = 0;
                r->dirty_hi = 0;
                r->dirty_epoch = 0;
                r->hi = 0;
                r->hi_scope = 0;
                r->live.store(false, std::memory_order_relaxed);
                r->serial.store(next_serial(), std::memory_order_relaxed);
            }

            /*
             * DIAGNOSTIC (P4f3).  Attribute one page-in to the device write
             * that put the bytes there.  The registry lock must be held, and
             * the caller must be about to call transfer_locked(r, side::host).
             *
             * A record with no recorded writer goes into the single zero-frame
             * bucket: either nothing ever wrote it through the registry (the
             * never-written skip refused it because its birth epoch was stale)
             * or the write reached the host mirror by a route that does not
             * stamp the device side - registry::publish_device_write is the
             * only one, and it leaves both sides valid, so it cannot be the
             * cause of a page-in.
             */
            inline void record_pagein_writer_locked(const record &r)
            {
                const std::uint64_t ser = r.serial.load(std::memory_order_relaxed);
                const auto it = device_write_sites().find(r.dev);
                const device_writer *w = (it == device_write_sites().end() || it->second.nframes == 0 || it->second.serial != ser
                                              ? nullptr
                                              : &it->second);
                const std::uint64_t h = (w == nullptr ? 0 : hash_frames(w->frames, w->nframes));

                const bool unwritten = !r.is_written();
                const std::uint64_t cur_epoch = stamp_epoch().load(std::memory_order_relaxed);
                const bool birth_zero = (r.birth_epoch == 0);

                pagein_writer_site &p = pagein_writer_sites()[h];
                if (p.count == 0)
                {
                    p.nframes = (w != nullptr ? w->nframes : 0);
                    for (int i = 0; i < p.nframes; ++i)
                    {
                        p.frames[i] = w->frames[i];
                    }
                    p.min_alloc = ~std::size_t(0);
                }
                ++p.count;
                p.bytes += r.bytes;
                p.min_alloc = (r.bytes < p.min_alloc ? r.bytes : p.min_alloc);
                p.max_alloc = (r.bytes > p.max_alloc ? r.bytes : p.max_alloc);
                if (unwritten)
                {
                    ++p.n_unwritten;
                    ++trace_activity().pagein_unwritten;
                    if (birth_zero)
                    {
                        ++p.n_birth_zero;
                    }
                    else
                    {
                        ++p.n_epoch_stale;
                    }
                }
                if (w == nullptr || w->side == preference::none)
                {
                    ++p.n_unscoped;
                }
                else if (w->side == preference::host)
                {
                    ++p.n_host_scope;
                }
                else
                {
                    ++p.n_device_scope;
                }

                if (!unwritten)
                {
                    return;
                }

                /*
                 * An epoch-refused page-in: aggregate it by the site that
                 * ALLOCATED the buffer, with the reason.  See alloc_sites.
                 */
                const auto ai = alloc_sites().find(r.dev);
                const alloc_site *a = (ai == alloc_sites().end() || ai->second.serial != ser ? nullptr : &ai->second);
                const std::uint64_t ah = (a == nullptr ? 0 : hash_frames(a->frames, a->nframes));
                alloc_refusal_site &q = alloc_refusal_sites()[ah];
                if (q.count == 0)
                {
                    q.nframes = (a != nullptr ? a->nframes : 0);
                    for (int i = 0; i < q.nframes; ++i)
                    {
                        q.frames[i] = a->frames[i];
                    }
                    q.min_alloc = ~std::size_t(0);
                    q.birth_min = ~std::uint64_t(0);
                    q.cur_min = ~std::uint64_t(0);
                }
                ++q.count;
                q.bytes += r.bytes;
                q.min_alloc = (r.bytes < q.min_alloc ? r.bytes : q.min_alloc);
                q.max_alloc = (r.bytes > q.max_alloc ? r.bytes : q.max_alloc);
                if (birth_zero)
                {
                    ++q.n_birth_zero;
                }
                else
                {
                    ++q.n_epoch_stale;
                    q.birth_min = (r.birth_epoch < q.birth_min ? r.birth_epoch : q.birth_min);
                    q.birth_max = (r.birth_epoch > q.birth_max ? r.birth_epoch : q.birth_max);
                }
                q.cur_min = (cur_epoch < q.cur_min ? cur_epoch : q.cur_min);
                q.cur_max = (cur_epoch > q.cur_max ? cur_epoch : q.cur_max);
            }

            /*
             * Make side s of r readable, moving only the bytes that are LIVE.
             *
             * (offset, nbytes) is the window the caller is about to read.  It
             * is not the transfer: the mirror addresses the same bytes at the
             * same offsets as the device buffer, so a page-in fills the whole
             * live prefix and the window only widens it.  nbytes == 0 says the
             * entry point does not know its window, which costs the transfer
             * nothing but takes the conservative branch wherever the window
             * would have narrowed one.
             */
            inline void acquire_read_locked(record &r, side s, std::size_t offset, std::size_t nbytes)
            {
                if (r.valid_on(s))
                {
                    return;
                }
                const request_window w{offset, nbytes};
                const std::size_t want = (offset + nbytes > r.bytes ? r.bytes : offset + nbytes);

                /*
                 * An allocation that has never been written holds no content to
                 * move.  See record::written / record::birth_epoch for why the
                 * epoch has to match.
                 */
                if (!r.is_written() && r.birth_epoch != 0 &&
                    r.birth_epoch == stamp_epoch().load(std::memory_order_relaxed))
                {
                    if (s == side::host)
                    {
                        CALL_AND_RETHROW(ensure_mirror_locked(r));
                    }
                    if (trace_enabled().load(std::memory_order_relaxed))
                    {
                        ++trace_activity().unwritten_skips;
                    }
                    const bool before = has_host_state(r);
                    r.add_valid(mask_of(s));
                    note_state_change(before, has_host_state(r));
                    return;
                }

                /*
                 * A SCRATCH record is paged in only when its live copy is
                 * somewhere else.
                 *
                 * The buffer is dead between uses, so the bytes that matter are
                 * the ones the CURRENT use put there, and last_written_side is
                 * where they are.  If that is already this side - the common
                 * case, because the whole of a node's update runs on one side -
                 * the read costs nothing at all.  If it is the other side (the
                 * node whose update this is sits across a boundary edge from
                 * the one that used the buffer last, or the operation was
                 * vetoed off the node's side because one of its operands has no
                 * mirror) the copy is made, exactly once, and both sides are
                 * valid afterwards.
                 *
                 * This is what an earlier version of the mode got wrong: it
                 * skipped the transfer unconditionally, which is only sound if
                 * every use writes the buffer before reading it AND the write
                 * lands on the side that reads it.  Neither holds in general -
                 * measured, four residency tests read a scratch buffer from the
                 * side opposite the one that had written it - and the failure
                 * was silent.  Keying on last_written_side keeps the saving
                 * (one transfer per boundary crossing instead of one per
                 * acquire) and cannot be wrong.
                 */
                if (r.pref_value() == preference::either &&
                    (r.written_side() == 0 || r.written_side() == mask_of(s)))
                {
                    if (s == side::host)
                    {
                        CALL_AND_RETHROW(ensure_mirror_locked(r));
                    }
                    const bool before = has_host_state(r);
                    r.add_valid(mask_of(s));
                    note_state_change(before, has_host_state(r));
                    return;
                }

                if (r.pref_value() == preference::either)
                {
                    stat_scratch_crossings().fetch_add(1, std::memory_order_relaxed);
                    if (trace_enabled().load(std::memory_order_relaxed))
                    {
                        activity_counters &a = trace_activity();
                        ++a.scratch_crossings;
                        if (r.write_scope() == current_scope_id())
                        {
                            ++a.scratch_cross_same_use;
                            if (current_scope_id() == 0)
                            {
                                ++a.scratch_cross_unscoped;
                            }
                        }
                        else
                        {
                            ++a.scratch_cross_diff_use;
                        }
                    }
                    if (strict_scratch_enabled().load(std::memory_order_relaxed) &&
                        current_scope_id() != 0 && r.write_scope() == current_scope_id())
                    {
                        std::fprintf(stderr,
                                     "\n===== residency scratch contract violated =====\n"
                                     "  allocation %p (%zu bytes) was written on the %s and is being read on the %s\n"
                                     "  WITHIN ONE node update.  A node's local work runs entirely on one side, so an\n"
                                     "  operation here was dispatched off the node's side - most likely vetoed to the\n"
                                     "  device because one of its operands has no host mirror.\n"
                                     "  Stack of the offending read:\n",
                                     r.dev, r.bytes, (r.written_side() == masks::host ? "host" : "device"),
                                     (s == side::host ? "host" : "device"));
                        print_backtrace(stderr, 24);
                        {
                            auto it = scratch_write_sites().find(r.dev);
                            if (it != scratch_write_sites().end())
                            {
                                std::fprintf(stderr, "  Stack of the write that put the live copy on the other side:\n");
                                print_frames(stderr, it->second.frames, it->second.nframes, 24);
                            }
                        }
                        std::fflush(stderr);
                        ASSERT(false, "A residency scratch buffer was written on one side and read on the other within a single node update.  Some operation in the update was dispatched off the node's side.");
                    }

                    /*
                     * TRANSFER GRANULARITY (P4g).  How much of a scratch buffer
                     * a crossing has to move depends on WHOSE bytes are on the
                     * other side, and the two answers are very different: the
                     * Krylov basis of a chi = 256 sweep is a tree wide 3.2 GB
                     * allocation, so moving all of it for one boundary node's
                     * window is what made a heterogeneous step twice a pure
                     * device one.
                     *
                     * SAME USE (the scope ids match, which includes 0 == 0,
                     * i.e. work outside any node update such as the
                     * orthogonalisation or an environment rebuild): the live
                     * copy is the CURRENT use's, so everything it has written
                     * has to come across - the extent, widened by this window -
                     * and both sides end up valid, exactly as before.  This is
                     * the vetoed-operation case, and the extent is what makes
                     * the reads that follow it on this side correct.
                     *
                     * DIFFERENT USE: the bytes on the other side belong to a
                     * use that is over, and content never legitimately crosses
                     * uses through a scratch buffer - that is what `either`
                     * MEANS.  They are therefore dead by contract, and the only
                     * thing the reader can be owed is that the bytes it names
                     * read as they would have done: copy exactly its window
                     * into its own buffer and change nothing else.  Validity,
                     * written_side, write_scope and the extent all stay with
                     * the other side, so a second read-before-write of another
                     * window copies that window too (cheap), and the reader's
                     * first write makes the buffer its own through
                     * scratch_write_locked.
                     *
                     * An unknown window cannot be narrowed to and is treated as
                     * the same-use case.
                     */
                    if (r.write_scope() != current_scope_id() && nbytes != 0)
                    {
                        CALL_AND_RETHROW(transfer_range_locked(r, s, offset, want - offset, w));
                        return;
                    }
                    const std::size_t ext = scratch_extent(r);
                    // ext == 0 says the registry has recorded nothing for this
                    // use, which a same-use crossing cannot normally reach
                    // (scratch_write_locked sets the extent and the scope
                    // together); the whole buffer is the only safe answer if it
                    // ever does, as it is for an unknown window
                    const std::size_t sext = (ext == 0 ? r.bytes : (nbytes == 0 ? ext : (want > ext ? want : ext)));
                    if (s == side::host && trace_enabled().load(std::memory_order_relaxed))
                    {
                        record_pagein_writer_locked(r);
                    }
                    CALL_AND_RETHROW(transfer_locked(r, s, sext, w));
                    const bool before = has_host_state(r);
                    r.add_valid(mask_of(s));
                    note_state_change(before, has_host_state(r));
                    return;
                }
                if (s == side::host && trace_enabled().load(std::memory_order_relaxed))
                {
                    record_pagein_writer_locked(r);
                }
                /*
                 * TRANSFER GRANULARITY (P4g), coherent records.  Only the live
                 * prefix moves: everything past detail::dirty_extent is dead by
                 * the same prefix rule acquire_write applies when it declines to
                 * page an allocation in before a write at its base.  The window
                 * widens it, so a caller can never be handed less than it asked
                 * for.
                 */
                const std::size_t d = dirty_extent(r);
                CALL_AND_RETHROW(transfer_locked(r, s, (want > d ? want : d), w));
                const bool before = has_host_state(r);
                // the other side was valid by precondition, so both are now
                r.add_valid(mask_of(s));
                note_state_change(before, has_host_state(r));
            }

            /*
             * The write half of the scratch mode, shared by every write
             * acquire.  Returns true when the record is scratch and the
             * caller's validity bookkeeping has been done here.
             *
             * A scratch write never pages anything in, whatever its offset:
             * nothing outside the window it writes is live, which is what being
             * scratch means.  (For a non scratch allocation only a write at
             * offset zero may skip the page-in - the prefix rule - because the
             * bytes around it might still be wanted.)  Validity is otherwise
             * kept exactly as for any other record, so that everything which
             * inspects it still gets a true answer, and the stale side is not
             * poisoned because the two sides of a scratch allocation are
             * independent working copies.
             */
            inline bool scratch_write_locked(const record &r, side s, std::size_t offset, std::size_t nbytes)
            {
                if (r.pref_value() != preference::either)
                {
                    return false;
                }
                // the extent this use has written, which is what a same-use
                // crossing then has to move (see acquire_read_locked)
                note_scratch_write(r, offset, nbytes);
                r.set_written(true);
                r.set_written_side(mask_of(s));
                r.set_write_scope(current_scope_id());
                if (strict_scratch_enabled().load(std::memory_order_relaxed))
                {
                    record_scratch_write_locked(r);
                }
                if (s == side::host)
                {
                    CALL_AND_RETHROW(ensure_mirror_locked(r));
                }
                else
                {
                    stamp_device_write_locked(r);
                }
                r.set_valid(mask_of(s));
                // a record carrying a preference already counts towards the
                // host state, so there is nothing to note
                return true;
            }

            ///////////////////////////////////////////////////////////////////
            //                     the host fast path                        //
            ///////////////////////////////////////////////////////////////////
            /*
             * A node update scoped to the HOST resolves its operands' mirrors
             * without the registry lock and without a map descent.
             *
             * WHY.  In the stages of an adaptive run where no node is on the
             * device, a "heterogeneous" step is an all-host sweep that still
             * pays the registry for every operand of every operation: 2.05
             * million entry point calls in one traced holstein step, 2.6 us
             * apiece, which is 1.7 times the blas time for arithmetic that is
             * the blas arithmetic.  Almost all of that is bookkeeping the
             * record does not need: the allocation is already host valid and
             * host-only, and the call changes nothing about it.
             *
             * WHAT IT SKIPS, AND WHY THAT IS EXACTLY NOTHING.  Take
             * acquire_host_mirror first.  Under the lock it does three things:
             * ensure_mirror_locked, acquire_read_locked(host), and the pointer
             * arithmetic.  ensure_mirror_locked returns immediately when the
             * mirror exists, since a live record's bytes never change (so
             * host_bytes >= bytes always holds once allocated) and a change of
             * pinned_requested that would force a reallocation frees the mirror
             * and bumps the serial on the spot - so a CURRENT cache entry with
             * a non-null host snapshot proves the call is a no-op.
             * acquire_read_locked returns on its very first line when the side
             * asked for is already valid, before the never-written rule, before
             * the scratch rule and before any transfer or crossing count - so
             * `valid & host` proves that call is a no-op too.  That is the whole
             * read condition: nothing about pref, last_written_side or the
             * scratch contract needs testing, because a record whose host side
             * is valid can never reach the code those fields guard.  (A scratch
             * record whose live copy is on the device has valid == dev, so it
             * fails the test and takes the locked path, which is what counts the
             * crossing and what the strict mode asserts on.)
             *
             * acquire_host_mirror_write adds the write half: the read acquire
             * under `rmw || offset != 0`, again a no-op when the host side is
             * valid; then scratch_write_locked or the plain write.  The plain
             * write sets written, sets valid to host-only and re-notes the host
             * state count, so it is a no-op exactly when the record is already
             * written and already host-ONLY (`valid == masks::host`, not merely
             * the bit: with both sides valid the locked path would invalidate
             * the device, which the fast path must never silently skip).  The
             * host state count cannot move either, since has_host_state is
             * host_valid || pref, and host_valid is true on both sides of the
             * assignment.  For a SCRATCH record the locked path additionally
             * stamps last_written_side and last_write_scope, so the fast path
             * demands they already say "written on the host, in this scope" -
             * which also means the strict mode's write-site stack was captured
             * by the first write of this buffer in this scope, so the diagnostic
             * still names a stack from the right scope.
             *
             * WHAT IT DOES NOT SKIP.  Poisoning (a debug mode that memsets the
             * side being invalidated) and the trace (whose counters are plain
             * integers kept under the lock, so a lock-free increment would
             * race) both stand the fast path down, exactly as they do
             * scoped_choose.  A traced run therefore reports the locked path's
             * numbers, and host_fast is zero in it by construction.
             *
             * RACES.  The five record fields read here are atomic and read
             * relaxed; the pointer, offset and range come from a thread local
             * snapshot guarded by serial rather than from the record.  Two
             * workers of an OMP parallel region call these entry points
             * concurrently on DISJOINT allocations, which is race free; two
             * threads touching the SAME allocation from different sides at the
             * same time is an application bug the locked path does not defend
             * against either (it would serialise the two accesses and still
             * leave the result undefined).  A stale read can only be one that
             * has not yet seen another thread's state change, and every state
             * change either clears one of the conditions above (sending the
             * access down the locked path, which is always correct) or bumps
             * the serial (invalidating the entry outright).
             */
            inline bool host_fast_enabled()
            {
                return host_fast_allowed() &&
                       current_side() == preference::host &&
                       !trace_enabled().load(std::memory_order_relaxed) &&
                       !poison_enabled();
            }

            // A host READ of this allocation needs no state change.
            inline bool host_fast_readable(const ptr_cache_entry &e)
            {
                return e.host != nullptr && (e.rec->valid_mask() & masks::host) != 0;
            }

            /*
             * A host WRITE (or read-modify-write) of nbytes at this entry's
             * pointer needs no state change.
             *
             * The window matters as well as the record's state: a write that
             * runs past the live extent the registry has RECORDED (see
             * ptr_cache_entry::extent) has to be taken under the lock, or the
             * extent a later page-in moves would be too small.  nbytes == 0 is
             * an unknown window and is never fast.
             */
            inline bool host_fast_writable(const ptr_cache_entry &e, std::size_t nbytes)
            {
                const record &r = *e.rec;
                if (e.host == nullptr || !r.is_written() || r.valid_mask() != masks::host)
                {
                    return false;
                }
                if (nbytes == 0 || e.offset + nbytes > e.extent)
                {
                    return false;
                }
                if (r.pref_value() == preference::either)
                {
                    return r.written_side() == masks::host && r.write_scope() == current_scope_id();
                }
                return true;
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
                r->set_valid(masks::dev);
                r->set_pref(preference::none);
                r->pref_inherited = false;
                r->bytes_in = 0;
                r->bytes_out = 0;
                // no device write has been stamped on this allocation yet
                r->last_dev_stream = nullptr;
                r->last_dev_epoch = 0;
                r->live.store(true, std::memory_order_relaxed);
                r->set_written_side(0);
                r->set_write_scope(0);
                /*
                 * Nothing has been written here yet.  The birth epoch is what
                 * says whether that can be relied on later: it is zero unless
                 * the registry already holds host state, since only then does
                 * every write to the allocation reach the registry at all.
                 */
                r->set_written(false);
                r->birth_epoch = (detail::host_state_count().load(std::memory_order_relaxed) == 0
                                      ? std::uint64_t(0)
                                      : detail::stamp_epoch().load(std::memory_order_relaxed));
                // nothing is live in it yet; epoch 0 never matches, so
                // detail::dirty_extent answers the whole allocation until a
                // write records an extent (see record::dirty_hi)
                r->dirty_hi = 0;
                r->dirty_epoch = 0;
                r->hi = 0;
                r->hi_scope = 0;
                // a fresh identity, so nothing that cached this record while it
                // described its previous allocation can mistake it for current
                r->serial.store(detail::next_serial(), std::memory_order_relaxed);
                map[dev] = r;
                if (detail::trace_enabled().load(std::memory_order_relaxed))
                {
                    ++detail::trace_activity().adds;
                    // DIAGNOSTIC (P4f3).  Where this buffer came from, so that a
                    // later epoch-refused page-in of it can name its allocator.
                    detail::alloc_site &a = detail::alloc_sites()[dev];
                    a.nframes = detail::capture_stack(a.frames);
                    a.serial = r->serial.load(std::memory_order_relaxed);
                }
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
                if (detail::trace_enabled().load(std::memory_order_relaxed))
                {
                    ++detail::trace_activity().removes;
                }
            }

            /*
             * Make ptr's allocation readable on side s.
             *
             * nbytes describes the caller's window.  The transfer moves the
             * allocation's LIVE PREFIX, widened to include that window; zero
             * says the caller does not know it, which only makes the transfer
             * more conservative.  On return both sides are valid (a cross-side
             * read of a scratch buffer belonging to an EARLIER use is the one
             * exception - see detail::acquire_read_locked).
             */
            static void acquire_read(const void *ptr, std::size_t nbytes, side s)
            {
                if (s == side::device && detail::host_state_count().load(std::memory_order_relaxed) == 0)
                {
                    return;
                }
                detail::trace_phase tp(detail::phase::registry);
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr)
                {
                    return;
                }
                if (detail::trace_enabled().load(std::memory_order_relaxed))
                {
                    ++detail::trace_activity().acquire_read;
                }
                CALL_AND_RETHROW(detail::acquire_read_locked(*r, s, offset, nbytes));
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
                detail::trace_phase tp(detail::phase::registry);
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr)
                {
                    return;
                }

                if (detail::trace_enabled().load(std::memory_order_relaxed))
                {
                    ++detail::trace_activity().acquire_write;
                    if (detail::offside_write(s))
                    {
                        detail::trace_offside_locked(*r);
                    }
                }

                bool handled = false;
                CALL_AND_RETHROW(handled = detail::scratch_write_locked(*r, s, offset, nbytes));
                if (handled)
                {
                    return;
                }

                if (offset != 0)
                {
                    // not a prefix of the allocation, so bytes the caller is not
                    // writing sit on either side of the window
                    CALL_AND_RETHROW(detail::acquire_read_locked(*r, s, offset, nbytes));
                }
                // the page-in above (or the prefix rule) has made the whole of
                // the live extent valid on this side, so the write extends it
                detail::note_coherent_write(*r, offset, nbytes);
                r->set_written(true);

                const bool before = detail::has_host_state(*r);
                r->set_valid(mask_of(s));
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
                if (s == side::device && detail::host_state_count().load(std::memory_order_relaxed) == 0)
                {
                    return;
                }
                detail::trace_phase tp(detail::phase::registry);
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr)
                {
                    return;
                }
                if (detail::trace_enabled().load(std::memory_order_relaxed))
                {
                    ++detail::trace_activity().acquire_rmw;
                    if (detail::offside_write(s))
                    {
                        detail::trace_offside_locked(*r);
                    }
                }
                CALL_AND_RETHROW(detail::acquire_read_locked(*r, s, offset, nbytes));
                bool handled = false;
                CALL_AND_RETHROW(handled = detail::scratch_write_locked(*r, s, offset, nbytes));
                if (handled)
                {
                    return;
                }
                detail::note_coherent_write(*r, offset, nbytes, false);
                r->set_written(true);
                const bool before = detail::has_host_state(*r);
                r->set_valid(mask_of(s));
                if (s == side::device)
                {
                    detail::stamp_device_write_locked(*r);
                }
                detail::note_state_change(before, detail::has_host_state(*r));
                detail::poison_locked(*r, (s == side::host ? side::device : side::host));
            }

            /*
             * A device write that has already happened, inside a HOST scoped
             * node update, is copied to the host mirror and recorded as if
             * the host had made it.
             *
             * This exists for the one writer the placement cannot move: the
             * curand fill of random_engine<cuda_backend>.  It has to run on
             * the device whatever the node's side, so that a placed run
             * consumes exactly the pure device random stream (which is what
             * makes an adaptive placed run comparable to a pure cuda one at
             * 1e-10 rather than only in its physics).  Left at that, the fill
             * is an off-side write into a buffer the rest of the update reads
             * on the host, and the first host read pages the WHOLE allocation
             * in - the subspace expansion's random vector is a tree wide
             * buffer, so that was 64 MB per 4 kB of random numbers, some 900
             * times per holstein step: 93 % of every byte an all-host adaptive
             * step moved.  Copying just the window the fill wrote, once, from
             * the writer, makes the buffer host valid at the cost of the bytes
             * actually generated.
             *
             * The device copy is left valid too: the two are identical, and a
             * later device use of the same buffer then costs nothing.  For a
             * scratch record the live side becomes the host, so the read that
             * follows inside the same scope is not a crossing.  A write that
             * is neither scratch nor a prefix of its allocation has, by the
             * prefix rule in acquire_write, already made the device side
             * wholly valid; the host side is then completed with a whole
             * allocation transfer, the only way to know it is complete.
             *
             * Outside a host scope, and in a run with no host state at all,
             * this is a no-op: the device write stands as it is.  The caller
             * must have synchronised the stream the write ran on (the
             * generators do).
             */
            static void publish_device_write(const void *ptr, std::size_t nbytes)
            {
                if (ptr == nullptr || nbytes == 0 || detail::current_side() != preference::host ||
                    detail::host_state_count().load(std::memory_order_relaxed) == 0)
                {
                    return;
                }
                detail::trace_phase tp(detail::phase::registry);
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr)
                {
                    return;
                }
                ASSERT(offset + nbytes <= r->bytes, "Failed to publish a device write to the host mirror.  The window runs past the end of the allocation.");
                CALL_AND_RETHROW(detail::ensure_mirror_locked(*r));
                if (detail::trace_enabled().load(std::memory_order_relaxed))
                {
                    ++detail::trace_activity().published_writes;
                    detail::trace_activity().published_bytes += nbytes;
                }

                const bool before = detail::has_host_state(*r);
                if (r->pref_value() == preference::either || offset == 0)
                {
                    detail::trace_phase tpt(detail::phase::transfer);
                    cudaStream_t stream = detail::current_stream();
                    CALL_AND_RETHROW(detail::order_device_to_host_locked(*r, stream));
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(static_cast<char *>(r->host) + offset, static_cast<const char *>(r->dev) + offset, nbytes, cudaMemcpyDeviceToHost, stream)), "Failed to publish a device write to its host mirror.");
                    CALL_AND_HANDLE(cuda_safe_call(cudaStreamSynchronize(stream)), "Failed to synchronise the stream following the publication of a device write.");
                    detail::stat_d2h().fetch_add(nbytes, std::memory_order_relaxed);
                    detail::stat_syncs().fetch_add(1, std::memory_order_relaxed);
                    r->bytes_out += nbytes;
                }
                else
                {
                    /*
                     * A non-prefix coherent write: acquire_write has already
                     * paged the live extent in on the DEVICE and extended it to
                     * cover this window, so completing the host side means
                     * moving that extent - nothing beyond it is live.
                     */
                    const std::size_t d = detail::dirty_extent(*r);
                    const detail::request_window w{offset, nbytes};
                    CALL_AND_RETHROW(detail::transfer_locked(*r, side::host, (offset + nbytes > d ? offset + nbytes : d), w));
                }
                if (r->pref_value() == preference::either)
                {
                    // the live copy of a scratch buffer is now the host's
                    detail::note_scratch_write(*r, offset, nbytes);
                    r->set_written_side(masks::host);
                    r->set_write_scope(detail::current_scope_id());
                    if (detail::strict_scratch_enabled().load(std::memory_order_relaxed))
                    {
                        detail::record_scratch_write_locked(*r);
                    }
                }
                else
                {
                    /*
                     * The prefix rule applies here in its strongest form: at
                     * offset zero the branch above copied exactly [0, nbytes)
                     * and declared BOTH sides valid, so [0, nbytes) is all the
                     * host mirror actually holds.
                     */
                    detail::note_coherent_write(*r, offset, nbytes);
                }
                r->set_written(true);
                r->set_valid(masks::host | masks::dev);
                detail::note_state_change(before, detail::has_host_state(*r));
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
                if (detail::trace_enabled().load(std::memory_order_relaxed) && detail::offside_write(s))
                {
                    detail::trace_offside_locked(*r);
                }
                bool handled = false;
                // no window: the caller has not said how much it wrote, so the
                // extent has to be assumed to be the whole allocation
                CALL_AND_RETHROW(handled = detail::scratch_write_locked(*r, s, offset, 0));
                if (handled)
                {
                    return;
                }
                detail::note_coherent_write(*r, offset, 0);
                r->set_written(true);
                const bool before = detail::has_host_state(*r);
                r->set_valid(mask_of(s));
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
                const preference amb = detail::current_side();
                if (amb != preference::none)
                {
                    return (amb == preference::host ? side::host : side::device);
                }
                const void *operands[] = {out, static_cast<const void *>(ins)...};
                return choose_impl(operands, sizeof...(Ptrs) + 1, nullptr);
            }

            /*
             * choose() for a set of operands that is only known at run time -
             * the leaves of an expression tree, say.  operands[0] is the
             * output, exactly as in choose(); the rule applied is identical.
             */
            /*
             * The registry-free answer for an operation inside a node update,
             * when there is one.  Returns false when the caller must fall back
             * to choose_n.
             *
             * A node update runs entirely on one side, so inside a scope the
             * side is already decided and the only thing choose_n's locked
             * operand scan still establishes is whether every operand belongs
             * to a registered allocation - the veto the dispatch layer applies
             * before running on the host, since an unregistered operand has no
             * mirror.  A DEVICE scope does not need that at all (the device
             * path takes raw pointers whatever they are), and a HOST scope can
             * often settle it from the thread local memo without a lock.
             *
             * Deliberately not taken while the diagnostic trace is on: the
             * trace counters are plain integers kept under the registry lock,
             * and a lock-free increment of them would race.  A traced run
             * therefore reports the locked path's numbers, as it did before.
             */
            static bool scoped_choose(const void *const *operands, std::size_t n, side &answer)
            {
                const preference amb = detail::current_side();
                if (n == 0 || amb == preference::none ||
                    detail::trace_enabled().load(std::memory_order_relaxed))
                {
                    return false;
                }
                if (amb == preference::device)
                {
                    answer = side::device;
                    detail::stat_scoped_fast().fetch_add(1, std::memory_order_relaxed);
                    return true;
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    if (!detail::memo_probe(operands[i]))
                    {
                        return false;
                    }
                }
                answer = side::host;
                detail::stat_scoped_fast().fetch_add(1, std::memory_order_relaxed);
                return true;
            }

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
                if (r->pref_value() != p)
                {
                    // the extents are read differently for a scratch record
                    // than for a coherent one (detail::known_extent), so a
                    // record that changes mode starts them again rather than
                    // carrying a mark the new mode would misread
                    r->dirty_hi = 0;
                    r->dirty_epoch = 0;
                    r->hi = 0;
                    r->hi_scope = 0;
                }
                r->set_pref(p);
                r->pref_inherited = false;
                detail::note_state_change(before, detail::has_host_state(*r));
            }

            /*
             * Declare ptr's allocation SCRATCH: dead between uses, so that the
             * registry may keep a working copy on each side and never move one
             * to the other.  See preference::either.
             *
             * Deliberately conditional on the registry already holding host
             * state.  A pure device run - gpu_threshold == 0, the default -
             * never sets a preference on anything, so host_state_count() stays
             * zero, this returns after one relaxed atomic load, and the
             * registry is never touched at all: the tagging cannot perturb the
             * bit-identical device only path even though the call sites are in
             * code that path runs.  A heterogeneous sweep applies its node
             * placement at the start of every step, so by the time a working
             * buffer is resized inside the step the count is nonzero and the
             * tag takes.
             *
             * Idempotent, and re-applied at each use, so a buffer that was
             * reallocated (and whose preference was therefore carried over by
             * tensor::reallocate, or lost) ends up scratch either way.
             */
            static void mark_scratch(const void *ptr)
            {
                if (ptr == nullptr || detail::host_state_count().load(std::memory_order_relaxed) == 0)
                {
                    return;
                }
                if (detail::trace_enabled().load(std::memory_order_relaxed))
                {
                    ++detail::trace_activity().scratch_tags;
                }

                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr || r->pref_value() == preference::either)
                {
                    return;
                }
                const bool before = detail::has_host_state(*r);
                r->set_pref(preference::either);
                // scratch is a property of the buffer, not of the data flowing
                // through it, so it is never overwritten by inheritance
                r->pref_inherited = false;
                r->set_written_side(0);
                r->set_write_scope(0);
                // no use of it AS SCRATCH has written anything yet
                r->hi = 0;
                r->hi_scope = 0;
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
                if (src == nullptr || src->pref_value() == preference::none)
                {
                    return;
                }
                const preference p = src->pref_value();
                record *dest = detail::lookup_locked(to, offset);
                if (dest == nullptr)
                {
                    return;
                }
                const bool before = detail::has_host_state(*dest);
                if (dest->pref_value() != p)
                {
                    // see set_preference
                    dest->dirty_hi = 0;
                    dest->dirty_epoch = 0;
                    dest->hi = 0;
                    dest->hi_scope = 0;
                }
                dest->set_pref(p);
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
                return (r == nullptr ? preference::none : r->pref_value());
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
             *
             * nbytes is the caller's window.  A page-in moves the allocation's
             * live prefix widened to include it; leaving it zero is safe (the
             * live prefix is never narrower than what the caller may read) and
             * costs only a transfer that is not counted into the trace's
             * requested-against-transferred ratio.
             */
            static void *acquire_host_mirror(const void *ptr, std::size_t *avail_bytes = nullptr, const record **rec = nullptr, std::uint64_t *rec_serial = nullptr, std::size_t nbytes = 0)
            {
                // see detail::host_fast_enabled
                if (detail::host_fast_enabled())
                {
                    const detail::ptr_cache_entry *e = detail::ptr_cache_probe(ptr);
                    if (e != nullptr && detail::host_fast_readable(*e))
                    {
                        if (avail_bytes != nullptr)
                        {
                            *avail_bytes = e->bytes - e->offset;
                        }
                        if (rec != nullptr)
                        {
                            *rec = e->rec;
                        }
                        if (rec_serial != nullptr)
                        {
                            *rec_serial = e->serial;
                        }
                        detail::stat_host_fast().fetch_add(1, std::memory_order_relaxed);
                        return static_cast<void *>(e->host + e->offset);
                    }
                }
                detail::trace_phase tp(detail::phase::registry);
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr)
                {
                    return nullptr;
                }
                if (detail::trace_enabled().load(std::memory_order_relaxed))
                {
                    ++detail::trace_activity().host_mirror_read;
                }
                // the mirror IS the buffer the caller is about to address, so it
                // has to exist even on the paths (scratch, never written) that
                // acquire the host side without paging anything in
                CALL_AND_RETHROW(detail::ensure_mirror_locked(*r));
                CALL_AND_RETHROW(detail::acquire_read_locked(*r, side::host, offset, nbytes));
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
                    *rec_serial = r->serial.load(std::memory_order_relaxed);
                }
                // refill the exact pointer memo with the POST-acquire snapshot,
                // so that the next identical call takes the fast path
                detail::ptr_cache_store(ptr, r, offset);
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
                // see detail::host_fast_enabled
                if (detail::host_fast_enabled())
                {
                    const detail::ptr_cache_entry *e = detail::ptr_cache_probe(ptr);
                    if (e != nullptr && detail::host_fast_writable(*e, nbytes))
                    {
                        if (avail_bytes != nullptr)
                        {
                            *avail_bytes = e->bytes - e->offset;
                        }
                        detail::stat_host_fast().fetch_add(1, std::memory_order_relaxed);
                        return static_cast<void *>(e->host + e->offset);
                    }
                }
                detail::trace_phase tp(detail::phase::registry);
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr)
                {
                    return nullptr;
                }
                if (detail::trace_enabled().load(std::memory_order_relaxed))
                {
                    ++detail::trace_activity().host_mirror_write;
                }
                CALL_AND_RETHROW(detail::ensure_mirror_locked(*r));
                if (rmw || offset != 0)
                {
                    CALL_AND_RETHROW(detail::acquire_read_locked(*r, side::host, offset, nbytes));
                }
                bool handled = false;
                CALL_AND_RETHROW(handled = detail::scratch_write_locked(*r, side::host, offset, nbytes));
                if (!handled)
                {
                    // rmw declares the window read as well as written, which
                    // says nothing about the bytes past it, so it may only
                    // extend the dirty extent
                    detail::note_coherent_write(*r, offset, nbytes, !rmw);
                    r->set_written(true);
                    const bool before = detail::has_host_state(*r);
                    r->set_valid(masks::host);
                    detail::note_state_change(before, detail::has_host_state(*r));
                    detail::poison_locked(*r, side::device);
                }
                if (avail_bytes != nullptr)
                {
                    *avail_bytes = r->bytes - offset;
                }
                detail::ptr_cache_store(ptr, r, offset);
                return static_cast<void *>(static_cast<char *>(r->host) + offset);
            }

            /*
             * Resolve a whole operation's host operands under ONE registry
             * lock: nreads read-only pointers and one output.
             *
             * The elementwise expression tree evaluators were paying a lock per
             * leaf plus one for the output plus one for choose(), for
             * evaluations of a few dozen elements - roughly six lock
             * acquisitions and 0.84 us for a 40 element expression, which at
             * chi = 4 is the whole cost of the phase.  Resolving them together
             * costs one.
             *
             * Returns false, having changed nothing, if any pointer belongs to
             * no registered allocation; the caller then runs on the device, as
             * it would have done had choose() vetoed the host.  Reads are
             * resolved before the write, which is the ordering the dispatch
             * layer requires when a leaf shares the output's allocation (see
             * host_dispatch.cuh).
             */
            static constexpr std::size_t host_batch_max = 16;

            static bool acquire_host_batch(const void *const *reads, std::size_t nreads, void **read_mirrors,
                                           const void *write, std::size_t write_bytes, bool write_rmw, void **write_mirror)
            {
                if (nreads > host_batch_max)
                {
                    return false;
                }
                /*
                 * The whole operand list, lock free.  See detail::host_fast_enabled.
                 * Nothing here changes any record's state, so the ordering the
                 * locked path needs (reads before the write, since a pure write
                 * at offset zero would otherwise declare the host side valid
                 * without filling it) does not apply.
                 */
                if (detail::host_fast_enabled())
                {
                    const detail::ptr_cache_entry *we = detail::ptr_cache_probe(write);
                    if (we != nullptr && detail::host_fast_writable(*we, write_bytes))
                    {
                        const detail::ptr_cache_entry *re[host_batch_max];
                        bool all = true;
                        for (std::size_t i = 0; i < nreads; ++i)
                        {
                            re[i] = detail::ptr_cache_probe(reads[i]);
                            if (re[i] == nullptr || !detail::host_fast_readable(*re[i]))
                            {
                                all = false;
                                break;
                            }
                        }
                        if (all)
                        {
                            for (std::size_t i = 0; i < nreads; ++i)
                            {
                                read_mirrors[i] = static_cast<void *>(re[i]->host + re[i]->offset);
                            }
                            *write_mirror = static_cast<void *>(we->host + we->offset);
                            detail::stat_host_fast().fetch_add(1, std::memory_order_relaxed);
                            return true;
                        }
                    }
                }
                detail::trace_phase tp(detail::phase::registry);
                std::lock_guard<std::mutex> lock(detail::registry_mutex());

                record *rrec[host_batch_max];
                std::size_t roff[host_batch_max];
                std::size_t woff = 0;
                record *wrec = detail::lookup_locked(write, woff);
                if (wrec == nullptr)
                {
                    return false;
                }
                for (std::size_t i = 0; i < nreads; ++i)
                {
                    rrec[i] = detail::lookup_locked(reads[i], roff[i]);
                    if (rrec[i] == nullptr)
                    {
                        return false;
                    }
                }

                const bool tracing = detail::trace_enabled().load(std::memory_order_relaxed);
                if (tracing)
                {
                    detail::trace_activity().host_mirror_read += nreads;
                    ++detail::trace_activity().host_mirror_write;
                }

                for (std::size_t i = 0; i < nreads; ++i)
                {
                    // the evaluators do not carry a per leaf extent, so each
                    // leaf is paged in over its whole live prefix
                    CALL_AND_RETHROW(detail::ensure_mirror_locked(*rrec[i]));
                    CALL_AND_RETHROW(detail::acquire_read_locked(*rrec[i], side::host, roff[i], 0));
                    read_mirrors[i] = static_cast<void *>(static_cast<char *>(rrec[i]->host) + roff[i]);
                    detail::ptr_cache_store(reads[i], rrec[i], roff[i]);
                }

                CALL_AND_RETHROW(detail::ensure_mirror_locked(*wrec));
                if (write_rmw || woff != 0)
                {
                    CALL_AND_RETHROW(detail::acquire_read_locked(*wrec, side::host, woff, write_bytes));
                }
                bool handled = false;
                CALL_AND_RETHROW(handled = detail::scratch_write_locked(*wrec, side::host, woff, write_bytes));
                if (!handled)
                {
                    detail::note_coherent_write(*wrec, woff, write_bytes, !write_rmw);
                    wrec->set_written(true);
                    const bool before = detail::has_host_state(*wrec);
                    wrec->set_valid(masks::host);
                    detail::note_state_change(before, detail::has_host_state(*wrec));
                    detail::poison_locked(*wrec, side::device);
                }
                *write_mirror = static_cast<void *>(static_cast<char *>(wrec->host) + woff);
                detail::ptr_cache_store(write, wrec, woff);
                return true;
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
                    r->set_valid(masks::dev);
                    detail::note_state_change(before, detail::has_host_state(*r));
                    // the mirror has gone, so nothing may keep pointing into it
                    r->serial.store(detail::next_serial(), std::memory_order_relaxed);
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
                s.scratch_crossings = detail::stat_scratch_crossings().load(std::memory_order_relaxed);
                s.scoped_fast = detail::stat_scoped_fast().load(std::memory_order_relaxed);
                s.host_fast = detail::stat_host_fast().load(std::memory_order_relaxed);
                return s;
            }

            static void reset_stats()
            {
                detail::stat_h2d().store(0, std::memory_order_relaxed);
                detail::stat_d2h().store(0, std::memory_order_relaxed);
                detail::stat_syncs().store(0, std::memory_order_relaxed);
                detail::stat_scratch_crossings().store(0, std::memory_order_relaxed);
                detail::stat_scoped_fast().store(0, std::memory_order_relaxed);
                detail::stat_host_fast().store(0, std::memory_order_relaxed);
            }

            static void set_poison(bool enable) { detail::poison_enabled() = enable; }
            static bool poison() { return detail::poison_enabled(); }

            ///////////////////////////////////////////////////////////////////
            //                       diagnostic trace                        //
            ///////////////////////////////////////////////////////////////////
            // See detail::trace_enabled.  Off by default, on for a process with
            // PYTTN_RESIDENCY_TRACE=1, and switchable at run time so that a
            // caller can trace one step of a sweep rather than a whole run.
            static void install_fatal_handler() { detail::install_fatal_handler(); }

            static void set_trace(bool enable) { detail::trace_enabled().store(enable, std::memory_order_relaxed); }
            static bool trace() { return detail::trace_enabled().load(std::memory_order_relaxed); }

            // Print the per call site transfer histogram, the choose() reason
            // counts and the registry activity counters to stderr.
            static void trace_dump(int top = 25, int frames = 12)
            {
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                detail::trace_dump_locked(top, frames);
            }

            // Tell the trace that one timed step has completed, so that counts
            // in the dump can be reported per step.  A no-op when the trace is
            // off; the caller need not hold anything.
            static void trace_mark_step()
            {
                if (!detail::trace_enabled().load(std::memory_order_relaxed))
                {
                    return;
                }
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                ++detail::trace_steps();
            }

            static void trace_reset()
            {
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                detail::trace_sites().clear();
                detail::offside_sites().clear();
                detail::device_write_sites().clear();
                detail::pagein_writer_sites().clear();
                detail::alloc_sites().clear();
                detail::alloc_refusal_sites().clear();
                detail::epoch_bump_sites().clear();
                detail::epoch_bump_total() = 0;
                detail::trace_steps() = 0;
                detail::trace_choose() = detail::choose_counters{};
                detail::trace_activity() = detail::activity_counters{};
                for (int i = 0; i < static_cast<int>(detail::phase::count_); ++i)
                {
                    detail::phase_ns()[i] = 0;
                    detail::phase_calls()[i] = 0;
                }
            }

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
                /*
                 * Inside a node update the answer is the node's side, full
                 * stop.  No operand voting, no inherited preferences, no size
                 * rules: the update was assessed once, and every operation in
                 * it - including the ones whose only operand is a scratch
                 * buffer, which is what the operand rules cannot place - belongs
                 * on that side.
                 *
                 * The operand scan below still has to run when the caller asked
                 * for all_registered, since the dispatch layer vetoes a host
                 * answer for an operation with an operand that has no mirror.
                 */
                const preference amb = detail::current_side();
                if (amb != preference::none && all_registered == nullptr)
                {
                    return (amb == preference::host ? side::host : side::device);
                }

                detail::trace_phase tp(detail::phase::choose);
                std::lock_guard<std::mutex> lock(detail::registry_mutex());

                std::size_t offset = 0;
                preference out_pref = preference::none;

                // 2. an input's preference, the largest allocation deciding
                preference best = preference::none;
                std::size_t best_bytes = 0;
                std::size_t dev_bytes = 0;
                std::size_t host_bytes = 0;
                const bool tracing = detail::trace_enabled().load(std::memory_order_relaxed);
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
                    /*
                     * A SCRATCH operand says nothing about placement: it has a
                     * usable copy on both sides, so it neither expresses a
                     * preference of its own nor votes with its bytes.  Leaving
                     * it out here is the whole point of the mode - the tree wide
                     * working buffers are the largest allocations in the run, so
                     * with them counted every rule below answers about them
                     * rather than about the state the operation is really on.
                     */
                    if (r->pref_value() == preference::either)
                    {
                        // a scratch record has a usable copy on both sides and
                        // says nothing about where anything should run
                        continue;
                    }
                    if (i == 0)
                    {
                        out_pref = r->pref_value();
                        if (out_pref != preference::none && all_registered == nullptr && !tracing)
                        {
                            // nobody is asking about the operands, so the
                            // output's preference settles it here
                            return (out_pref == preference::host ? side::host : side::device);
                        }
                    }
                    else if (r->pref_value() != preference::none)
                    {
                        if (r->bytes > best_bytes)
                        {
                            best = r->pref_value();
                            best_bytes = r->bytes;
                        }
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
                if (tracing && !all)
                {
                    ++detail::trace_choose().unregistered_operand;
                }
                if (amb != preference::none)
                {
                    const side ans = (amb == preference::host ? side::host : side::device);
                    if (tracing)
                    {
                        ++detail::trace_choose().by_current_side[ans == side::host ? 1 : 0];
                    }
                    return ans;
                }

                // 1. the output's own preference
                if (out_pref != preference::none)
                {
                    const side ans = (out_pref == preference::host ? side::host : side::device);
                    if (tracing)
                    {
                        ++detail::trace_choose().by_reason[static_cast<int>(detail::choose_reason::out_pref)][ans == side::host ? 1 : 0];
                    }
                    return ans;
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
                        if (o != nullptr && o->pref_value() != preference::either && (o->pref_value() == preference::none || o->pref_inherited) && o->pref_value() != best)
                        {
                            const bool before = detail::has_host_state(*o);
                            o->set_pref(best);
                            o->pref_inherited = true;
                            detail::note_state_change(before, detail::has_host_state(*o));
                        }
                    }
                    const side ans = (best == preference::host ? side::host : side::device);
                    if (tracing)
                    {
                        ++detail::trace_choose().by_reason[static_cast<int>(detail::choose_reason::in_pref)][ans == side::host ? 1 : 0];
                    }
                    return ans;
                }

                // 3. wherever the most operand bytes already are, 4. failing that the device
                const side ans = (host_bytes > dev_bytes ? side::host : side::device);
                if (tracing)
                {
                    const int r = static_cast<int>(host_bytes == 0 && dev_bytes == 0 ? detail::choose_reason::fallback_device : detail::choose_reason::validity);
                    ++detail::trace_choose().by_reason[r][ans == side::host ? 1 : 0];
                }
                return ans;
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
            static inline void mark_scratch(const void *ptr) { CALL_AND_RETHROW(registry::mark_scratch(ptr)); }
            static inline scope_state current_scope() { return scope_state{detail::current_side(), detail::current_scope_id()}; }
            static inline void set_current_scope(scope_state st)
            {
                detail::current_side() = st.side;
                detail::current_scope_id() = st.id;
            }
            static inline std::uint64_t new_scope_id() { return detail::next_scope_id(); }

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
                if (r->pref_value() == preference::host)
                {
                    return side::host;
                }
                if (r->pref_value() == preference::device)
                {
                    return side::device;
                }
                // preference::either is not a side: a scratch allocation has a
                // usable copy on both, so it follows the validity rule below
                // like an allocation with no preference at all
                return ((r->host_valid() && !r->device_valid()) ? side::host : side::device);
            }

            static inline transfer_stats stats() { return registry::stats(); }
            static inline void reset_stats() { registry::reset_stats(); }
        };

    } // namespace residency
} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_CUDA_RESIDENCY_CUH_//
