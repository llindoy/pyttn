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

// backtrace()/dladdr(), for the diagnostic transfer trace
#include <dlfcn.h>
#include <execinfo.h>

namespace linalg
{
    //per allocation host/device residency tracking for cuda backend.
    namespace residency
    {

        //the state of a single device allocaiton
        struct record
        {
            void *dev;                      //device pointer
            std::size_t bytes;

            mutable void *host;             //host mirror
            mutable std::size_t host_bytes;
            mutable bool host_pinned;
            mutable bool pinned_requested;  //whether the mirror should be page locked

            mutable std::atomic<std::uint8_t> valid;
            mutable std::atomic<preference> pref;

            //whether pref was inherited from inputs
            mutable bool pref_inherited;

            mutable std::atomic<std::uint64_t> serial;
            mutable std::atomic<bool> live;

            //flagging which side of the scratch was last written
            mutable std::atomic<std::uint8_t> last_written_side;

            // the identity of the update that made the scratch write
            mutable std::atomic<std::uint64_t> last_write_scope;

            // number of bytes transferred for this record
            mutable std::uint64_t bytes_in;
            mutable std::uint64_t bytes_out;

            //last used stream for device side write
            mutable void *last_dev_stream;
            mutable std::uint64_t last_dev_epoch;

            //whether any writes have hit this allocation since it was created (used for diagnostics)
            mutable std::atomic<bool> written;
            mutable std::uint64_t birth_epoch;

            //flags for marking the size of writes of the buffer 
            //avoids full buffer transfers on small writes.
            mutable std::size_t dirty_hi;
            mutable std::uint64_t dirty_epoch;

            //same buf for either
            mutable std::size_t hi;
            mutable std::uint64_t hi_scope;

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

            bool current(std::uint64_t s) const{return live.load(std::memory_order_relaxed) && serial.load(std::memory_order_relaxed) == s;}
        };

        namespace detail
        {
            //number of host valid/preferred terms
            inline std::atomic<std::size_t> &host_state_count()
            {
                static std::atomic<std::size_t> count(0);
                return count;
            }

            inline std::uint64_t next_serial()
            {
                static std::atomic<std::uint64_t> counter(1);
                return counter.fetch_add(1, std::memory_order_relaxed);
            }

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

            // The identity of the node update in 
            inline std::uint64_t &current_scope_id();


            //the number of bytes that have to be moved
            inline std::size_t dirty_extent(const record &r)
            {
                //either return the number of written bytes or the full buffer depending on the dirty flags
                return (r.dirty_epoch != 0 && r.dirty_epoch == stamp_epoch().load(std::memory_order_relaxed)
                            ? r.dirty_hi
                            : r.bytes);
            }

            //record a write into a register 
            inline void record_coherent_write(const record &r, std::size_t offset, std::size_t nbytes, bool prefix = true)
            {
                const std::size_t requested_size = (offset + nbytes > r.bytes ? r.bytes : offset + nbytes);
                if (nbytes == 0){r.dirty_hi = r.bytes;}
                else if (offset == 0 && prefix){r.dirty_hi = requested_size;}
                else
                {
                    const std::size_t d = dirty_extent(r);
                    r.dirty_hi = (requested_size > d ? requested_size : d);
                }
                r.dirty_epoch = stamp_epoch().load(std::memory_order_relaxed);
            }

            //how much scratch has been written by the current scope
            inline std::size_t scratch_extent(const record &r){return (r.hi_scope == current_scope_id() ? r.hi : 0);}

            //record a write into the scratch record
            inline void record_scratch_write(const record &r, std::size_t offset, std::size_t nbytes)
            {
                const std::size_t requested_size = (offset + nbytes > r.bytes ? r.bytes : offset + nbytes);
                if (nbytes == 0){r.hi = r.bytes;}
                else if (r.hi_scope != current_scope_id() || offset == 0){r.hi = requested_size;}
                else{r.hi = (requested_size > r.hi ? requested_size : r.hi);}
                r.hi_scope = current_scope_id();
            }

            //extent of record on host side
            inline std::size_t known_extent(const record &r){return (r.pref_value() == preference::either ? scratch_extent(r) : dirty_extent(r));}

            //record storage into a deque of records.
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
                static std::map<void *, record *> r;
                return r;
            }

            //access statistics
            inline std::atomic<std::uint64_t> &stat_host_to_device()
            {
                static std::atomic<std::uint64_t> v(0);
                return v;
            }
            inline std::atomic<std::uint64_t> &stat_device_to_host()
            {
                static std::atomic<std::uint64_t> v(0);
                return v;
            }
            inline std::atomic<std::uint64_t> &stat_syncs()
            {
                static std::atomic<std::uint64_t> v(0);
                return v;
            }

            // How many times the scratch buffer crosses host <-> device
            inline std::atomic<std::uint64_t> &stat_scratch_crossings()
            {
                static std::atomic<std::uint64_t> v(0);
                return v;
            }

            // number of decisions that don't require locking the registry
            inline std::atomic<std::uint64_t> &stat_scoped_fast()
            {
                static std::atomic<std::uint64_t> v(0);
                return v;
            }

            // Host mirror accesses avoiding registry lock
            inline std::atomic<std::uint64_t> &stat_host_fast()
            {
                static std::atomic<std::uint64_t> v(0);
                return v;
            }

            //diagnostics
            inline std::atomic<bool> &trace_enabled()
            {
                static std::atomic<bool> enabled([]() -> bool
                                                 {
                    const char *e = std::getenv("PYTTN_RESIDENCY_TRACE");
                    return (e != nullptr && e[0] == '1'); }());
                return enabled;
            }

            static constexpr int trace_nframes = 24;
            static constexpr int trace_nskip = 1;

            struct trace_site
            {
                void *frames[trace_nframes];
                int nframes;
                std::uint64_t count_host_to_device;
                std::uint64_t count_device_to_host;
                std::uint64_t bytes_host_to_device;
                std::uint64_t bytes_device_to_host;
                std::size_t min_alloc;
                std::size_t max_alloc;
                std::uint64_t bytes_requested;
                std::uint64_t bytes_transferred_known;
                std::uint64_t count_known;
            };

            inline std::map<std::uint64_t, trace_site> &trace_sites()
            {
                static std::map<std::uint64_t, trace_site> s;
                return s;
            }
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
            struct device_writer
            {
                void *frames[trace_nframes];
                int nframes;
                preference side;
                std::uint64_t scope;
                std::uint64_t serial;
            };

            inline std::map<const void *, device_writer> &device_write_sites()
            {
                static std::map<const void *, device_writer> s;
                return s;
            }
            //where each allocation was made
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
            
            struct alloc_refusal_site
            {
                void *frames[trace_nframes];
                int nframes;
                std::uint64_t count;
                std::uint64_t bytes;
                std::size_t min_alloc;
                std::size_t max_alloc;
                std::uint64_t n_birth_zero;
                std::uint64_t n_epoch_stale;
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

            //record how often host_state_count() falls to zero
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

            inline std::uint64_t &trace_steps()
            {
                static std::uint64_t n = 0;
                return n;
            }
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
            struct request_window
            {
                std::size_t offset;
                std::size_t nbytes;
            };

            // Which rule of choose_impl was used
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
                std::uint64_t by_reason[static_cast<int>(choose_reason::count_)][2];
                std::uint64_t by_current_side[2];
                std::uint64_t unregistered_term;
            };

            inline choose_counters &trace_choose()
            {
                static choose_counters c{};
                return c;
            }

            // Registry activity
            struct activity_counters
            {
                std::uint64_t adds;
                std::uint64_t removes;
                std::uint64_t acquire_read;
                std::uint64_t acquire_write;
                std::uint64_t aquire_readevice_write;
                std::uint64_t host_mirror_read;
                std::uint64_t host_mirror_write;
                std::uint64_t lookup_cache_hits;
                std::uint64_t lookup_map_descents;
                std::uint64_t mirror_allocs;
                std::uint64_t mirror_alloc_bytes;
                std::uint64_t mirror_frees;
                std::uint64_t host_expr_elements;
                std::uint64_t scratch_crossings;
                std::uint64_t scratch_cross_same_use;
                std::uint64_t scratch_cross_diff_use;
                std::uint64_t scratch_cross_unscoped;
                std::uint64_t scratch_tags;
                std::uint64_t unwritten_skips;
                std::uint64_t published_writes;
                std::uint64_t published_bytes;
                std::uint64_t pagein_unwritten;
                std::uint64_t xfer_n_scratch;
                std::uint64_t xfer_requested_scratch;
                std::uint64_t xfer_transferred_scratch;
                std::uint64_t xfer_n_coherent;
                std::uint64_t xfer_requested_coherent;
                std::uint64_t xfer_transferred_coherent;
                std::uint64_t xfer_n_unknown;
                std::uint64_t xfer_transferred_unknown;
            };

            inline activity_counters &trace_activity()
            {
                static activity_counters a{};
                return a;
            }

            //flags for wall time monitor
            enum class phase : int
            {
                transfer = 0,
                mirror,
                registry,
                choose,
                host_expression,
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

            //accumulate time in the different phases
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
                    ++s.count_device_to_host;
                    s.bytes_device_to_host += moved;
                }
                else
                {
                    ++s.count_host_to_device;
                    s.bytes_host_to_device += moved;
                }
                s.min_alloc = (r.bytes < s.min_alloc ? r.bytes : s.min_alloc);
                s.max_alloc = (r.bytes > s.max_alloc ? r.bytes : s.max_alloc);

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

            // The current stack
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
                { return (a->bytes_host_to_device + a->bytes_device_to_host) > (b->bytes_host_to_device + b->bytes_device_to_host); };
                auto by_count = [](const trace_site *a, const trace_site *b)
                { return (a->count_host_to_device + a->count_device_to_host) > (b->count_host_to_device + b->count_device_to_host); };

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
                        const std::uint64_t nt = s.count_host_to_device + s.count_device_to_host;
                        const std::uint64_t nb = s.bytes_host_to_device + s.bytes_device_to_host;
                        std::fprintf(f, "  [%2d] n=%llu  bytes=%llu (%.3f GB)  mean=%.1f B\n", i,
                                     static_cast<unsigned long long>(nt), static_cast<unsigned long long>(nb),
                                     static_cast<double>(nb) / 1073741824.0,
                                     (nt == 0 ? 0.0 : static_cast<double>(nb) / static_cast<double>(nt)));
                        std::fprintf(f, "       h2d n=%llu b=%llu | d2h n=%llu b=%llu | alloc %zu..%zu B\n",
                                     static_cast<unsigned long long>(s.count_host_to_device), static_cast<unsigned long long>(s.bytes_host_to_device),
                                     static_cast<unsigned long long>(s.count_device_to_host), static_cast<unsigned long long>(s.bytes_device_to_host),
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
                std::fprintf(f, "  calls with an unregistered term = %llu\n", static_cast<unsigned long long>(c.unregistered_term));

                const activity_counters &a = trace_activity();
                std::fprintf(f, "\n--- registry activity ---\n");
                std::fprintf(f, "  add=%llu remove=%llu\n", static_cast<unsigned long long>(a.adds), static_cast<unsigned long long>(a.removes));
                std::fprintf(f, "  acquire_read=%llu acquire_write=%llu aquire_readevice_write=%llu\n",
                             static_cast<unsigned long long>(a.acquire_read), static_cast<unsigned long long>(a.acquire_write), static_cast<unsigned long long>(a.aquire_readevice_write));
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

            //poison to help identify residency bugs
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

            //switch for turning on memo probing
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

            // The stream every transfer occurs on
            inline cudaStream_t current_stream()
            {
                return reinterpret_cast<cudaStream_t>(const_cast<void *>(cuda_backend::environment().current_stream()));
            }

            // thread local memo of the last lookup
            static constexpr int lookup_cache_ways = 4;

            struct lookup_cache
            {
                record *rec[lookup_cache_ways];
                std::uint64_t serial[lookup_cache_ways];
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
                std::size_t extent;
            };

            inline ptr_cache_entry *ptr_cache()
            {
                static thread_local ptr_cache_entry c[ptr_cache_size] = {};
                return c;
            }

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

            // Find the record owning ptr and its byte offset
            inline record *lookup_locked(const void *ptr, std::size_t &offset)
            {
                if (ptr == nullptr)
                {
                    return nullptr;
                }

                void *p = const_cast<void *>(ptr);
                const char *q = static_cast<const char *>(ptr);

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

            //check if ptr belongs to a registered allocation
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


            inline bool has_host_state(const record &r) { return r.host_valid() || r.pref_value() != preference::none; }

            inline void record_state_change(bool before, bool after)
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
                    if (host_state_count().fetch_sub(1, std::memory_order_relaxed) == 1)
                    {
                        const std::uint64_t e = stamp_epoch().fetch_add(1, std::memory_order_relaxed) + 1;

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

            //reusable event per process for ordering device to host copy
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

            // (re)allocate the host mirror
            inline void ensure_mirror_locked(const record &r)
            {
                if (r.host != nullptr && r.host_bytes >= r.bytes && r.host_pinned == r.pinned_requested){return;}
                trace_phase tp(phase::mirror);

                if (r.host != nullptr)
                {
                    if (r.host_pinned){cuda_safe_call(cudaFreeHost(r.host));}
                    else{std::free(r.host);}
                    r.host = nullptr;
                    r.host_bytes = 0;
                    if (trace_enabled().load(std::memory_order_relaxed)){++trace_activity().mirror_frees;}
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
                if (poison_enabled())
                {
                    std::memset(r.host, poison_byte, r.bytes);
                }
                r.host_bytes = r.bytes;
                r.serial.store(next_serial(), std::memory_order_relaxed);
            }

            inline void free_mirror_locked(const record &r)
            {
                if (r.host != nullptr)
                {
                    if (trace_enabled().load(std::memory_order_relaxed)){++trace_activity().mirror_frees;}
                    if (r.host_pinned){cuda_safe_call(cudaFreeHost(r.host));}
                    else{ std::free(r.host);}
                }
                r.host = nullptr;
                r.host_bytes = 0;
                r.host_pinned = false;
            }

            //which side the node update is occuring on
            inline preference &current_side()
            {
                static thread_local preference p = preference::none;
                return p;
            }

            inline bool offside_write(side s)
            {
                const preference amb = current_side();
                if (s == side::device)
                {
                    return amb != preference::device;
                }
                return amb == preference::device;
            }

            // The id of the current node update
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

            inline std::atomic<bool> &strict_scratch_enabled()
            {
                static std::atomic<bool> enabled([]() -> bool
                                                 {
                    const char *e = std::getenv("PYTTN_RESIDENCY_STRICT_SCRATCH");
                    return (e != nullptr && e[0] == '1'); }());
                return enabled;
            }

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

            // Record where the device side record was last written
            inline void stamp_device_write_locked(const record &r)
            {
                r.last_dev_stream = const_cast<void *>(cuda_backend::environment().current_stream());
                r.last_dev_epoch = stamp_epoch().load(std::memory_order_relaxed);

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

            //set up a divec to host copy on a stream
            inline void order_device_to_host_locked(const record &r, cudaStream_t stream)
            {
                if (cuda_backend::environment().nstreams() <= 1){return;}
                const bool stamp_current = (r.last_dev_epoch != 0 && r.last_dev_epoch == stamp_epoch().load(std::memory_order_relaxed));
                if (stamp_current && static_cast<cudaStream_t>(r.last_dev_stream) == stream){return;}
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

            //copy a range to the specified side
            inline void transfer_range_locked(const record &r, side to, std::size_t offset, std::size_t nbytes, const request_window &w)
            {
                trace_phase tp(phase::transfer);
                if (to == side::host){ensure_mirror_locked(r);}
                if (nbytes == 0)
                {
                    if (trace_enabled().load(std::memory_order_relaxed)){trace_transfer_locked(r, to, 0, w);}
                    return;
                }
                if (trace_enabled().load(std::memory_order_relaxed)){trace_transfer_locked(r, to, nbytes, w);}
                cudaStream_t stream = current_stream();
                if (to == side::host)
                {
                    CALL_AND_RETHROW(order_device_to_host_locked(r, stream));
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(static_cast<char *>(r.host) + offset, static_cast<const char *>(r.dev) + offset, nbytes, cudaMemcpyDeviceToHost, stream)), "Failed to page a device allocation in to its host mirror.");
                    stat_device_to_host().fetch_add(nbytes, std::memory_order_relaxed);
                    r.bytes_out += nbytes;
                }
                else
                {
                    ASSERT(r.host != nullptr, "Failed to page a host mirror back to the device.  The mirror has not been allocated.");
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(static_cast<char *>(r.dev) + offset, static_cast<const char *>(r.host) + offset, nbytes, cudaMemcpyHostToDevice, stream)), "Failed to page a host mirror back to the device.");
                    stat_host_to_device().fetch_add(nbytes, std::memory_order_relaxed);
                    r.bytes_in += nbytes;
                    stamp_device_write_locked(r);
                }
                CALL_AND_HANDLE(cuda_safe_call(cudaStreamSynchronize(stream)), "Failed to synchronise the stream following a residency transfer.");
                stat_syncs().fetch_add(1, std::memory_order_relaxed);
            }

            //perform a locked transfer of size extent
            inline void transfer_locked(const record &r, side to, std::size_t extent, const request_window &w)
            {
                const std::size_t n = (extent > r.bytes ? r.bytes : extent);
                CALL_AND_RETHROW(transfer_range_locked(r, to, 0, n, w));
            }

            // Fill the side that has been poisoned
            inline void poison_locked(const record &r, side stale)
            {
                if (!poison_enabled()){return;}
                if (stale == side::host)
                {
                    if (r.host != nullptr){std::memset(r.host, poison_byte, r.bytes);}
                }
                else
                {
                    cudaStream_t stream = current_stream();
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemsetAsync(r.dev, poison_byte, r.bytes, stream)), "Failed to poison the stale device side of an allocation.");
                }
            }

            // Retire a record
            inline void retire_locked(record *r)
            {
                record_state_change(has_host_state(*r), false);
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

            //make side s of the record readable
            inline void acquire_read_locked(record &r, side s, std::size_t offset, std::size_t nbytes)
            {
                if (r.valid_on(s))
                {
                    return;
                }
                const request_window w{offset, nbytes};
                const std::size_t requested_size = (offset + nbytes > r.bytes ? r.bytes : offset + nbytes);

                if (!r.is_written() && r.birth_epoch != 0 && r.birth_epoch == stamp_epoch().load(std::memory_order_relaxed))
                {
                    if (s == side::host){CALL_AND_RETHROW(ensure_mirror_locked(r));}
                    if (trace_enabled().load(std::memory_order_relaxed)){++trace_activity().unwritten_skips;}
                    const bool before = has_host_state(r);
                    r.add_valid(mask_of(s));
                    record_state_change(before, has_host_state(r));
                    return;
                }

                //handle the scratch record
                if (r.pref_value() == preference::either && (r.written_side() == 0 || r.written_side() == mask_of(s)))
                {
                    if (s == side::host){CALL_AND_RETHROW(ensure_mirror_locked(r));}
                    const bool before = has_host_state(r);
                    r.add_valid(mask_of(s));
                    record_state_change(before, has_host_state(r));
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
                            if (current_scope_id() == 0){++a.scratch_cross_unscoped;}
                        }
                        else{++a.scratch_cross_diff_use;}
                    }
                    if (strict_scratch_enabled().load(std::memory_order_relaxed) && current_scope_id() != 0 && r.write_scope() == current_scope_id())
                    {
                        std::fprintf(stderr,
                                     "\n===== residency scratch contract violated =====\n"
                                     "  allocation %p (%zu bytes) was written on the %s and is being read on the %s\n"
                                     "  WITHIN ONE node update.  A node's local work runs entirely on one side, so an\n"
                                     "  operation here was dispatched off the node's side - most likely vetoed to the\n"
                                     "  device because one of its terms has no host mirror.\n"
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

                    if (r.write_scope() != current_scope_id() && nbytes != 0)
                    {
                        CALL_AND_RETHROW(transfer_range_locked(r, s, offset, requested_size - offset, w));
                        return;
                    }
                    const std::size_t ext = scratch_extent(r);
                    const std::size_t sext = (ext == 0 ? r.bytes : (nbytes == 0 ? ext : (requested_size > ext ? requested_size : ext)));
                    if (s == side::host && trace_enabled().load(std::memory_order_relaxed)){record_pagein_writer_locked(r);}
                    CALL_AND_RETHROW(transfer_locked(r, s, sext, w));
                    const bool before = has_host_state(r);
                    r.add_valid(mask_of(s));
                    record_state_change(before, has_host_state(r));
                    return;
                }
                if (s == side::host && trace_enabled().load(std::memory_order_relaxed))
                {
                    record_pagein_writer_locked(r);
                }

                const std::size_t d = dirty_extent(r);
                CALL_AND_RETHROW(transfer_locked(r, s, (requested_size > d ? requested_size : d), w));
                const bool before = has_host_state(r);
                // the other side was valid by precondition, so both are now
                r.add_valid(mask_of(s));
                record_state_change(before, has_host_state(r));
            }

            //writing scratch records
            inline bool scratch_write_locked(const record &r, side s, std::size_t offset, std::size_t nbytes)
            {
                if (r.pref_value() != preference::either)
                {
                    return false;
                }
                record_scratch_write(r, offset, nbytes);
                r.set_written(true);
                r.set_written_side(mask_of(s));
                r.set_write_scope(current_scope_id());
                if (strict_scratch_enabled().load(std::memory_order_relaxed)){record_scratch_write_locked(r);}
                if (s == side::host){CALL_AND_RETHROW(ensure_mirror_locked(r));}
                else{stamp_device_write_locked(r);}
                r.set_valid(mask_of(s));
                return true;
            }

            //host fast path - skips registry if everything is host side
            inline bool host_fast_enabled()
            {
                return host_fast_allowed() && current_side() == preference::host && !trace_enabled().load(std::memory_order_relaxed) && !poison_enabled();
            }

            // A host read doesn't change state
            inline bool host_fast_readable(const ptr_cache_entry &e){return e.host != nullptr && (e.rec->valid_mask() & masks::host) != 0;}

            //host write doesn't change state
            inline bool host_fast_writable(const ptr_cache_entry &e, std::size_t nbytes)
            {
                const record &r = *e.rec;
                if (e.host == nullptr || !r.is_written() || r.valid_mask() != masks::host){return false;}
                if (nbytes == 0 || e.offset + nbytes > e.extent){return false;}
                if (r.pref_value() == preference::either){return r.written_side() == masks::host && r.write_scope() == current_scope_id();}
                return true;
            }
        } // namespace detail

        //the actual cuda registry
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
                r->set_valid(masks::dev);
                r->set_pref(preference::none);
                r->pref_inherited = false;
                r->bytes_in = 0;
                r->bytes_out = 0;
                r->last_dev_stream = nullptr;
                r->last_dev_epoch = 0;
                r->live.store(true, std::memory_order_relaxed);
                r->set_written_side(0);
                r->set_write_scope(0);
                r->set_written(false);
                r->birth_epoch = (detail::host_state_count().load(std::memory_order_relaxed) == 0
                                      ? std::uint64_t(0)
                                      : detail::stamp_epoch().load(std::memory_order_relaxed));
                r->dirty_hi = 0;
                r->dirty_epoch = 0;
                r->hi = 0;
                r->hi_scope = 0;
                r->serial.store(detail::next_serial(), std::memory_order_relaxed);
                map[dev] = r;
                if (detail::trace_enabled().load(std::memory_order_relaxed))
                {
                    ++detail::trace_activity().adds;
                    detail::alloc_site &a = detail::alloc_sites()[dev];
                    a.nframes = detail::capture_stack(a.frames);
                    a.serial = r->serial.load(std::memory_order_relaxed);
                }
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
                if (detail::trace_enabled().load(std::memory_order_relaxed)){++detail::trace_activity().removes;}
            }

            //make the ptr readable on side s
            static void acquire_read(const void *ptr, std::size_t nbytes, side s)
            {
                if (s == side::device && detail::host_state_count().load(std::memory_order_relaxed) == 0){return;}
                detail::trace_phase tp(detail::phase::registry);
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr){return;}
                if (detail::trace_enabled().load(std::memory_order_relaxed)){++detail::trace_activity().acquire_read;}
                CALL_AND_RETHROW(detail::acquire_read_locked(*r, s, offset, nbytes));
            }

            //set up for a write of nbytes on side s for ptr
            static void acquire_write(const void *ptr, std::size_t nbytes, side s, bool poison_stale = true)
            {
                if (s == side::device && detail::host_state_count().load(std::memory_order_relaxed) == 0){return;}
                detail::trace_phase tp(detail::phase::registry);
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr){return;}

                if (detail::trace_enabled().load(std::memory_order_relaxed))
                {
                    ++detail::trace_activity().acquire_write;
                    if (detail::offside_write(s)){detail::trace_offside_locked(*r);}
                }

                bool handled = false;
                CALL_AND_RETHROW(handled = detail::scratch_write_locked(*r, s, offset, nbytes));
                if (handled){return;}

                if (offset != 0){CALL_AND_RETHROW(detail::acquire_read_locked(*r, s, offset, nbytes));}
                detail::record_coherent_write(*r, offset, nbytes);
                r->set_written(true);

                const bool before = detail::has_host_state(*r);
                r->set_valid(mask_of(s));
                if (s == side::device){detail::stamp_device_write_locked(*r);}
                detail::record_state_change(before, detail::has_host_state(*r));
                if (poison_stale){detail::poison_locked(*r, (s == side::host ? side::device : side::host));}
            }

            //read followed by write - avoids locking twice
            static void aquire_readevice_write(const void *ptr, std::size_t nbytes, side s)
            {
                if (s == side::device && detail::host_state_count().load(std::memory_order_relaxed) == 0){return;}
                detail::trace_phase tp(detail::phase::registry);
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr){return;}
                if (detail::trace_enabled().load(std::memory_order_relaxed))
                {
                    ++detail::trace_activity().aquire_readevice_write;
                    if (detail::offside_write(s)){detail::trace_offside_locked(*r);}
                }
                CALL_AND_RETHROW(detail::acquire_read_locked(*r, s, offset, nbytes));
                bool handled = false;
                CALL_AND_RETHROW(handled = detail::scratch_write_locked(*r, s, offset, nbytes));
                if (handled){return;}
                detail::record_coherent_write(*r, offset, nbytes, false);
                r->set_written(true);
                const bool before = detail::has_host_state(*r);
                r->set_valid(mask_of(s));
                if (s == side::device){detail::stamp_device_write_locked(*r);}
                detail::record_state_change(before, detail::has_host_state(*r));
                detail::poison_locked(*r, (s == side::host ? side::device : side::host));
            }

            //copy device write to host
            static void publish_device_write(const void *ptr, std::size_t nbytes)
            {
                if (ptr == nullptr || nbytes == 0 || detail::current_side() != preference::host ||
                    detail::host_state_count().load(std::memory_order_relaxed) == 0){return;}
                detail::trace_phase tp(detail::phase::registry);
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr){return;}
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
                    detail::stat_device_to_host().fetch_add(nbytes, std::memory_order_relaxed);
                    detail::stat_syncs().fetch_add(1, std::memory_order_relaxed);
                    r->bytes_out += nbytes;
                }
                else
                {
                    const std::size_t d = detail::dirty_extent(*r);
                    const detail::request_window w{offset, nbytes};
                    CALL_AND_RETHROW(detail::transfer_locked(*r, side::host, (offset + nbytes > d ? offset + nbytes : d), w));
                }
                if (r->pref_value() == preference::either)
                {
                    detail::record_scratch_write(*r, offset, nbytes);
                    r->set_written_side(masks::host);
                    r->set_write_scope(detail::current_scope_id());
                    if (detail::strict_scratch_enabled().load(std::memory_order_relaxed)){detail::record_scratch_write_locked(*r);}
                }
                else
                {
                    detail::record_coherent_write(*r, offset, nbytes);
                }
                r->set_written(true);
                r->set_valid(masks::host | masks::dev);
                detail::record_state_change(before, detail::has_host_state(*r));
            }

            //fill stale side of ptr with poison bytes
            static void poison_stale(const void *ptr, side stale)
            {
                if (!detail::poison_enabled()){return;}
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr || r->valid_on(stale)){return;}
                detail::poison_locked(*r, stale);
            }

            //overload for whole buffer read
            static void acquire_read(const void *ptr, side s) { CALL_AND_RETHROW(acquire_read(ptr, 0, s)); }

            //mark that the ptrs allocation has occured on s
            static void mark_written(const void *ptr, side s)
            {
                if (s == side::device && detail::host_state_count().load(std::memory_order_relaxed) == 0){return;}
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr){return;}
                if (detail::trace_enabled().load(std::memory_order_relaxed) && detail::offside_write(s)){detail::trace_offside_locked(*r);}
                bool handled = false;
                CALL_AND_RETHROW(handled = detail::scratch_write_locked(*r, s, offset, 0));
                if (handled){return;}
                detail::record_coherent_write(*r, offset, 0);
                r->set_written(true);
                const bool before = detail::has_host_state(*r);
                r->set_valid(mask_of(s));
                if (s == side::device){detail::stamp_device_write_locked(*r);}
                detail::record_state_change(before, detail::has_host_state(*r));
                detail::poison_locked(*r, (s == side::host ? side::device : side::host));
            }

            //Choose which side an operation writing and reading run on.
            template <typename... Ptrs>
            static side choose(const void *out, Ptrs... ins)
            {
                if (detail::host_state_count().load(std::memory_order_relaxed) == 0){return side::device;}
                const preference amb = detail::current_side();
                if (amb != preference::none){return (amb == preference::host ? side::host : side::device);}
                const void *terms[] = {out, static_cast<const void *>(ins)...};
                return choose_impl(terms, sizeof...(Ptrs) + 1, nullptr);
            }

            //chose for a set of terms that are only know at run time
            static bool scoped_choose(const void *const *terms, std::size_t n, side &answer)
            {
                const preference amb = detail::current_side();
                if (n == 0 || amb == preference::none || detail::trace_enabled().load(std::memory_order_relaxed)){return false;}
                if (amb == preference::device)
                {
                    answer = side::device;
                    detail::stat_scoped_fast().fetch_add(1, std::memory_order_relaxed);
                    return true;
                }
                for (std::size_t i = 0; i < n; ++i){if (!detail::memo_probe(terms[i])){return false;}}
                answer = side::host;
                detail::stat_scoped_fast().fetch_add(1, std::memory_order_relaxed);
                return true;
            }

            static side choose_n(const void *const *terms, std::size_t n, bool *all_registered = nullptr)
            {
                if (n == 0 || detail::host_state_count().load(std::memory_order_relaxed) == 0)
                {
                    if (all_registered != nullptr){*all_registered = false;}
                    return side::device;
                }
                return choose_impl(terms, n, all_registered);
            }

            //set the preference on which side an allocation should be performed on
            static void set_preference(const void *ptr, preference p)
            {
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr){return;}
                const bool before = detail::has_host_state(*r);
                if (r->pref_value() != p)
                {
                    r->dirty_hi = 0;
                    r->dirty_epoch = 0;
                    r->hi = 0;
                    r->hi_scope = 0;
                }
                r->set_pref(p);
                r->pref_inherited = false;
                detail::record_state_change(before, detail::has_host_state(*r));
            }

            //set ptr to be a scratch space
            static void mark_scratch(const void *ptr)
            {
                if (ptr == nullptr || detail::host_state_count().load(std::memory_order_relaxed) == 0){return;}
                if (detail::trace_enabled().load(std::memory_order_relaxed)){++detail::trace_activity().scratch_tags;}

                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr || r->pref_value() == preference::either){return;}
                const bool before = detail::has_host_state(*r);
                r->set_pref(preference::either);
                r->pref_inherited = false;
                r->set_written_side(0);
                r->set_write_scope(0);
                r->hi = 0;
                r->hi_scope = 0;
                detail::record_state_change(before, detail::has_host_state(*r));
            }

            //copy allocation preference of to to from
            static void inherit_preference(const void *to, const void *from)
            {
                if (to == nullptr || from == nullptr || detail::host_state_count().load(std::memory_order_relaxed) == 0){return;}
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *src = detail::lookup_locked(from, offset);
                if (src == nullptr || src->pref_value() == preference::none){return;}
                const preference p = src->pref_value();
                record *dest = detail::lookup_locked(to, offset);
                if (dest == nullptr){return;}
                const bool before = detail::has_host_state(*dest);
                if (dest->pref_value() != p)
                {
                    dest->dirty_hi = 0;
                    dest->dirty_epoch = 0;
                    dest->hi = 0;
                    dest->hi_scope = 0;
                }
                dest->set_pref(p);
                dest->pref_inherited = src->pref_inherited;
                detail::record_state_change(before, detail::has_host_state(*dest));
            }

            static preference get_preference(const void *ptr)
            {
                if (detail::host_state_count().load(std::memory_order_relaxed) == 0){return preference::none;}
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                return (r == nullptr ? preference::none : r->pref_value());
            }

            //for ptr on host return the ptr
            static void *acquire_host_mirror(const void *ptr, std::size_t *avail_bytes = nullptr, const record **rec = nullptr, std::uint64_t *rec_serial = nullptr, std::size_t nbytes = 0)
            {
                if (detail::host_fast_enabled())
                {
                    const detail::ptr_cache_entry *e = detail::ptr_cache_probe(ptr);
                    if (e != nullptr && detail::host_fast_readable(*e))
                    {
                        if (avail_bytes != nullptr){*avail_bytes = e->bytes - e->offset;}
                        if (rec != nullptr){*rec = e->rec;}
                        if (rec_serial != nullptr){*rec_serial = e->serial;}
                        detail::stat_host_fast().fetch_add(1, std::memory_order_relaxed);
                        return static_cast<void *>(e->host + e->offset);
                    }
                }
                detail::trace_phase tp(detail::phase::registry);
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr){return nullptr;}
                if (detail::trace_enabled().load(std::memory_order_relaxed)){++detail::trace_activity().host_mirror_read;}

                CALL_AND_RETHROW(detail::ensure_mirror_locked(*r));
                CALL_AND_RETHROW(detail::acquire_read_locked(*r, side::host, offset, nbytes));
                if (avail_bytes != nullptr){*avail_bytes = r->bytes - offset;}
                if (rec != nullptr){*rec = r;}
                if (rec_serial != nullptr){*rec_serial = r->serial.load(std::memory_order_relaxed);}

                detail::ptr_cache_store(ptr, r, offset);
                return static_cast<void *>(static_cast<char *>(r->host) + offset);
            }
            //for ptr on host write into the ptr
            static void *acquire_host_mirror_write(const void *ptr, std::size_t nbytes, bool rmw = false, std::size_t *avail_bytes = nullptr)
            {
                // see detail::host_fast_enabled
                if (detail::host_fast_enabled())
                {
                    const detail::ptr_cache_entry *e = detail::ptr_cache_probe(ptr);
                    if (e != nullptr && detail::host_fast_writable(*e, nbytes))
                    {
                        if (avail_bytes != nullptr){*avail_bytes = e->bytes - e->offset;}
                        detail::stat_host_fast().fetch_add(1, std::memory_order_relaxed);
                        return static_cast<void *>(e->host + e->offset);
                    }
                }
                detail::trace_phase tp(detail::phase::registry);
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr){return nullptr;}
                if (detail::trace_enabled().load(std::memory_order_relaxed)){++detail::trace_activity().host_mirror_write;}
                CALL_AND_RETHROW(detail::ensure_mirror_locked(*r));
                if (rmw || offset != 0){CALL_AND_RETHROW(detail::acquire_read_locked(*r, side::host, offset, nbytes));}
                bool handled = false;
                CALL_AND_RETHROW(handled = detail::scratch_write_locked(*r, side::host, offset, nbytes));
                if (!handled)
                {
                    detail::record_coherent_write(*r, offset, nbytes, !rmw);
                    r->set_written(true);
                    const bool before = detail::has_host_state(*r);
                    r->set_valid(masks::host);
                    detail::record_state_change(before, detail::has_host_state(*r));
                    detail::poison_locked(*r, side::device);
                }
                if (avail_bytes != nullptr){*avail_bytes = r->bytes - offset;}
                detail::ptr_cache_store(ptr, r, offset);
                return static_cast<void *>(static_cast<char *>(r->host) + offset);
            }

            static constexpr std::size_t host_batch_max = 16;
            //get all host terms of an operation using one lock 
            static bool acquire_host_batch(const void *const *reads, std::size_t nreads, void **read_mirrors,
                                           const void *write, std::size_t write_bytes, bool write_rmw, void **write_mirror)
            {
                if (nreads > host_batch_max){return false;}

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
                            if (re[i] == nullptr || !detail::host_fast_readable(*re[i])){all = false; break;}
                        }
                        if (all)
                        {
                            for (std::size_t i = 0; i < nreads; ++i){read_mirrors[i] = static_cast<void *>(re[i]->host + re[i]->offset);}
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
                if (wrec == nullptr){return false;}
                for (std::size_t i = 0; i < nreads; ++i)
                {
                    rrec[i] = detail::lookup_locked(reads[i], roff[i]);
                    if (rrec[i] == nullptr){return false;}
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
                if (write_rmw || woff != 0){CALL_AND_RETHROW(detail::acquire_read_locked(*wrec, side::host, woff, write_bytes));}
                bool handled = false;
                CALL_AND_RETHROW(handled = detail::scratch_write_locked(*wrec, side::host, woff, write_bytes));
                if (!handled)
                {
                    detail::record_coherent_write(*wrec, woff, write_bytes, !write_rmw);
                    wrec->set_written(true);
                    const bool before = detail::has_host_state(*wrec);
                    wrec->set_valid(masks::host);
                    detail::record_state_change(before, detail::has_host_state(*wrec));
                    detail::poison_locked(*wrec, side::device);
                }
                *write_mirror = static_cast<void *>(static_cast<char *>(wrec->host) + woff);
                detail::ptr_cache_store(write, wrec, woff);
                return true;
            }

            //set page lock status of the ptr
            static void set_pinned_mirror(const void *ptr, bool enable)
            {
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                if (r == nullptr || r->pinned_requested == enable){return;}
                r->pinned_requested = enable;
                if (r->host != nullptr && r->host_pinned != enable)
                {
                    const bool before = detail::has_host_state(*r);
                    detail::free_mirror_locked(*r);
                    r->set_valid(masks::dev);
                    detail::record_state_change(before, detail::has_host_state(*r));
                    r->serial.store(detail::next_serial(), std::memory_order_relaxed);
                }
            }

            //query allocation state
            static const record *find(const void *ptr, std::size_t *offset = nullptr)
            {
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t off = 0;
                record *r = detail::lookup_locked(ptr, off);
                if (r != nullptr && offset != nullptr){*offset = off;}
                return r;
            }

            static bool is_valid_on(const void *ptr, side s)
            {
                if (s == side::device && detail::host_state_count().load(std::memory_order_relaxed) == 0){return true;}
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                std::size_t offset = 0;
                record *r = detail::lookup_locked(ptr, offset);
                return (r == nullptr ? (s == side::device) : r->valid_on(s));
            }

            static transfer_stats stats()
            {
                transfer_stats s;
                s.bytes_host_to_device = detail::stat_host_to_device().load(std::memory_order_relaxed);
                s.bytes_device_to_host = detail::stat_device_to_host().load(std::memory_order_relaxed);
                s.n_syncs = detail::stat_syncs().load(std::memory_order_relaxed);
                s.scratch_crossings = detail::stat_scratch_crossings().load(std::memory_order_relaxed);
                s.scoped_fast = detail::stat_scoped_fast().load(std::memory_order_relaxed);
                s.host_fast = detail::stat_host_fast().load(std::memory_order_relaxed);
                return s;
            }

            static void reset_stats()
            {
                detail::stat_host_to_device().store(0, std::memory_order_relaxed);
                detail::stat_device_to_host().store(0, std::memory_order_relaxed);
                detail::stat_syncs().store(0, std::memory_order_relaxed);
                detail::stat_scratch_crossings().store(0, std::memory_order_relaxed);
                detail::stat_scoped_fast().store(0, std::memory_order_relaxed);
                detail::stat_host_fast().store(0, std::memory_order_relaxed);
            }

            static void set_poison(bool enable) { detail::poison_enabled() = enable; }
            static bool poison() { return detail::poison_enabled(); }

            //diagnostics
            static void install_fatal_handler() { detail::install_fatal_handler(); }

            static void set_trace(bool enable) { detail::trace_enabled().store(enable, std::memory_order_relaxed); }
            static bool trace() { return detail::trace_enabled().load(std::memory_order_relaxed); }
            static void trace_dump(int top = 25, int frames = 12)
            {
                std::lock_guard<std::mutex> lock(detail::registry_mutex());
                detail::trace_dump_locked(top, frames);
            }
            static void trace_mark_step()
            {
                if (!detail::trace_enabled().load(std::memory_order_relaxed)){return;}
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

            //number of tracked allocations that are host valid/preferred
            static std::size_t host_state_count() { return detail::host_state_count().load(std::memory_order_relaxed); }

        private:
            static side choose_impl(const void *const *terms, std::size_t n, bool *all_registered)
            {
                //if preference specified use the preference
                const preference amb = detail::current_side();
                if (amb != preference::none && all_registered == nullptr){return (amb == preference::host ? side::host : side::device);}

                detail::trace_phase tp(detail::phase::choose);
                std::lock_guard<std::mutex> lock(detail::registry_mutex());

                std::size_t offset = 0;
                preference out_pref = preference::none;

                // next use preference based on largest input size
                preference best = preference::none;
                std::size_t best_bytes = 0;
                std::size_t dev_bytes = 0;
                std::size_t host_bytes = 0;
                const bool tracing = detail::trace_enabled().load(std::memory_order_relaxed);

                bool all = true;
                for (std::size_t i = 0; i < n; ++i)
                {
                    record *r = detail::lookup_locked(terms[i], offset);
                    if (r == nullptr){all = false; continue;}
                    
                    //unless it is a scratch space in which case we don't care where it is
                    if (r->pref_value() == preference::either){continue;}
                    if (i == 0)
                    {
                        out_pref = r->pref_value();
                        if (out_pref != preference::none && all_registered == nullptr && !tracing)
                        {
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
                    if (r->device_valid()){dev_bytes += r->bytes;}
                    if (r->host_valid()){host_bytes += r->bytes;}
                }

                if (all_registered != nullptr){*all_registered = all;}
                if (tracing && !all){++detail::trace_choose().unregistered_term;}
                if (amb != preference::none)
                {
                    const side ans = (amb == preference::host ? side::host : side::device);
                    if (tracing){++detail::trace_choose().by_current_side[ans == side::host ? 1 : 0];}
                    return ans;
                }

                // next look at the outputs preferenc
                if (out_pref != preference::none)
                {
                    const side ans = (out_pref == preference::host ? side::host : side::device);
                    if (tracing){++detail::trace_choose().by_reason[static_cast<int>(detail::choose_reason::out_pref)][ans == side::host ? 1 : 0];}
                    return ans;
                }
                if (best != preference::none)
                {
                    if (n > 0)
                    {
                        std::size_t out_offset = 0;
                        record *o = detail::lookup_locked(terms[0], out_offset);
                        if (o != nullptr && o->pref_value() != preference::either && (o->pref_value() == preference::none || o->pref_inherited) && o->pref_value() != best)
                        {
                            const bool before = detail::has_host_state(*o);
                            o->set_pref(best);
                            o->pref_inherited = true;
                            detail::record_state_change(before, detail::has_host_state(*o));
                        }
                    }
                    const side ans = (best == preference::host ? side::host : side::device);
                    if (tracing){++detail::trace_choose().by_reason[static_cast<int>(detail::choose_reason::in_pref)][ans == side::host ? 1 : 0];}
                    return ans;
                }

                // next where the most bits of the terms are.  And finally fall back to device
                const side ans = (host_bytes > dev_bytes ? side::host : side::device);
                if (tracing)
                {
                    const int r = static_cast<int>(host_bytes == 0 && dev_bytes == 0 ? detail::choose_reason::fallback_device : detail::choose_reason::validity);
                    ++detail::trace_choose().by_reason[r][ans == side::host ? 1 : 0];
                }
                return ans;
            }
        };

        //preference with scope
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

        //cuda implementation of the residency policy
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

            static inline side effective_side(const void *ptr)
            {
                const record *r = registry::find(ptr);
                if (r == nullptr){return side::device;}
                if (r->pref_value() == preference::host){return side::host;}
                if (r->pref_value() == preference::device){return side::device;}
                return ((r->host_valid() && !r->device_valid()) ? side::host : side::device);
            }

            static inline transfer_stats stats() { return registry::stats(); }
            static inline void reset_stats() { registry::reset_stats(); }
        };

    } // namespace residency
} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_CUDA_RESIDENCY_CUH_//
