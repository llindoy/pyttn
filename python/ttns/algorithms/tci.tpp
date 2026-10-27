/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2026 NPL Management Limited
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

#ifndef PYTHON_BINDING_TCI_TPP
#define PYTHON_BINDING_TCI_TPP

#include "tci.hpp"
#include "common_bindings.hpp"

namespace py = pybind11;

inline void initialise_pivot_strategy_enum(py::module &m)
{
    py::enum_<linalg::pivot_strategy>(m, "pivot_strategy")
        .value("full", linalg::pivot_strategy::full, "Scan the entire remaining candidate superblock at every pivot step (O(n*m) per pivot) - exhaustive, most robust, the default.")
        .value("rook", linalg::pivot_strategy::rook, "Alternately maximise over the remaining rows then remaining columns from a random starting column until a locally-dominant entry is found (O(n+m) per pivot).");
}

template <typename T, typename backend>
void init_tci_options(py::module &m, const std::string &label)
{
    using namespace ttns;
    using opts = tci_options<T>;
    using real_type = typename opts::real_type;

    py::class_<opts>(m, label.c_str(), "Options controlling a tree_cross_interpolation run.")
        .def(py::init<>())
        .def_readwrite("tol", &opts::tol, "Pivot-magnitude tolerance used by prrLU at every edge: a candidate pivot is rejected once it falls below tol times the largest |f| evaluated so far (normalize_error) or tol times the first pivot found at that edge. (Default: 1e-10)")
        .def_readwrite("normalize_error", &opts::normalize_error, "Measure pivot errors against the largest |f| evaluated so far instead of each edge's first pivot. (Default: True)")
        .def_readwrite("nbond", &opts::nbond, "Hard cap on the bond dimension (rank) of any edge. 0 = unlimited (governed by tol alone). (Default: 0)")
        .def_readwrite("max_sweeps", &opts::max_sweeps, "Most sweeps (each followed by a global error search) performed by run() before the nesting sweeps. (Default: 20)")
        .def_readwrite("n_random_pivots", &opts::n_random_pivots, "Number of uniformly random proposals added to each side of every edge's superblock on each sweep of run(). (Default: 0)")
        .def_readwrite("n_global_starts", &opts::n_global_starts, "Number of starting points of the global error search run after each sweep of run(); 0 disables it. (Default: 4)")
        .def_readwrite("global_search_rounds", &opts::global_search_rounds, "Rounds of one-leaf-at-a-time climbing of |f - f~| from each starting point of the global search. (Default: 2)")
        .def_readwrite("max_global_pivots", &opts::max_global_pivots, "Most points the global search inserts as global pivots per sweep. (Default: 4)")
        .def_readwrite("pool_size", &opts::pool_size, "Spare pivots kept per edge past its accepted rank during the sweeps of run(); a neighbouring edge that selects one promotes it into this edge's pivots. (Default: 0)")
        .def_readwrite("clean_sweeps", &opts::clean_sweeps, "Number of consecutive clean sweeps (every edge error below tol and the global search grows no edge) run() requires to converge. (Default: 2)")
        .def_readwrite("nesting_sweeps", &opts::nesting_sweeps, "Number of additional pure-nested (no random proposals) cleanup sweeps performed by run() after convergence. (Default: 2)")
        .def_readwrite("search", &opts::search, "Pivot search strategy used by prrLU at every edge - pivot_strategy.full or pivot_strategy.rook. (Default: pivot_strategy.full)")
        .def_readwrite("max_superblock_size", &opts::max_superblock_size, "Guard against evaluating a superblock larger than this many entries; 0 = unlimited. (Default: 0)")
        .def_readwrite("cache", &opts::cache, "Whether function evaluations are memoised across the sweep (recommended - superblocks at adjacent edges/sweeps overlap heavily). (Default: True)")
        .def_readwrite("seed", &opts::seed, "Seed for the random pivot proposals used by enrichment sweeps and sample_error(). (Default: 0)")
        .def("__repr__", [label](const opts &o)
             { return label + "(tol=" + std::to_string(static_cast<double>(o.tol)) + ", nbond=" + std::to_string(o.nbond) + ", max_sweeps=" + std::to_string(o.max_sweeps) + ", n_random_pivots=" + std::to_string(o.n_random_pivots) + ")"; });
}

template <typename T, typename backend>
void init_tci(py::module &m, const std::string &label)
{
    using namespace ttns;

    using alg = tree_cross_interpolation<T, backend>;
    using _ttn = typename alg::ttn_type;
    using function_type = typename alg::function_type;
    using size_type = typename alg::size_type;
    using real_type = typename alg::real_type;

    auto cls = py::class_<alg>(m, label.c_str());

    cls.def(py::init<>());
    cls.def(py::init<const _ttn &, function_type, tci_options<T>>(),
            py::arg("prototype"), py::arg("f"), py::arg("options") = tci_options<T>(),
            R"mydelim(
              Construct a new tree_cross_interpolation object, ready to sweep.

              :param prototype: A Tree Tensor Network with the desired topology and leaf dimensions.  Its bond dimensions are irrelevant - they are resized freely as the sweep discovers ranks (a topology built with ntreeBuilder.mps_tree/mlmctdh_tree at chi=1 is a natural choice).
              :type prototype: ttn_complex
              :param f: A callable f(multi_index: List[int]) -> value, taking one integer index per leaf (in the ttn's own leaf ordering) and returning the tensor entry at that multi-index.
              :type f: Callable[[List[int]], complex]
              :param options: Options controlling the sweep (tolerance, max bond dimension, global error search, enrichment, pivot search strategy). (Default: tci_options_complex())
              :type options: tci_options_complex, optional
              )mydelim");
    cls.def("initialise", &alg::initialise,
            py::arg("prototype"), py::arg("f"), py::arg("options") = tci_options<T>(),
            "Reinitialise this tree_cross_interpolation object for a new prototype ttn and function.");
    cls.def("clear", &alg::clear, "Reset this object to its default-constructed (empty) state.");
    cls.def("set_function", &alg::set_function, py::arg("f"), "Replace the function being interpolated (clears the function-evaluation cache).");
    cls.def("set_initial_pivot", &alg::set_initial_pivot, py::arg("multi_index"),
            "Reset every edge's pivot set to the single global pivot given (length must equal the number of leaves, in the ttn's own leaf ordering).");
    cls.def("insert_global_pivot", &alg::insert_global_pivot, py::arg("multi_index"),
            "Insert a full multi-index as a global pivot: every edge whose interpolation error there exceeds tol gains the pair (restriction to its subtree, restriction to its complement), keeping the pivots nested.  Returns the number of edges whose rank grew.");

    cls.def("step", &alg::step, py::arg("n_random_pivots"),
            "Perform one full sweep (post-order update, leaves -> root; then pre-order update, root -> leaves) with the given number of random enrichment proposals appended to every edge's superblock.  Returns the largest per-edge relative pivot error observed.");
    cls.def("global_search", &alg::global_search,
            "Search for multi-indices where the current interpolant is worst, by climbing |f - f~| one leaf index at a time from tci_options.n_global_starts points, and insert those above tol as global pivots.  Returns the number of edges whose rank grew.");
    cls.def("run", &alg::run,
            "Sweep to convergence (up to tci_options.max_sweeps sweeps, each followed by a global error search; converged after tci_options.clean_sweeps consecutive sweeps whose per-edge errors are below tol and whose search grows no edge), then perform tci_options.nesting_sweeps pure-nested cleanup sweeps.  Returns True if converged before max_sweeps was exhausted.");

    cls.def(
        "construct", [](const alg &o, _ttn &A)
        { o.construct(A); },
        py::arg("A"), "Assemble the current pivot sets into an interpolating ttn, written into A (resized node-by-node as needed - A's topology must match the prototype this object was initialised with).");
    cls.def(
        "construct", [](const alg &o)
        { return o.construct(); },
        "Assemble the current pivot sets into a freshly constructed interpolating ttn.");

    cls.def("bond_dimensions", &alg::bond_dimensions, "Current rank of every non-root edge, as a dict keyed by tree node id (the id of the child node that owns that edge) - see ttn.at()/node ids for how to interpret these.");
    cls.def("nfunction_evaluations", &alg::nfunction_evaluations, "Total number of (uncached) calls made to the interpolated function so far.");
    cls.def("last_pivot_error", &alg::last_pivot_error, "The largest per-edge relative pivot error observed on the most recent step()/run().");
    cls.def("nsweeps", &alg::nsweeps, "Total number of sweeps performed so far.");
    cls.def("converged", &alg::converged, "Whether the most recent run() reached tol before exhausting max_sweeps.");
    cls.def("sample_error", &alg::sample_error, py::arg("n"),
            "Construct the current interpolant and compare it against f at n random multi-indices (via bottom-up contraction, never densifying the full tensor).  A genuine (if statistical) global accuracy check, complementing the local per-edge pivot error.");

    cls.def("backend", [](const alg &)
            { return linalg::traits<backend>::label(); });

    python_bindings::bind_dtype<T>(cls);
    python_bindings::bind_copyable(cls);

    cls.doc() = R"mydelim(
        Tree generalisation of maxvol-based tensor cross interpolation (TCI).

        Given a black-box function f(i_1,...,i_d) -> value (one integer index per leaf of a
        TTN topology), adaptively constructs a ttn approximating the corresponding tensor, by
        selecting pivot multi-indices per bond via rank-revealing LU (prrLU).  After each sweep a
        global search climbs the interpolation error |f - f~| one leaf index at a time and inserts
        the worst points as nested global pivots at every edge, which is how rank reaches edges
        between interior nodes that carry no physical index.  Errors are measured against the
        largest |f| evaluated (tci_options.normalize_error).
        )mydelim";

}

template <typename T, typename backend>
void init_ms_ttn_matrix(py::module &m, const std::string &label)
{
    using namespace ttns;

    using mat = ms_ttn_matrix<T, backend>;
    using ttn_type = typename mat::ttn_type;
    using ms_ttn_type = typename mat::ms_ttn_type;
    using size_type = typename mat::size_type;

    auto cls = py::class_<mat>(m, label.c_str());
    cls.def(py::init<>());
    cls.def(py::init<size_type, const std::string &>(), py::arg("nset"), py::arg("topology"),
            "Construct an nset x nset matrix of independent ttns sharing the given topology (bond dimensions are placeholders, resized freely per entry - e.g. by ms_tree_cross_interpolation's matrix mode).");
    cls.def("nset", &mat::nset, "The number of sets (both matrix dimensions - this container is always square by construction).");
    cls.def("size", &mat::size, "Total number of ttn entries (nset*nset).");
    cls.def(
        "__getitem__", [](mat &o, std::pair<size_type, size_type> ij) -> ttn_type &
        { return o(ij.first, ij.second); },
        py::arg("ij"), py::return_value_policy::reference_internal, "Access entry (i,j) - M[i,j] returns a reference, so e.g. M[i,j].random() mutates the matrix in place.");
    cls.def(
        "__setitem__", [](mat &o, std::pair<size_type, size_type> ij, const ttn_type &v)
        { o(ij.first, ij.second) = v; },
        py::arg("ij"), py::arg("value"), "Assign a ttn into entry (i,j).");
    cls.def("row", &mat::row, py::arg("i"), "Extract row i (fixed row/bra set index, varying column/ket set index j=0..nset-1) as a genuine ms_ttn, via ms_ttn::set_slice.");
    cls.def("column", &mat::column, py::arg("j"), "Extract column j (fixed column/ket set index, varying row/bra set index i=0..nset-1) as a genuine ms_ttn, via ms_ttn::set_slice.");
    cls.def("flatten", &mat::flatten, "Flatten the full nset x nset matrix into a single ms_ttn with nset*nset slices, row-major (slice index = i*nset + j).");
    cls.def("backend", [](const mat &)
            { return linalg::traits<backend>::label(); });

    cls.doc() = R"mydelim(
        An nset x nset matrix of independent ttn objects sharing a common topology - e.g. a
        diabatic potential-energy-surface coupling matrix V_ij(x) (i,j = electronic/set state
        indices), as produced by ms_tree_cross_interpolation's matrix mode and consumed by
        ms_ttn_to_sop.

        Distinct from ms_ttn, which is rank-1 over sets (a single collection of nset state
        "sheets"): this is rank-2 (independent row AND column set indices, no shared bond
        structure between entries at all), matching multiset_sop_operator's own row/col block
        structure.  Row/column extraction into an actual ms_ttn, and flatten() (the primary
        conversion route, row-major into a single ms_ttn with nset*nset slices), both reuse the
        existing ms_ttn::set_slice assignment mechanism.
        )mydelim";

    (void)sizeof(ms_ttn_type);
}

template <typename T, typename backend>
void init_ms_tci(py::module &m, const std::string &label)
{
    using namespace ttns;

    using alg = ms_tree_cross_interpolation<T, backend>;
    using vector_function_type = typename alg::vector_function_type;
    using matrix_function_type = typename alg::matrix_function_type;
    using ms_ttn_type = typename alg::ms_ttn_type;
    using ms_ttn_matrix_type = typename alg::ms_ttn_matrix_type;
    using size_type = typename alg::size_type;
    using real_type = typename alg::real_type;

    auto cls = py::class_<alg>(m, label.c_str());

    cls.def(py::init<>());

    // Two distinct method names (not overloaded constructors/methods on a
    // single "initialise") because pybind11 cannot disambiguate a generic
    // Python callable between std::function<T(size_t, multi_index)> and
    // std::function<T(size_t, size_t, multi_index)> by arity - both would be
    // equally "viable" overloads at the binding level regardless of what the
    // Python callable actually accepts.
    cls.def(
        "initialise_vector", [](alg &o, size_type nset, const std::string &topology, vector_function_type f, tci_options<T> opts)
        { o.initialise(nset, topology, f, opts); },
        py::arg("nset"), py::arg("topology"), py::arg("f"), py::arg("options") = tci_options<T>(),
        R"mydelim(
          Initialise in VECTOR mode: f(i, multi_index) -> value, one independent tree cross
          interpolation fit per set index i=0..nset-1 (e.g. nset uncoupled potential energy
          surfaces).  construct_vector() assembles the result into an ms_ttn.

          :param nset: The number of sets.
          :type nset: int
          :param topology: The (per-set) ttn topology - bond dimensions are placeholders, resized freely as the sweep discovers ranks.
          :type topology: str
          :param f: A callable f(i: int, multi_index: List[int]) -> value.
          :type f: Callable[[int, List[int]], complex]
          :param options: Options controlling every underlying single-set sweep.
          :type options: tci_options_complex, optional
          )mydelim");
    cls.def(
        "initialise_matrix", [](alg &o, size_type nset, const std::string &topology, matrix_function_type f, tci_options<T> opts)
        { o.initialise(nset, topology, f, opts); },
        py::arg("nset"), py::arg("topology"), py::arg("f"), py::arg("options") = tci_options<T>(),
        R"mydelim(
          Initialise in MATRIX mode: f(i, j, multi_index) -> value, one independent tree cross
          interpolation fit per set PAIR (i,j), i,j=0..nset-1 (e.g. a diabatic coupling matrix
          V_ij(x), matching multiset_sop_operator's own row/col block structure).
          construct_matrix() assembles the result into an ms_ttn_matrix.

          :param nset: The number of sets.
          :type nset: int
          :param topology: The (per-set-pair) ttn topology - bond dimensions are placeholders, resized freely as the sweep discovers ranks.
          :type topology: str
          :param f: A callable f(i: int, j: int, multi_index: List[int]) -> value.
          :type f: Callable[[int, int, List[int]], complex]
          :param options: Options controlling every underlying single-set sweep.
          :type options: tci_options_complex, optional
          )mydelim");

    cls.def("clear", &alg::clear, "Reset this object to its default-constructed (empty) state.");
    cls.def("is_vector_mode", &alg::is_vector_mode, "Whether this object was initialised via initialise_vector().");
    cls.def("is_matrix_mode", &alg::is_matrix_mode, "Whether this object was initialised via initialise_matrix().");
    cls.def("nset", &alg::nset, "The number of sets.");

    cls.def("step", &alg::step, py::arg("n_random_pivots"), "Sweep every underlying engine once; returns the largest per-edge pivot error observed across all of them.");
    cls.def("run", &alg::run, "Sweep every underlying engine to convergence.  Returns True only if every one of them converged.");

    cls.def("construct_vector", &alg::construct_vector, "Assemble the current fits into an ms_ttn (vector mode only).");
    cls.def("construct_matrix", &alg::construct_matrix, "Assemble the current fits into an ms_ttn_matrix (matrix mode only).");

    cls.def("nfunction_evaluations", &alg::nfunction_evaluations, "Total number of (uncached) function calls across every underlying engine.");
    cls.def("last_pivot_error", &alg::last_pivot_error, "The largest per-edge relative pivot error observed across every engine on the most recent step()/run().");
    cls.def("converged", &alg::converged, "Whether every underlying engine converged on the most recent run().");

    cls.def("backend", [](const alg &)
            { return linalg::traits<backend>::label(); });

    python_bindings::bind_dtype<T>(cls);
    python_bindings::bind_copyable(cls);

    cls.doc() = R"mydelim(
        Multiset tree cross interpolation: applies single-set tree_cross_interpolation
        independently per set index (VECTOR mode, f(i,multi_index)) or per set pair (MATRIX
        mode, f(i,j,multi_index)) - every set/set-pair gets its own fully independent
        tree_cross_interpolation engine, reused entirely, not reimplemented.
        )mydelim";

    (void)sizeof(ms_ttn_type);
    (void)sizeof(ms_ttn_matrix_type);
}

template <typename real_type, typename backend>
void initialise_tci_types(py::module &m)
{
    using namespace ttns;
    using complex_type = std::complex<real_type>;

    initialise_pivot_strategy_enum(m);

#ifdef BUILD_REAL_TTN
    init_tci_options<real_type, backend>(m, "tci_options_real");
    init_tci<real_type, backend>(m, "tci_real");
    init_ms_ttn_matrix<real_type, backend>(m, "ms_ttn_matrix_real");
    init_ms_tci<real_type, backend>(m, "ms_tci_real");
#endif
    init_tci_options<complex_type, backend>(m, "tci_options_complex");
    init_tci<complex_type, backend>(m, "tci_complex");
    init_ms_ttn_matrix<complex_type, backend>(m, "ms_ttn_matrix_complex");
    init_ms_tci<complex_type, backend>(m, "ms_tci_complex");
}

#endif // PYTHON_BINDING_TCI_TPP
