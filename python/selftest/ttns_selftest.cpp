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

#include <ttns_lib/operators/multiset_sop_operator.hpp>
#include <ttns_lib/operators/sop_operator.hpp>

#include <pybind11/complex.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace pyttn_selftest
{
    using backend_type = linalg::blas_backend;
    using size_type = std::size_t;

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  Node lookup: sop_operator/multiset_sop_operator expose no node handle to Python, so    //
    //  every entry point below takes the operator plus the target node's id (the same ids     //
    //  sop_operator::bond_dimensions() already surfaces) and looks the tree_node up itself.   //
    ///////////////////////////////////////////////////////////////////////////////////////////

    template <typename T>
    static const typename ttns::sop_operator<T, backend_type>::node_type &find_node(const ttns::sop_operator<T, backend_type> &op, size_type node_id)
    {
        for (const auto &n : op.contraction_info())
        {
            if (n.id() == node_id)
            {
                return n;
            }
        }
        throw std::out_of_range("No node with id " + std::to_string(node_id) + " in this sop_operator's contraction_info tree.");
    }

    template <typename T>
    static const typename ttns::multiset_sop_operator<T, backend_type>::node_type &find_ms_node(const ttns::multiset_sop_operator<T, backend_type> &op, size_type node_id)
    {
        for (const auto &n : op.contraction_info())
        {
            if (n.id() == node_id)
            {
                return n;
            }
        }
        throw std::out_of_range("No node with id " + std::to_string(node_id) + " in this multiset_sop_operator's contraction_info tree.");
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  Conversion of pattern_group / term_chunk / term_incidence_entry / raw term data into   //
    //  plain Python containers (dicts of lists), so the test file needs no knowledge of the   //
    //  C++ types at all.                                                                      //
    ///////////////////////////////////////////////////////////////////////////////////////////

    static py::list groups_to_py(const std::vector<ttns::pattern_group> &groups)
    {
        py::list out;
        for (const auto &g : groups)
        {
            py::dict d;
            d["modes"] = g.modes;
            py::list members;
            for (const auto &m : g.members)
            {
                members.append(py::make_tuple(m[0], m[1]));
            }
            d["members"] = members;
            d["operand_index"] = g.operand_index;
            d["parent_index"] = g.parent_index;
            out.append(d);
        }
        return out;
    }

    static py::list identity_members_to_py(const std::vector<std::array<size_type, 2>> &members)
    {
        py::list out;
        for (const auto &m : members)
        {
            out.append(py::make_tuple(m[0], m[1]));
        }
        return out;
    }

    static py::list partition_to_py(const ttns::term_partition &part)
    {
        py::list out;
        for (const auto &c : part.chunks)
        {
            py::dict d;
            d["group"] = c.group;
            d["begin"] = c.begin;
            d["end"] = c.end;
            out.append(d);
        }
        return out;
    }

    static py::list incidence_to_py(const std::vector<ttns::term_incidence_entry> &inc)
    {
        py::list out;
        for (const auto &e : inc)
        {
            py::dict d;
            d["parent_indices"] = e.parent_indices;
            py::list ops;
            for (const auto &mc : e.child_operands)
            {
                ops.append(py::make_tuple(mc[0], mc[1]));
            }
            d["child_operands"] = ops;
            out.append(d);
        }
        return out;
    }

    // Raw term dump: the ground truth the test file recomputes its own
    // expected grouping from, independent of build_pattern_index() itself.
    template <typename T>
    static py::list raw_terms_to_py(const ttns::sparse_section<T> &sec)
    {
        py::list out;
        for (size_type ind = 0; ind < sec.nterms(); ++ind)
        {
            const auto &t = sec.term(ind);
            py::dict d;
            d["is_identity_spf"] = t.is_identity_spf();
            d["nspf_coeff"] = t.spf_coeff().size();
            d["is_identity_mf"] = t.is_identity_mf();

            py::list spf;
            for (size_type i = 0; i < t.nspf_terms(); ++i)
            {
                py::list subterm;
                for (const auto &mc : t.spf_indexing()[i])
                {
                    subterm.append(py::make_tuple(mc[0], mc[1]));
                }
                spf.append(subterm);
            }
            d["spf_indexing"] = spf;

            py::list mf;
            for (size_type it = 0; it < t.nmf_terms(); ++it)
            {
                const auto &mfi = t.mf_indexing()[it];
                py::dict md;
                md["parent_index"] = mfi.parent_index();
                py::list sib;
                for (const auto &mc : mfi.sibling_indices())
                {
                    sib.append(py::make_tuple(mc[0], mc[1]));
                }
                md["sibling_indices"] = sib;
                mf.append(md);
            }
            d["mf_indexing"] = mf;

            out.append(d);
        }
        return out;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  Templated implementations, instantiated below for real (double) and complex           //
    //  (std::complex<double>) coefficients - the blas backend is enough to exercise the       //
    //  index; it holds no backend-resident state at all.                                      //
    ///////////////////////////////////////////////////////////////////////////////////////////

    template <typename T>
    static size_type node_count_impl(const ttns::sop_operator<T, backend_type> &op)
    {
        size_type n = 0;
        for (const auto &node : op.contraction_info())
        {
            (void)node;
            ++n;
        }
        return n;
    }

    template <typename T>
    static bool is_leaf_impl(const ttns::sop_operator<T, backend_type> &op, size_type node_id)
    {
        return find_node(op, node_id).is_leaf();
    }

    template <typename T>
    static py::object parent_id_impl(const ttns::sop_operator<T, backend_type> &op, size_type node_id)
    {
        const auto &n = find_node(op, node_id);
        if (n.is_root())
        {
            return py::none();
        }
        return py::cast(n.parent().id());
    }

    template <typename T>
    static std::vector<size_type> children_ids_impl(const ttns::sop_operator<T, backend_type> &op, size_type node_id)
    {
        const auto &n = find_node(op, node_id);
        std::vector<size_type> out;
        out.reserve(n.size());
        for (size_type i = 0; i < n.size(); ++i)
        {
            out.push_back(n[i].id());
        }
        return out;
    }

    template <typename T>
    static size_type nterms_sparse_impl(const ttns::sop_operator<T, backend_type> &op, size_type node_id)
    {
        return find_node(op, node_id)().sparse().nterms();
    }

    // Only legal on a leaf: the index into that mode's own operator list
    // (sop_operator::operators(leaf_index)/nterms(leaf_index)) that a leaf
    // node's spf_indexing()/child_operands "cri" actually refers to - a
    // completely different numbering from the tree's own node ids.
    template <typename T>
    static size_type leaf_index_impl(const ttns::sop_operator<T, backend_type> &op, size_type node_id)
    {
        return find_node(op, node_id).leaf_index();
    }

    template <typename T>
    static bool has_pattern_index_impl(const ttns::sop_operator<T, backend_type> &op, size_type node_id)
    {
        return find_node(op, node_id)().sparse().has_pattern_index();
    }

    template <typename T>
    static py::list raw_terms_impl(const ttns::sop_operator<T, backend_type> &op, size_type node_id)
    {
        return raw_terms_to_py(find_node(op, node_id)().sparse());
    }

    template <typename T>
    static py::list pattern_groups_impl(const ttns::sop_operator<T, backend_type> &op, size_type node_id)
    {
        return groups_to_py(find_node(op, node_id)().sparse().pattern_groups());
    }

    template <typename T>
    static py::list mf_pattern_groups_impl(const ttns::sop_operator<T, backend_type> &op, size_type node_id)
    {
        return groups_to_py(find_node(op, node_id)().sparse().mf_pattern_groups());
    }

    template <typename T>
    static py::list identity_spf_members_impl(const ttns::sop_operator<T, backend_type> &op, size_type node_id)
    {
        return identity_members_to_py(find_node(op, node_id)().sparse().identity_spf_members());
    }

    template <typename T>
    static py::list identity_mf_members_impl(const ttns::sop_operator<T, backend_type> &op, size_type node_id)
    {
        return identity_members_to_py(find_node(op, node_id)().sparse().identity_mf_members());
    }

    template <typename T>
    static py::list term_partition_impl(const ttns::sop_operator<T, backend_type> &op, size_type node_id, size_type batch_size)
    {
        return partition_to_py(find_node(op, node_id)().sparse().partition(batch_size));
    }

    template <typename T>
    static py::list mf_term_partition_impl(const ttns::sop_operator<T, backend_type> &op, size_type node_id, size_type batch_size)
    {
        return partition_to_py(find_node(op, node_id)().sparse().mf_partition(batch_size));
    }

    template <typename T>
    static py::list term_incidence_impl(const ttns::sop_operator<T, backend_type> &op, size_type node_id)
    {
        return incidence_to_py(find_node(op, node_id)().sparse().term_incidence());
    }

    // -- multiset: pattern_groups only, for the common-diagonal sharing check --

    template <typename T>
    static size_type ms_node_count_impl(const ttns::multiset_sop_operator<T, backend_type> &op)
    {
        size_type n = 0;
        for (const auto &node : op.contraction_info())
        {
            (void)node;
            ++n;
        }
        return n;
    }

    template <typename T>
    static py::list ms_pattern_groups_impl(const ttns::multiset_sop_operator<T, backend_type> &op, size_type node_id, size_type row, size_type col)
    {
        const auto &n = find_ms_node(op, node_id);
        return groups_to_py(n()[row][col].sparse().pattern_groups());
    }

    template <typename T>
    static bool ms_shares_payload_impl(const ttns::multiset_sop_operator<T, backend_type> &op, size_type node_id, size_type row_a, size_type col_a, size_type row_b, size_type col_b)
    {
        const auto &n = find_ms_node(op, node_id);
        const auto &a = n()[row_a][col_a];
        const auto &b = n()[row_b][col_b];
        // payload_shared() only tells us OUR side has an alias somewhere; the
        // pattern index equality check in Python is the real assertion, this
        // is just a fast sanity hint available from C++.
        return a.payload_shared() && b.payload_shared();
    }

} // namespace pyttn_selftest

PYBIND11_MODULE(_ttns_selftest, m)
{
    using namespace pyttn_selftest;

    m.doc() = R"mydelim(
        Opt-in C++ selftest battery exposing sop_operator's sparse-section term
        structure and G1 pattern index to Python.

        This module is a test hook, not part of the public pyTTN API.  It is only
        built when pyttn is configured with PYTTN_BUILD_SELFTEST=1 (see
        python/CMakeLists.txt), and is only ever imported from
        tests/pyttn/operators/test_pattern_index.py.

        Every function here takes a `sop_operator_real`/`sop_operator_complex` (or
        `multiset_sop_operator_*`) object built the ordinary way through the pyttn
        API, plus a node id - the tree node ids `sop_operator.bond_dimensions()`
        already reports keyed by, i.e. `contraction_info()`'s own `tree_node::id()`
        - and returns that node's sparse_section term data as plain Python
        containers (lists/dicts/tuples), independent of docs/design/
        tensor_contraction_redesign.md section 14's pattern_group/term_chunk/
        term_incidence_entry C++ types.
        )mydelim";

    m.def("node_count", &node_count_impl<double>);
    m.def("node_count", &node_count_impl<std::complex<double>>);

    m.def("is_leaf", &is_leaf_impl<double>, py::arg("op"), py::arg("node"));
    m.def("is_leaf", &is_leaf_impl<std::complex<double>>, py::arg("op"), py::arg("node"));

    m.def("parent_id", &parent_id_impl<double>, py::arg("op"), py::arg("node"));
    m.def("parent_id", &parent_id_impl<std::complex<double>>, py::arg("op"), py::arg("node"));

    m.def("children_ids", &children_ids_impl<double>, py::arg("op"), py::arg("node"));
    m.def("children_ids", &children_ids_impl<std::complex<double>>, py::arg("op"), py::arg("node"));

    m.def("nterms_sparse", &nterms_sparse_impl<double>, py::arg("op"), py::arg("node"));
    m.def("nterms_sparse", &nterms_sparse_impl<std::complex<double>>, py::arg("op"), py::arg("node"));

    m.def("leaf_index", &leaf_index_impl<double>, py::arg("op"), py::arg("node"),
          "The leaf's own index into sop_operator.nterms()/.operators() - only legal when is_leaf(op, node).");
    m.def("leaf_index", &leaf_index_impl<std::complex<double>>, py::arg("op"), py::arg("node"));

    m.def("has_pattern_index", &has_pattern_index_impl<double>, py::arg("op"), py::arg("node"));
    m.def("has_pattern_index", &has_pattern_index_impl<std::complex<double>>, py::arg("op"), py::arg("node"));

    m.def("raw_terms", &raw_terms_impl<double>, py::arg("op"), py::arg("node"),
          R"mydelim(
        The node's sparse terms exactly as operator_contraction_info stores them:
        one entry per term with `is_identity_spf`, `is_identity_mf`,
        `spf_indexing` (list of sub-terms, each a list of `(mode, cri)` pairs) and
        `mf_indexing` (list of `{parent_index, sibling_indices}`, each
        `sibling_indices` a list of `(mode, cri)` pairs).

        This is the ground truth the pattern index is built from - independent of
        `pattern_groups`/`mf_pattern_groups`/`term_partition`/`term_incidence`, so
        a test can recompute the expected grouping in Python and compare, rather
        than trusting the index's own bookkeeping.

        :param op: A `sop_operator_real`/`sop_operator_complex` object.
        :param node: A node id from `op`'s `contraction_info()` tree.
        :return: One dict per sparse term, in local (`ind`) order.
        :rtype: list[dict]
        )mydelim");
    m.def("raw_terms", &raw_terms_impl<std::complex<double>>, py::arg("op"), py::arg("node"));

    m.def("pattern_groups", &pattern_groups_impl<double>, py::arg("op"), py::arg("node"),
          R"mydelim(
        The node's spf-side pattern index (sparse_section::pattern_groups()).

        Every non-identity sub-term of `spf_indexing()` (a `(ind, i)` pair) is
        grouped with every other sub-term sharing the same ascending,
        identity-pruned mode list.  Sub-terms whose mode list is empty (every
        mode collapsed to the identity) are never grouped - see
        `identity_spf_members`.

        :param op: A `sop_operator_real`/`sop_operator_complex` object.
        :param node: A node id from `op`'s `contraction_info()` tree.
        :return: One dict per group: `modes` (list[int]), `members`
            (list[tuple[int, int]] of `(ind, i)`), `operand_index` (list[int],
            length `len(members) * len(modes)`, row major - `operand_index[m *
            len(modes) + k]` is the `cri` member `m` uses at `modes[k]`).
            `parent_index` is present but meaningless here (always 0).
        :rtype: list[dict]
        )mydelim");
    m.def("pattern_groups", &pattern_groups_impl<std::complex<double>>, py::arg("op"), py::arg("node"));

    m.def("mf_pattern_groups", &mf_pattern_groups_impl<double>, py::arg("op"), py::arg("node"),
          R"mydelim(
        The node's mf-side pattern index (sparse_section::mf_pattern_groups()).

        Every non-identity sub-term of `mf_indexing()` (a `(ind, it)` pair) is
        grouped with every other sub-term sharing the same `(sibling mode list,
        parent_index)` pair.  Sub-terms with no siblings (an empty
        `sibling_indices`) are never grouped - see `identity_mf_members`.

        :return: As `pattern_groups`, plus a meaningful `parent_index` per group.
        :rtype: list[dict]
        )mydelim");
    m.def("mf_pattern_groups", &mf_pattern_groups_impl<std::complex<double>>, py::arg("op"), py::arg("node"));

    m.def("identity_spf_members", &identity_spf_members_impl<double>, py::arg("op"), py::arg("node"));
    m.def("identity_spf_members", &identity_spf_members_impl<std::complex<double>>, py::arg("op"), py::arg("node"));

    m.def("identity_mf_members", &identity_mf_members_impl<double>, py::arg("op"), py::arg("node"));
    m.def("identity_mf_members", &identity_mf_members_impl<std::complex<double>>, py::arg("op"), py::arg("node"));

    m.def("term_partition", &term_partition_impl<double>, py::arg("op"), py::arg("node"), py::arg("batch_size"),
          R"mydelim(
        sparse_section::partition(batch_size) for this node: pattern_groups()
        (plus the identity spf members, as pseudo group `len(pattern_groups())`)
        chunked into batch dispatch units of at most `batch_size` members each.

        :return: One dict per chunk: `group`, `begin`, `end` (a member range
            `[begin, end)` into `pattern_groups()[group].members`, or into
            `identity_spf_members()` when `group == len(pattern_groups())`).
        :rtype: list[dict]
        )mydelim");
    m.def("term_partition", &term_partition_impl<std::complex<double>>, py::arg("op"), py::arg("node"), py::arg("batch_size"));

    m.def("mf_term_partition", &mf_term_partition_impl<double>, py::arg("op"), py::arg("node"), py::arg("batch_size"),
          "As term_partition, but sparse_section::mf_partition(batch_size) over mf_pattern_groups().");
    m.def("mf_term_partition", &mf_term_partition_impl<std::complex<double>>, py::arg("op"), py::arg("node"), py::arg("batch_size"));

    m.def("term_incidence", &term_incidence_impl<double>, py::arg("op"), py::arg("node"),
          R"mydelim(
        sparse_section::term_incidence() for this node: per local sparse term
        `ind`, the parent-side mf indices it feeds and the child operands it
        consumes.

        :return: One dict per sparse term, in `ind` order: `parent_indices`
            (sorted list[int], the union of `mf_indexing()[it].parent_index()`
            over `it`) and `child_operands` (sorted list[tuple[int, int]], the
            union of `spf_indexing()[i]` over `i`, each a `(mode, cri)` pair).
        :rtype: list[dict]
        )mydelim");
    m.def("term_incidence", &term_incidence_impl<std::complex<double>>, py::arg("op"), py::arg("node"));

    // -- multiset common-diagonal sharing check --

    m.def("ms_node_count", &ms_node_count_impl<double>);
    m.def("ms_node_count", &ms_node_count_impl<std::complex<double>>);

    m.def("ms_pattern_groups", &ms_pattern_groups_impl<double>, py::arg("op"), py::arg("node"), py::arg("row"), py::arg("col"),
          R"mydelim(
        As `pattern_groups`, for block `(row, col)` of a `multiset_sop_operator`.

        Common-diagonal blocks (constructed from one shared `common_diagonal` SOP)
        alias their whole sparse_section payload (sttn_node_data::share_payload_from,
        a shared_ptr assignment) rather than copying it, so two diagonal blocks'
        pattern index is not just equal but the literal same object - built once.

        :param op: A `multiset_sop_operator_real`/`multiset_sop_operator_complex` object.
        :param node: A node id from `op`'s `contraction_info()` tree.
        :param row: The set-pair row index.
        :param col: The set-pair column index.
        :rtype: list[dict]
        )mydelim");
    m.def("ms_pattern_groups", &ms_pattern_groups_impl<std::complex<double>>, py::arg("op"), py::arg("node"), py::arg("row"), py::arg("col"));

    m.def("ms_shares_payload", &ms_shares_payload_impl<double>, py::arg("op"), py::arg("node"), py::arg("row_a"), py::arg("col_a"), py::arg("row_b"), py::arg("col_b"));
    m.def("ms_shares_payload", &ms_shares_payload_impl<std::complex<double>>, py::arg("op"), py::arg("node"), py::arg("row_a"), py::arg("col_a"), py::arg("row_b"), py::arg("col_b"));
}
