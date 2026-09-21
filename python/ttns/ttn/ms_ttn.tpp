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

#ifndef PYTHON_BINDING_MS_TTN_TPP
#define PYTHON_BINDING_MS_TTN_TPP

#include "ms_ttn.hpp"
#include "residency_bindings.hpp"
#include "../../../ttnpp/ttns_lib/observables/matrix_element.hpp"
namespace py = pybind11;

template <typename T, typename backend>
void init_msttn(py::module &m, const std::string &label)
{
    using namespace ttns;
    using numpy_type = typename linalg::numpy_converter<T>::type;
    using conv = linalg::pybuffer_converter<backend>;

    using real_type = typename linalg::get_real_type<T>::type;
    using size_type = typename linalg::traits<backend>::size_type;

#ifdef PYTTN_BUILD_CUDA
     using otherbackend = typename other_backend<backend>::type;
#endif

    using _msttn = ms_ttn<T, backend>;
    using _msttn_node = typename _msttn::node_type;
    using _msttn_node_data = multiset_node_data<T, backend>;
    using _msttn_slice = multiset_ttn_slice<T, backend, false>;
    using _mssop = multiset_sop_operator<T, backend>;
    using _msttnExpression = msttnExpression<T, backend>;
    using _ms_ttn_scal_op = ms_ttn_scal_op<T, backend>;
    using _ms_sop_ttn_contraction_term = ms_sop_ttn_contraction_term<T, backend>;
    // using _msttn_slice_real = multiset_ttn_slice<real_type, backend, false>;

    py::class_<_msttn_node>(m, (std::string("ms_ttn_node_") + label).c_str())
        .def(py::init())
        .def("data", static_cast<_msttn_node_data &(_msttn_node::*)()>(&_msttn_node::operator()))
        .def("data", static_cast<const _msttn_node_data &(_msttn_node::*)() const>(&_msttn_node::operator()))
        .def("__call__", static_cast<_msttn_node_data &(_msttn_node::*)()>(&_msttn_node::operator()))
        .def("__call__", static_cast<const _msttn_node_data &(_msttn_node::*)() const>(&_msttn_node::operator()))
        .def("is_root", &_msttn_node::is_root)
        .def("is_leaf", &_msttn_node::is_leaf)
        // mirrors ttn_node.is_frozen, so the freeze_saturated_nodes state of a multiset tree is inspectable from python too.
        .def("is_frozen", &_msttn_node::is_frozen, "Whether this node is currently frozen by the freeze_saturated_nodes optimisation, i.e. whether its site update, orthogonality shift, subspace expansion and environment updates are all being skipped.")
        .def("complex_dtype", [](const _msttn_node &)
             { return !std::is_same<T, real_type>::value; })
        .def_property_readonly("dtype", [](const  _msttn_node &){
               if constexpr (std::is_same<T, real_type>::value){return py::dtype::of<real_type>();}
               else{return py::dtype::of<T>();} })

        .def("conj", &_msttn_node::conj)
        .def("nmodes", &_msttn_node::size)

        .def("__len__", &_msttn_node::size)
        .def("__str__", [](const _msttn_node &o)
             {std::ostringstream oss; oss << o; return oss.str(); })

        .def("child", [](_msttn_node &i, size_t ind)
              { return i.at(ind); }, py::return_value_policy::reference, py::keep_alive<0, 1>())
        .def("__getitem__", [](_msttn_node &i, size_t ind)
              { return i.at(ind); }, py::return_value_policy::reference, py::keep_alive<0, 1>())
        .def(
            "__iter__",
            [](_msttn_node &s)
            { return py::make_iterator(s.begin(), s.end()); },
            py::keep_alive<0, 1>())
        .def("backend", [](const _msttn_node &)
             { return linalg::traits<backend>::label(); });

    // TODO: Figure out why the commented out assign functions don't compile
    using sobj_type = typename _msttn_slice::obj_type;
    auto msttn_slice_cls = py::class_<_msttn_slice>(m, (std::string("ms_ttn_slice_") + label).c_str());
    //the residency policy is owned by the parent ms_ttn; a slice only reads it
    bind_residency_policy_readonly(msttn_slice_cls);
    msttn_slice_cls
        .def(py::init<sobj_type, size_type>())
        .def(py::init<const _msttn_slice &>())
        .def("assign", static_cast<_msttn_slice &(_msttn_slice::*)(const ttn<real_type, backend> &)>(&_msttn_slice::template operator= <real_type, backend>))
        .def("assign", static_cast<_msttn_slice &(_msttn_slice::*)(const ttn<T, backend> &)>(&_msttn_slice::template operator= <T, backend>))
        //.def("assign", static_cast<_msttn_slice& (_msttn_slice::*)(const _msttn_slice_real&)>(&_msttn_slice::template operator=<real_type, backend>))
        //.def("assign", static_cast<_msttn_slice& (_msttn_slice::*)(const _msttn_slice&)>(&_msttn_slice::template operator=<T, backend>))
        .def("complex_dtype", [](const _msttn_slice &)
             { return !std::is_same<T, real_type>::value; })
         .def_property_readonly("dtype", [](const  _msttn_slice &){
               if constexpr (std::is_same<T, real_type>::value){return py::dtype::of<real_type>();}
               else{return py::dtype::of<T>();} })
        .def("nset", &_msttn_slice::nset)
        .def("backend", [](const _msttn_slice &)
             { return linalg::traits<backend>::label(); });

    // expose the ttn node class.  This is our core tensor network object.
    auto msttn_cls = py::class_<_msttn>(m, (std::string("ms_ttn_") + label).c_str());
    //the heterogeneous residency placement policy, which the state owns
    bind_residency_policy(msttn_cls);
    msttn_cls
        .def(py::init<const _msttn &>())
#ifdef BUILD_REAL_TTN
        .def(py::init<const ms_ttn<real_type, backend> &>())
#endif
#ifdef PYTTN_BUILD_CUDA
         //.def(py::init<const ms_ttn<T, otherbackend> &>())
#ifdef BUILD_REAL_TTN
         .def(py::init<const ms_ttn<real_type, otherbackend> &>())
#endif
#endif

        .def(py::init<size_t, const ntree<size_t> &, bool, bool, bool>(), py::arg(), py::arg(), py::arg("collapse_bond_matrices") = true, py::arg("purification") = false, py::arg("allocate_full") = true)
        .def(py::init<size_t, const ntree<size_t> &, const ntree<size_t> &, bool, bool, bool>(), py::arg(), py::arg(), py::arg(), py::arg("collapse_bond_matrices") = true, py::arg("purification") = false, py::arg("allocate_full") = true)
        .def(py::init<size_t, const std::string &, bool, bool, bool>(), py::arg(), py::arg(), py::arg("collapse_bond_matrices") = true, py::arg("purification") = false, py::arg("allocate_full") = true)
        .def(py::init<size_t, const std::string &, const std::string, bool, bool, bool>(), py::arg(), py::arg(), py::arg(), py::arg("collapse_bond_matrices") = true, py::arg("purification") = false, py::arg("allocate_full") = true, R"mydelim(
            For details see :class:`ms_ttn_dtype`

            :param allocate_full: Whether every set of every node allocates its full capacity-tree shape up front (True, the default - the behaviour pyTTN has always had) or only its initial occupied shape, growing geometrically towards that maximum as the bonds grow (False).  Lazy allocation makes an adaptive run in a large capacity tree pay only for the bond dimensions it has actually reached, at the cost of a bounded number of value-preserving reallocations per node.  Note that a numpy array returned by ``as_matrix()`` is invalidated by such a reallocation, so it must be re-fetched after any operation that can grow a bond.
            :type allocate_full: bool, optional

            )mydelim")

        .def("complex_dtype", [](const _msttn &)
             { return !std::is_same<T, real_type>::value; })
         .def_property_readonly("dtype", [](const  _msttn &){
               if constexpr (std::is_same<T, real_type>::value){return py::dtype::of<real_type>();}
               else{return py::dtype::of<T>();} })
        .def("assign", [](_msttn &o, const _msttn &i)
             { o = i; })
        //.def("assign", &_msttn::template operator=<real_type, backend> )
        .def("__copy__", [](const _msttn &o)
             { return _msttn(o); })
        .def("__deepcopy__", [](const _msttn &o, py::dict)
             { return _msttn(o); }, py::arg("memo"))

        .def("slice", static_cast<_msttn_slice (_msttn::*)(size_t)>(&_msttn::slice))

#ifdef BUILD_REAL_TTN
        .def("assign_slice", static_cast<void (_msttn::*)(size_type, const ttn<real_type, backend> &)>(&_msttn::template set_slice<real_type, backend>))
#endif
        .def("assign_slice", static_cast<void (_msttn::*)(size_type, const ttn<T, backend> &)>(&_msttn::template set_slice<T, backend>))
        //.def("assign_slice", static_cast<void (_msttn::*)(size_type, const _msttn_slice_real&)>(&_msttn::template set_slice<real_type, backend>))
        //.def("assign_slice", static_cast<void (_msttn::*)(size_type, const _msttn_slice&)>(&_msttn::template set_slice<T, backend>))
        .def("bonds", [](const _msttn &o)
             {std::vector<std::pair<int, int>> edges; o.get_edges(edges); return edges; })

        .def("bond_dimensions", &_msttn::bond_dimensions)
        .def("bond_dimensions", [](const _msttn &o)
             {typename _msttn::hrank_info res;  o.bond_dimensions(res);   return res; })

        .def_property_readonly("allocate_full", [](const _msttn &o)
             { return o.allocate_full(); }, R"mydelim(
            :returns: Whether every set of every node of the tree holds its storage at its logical maximum - the shape set by the capacity tree - rather than growing it on demand.  True for a tree constructed with allocate_full=True (the default) and for one unpickled from such a tree; False as soon as any set of any node is lazily allocated.  Read only: the flag is fixed when the tree is built.
            :rtype: bool

            )mydelim")
        .def_property("growth_factor", [](const _msttn &o)
             { return o.growth_factor(); }, [](_msttn &o, double f)
             { o.set_growth_factor(f); }, R"mydelim(
            The factor by which a lazily allocated node's capacity is multiplied each time it has to grow (default 2.0, must be at least 1.0).  Setting it stamps every set of every node of the tree.  Ignored entirely while allocate_full is True.

            )mydelim")
        .def_property("minimum_truncated_bond", [](const _msttn &o)
              { return o.minimum_truncated_bond(); }, [](_msttn &o, size_t n)
              { o.set_minimum_truncated_bond(n); }, R"mydelim(
            The narrowest bond a truncation of this state may leave, where the matricisation it
            decomposes has the rows to complete the padded columns to an orthonormal set.  The
            default of 2 keeps room for a subspace expansion to grow a bond back; an algorithm that
            wants a bond of one where the state needs only one, such as a tempo memory chain, sets
            it to 1.

            )mydelim")
        .def_property("decomposition_mode", [](const _msttn &o)
             { return o.orthogonality_engine().decomposition_mode(); }, [](_msttn &o, orthogonality::decomposition_mode m)
             { o.orthogonality_engine().decomposition_mode() = m; }, R"mydelim(
            How the orthogonality sweeps factorise a node tensor (unit G-svd).  ``decomposition_mode.qr_first`` (the default) has the cuda backend Householder-QR a tall site matrix and SVD only the small R, and skips the singular values altogether (a QR alone) on a bond that is already at capacity when no truncation, bond cap, or subspace expansion can read them; ``decomposition_mode.gesvd`` restores the single whole-matrix cuSOLVER gesvd.  The blas backend's LAPACK gesvd already QR-preprocesses, so the setting changes nothing there.

            )mydelim")
        .def("total_capacity", [](const _msttn &o)
             { return o.total_capacity(); }, R"mydelim(
            :returns: The total number of tensor elements PHYSICALLY allocated across the tree, summed over every set of every node.  Equal to total_max_capacity() when allocate_full is True.
            :rtype: int

            )mydelim")
        .def("total_max_capacity", [](const _msttn &o)
             { return o.total_max_capacity(); }, R"mydelim(
            :returns: The total number of tensor elements the tree would occupy with every set of every node at its logical maximum shape - what a tree built with allocate_full=True costs from construction.
            :rtype: int

            )mydelim")
        .def("node_capacities", [](const _msttn &o)
             {
                   std::vector<size_t> res;
                   res.reserve(o.size());
                   for (const auto &a : o)
                   {
                       res.push_back(static_cast<size_t>(a.total_capacity()));
                   }
                   return res; }, R"mydelim(
            :returns: The physically allocated capacity of each node - summed over that node's sets - in the tree's node traversal order (the same order as :meth:`node`).
            :rtype: list[int]

            )mydelim")

        .def("bond_capacities", &_msttn::bond_capacities)
        .def("bond_capacities", [](const _msttn &o)
             {typename _msttn::hrank_info res;  o.bond_capacities(res);   return res; })

        .def("resize", static_cast<void (_msttn::*)(const ntree<size_t, std::allocator<size_t>> &, size_t, bool, bool, bool, bool)>(&_msttn::resize), py::arg(), py::arg(), py::arg("collapse_bond_matrices") = true, py::arg("purification") = false, py::arg("ttndo") = false, py::arg("allocate_full") = true)
        .def("resize", static_cast<void (_msttn::*)(const ntree<size_t, std::allocator<size_t>> &, const ntree<size_t, std::allocator<size_t>> &, size_t, bool, bool, bool, bool)>(&_msttn::resize), py::arg(), py::arg(), py::arg(), py::arg("collapse_bond_matrices") = true, py::arg("purification") = false, py::arg("ttndo") = false, py::arg("allocate_full") = true)
        .def("resize", static_cast<void (_msttn::*)(const std::string &, size_t, bool, bool, bool, bool)>(&_msttn::resize), py::arg(), py::arg(), py::arg("collapse_bond_matrices") = true, py::arg("purification") = false, py::arg("ttndo") = false, py::arg("allocate_full") = true)
        .def("resize", static_cast<void (_msttn::*)(const std::string &, const std::string &, size_t, bool, bool, bool, bool)>(&_msttn::resize), py::arg(), py::arg(), py::arg(), py::arg("collapse_bond_matrices") = true, py::arg("purification") = false, py::arg("ttndo") = false, py::arg("allocate_full") = true)
        .def("set_seed", &_msttn::template set_seed<int>)
        .def("reset_orthogonality_centre", &_msttn::reset_orthogonality_centre)

        .def("set_state", &_msttn::template set_state<int>, py::arg(), py::arg("random_primitive") = false, py::arg("random_internal") = true)
        .def("set_state", &_msttn::template set_state<size_t>, py::arg(), py::arg("random_primitive") = false, py::arg("random_internal") = true)

        .def("set_state", &_msttn::template set_state<numpy_type, int>, py::arg(), py::arg(), py::arg("random_primitive") = false, py::arg("random_internal") = true)
        .def("set_state", &_msttn::template set_state<numpy_type, size_t>, py::arg(), py::arg(), py::arg("random_primitive") = false, py::arg("random_internal") = true)

        .def("set_state", &_msttn::template set_state<real_type, int>, py::arg(), py::arg(), py::arg("random_primitive") = false, py::arg("random_internal") = true)
        .def("set_state", &_msttn::template set_state<real_type, size_t>, py::arg(), py::arg(), py::arg("random_primitive") = false, py::arg("random_internal") = true)
        .def("set_state_purification", &_msttn::template set_state<int>, py::arg(), py::arg("random_primitive") = false, py::arg("random_internal") = true)
        .def("set_state_purification", &_msttn::template set_state<size_t>, py::arg(), py::arg("random_primitive") = false, py::arg("random_internal") = true)

        .def("set_product", [](_msttn &self, size_t sind, std::vector<py::buffer> &ps, bool random_internal)
             {
                                std::vector<linalg::vector<T, backend>> _ps(ps.size());
                                for(size_t i = 0; i < ps.size(); ++i)
                                {
                                    conv::copy_to_tensor(ps[i], _ps[i]);
                                }
                                self.set_product(sind, _ps, random_internal); }, py::arg(), py::arg(), py::arg("random_internal") = true, "For details see :meth:`pyttn.ms_ttn_dtype.set_product`")
        .def("set_product", [](_msttn &self, std::vector<T> &coeff, std::vector<std::vector<py::buffer>> &ps, bool random_internal)
             {
                                std::vector<std::vector<linalg::vector<T, backend>>> _ps(ps.size());
                                for(size_t i = 0; i < ps.size(); ++i)
                                {
                                    _ps[i].resize(ps[i].size());
                                    for(size_t j = 0; j < ps[i].size(); ++j)
                                    {
                                        conv::copy_to_tensor(ps[i][j], _ps[i][j]);
                                    }
                                }
                                self.set_product(coeff, _ps, random_internal); }, py::arg(), py::arg(), py::arg("random_internal") = true, "For details see :meth:`pyttn.ms_ttn_dtype.set_product`")

        .def("__imul__", [](_msttn &a, const real_type &b)
             { return a *= b; })
        .def("__imul__", [](_msttn &a, const numpy_type &b)
             { return a *= T(b); })
        .def("__idiv__", [](_msttn &a, const real_type &b)
             { return a *= b; })
        .def("__idiv__", [](_msttn &a, const numpy_type &b)
             { return a *= T(b); })

        .def("__add__", [](const _msttn &a, const _msttn &b) -> py::object
             {
                  _msttnExpression expr = a + b;
                  if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                  _msttn r; expr.evaluate(r); return py::cast(r);
             }, "Returns a+b - a concrete ms_ttn by default, or a lazy msttnExpression inside a pyttn.lazy() scope.")
        .def("__sub__", [](const _msttn &a, const _msttn &b) -> py::object
             {
                  _msttnExpression expr = a - b;
                  if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                  _msttn r; expr.evaluate(r); return py::cast(r);
             }, "Returns a-b - a concrete ms_ttn by default, or a lazy msttnExpression inside a pyttn.lazy() scope.")
        .def("__add__", [](const _msttn &a, const _msttnExpression &b) -> py::object
             {
                  _msttnExpression expr = a + b;
                  if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                  _msttn r; expr.evaluate(r); return py::cast(r);
             }, "Returns a+b - a concrete ms_ttn by default, or a lazy msttnExpression inside a pyttn.lazy() scope.")
        .def("__radd__", [](const _msttn &a, const _msttnExpression &b) -> py::object
             {
                  _msttnExpression expr = b + a;
                  if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                  _msttn r; expr.evaluate(r); return py::cast(r);
             }, "Returns b+a - a concrete ms_ttn by default, or a lazy msttnExpression inside a pyttn.lazy() scope.")
        .def("__sub__", [](const _msttn &a, const _msttnExpression &b) -> py::object
             {
                  _msttnExpression expr = a - b;
                  if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                  _msttn r; expr.evaluate(r); return py::cast(r);
             }, "Returns a-b - a concrete ms_ttn by default, or a lazy msttnExpression inside a pyttn.lazy() scope.")
        .def("__rsub__", [](const _msttn &a, const _msttnExpression &b) -> py::object
             {
                  _msttnExpression expr = b - a;
                  if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                  _msttn r; expr.evaluate(r); return py::cast(r);
             }, "Returns b-a - a concrete ms_ttn by default, or a lazy msttnExpression inside a pyttn.lazy() scope.")
        .def("__mul__", [](const _msttn &a, const real_type &b) -> py::object
             {
                  _msttnExpression expr; expr += _ms_ttn_scal_op(a, T(b));
                  if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                  _msttn r; expr.evaluate(r); return py::cast(r);
             }, "Returns a*b - a concrete ms_ttn by default, or a lazy msttnExpression inside a pyttn.lazy() scope.")
        .def("__mul__", [](const _msttn &a, const numpy_type &b) -> py::object
             {
                  _msttnExpression expr; expr += _ms_ttn_scal_op(a, T(b));
                  if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                  _msttn r; expr.evaluate(r); return py::cast(r);
             }, "For details see :meth:`pyttn.ms_ttn_dtype.__mul__`")
        .def("__rmul__", [](const _msttn &a, const real_type &b) -> py::object
             {
                  _msttnExpression expr; expr += _ms_ttn_scal_op(a, T(b));
                  if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                  _msttn r; expr.evaluate(r); return py::cast(r);
             }, "Returns b*a - a concrete ms_ttn by default, or a lazy msttnExpression inside a pyttn.lazy() scope.")
        .def("__rmul__", [](const _msttn &a, const numpy_type &b) -> py::object
             {
                  _msttnExpression expr; expr += _ms_ttn_scal_op(a, T(b));
                  if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                  _msttn r; expr.evaluate(r); return py::cast(r);
             }, "For details see :meth:`pyttn.ms_ttn_dtype.__rmul__`")
        .def("__matmul__", [](const _msttn &a, _mssop &op) -> py::object
             {
                  _msttnExpression expr; expr += _ms_sop_ttn_contraction_term(op, a);
                  if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                  _msttn r; expr.evaluate(r); return py::cast(r);
             }, "Returns a @ op - a concrete ms_ttn by default, or a lazy msttnExpression inside a pyttn.lazy() scope.")
        .def("__rmatmul__", [](const _msttn &a, _mssop &op) -> py::object
             {
                  _msttnExpression expr; expr += _ms_sop_ttn_contraction_term(op, a);
                  if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                  _msttn r; expr.evaluate(r); return py::cast(r);
             }, "For details see :meth:`pyttn.ms_ttn_dtype.__matmul__`")

        .def("conj", &_msttn::conj)
        .def("random", &_msttn::random)
        .def("zero", &_msttn::zero)

        .def("clear", &_msttn::clear)
        .def("__iter__", [](_msttn &s)
             { return py::make_iterator(s.begin(), s.end()); }, py::keep_alive<0, 1>())

        .def_property("nthreads", static_cast<size_type (_msttn::*)() const>(&_msttn::nthreads), [](_msttn &o, const size_type &i)
                      { o.nthreads() = i; })
        .def("mode_dimensions", [](const _msttn &o)
             { return o.mode_dimensions(); })
        .def("dim", [](const _msttn &o, size_t i)
             { return o.dim(i); })
        .def("nmodes", [](const _msttn &o)
             { return o.nmodes(); })
        .def("is_purification", [](const _msttn &o)
             { return o.is_purification(); })
        .def("ntensors", [](const _msttn &o)
             { return o.ntensors(); })
        .def("nsites", [](const _msttn &o)
             { return o.ntensors(); })
        .def("nset", [](const _msttn &o)
             { return o.nset(); })
        .def("nelems", [](const _msttn &o)
             { return o.nelems(); })
        .def("__len__", [](const _msttn &o)
             { return o.nmodes(); })

        /*
        //.def("compute_maximum_bond_entropy", &_msttn::compute_maximum_bond_entropy)
        //.def("maximum_bond_entropy", [](const _msttn& o){return o.maximum_bond_entropy();})
        //.def("bond_entropy", &_msttn::bond_entropy)
        //.def("minimum_bond_dimension", [](const _msttn& o){return o.minimum_bond_dimension();})
        */
        .def("maximum_bond_dimension", [](const _msttn &o)
             { return o.maximum_bond_dimension(); }, "For details see :meth:`pyttn.ttn_dtype.maximum_bond_dimension`")
        .def("maximum_bond_dimension_per_set", [](const _msttn &o)
             { return o.maximum_bond_dimension_per_set(); }, R"mydelim(
            The per-set analogue of maximum_bond_dimension(): the maximum bond
            dimension reached by each set variable, taken across every node in
            the tree.  Intended for diagnosing adaptive bond-dimension growth
            alongside set_weights() - correct behaviour is bond dimension
            growing largest for the most heavily-populated sets.

            :returns: The maximum bond dimension of each set, in set order.
            :rtype: list[int]
            )mydelim")
        .def("has_orthogonality_centre", [](const _msttn &o)
             { return o.has_orthogonality_centre(); })
        .def("orthogonality_centre", [](const _msttn &o)
             { return o.orthogonality_centre(); })
        .def("is_orthogonalised", [](const _msttn &o)
             { return o.is_orthogonalised(); })

        .def("force_set_orthogonality_centre", static_cast<void (_msttn::*)(size_t)>(&_msttn::force_set_orthogonality_centre))
        .def("force_set_orthogonality_centre", static_cast<void (_msttn::*)(const std::list<size_t> &)>(&_msttn::force_set_orthogonality_centre))
        .def("shift_orthogonality_centre", &_msttn::shift_orthogonality_centre, py::arg(), py::arg("tol") = 0, py::arg("nchi") = 0)
        .def("set_orthogonality_centre", static_cast<void (_msttn::*)(size_t, double, size_t)>(&_msttn::set_orthogonality_centre), py::arg(), py::arg("tol") = 0, py::arg("nchi") = 0)
        .def("set_orthogonality_centre", static_cast<void (_msttn::*)(const std::list<size_t> &, double, size_t)>(&_msttn::set_orthogonality_centre), py::arg(), py::arg("tol") = 0, py::arg("nchi") = 0)
        .def("orthogonalise", &_msttn::orthogonalise, py::arg("force") = false)
        .def("truncate", &_msttn::truncate, py::arg("tol") = 0, py::arg("nchi") = 0, py::arg("include_frozen") = false)

        .def("pad_to", [](_msttn &o, const ntree<size_t> &topology, bool collapse_bond_matrices)
             { o.pad_to(topology, collapse_bond_matrices); }, py::arg("topology"), py::arg("collapse_bond_matrices") = true)
        .def("pad_to", [](_msttn &o, const ntree<size_t> &topology, const ntree<size_t> &capacity, bool collapse_bond_matrices)
             { o.pad_to(topology, capacity, collapse_bond_matrices); }, py::arg("topology"), py::arg("capacity"), py::arg("collapse_bond_matrices") = true,
             "Grow every bond of this ms_ttn up to the bond dimensions a target tree of bond dimensions gives rise to, adding unoccupied orthonormal functions that leave the state it holds unchanged.\n\n"
             ":param topology: The tree of target bond dimensions, of the same topology and local dimensions as this ms_ttn\n"
             ":type topology: ntree\n"
             ":param capacity: The tree of bond capacities capping the target, the target tree itself when omitted\n"
             ":type capacity: ntree, optional\n"
             ":param collapse_bond_matrices: Whether the target tree is sanitised with its bond matrices collapsed, as construction does. (Default: True)\n"
             ":type collapse_bond_matrices: bool, optional")
        .def("pad_to", [](_msttn &o, const _msttn &other)
             { o.pad_to(static_cast<const ttn_base<multiset_node_data, T, backend> &>(other)); }, py::arg("other"),
             "Grow every bond of every set of this ms_ttn up to the bond dimensions another network of the same structure holds, adding unoccupied orthonormal functions that leave the state it holds unchanged.\n\n"
             ":param other: The network whose bond dimensions are the target\n"
             ":type other: ms_ttn_dtype")

        .def("generation", &_msttn::generation, "Monotonic counter bumped whenever this ms_ttn's tensor content/bond dimension changes - used by sweeping algorithms to detect out-of-band modification.")
        .def("mark_modified", &_msttn::mark_modified, "Explicitly signal that this ms_ttn's tensor content was changed by code this object cannot observe itself (e.g. direct mutation of a node-data reference obtained via .at()/.node()) - call after such a mutation so sweeping algorithms sharing this state correctly detect it as stale.")
        .def("refresh_frozen_state", [](_msttn &o)
             { o.refresh_true_dims_and_frozen_state(); }, "Recompute this ms_ttn's true subtree dimensions and freeze_saturated_nodes frozen flags from scratch, e.g. after a node tensor was resized outside the sweeping algorithm.")

        .def("normalise", &_msttn::normalise)
        .def("norm", &_msttn::norm)

        .def("__str__", [](const _msttn &o)
             {std::stringstream oss;   oss << o; return oss.str(); })

        .def("__setitem__", [](_msttn &i, size_t ind, const _msttn_node_data &o)
             {
                  // matches ttn's __setitem__ binding - overwriting a whole node's data must
                  // invalidate any tracked orthogonality centre, not just leave it stale.
                  i[ind]() = o;
                  i.reset_orthogonality_centre();
             })
        .def("__getitem__", [](_msttn &i, size_t ind) -> _msttn_node_data &
             { return i[ind](); }, py::return_value_policy::reference, py::keep_alive<0, 1>())

         .def("at", [](_msttn &i, const std::vector<size_t> &ind) -> _msttn_node_data &
              { return i.at(ind)(); }, py::return_value_policy::reference, py::keep_alive<0, 1>(), "For details see :meth:`pyttn.ttn_dtype.resize`")
         .def("node", [](_msttn &i, size_t ind) -> _msttn_node &
              { return i[ind]; }, py::return_value_policy::reference, py::keep_alive<0, 1>())
    
        // Unlike ttn.site_tensor, this deliberately keeps returning a list of *copies* of the
        // per-set matrices rather than views over the node's storage: the multiset node holds
        // one ttn_node_data per set, and the existing observable behaviour (an independent
        // snapshot the caller may mutate freely) is preserved here unchanged.
        .def("site_tensor", 
            [](_msttn& self, size_t i)
            {   
                std::vector<linalg::matrix<T, backend>> ret(self.nset());
                 for(size_t j = 0; j < self.nset(); ++j)
                {
                    CALL_AND_HANDLE(ret[j] = self.site_tensor(i)[j].as_matrix(), "Failed to set site tensor.");
                }
                return ret;
            })
        .def(
                "set_site_tensor",
                [](_msttn& self, size_t i, const std::vector<linalg::matrix<T>>& mats)
                {   
                    if(mats.size() != self.nset())
                    {
                        RAISE_EXCEPTION("Failed to set site tensor.");
                    }
                    else
                    {
                        for(size_t j = 0; j < mats.size(); ++j)
                        {
                            // resizing setter - the caller may hand in a differently shaped
                            // matrix, so this goes through the node's own set_matrix rather
                            // than through the fixed-shape view as_matrix() now returns.
                            CALL_AND_HANDLE(self.site_tensor(i)[j].set_matrix(mats[j]), "Failed to set site tensor.");
                        }
                    }
                }
            )
        .def(
                "set_site_tensor",
                [](_msttn& self, size_t i, std::vector<py::buffer>& mats)
                {
                    if(mats.size() != self.nset())
                    {
                        RAISE_EXCEPTION("Failed to set site tensor.");
                    }
                    else
                    {
                        for(size_t j = 0; j < mats.size(); ++j)
                        {
                            // copy_to_tensor resizes its destination, so it cannot target the
                            // node's fixed-shape view; stage the buffer in a matrix first.
                            linalg::matrix<T, backend> tmp;
                            CALL_AND_HANDLE(conv::copy_to_tensor(mats[j], tmp), "Failed to set site tensor.");
                            CALL_AND_HANDLE(self.site_tensor(i)[j].set_matrix(tmp), "Failed to set site tensor.");
                        }
                    }
                }
            )


        //.def(
        //        "measure_without_collapse",
        //        [](_msttn& o, size_t i)
        //        {
        //            std::vector<real_type> p0;
        //            o.measure_without_collapse(i, p0);
        //            return p0;
        //        }
        //    )
        //.def(
        //        "measure_all_without_collapse",
        //        [](_msttn& o)
        //        {
        //            std::vector<std::vector<real_type>> p0;
        //            o.measure_all_without_collapse(p0);
        //            return p0;
        //        }
        //    )
        //.def(
        //        "collapse_basis",
        //        [](_msttn& o, std::vector<linalg::matrix<T>>& U, bool truncate=true, real_type tol=real_type(0), size_t nchi=0)
        //        {
        //            std::vector<size_t> state;
        //            real_type p = o.collapse_basis(U, state, truncate, tol, nchi);
        //            return std::make_pair(p, state);
        //        },
        //        py::arg(), py::arg("truncate")=true, py::arg("tol") = real_type(0), py::arg("nchi") = 0
        //    )
        //.def(
        //        "collapse_basis",
        //        [](_msttn& o, std::vector<py::buffer>& U, bool truncate=true, real_type tol=real_type(0), size_t nchi=0)
        //        {
        //            std::vector<linalg::matrix<T>> Uop(U.size());
        //            for(size_t i = 0; i < U.size(); ++i)
        //            {
        //                conv::copy_to_tensor(U[i], Uop[i]);
        //            }
        //            std::vector<size_t> state;
        //            real_type p = o.collapse_basis(Uop, state, truncate, tol, nchi);
        //            return std::make_pair(p, state);
        //        },
        //        py::arg(), py::arg("truncate")=true, py::arg("tol") = real_type(0), py::arg("nchi") = 0
        //    )
        //.def(
        //        "collapse",
        //        [](_msttn& o, bool truncate=true, real_type tol=real_type(0), size_t nchi=0)
        //        {
        //            std::vector<size_t> state;
        //            real_type p = o.collapse(state, truncate, tol, nchi);
        //            return std::make_pair(p, state);
        //        },
        //        py::arg("truncate")=true, py::arg("tol") = real_type(0), py::arg("nchi") = 0
        //    )

        //.def(
        //        "apply_one_body_operator",
        //        [](_msttn& o, const linalg::matrix<T>& op, size_t index, bool shift_orthogonality){CALL_AND_RETHROW(return o.apply_one_body_operator(op, index, shift_orthogonality));},
        //        py::arg(), py::arg(), py::arg("shift_orthogonality") = true
        //    )
        //.def(
        //        "apply_one_body_operator",
        //        [](_msttn& o, py::buffer& op, size_t index, bool shift_orthogonality)
        //        {
        //            linalg::matrix<T> mt;
        //            conv::copy_to_tensor(op, mt);
        //            CALL_AND_RETHROW(return o.apply_one_body_operator(mt, index, shift_orthogonality));
        //        },
        //        py::arg(), py::arg(), py::arg("shift_orthogonality") = true
        //    )
        //.def(
        //        "apply_one_body_operator",
        //        [](_msttn& o, siteop& op, bool shift_orthogonality){CALL_AND_RETHROW(return o.apply_one_body_operator(op, shift_orthogonality));},
        //        py::arg(), py::arg("shift_orthogonality") = true
        //    )
        //.def(
        //        "apply_one_body_operator",
        //        [](_msttn& o, siteop& op, size_t index, bool shift_orthogonality){CALL_AND_RETHROW(return o.apply_one_body_operator(op, index, shift_orthogonality));},
        //        py::arg(), py::arg(), py::arg("shift_orthogonality") = true
        //    )
        //Increment with additional operators as they are bound.

        //ttn& apply_one_body_operator(const Op<T, backend>& op, bool shift_orthogonality = true)
        //ttn& apply_operator(const Op<T, backend>& op, real_type tol = real_type(0), size_type nchi=0)
        
        .def("backend", [](const _msttn &)
             { return linalg::traits<backend>::label(); })

        .def("todense", [](const _msttn &o)
             { linalg::matrix<T, backend> state; CALL_AND_RETHROW(to_dense(o, state)); return state; },
             "Contract every set of this ms_ttn down to its own dense amplitude vector, returned as one (nset, dim) matrix with the set index as the leading axis.")
        .def("set_weights", &_msttn::set_weights,
             "Return exact gauge-invariant physical squared norms for every multiset component.")

#ifdef CEREAL_LIBRARY_FOUND
         .def("save", 
            [](const _msttn & a, const std::string& ofname, bool as_binary){serialisation_utilities::save_obj(a, ofname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
        .def("load", 
            [](_msttn & a, const std::string& ifname, bool as_binary){serialisation_utilities::load_obj(a, ifname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
         .def(py::pickle(
            [](const _msttn& a){return serialisation_utilities::__getstate__(a);},
            [](py::tuple t){return serialisation_utilities::__setstate__<_msttn>(t);}
         ))
#endif             
             
             ;
}

template <typename real_type, typename backend>
void initialise_msttn_types(py::module &m)
{
    using complex_type = std::complex<real_type>;

#ifdef BUILD_REAL_TTN
    init_msttn<real_type, backend>(m, "real");
#endif
    init_msttn<complex_type, backend>(m, "complex");
}

#endif // PYTHON_BINDING_MS_TTN_TPP
