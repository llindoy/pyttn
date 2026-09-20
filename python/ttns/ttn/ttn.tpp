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

#ifndef PYTHON_BINDING_TTN_TPP
#define PYTHON_BINDING_TTN_TPP

#include "ttn.hpp"
#include <ttns_lib/ttn/roll_nodes.hpp>
#include "../../lazy_context.hpp"
#include "residency_bindings.hpp"
#include <ttns_lib/operators/apply_op.hpp>



namespace py = pybind11;

// Hand a ttn node's storage back to python.
//
// ttn_node_data::as_matrix() returns a persistent rank 2 *view* over the node's own buffer
// rather than the linalg::matrix base, so the old "return a reference to the bound matrix
// type" binding no longer applies (the view type is not registered with pybind, and never
// should be - it does not own its storage).  On the blas backend the buffer is ordinary host
// memory, so it is wrapped zero copy in a numpy array whose ``base`` is the owning python
// object; that keeps the owner alive for exactly as long as the array is, which is what the
// old ``py::keep_alive<0, 1>`` bought.  On the cuda backend the buffer is device memory that
// numpy cannot address, so the binding keeps precisely the behaviour it has today and returns
// a reference to the node's linalg::matrix base - the bound, but numpy-opaque, cuda matrix
// type.  Extracting a cuda node's tensor as an array therefore remains unsupported, as
// pyttn.testing documents.
// unit G-svd: the site decomposition mode enum, registered once per module by
// initialise_ttn (both the blas only and the cuda definitions call this) and read
// by the ttn / ms_ttn `decomposition_mode` properties.
inline void initialise_decomposition_mode_enum(py::module &m)
{
    py::enum_<ttns::orthogonality::decomposition_mode>(m, "decomposition_mode")
        .value("gesvd", ttns::orthogonality::decomposition_mode::gesvd, "One whole-matrix singular value decomposition per site decomposition (the pre G-svd behaviour).")
        .value("qr_first", ttns::orthogonality::decomposition_mode::qr_first, "Householder QR first, SVD of the small R only, and a QR alone on a bond at capacity whose singular values nothing can read (the default; a no-op on the blas backend).")
        .value("randomised", ttns::orthogonality::decomposition_mode::randomised, "A truncating decomposition tries a randomised SVD first, accepting it only when an explicit residual shows the truncation criterion is met, and otherwise falls back to qr_first.  Decompositions that do not truncate are exact.  blas backend only; elsewhere it behaves as qr_first.");
}

template <typename T, typename backend, typename node_data_type>
py::object node_data_to_python(py::object owner, node_data_type &nd)
{
    using numpy_type = typename linalg::numpy_converter<T>::type;
    if constexpr (std::is_same<backend, linalg::blas_backend>::value)
    {
        auto &mv = nd.as_matrix();
        const py::ssize_t d0 = static_cast<py::ssize_t>(mv.shape(0));
        const py::ssize_t d1 = static_cast<py::ssize_t>(mv.shape(1));
        const py::ssize_t es = static_cast<py::ssize_t>(sizeof(numpy_type));
        if (mv.buffer() == nullptr || d0 == 0 || d1 == 0)
        {
            return py::array_t<numpy_type>(std::vector<py::ssize_t>{d0, d1});
        }
        return py::array_t<numpy_type>(std::vector<py::ssize_t>{d0, d1},
                                       std::vector<py::ssize_t>{d1 * es, es},
                                       reinterpret_cast<numpy_type *>(mv.buffer()), owner);
    }
    else
    {
        linalg::matrix<T, backend> mat(nd.as_matrix());
        return py::cast(std::move(mat));
    }
}

template <typename T, typename backend>
void init_ttn(py::module &m, const std::string &label)
{
     using namespace ttns;
     using _ttn = ttn<T, backend>;
     using _ttn_node = typename _ttn::node_type;
     using _ttn_node_data = ttn_node_data<T, backend>;
     using real_type = typename linalg::get_real_type<T>::type;
     using siteop = site_operator<T, backend>;
     using prodop = product_operator<T, backend>;
     using sop = sop_operator<T, backend>;
     using Optype = Op<T,backend>;

     using numpy_type = typename linalg::numpy_converter<T>::type;

     using conv = linalg::pybuffer_converter<backend>;

#ifdef PYTTN_BUILD_CUDA_NO
     using otherbackend = typename other_backend<backend>::type;
#endif

     py::class_<_ttn_node_data>(m, (std::string("ttn_data_") + label).c_str())
         .def(py::init())
         .def(py::init<const _ttn_node_data &>())
         .def("resize", &_ttn_node_data::resize)
         .def("reallocate", &_ttn_node_data::reallocate)

         .def("complex_dtype", [](const _ttn_node_data &){ return !std::is_same<T, real_type>::value; })
         .def_property_readonly("dtype", [](const  _ttn_node_data &){if constexpr (std::is_same<T, real_type>::value){return py::dtype::of<real_type>();} else{return py::dtype::of<T>();} })
         .def("conj", &_ttn_node_data::conj)
         .def("nmodes", &_ttn_node_data::nmodes)
         .def("__len__", &_ttn_node_data::nmodes)

         .def("hrank", &_ttn_node_data::hrank)
         .def("nspf", &_ttn_node_data::hrank)

         .def("dimen", &_ttn_node_data::dimen, py::arg("use_max_dim")=false)
         .def("dim", &_ttn_node_data::dim)
         .def("dims", &_ttn_node_data::dims)
         .def("set_dim", &_ttn_node_data::set_dim)

         .def("nelems", &_ttn_node_data::nelems)
         .def("nset", &_ttn_node_data::nset)

         .def("max_hrank", &_ttn_node_data::max_hrank)
         .def("max_nspf", &_ttn_node_data::max_hrank)
         .def("max_dimen", &_ttn_node_data::max_dimen)
         .def("max_dim", &_ttn_node_data::max_dim)
         .def("max_dims", &_ttn_node_data::max_dims)
         .def("capacity", &_ttn_node_data::capacity, R"mydelim(
            :returns: The number of elements PHYSICALLY allocated for this node's tensor.  Equal to max_capacity() for a node of a tree built with allocate_full=True; for a lazily allocated node it starts at the node's initial nelems() and grows geometrically towards max_capacity() as the bonds around the node grow.
            :rtype: int

            )mydelim")
         .def("max_capacity", &_ttn_node_data::logical_capacity, R"mydelim(
            :returns: The number of elements this node would occupy at its LOGICAL maximum shape, max_dimen()*max_hrank() - the shape set by the capacity tree.  This is the ceiling that a lazily allocated node's capacity() grows towards, and it does not depend on how the node is allocated.
            :rtype: int

            )mydelim")
         .def("allocate_full", &_ttn_node_data::allocate_full, R"mydelim(
            :returns: Whether this node holds its storage at its logical maximum (max_capacity()) rather than growing it on demand.
            :rtype: bool

            )mydelim")
         .def("growth_factor", &_ttn_node_data::growth_factor, R"mydelim(
            :returns: The factor by which this node's capacity is multiplied at each growth event when allocate_full() is False.
            :rtype: float

            )mydelim")
         .def("clear", &_ttn_node_data::clear)
         .def("__str__", [](const _ttn_node_data &o)
              {std::ostringstream oss; oss << o; return oss.str(); })

         // set_matrix is the resizing setter: the caller may hand in a differently shaped
         // matrix, which the node's own set_matrix() resizes its storage to.  That is exactly
         // what assigning through the (then resizing) matrix base used to do.
         .def("set_matrix", [](_ttn_node_data &i, const linalg::matrix<T, backend> &mat)
              { i.set_matrix(mat); })
#ifdef PYTTN_BUILD_CUDA_NO
         .def("set_matrix", [](_ttn_node_data &i, const linalg::matrix<T, otherbackend> &mat)
              { i.set_matrix(mat); })
#endif
         .def("set_matrix", [](_ttn_node_data &i, py::buffer &mat)
              {
                  // copy_to_tensor resizes its destination, so it cannot target the node's
                  // fixed-shape view; stage the buffer in a matrix and hand that to set_matrix.
                  linalg::matrix<T, backend> tmp;
                  CALL_AND_HANDLE(conv::copy_to_tensor(mat, tmp), "Failed to set matrix.");
                  i.set_matrix(tmp); })
         .def("set_tensor", [](_ttn_node_data &i, py::array_t<T, py::array::c_style | py::array::forcecast> arr)
              {
                  ASSERT(arr.ndim() >= 2, "Failed to set tensor.  It needs at least one mode axis and the rank axis.");
                  std::vector<size_t> mode_dims(arr.ndim() - 1);
                  size_t dimen = 1;
                  for (size_t k = 0; k + 1 < static_cast<size_t>(arr.ndim()); ++k){mode_dims[k] = arr.shape(k); dimen *= mode_dims[k];}
                  const size_t hrank = arr.shape(arr.ndim() - 1);
                  ASSERT(mode_dims.size() == i.nmodes(), "Failed to set tensor.  It must have one axis per mode of the node, plus the rank axis.");
                  py::array_t<T, py::array::c_style | py::array::forcecast> flat = arr.attr("reshape")(dimen, hrank);
                  linalg::matrix<T, backend> tmp;
                  CALL_AND_HANDLE(conv::copy_to_tensor(py::buffer(flat), tmp), "Failed to set tensor.");
                  CALL_AND_HANDLE(i.resize(hrank, mode_dims), "Failed to set tensor.  Failed to resize the node.");
                  CALL_AND_HANDLE(i.as_matrix() = tmp, "Failed to set tensor.");
              }, py::arg("tensor"),
              R"mydelim(
            Set the node's tensor from an array whose axes are the node's modes, in order, followed
            by its rank.  Unlike ``set_matrix`` this also resizes the node's mode dimensions, so the
            bonds either side must be made to agree again before the tree is used.

            :param tensor: The node's new tensor, with one axis per mode and a final rank axis.
            :type tensor: numpy.ndarray
            )mydelim")
         // allow for setting of the elements
         .def(
             "as_matrix", [](py::object self)
             { _ttn_node_data &i = self.cast<_ttn_node_data &>();
               return node_data_to_python<T, backend>(self, i); }, R"mydelim(
            :returns: The node's (dimen, hrank) tensor.  On the blas backend this is a numpy array VIEWING the node's own storage zero-copy (its base keeps the owner alive); on the cuda backend it is an owning copy in the bound cuda matrix type.

            .. warning::
               The blas array is invalidated by anything that reallocates the node's buffer.  For a tree built with ``allocate_full=True`` that only happens on an explicit ``reallocate``/``resize`` past the capacity tree; for a lazily allocated tree (``allocate_full=False``) every bond growth can move the buffer, so re-fetch ``as_matrix()`` after any operation that can grow a bond rather than holding on to the array across one.

            )mydelim")
         .def("backend", [](const _ttn_node_data &)
              { return linalg::traits<backend>::label(); });

     py::class_<_ttn_node>(m, (std::string("ttn_node_") + label).c_str())
         .def(py::init())
         .def("data", static_cast<_ttn_node_data &(_ttn_node::*)()>(&_ttn_node::operator()))
         .def("data", static_cast<const _ttn_node_data &(_ttn_node::*)() const>(&_ttn_node::operator()))
         .def("__call__", static_cast<_ttn_node_data &(_ttn_node::*)()>(&_ttn_node::operator()))
         .def("__call__", static_cast<const _ttn_node_data &(_ttn_node::*)() const>(&_ttn_node::operator()))         
         .def("is_root", &_ttn_node::is_root)
         .def("is_leaf", &_ttn_node::is_leaf)
         .def("is_frozen", &_ttn_node::is_frozen, R"mydelim(
            :returns: Whether or not this node is currently frozen by the freeze_saturated_nodes optimisation (either the bottom-up or the top-down/complement-saturation criterion) - i.e. whether its own site update, orthogonality shift, subspace expansion and environment updates are all being skipped.
            :rtype: bool

            )mydelim")
         .def("parent_bond_frozen", &_ttn_node::parent_bond_frozen, R"mydelim(
            :returns: Whether this node's parent is frozen while this node itself is not - i.e. whether this node is the active boundary of a top-down frozen region (its own site update still runs, but its bond towards its parent is fixed).
            :rtype: bool

            )mydelim")
         .def("complex_dtype", [](const _ttn_node &)
              { return !std::is_same<T, real_type>::value; })
         .def_property_readonly("dtype", [](const  _ttn_node &){
               if constexpr (std::is_same<T, real_type>::value){return py::dtype::of<real_type>();}
               else{return py::dtype::of<T>();} })
         .def("conj", &_ttn_node::conj)
         .def("nmodes", &_ttn_node::size)
         .def("__len__", &_ttn_node::size)
         .def("__str__", [](const _ttn_node &o)
              {std::ostringstream oss; oss << o; return oss.str(); })

         .def("child", [](_ttn_node &i, size_t ind) -> _ttn_node &
              { return i.at(ind); }, py::return_value_policy::reference, py::keep_alive<0, 1>())
         .def("__getitem__", [](_ttn_node &i, size_t ind) -> _ttn_node &
              { return i.at(ind); }, py::return_value_policy::reference, py::keep_alive<0, 1>())
         .def("__iter__", [](_ttn_node &s)
              { return py::make_iterator(s.begin(), s.end()); }, py::keep_alive<0, 1>())
         .def("backend", [](const _ttn_node &)
              { return linalg::traits<backend>::label(); });

     // expose the ttn node class.  This is our core tensor network object.
     auto ttn_cls = py::class_<_ttn>(m, (std::string("ttn_") + label).c_str());
     //the heterogeneous residency placement policy, which the state owns
     bind_residency_policy(ttn_cls);
     ttn_cls
         .def(py::init())
         .def(py::init<const _ttn &>())
#ifdef BUILD_REAL_TTN
         .def(py::init<const ttn<real_type, backend> &>())
#endif

#ifdef PYTTN_BUILD_CUDA_NO
         .def(py::init<const ttn<T, otherbackend> &>())
#ifdef BUILD_REAL_TTN
         .def(py::init<const ttn<real_type, otherbackend> &>())
#endif
#endif

#ifdef BUILD_REAL_TTN
         .def(py::init<const multiset_ttn_slice<real_type, backend, true> &>())
         .def(py::init<const multiset_ttn_slice<real_type, backend, false> &>())
#endif
         .def(py::init<const multiset_ttn_slice<T, backend, true> &>())
         .def(py::init<const multiset_ttn_slice<T, backend, false> &>())

         .def(py::init<const ntree<size_t> &, bool, bool, bool, bool>(), py::arg(), py::arg("collapse_bond_matrices") = true, py::arg("purification") = false, py::arg("ttndo") = false, py::arg("allocate_full") = true)
         .def(py::init<const ntree<size_t> &, const ntree<size_t> &, bool, bool, bool, bool>(), py::arg(), py::arg(), py::arg("collapse_bond_matrices") = true, py::arg("purification") = false, py::arg("ttndo") = false, py::arg("allocate_full") = true)
         .def(py::init<const std::string &, bool, bool, bool, bool>(), py::arg(), py::arg("collapse_bond_matrices") = true, py::arg("purification") = false, py::arg("ttndo") = false, py::arg("allocate_full") = true)
         .def(py::init<const std::string &, const std::string, bool, bool, bool, bool>(), py::arg(), py::arg(), py::arg("collapse_bond_matrices") = true, py::arg("purification") = false, py::arg("ttndo") = false, py::arg("allocate_full") = true, R"mydelim(
            For details see :class:`ttn_dtype`

            :param allocate_full: Whether every node allocates its full capacity-tree shape up front (True, the default - the behaviour pyTTN has always had) or only its initial occupied shape, growing geometrically towards that maximum as the bonds grow (False).  Lazy allocation makes an adaptive run in a large capacity tree pay only for the bond dimensions it has actually reached, at the cost of a bounded number of value-preserving reallocations per node.  Note that a numpy array returned by ``as_matrix()`` is invalidated by such a reallocation, so it must be re-fetched after any operation that can grow a bond.
            :type allocate_full: bool, optional

            )mydelim")

         .def("complex_dtype", [](const _ttn &)
              { return !std::is_same<T, real_type>::value; }, "For details see :class:`pyttn.ttn_dtype`")
         .def_property_readonly("dtype", [](const  _ttn &){
               if constexpr (std::is_same<T, real_type>::value){return py::dtype::of<real_type>();}
               else{return py::dtype::of<T>();} })
         .def("assign", &_ttn::template operator= <T, backend, true>)
         .def("assign", &_ttn::template operator= <T, backend, false>)

#ifdef BUILD_REAL_TTN
         .def("assign", &_ttn::template operator= <real_type, backend, true>)
         .def("assign", &_ttn::template operator= <real_type, backend, false>, "For details see :meth:`pyttn.ttn_dtype.assign`")
         .def("assign", [](_ttn &o, const _ttn &i)
              { o = i; })
         .def("assign", [](_ttn &o, const ttn<real_type, backend> &i)
              { o = i; })
#endif

         .def("__copy__", [](const _ttn &o)
              { return _ttn(o); })
         .def("__deepcopy__", [](const _ttn &o, py::dict)
              { return _ttn(o); }, py::arg("memo"))

         .def("bonds", [](const _ttn &o)
              {std::vector<std::pair<int, int>> edges; o.get_edges(edges); return edges; })

         .def("bond_dimensions", &_ttn::bond_dimensions)
         .def("bond_dimensions", [](const _ttn &o)
              {typename _ttn::hrank_info res;  o.bond_dimensions(res);   return res; })
         .def("bond_dimensions", [](const _ttn &o, typename _ttn::hrank_info &res)
              {;  o.bond_dimensions(res); }, "For details see :meth:`pyttn.ttn_dtype.bond_dimensions`")

         .def_property_readonly("allocate_full", [](const _ttn &o)
              { return o.allocate_full(); }, R"mydelim(
            :returns: Whether every node of the tree holds its storage at its logical maximum - the shape set by the capacity tree - rather than growing it on demand.  True for a tree constructed with allocate_full=True (the default) and for one unpickled from such a tree; False as soon as any node is lazily allocated.  Read only: the flag is fixed when the tree is built.
            :rtype: bool

            )mydelim")
         .def_property("growth_factor", [](const _ttn &o)
              { return o.growth_factor(); }, [](_ttn &o, double f)
              { o.set_growth_factor(f); }, R"mydelim(
            The factor by which a lazily allocated node's capacity is multiplied each time it has to grow (default 2.0, must be at least 1.0).  Setting it stamps every node of the tree.  A node whose capacity starts at c0 and ends at its maximum cmax is therefore reallocated at most ceil(log(cmax/c0)/log(growth_factor)) times.  Ignored entirely while allocate_full is True.

            )mydelim")
         .def_property("decomposition_mode", [](const _ttn &o)
              { return o.orthogonality_engine().decomposition_mode(); }, [](_ttn &o, orthogonality::decomposition_mode m)
              { o.orthogonality_engine().decomposition_mode() = m; }, R"mydelim(
            How the orthogonality sweeps factorise a node tensor (unit G-svd).  ``decomposition_mode.qr_first`` (the default) has the cuda backend Householder-QR a tall site matrix and SVD only the small R, and skips the singular values altogether (a QR alone) on a bond that is already at capacity when no truncation, bond cap, or subspace expansion can read them; ``decomposition_mode.gesvd`` restores the single whole-matrix cuSOLVER gesvd.  The blas backend's LAPACK gesvd already QR-preprocesses, so the setting changes nothing there.

            )mydelim")
         .def_property("minimum_truncated_bond", [](const _ttn &o)
              { return o.minimum_truncated_bond(); }, [](_ttn &o, size_t n)
              { o.set_minimum_truncated_bond(n); }, R"mydelim(
            The narrowest bond a truncation of this state may leave, where the matricisation it
            decomposes has the rows to complete the padded columns to an orthonormal set.  The
            default of 2 keeps room for a subspace expansion to grow a bond back; an algorithm that
            wants a bond of one where the state needs only one, such as a tempo memory chain, sets
            it to 1.

            )mydelim")
         .def_property("truncation_mode", [](const _ttn &o)
              { return o.orthogonality_engine().truncation_mode(); }, [](_ttn &o, orthogonality::truncation_mode m)
              { o.orthogonality_engine().truncation_mode() = m; }, R"mydelim(
            The criterion ``truncate`` and the truncating centre shifts apply to the singular
            values, with an always relative tolerance: ``singular_values_truncation`` (the default)
            keeps every value above tol times their norm, ``discarded_norm_truncation`` drops the
            smallest while the discarded norm stays within tol times the largest.

            )mydelim")
         .def("total_capacity", [](const _ttn &o)
              { return o.total_capacity(); }, R"mydelim(
            :returns: The total number of tensor elements PHYSICALLY allocated across the tree's nodes.  Equal to total_max_capacity() when allocate_full is True; for a lazily allocated tree it starts at the sum of the nodes' occupied sizes and grows towards it.
            :rtype: int

            )mydelim")
         .def("total_max_capacity", [](const _ttn &o)
              { return o.total_max_capacity(); }, R"mydelim(
            :returns: The total number of tensor elements the tree would occupy with every node at its logical maximum shape - what a tree built with allocate_full=True costs from construction.
            :rtype: int

            )mydelim")
         .def("node_capacities", [](const _ttn &o)
              {
                    std::vector<size_t> res;
                    res.reserve(o.size());
                    for (const auto &a : o)
                    {
                        res.push_back(static_cast<size_t>(a.total_capacity()));
                    }
                    return res; }, R"mydelim(
            :returns: The physically allocated capacity of each node, in the tree's node traversal order (the same order as :meth:`node`).
            :rtype: list[int]

            )mydelim")

         .def("bond_capacities", &_ttn::bond_capacities)
         .def("bond_capacities", [](const _ttn &o)
              {typename _ttn::hrank_info res;  o.bond_capacities(res);   return res; })
         .def("bond_capacities", [](const _ttn &o, typename _ttn::hrank_info &res)
              {;  o.bond_capacities(res); }, "For details see :meth:`pyttn.ttn_dtype.bond_capacities`")

         //.def("reset_orthogonality", &_ttn::reset_orthogonality)
         .def("reset_orthogonality_centre", &_ttn::reset_orthogonality_centre)

         .def("resize", static_cast<void (_ttn::*)(const ntree<size_t, std::allocator<size_t>> &, size_t, bool, bool, bool, bool)>(&_ttn::resize), py::arg(), py::arg("nset") = 1, py::arg("collapse_bond_matrices") = true, py::arg("purification") = false, py::arg("ttndo") = false, py::arg("allocate_full") = true)
         .def("resize", static_cast<void (_ttn::*)(const ntree<size_t, std::allocator<size_t>> &, const ntree<size_t, std::allocator<size_t>> &, size_t, bool, bool, bool, bool)>(&_ttn::resize), py::arg(), py::arg(), py::arg("nset") = 1, py::arg("collapse_bond_matrices") = true, py::arg("purification") = false, py::arg("ttndo") = false, py::arg("allocate_full") = true)
         .def("resize", static_cast<void (_ttn::*)(const std::string &, size_t, bool, bool, bool, bool)>(&_ttn::resize), py::arg(), py::arg("nset") = 1, py::arg("collapse_bond_matrices") = true, py::arg("purification") = false, py::arg("ttndo") = false, py::arg("allocate_full") = true)
         .def("resize", static_cast<void (_ttn::*)(const std::string &, const std::string &, size_t, bool, bool, bool, bool)>(&_ttn::resize), py::arg(), py::arg(), py::arg("nset") = 1, py::arg("collapse_bond_matrices") = true, py::arg("purification") = false, py::arg("ttndo") = false, py::arg("allocate_full") = true, "For details see :meth:`pyttn.ttn_dtype.resize`")
         .def("set_seed", &_ttn::template set_seed<int>, "For details see :meth:`pyttn.ttn_dtype.set_seed`")

         .def("set_state", &_ttn::template set_state<int>, py::arg(), py::arg("random_primitive") = false, py::arg("random_internal") = true)
         .def("set_state", &_ttn::template set_state<size_t>, py::arg(), py::arg("random_primitive") = false, py::arg("random_internal") = true, "For details see :meth:`pyttn.ttn_dtype.set_state`")
         .def("set_state_purification", &_ttn::template set_state<int>, py::arg(), py::arg("random_primitive") = false, py::arg("random_internal") = true)
         .def("set_state_purification", &_ttn::template set_state<size_t>, py::arg(), py::arg("random_primitive") = false, py::arg("random_internal") = true, "For details see :meth:`pyttn.ttn_dtype.set_state_purification`")

         .def("set_product", &_ttn::template set_product<real_type, backend>, py::arg(), py::arg("random_internal") = true)
         .def("set_product", &_ttn::template set_product<T, backend>, py::arg(), py::arg("random_internal") = true)
         .def("set_product", [](_ttn &self, std::vector<py::buffer> &ps, bool random_internal)
              {
                                std::vector<linalg::vector<T, backend>> _ps(ps.size());
                                for(size_t i = 0; i < ps.size(); ++i)
                                {
                                    conv::copy_to_tensor(ps[i], _ps[i]);
                                }
                                self.set_product(_ps, random_internal); }, py::arg(), py::arg("random_internal") = true, "For details see :meth:`pyttn.ttn_dtype.set_product`")
         .def("set_identity_purification", &_ttn::set_identity_purification, py::arg("random_internal") = true, "For details see :meth:`pyttn.ttn_dtype.set_identity_purification`")
         .def("sample_product_state", [](_ttn &o, const std::vector<std::vector<real_type>> &x, bool random_internal)
              {
                    std::vector<size_t> state;
                    o.sample_product_state(state, x, random_internal); 
                    return state; }, py::arg(), py::arg("random_internal") = true, "For details see :meth:`pyttn.ttn_dtype.sample_product_state`")

         .def("__imul__", [](_ttn &a, const real_type &b)
              { return a *= b; })
         .def("__imul__", [](_ttn &a, const numpy_type &b)
              { return a *= T(b); }, "For details see :meth:`pyttn.ttn_dtype.__imul__`")
         .def("__idiv__", [](_ttn &a, const real_type &b)
              { return a /= b; })
         .def("__idiv__", [](_ttn &a, const numpy_type &b)
              { return a /= T(b); }, "For details see :meth:`pyttn.ttn_dtype.__idiv__`")

         // __add__/__sub__/__mul__/__matmul__ (and their reflected forms) are eager by default -
         // they immediately evaluate and return a concrete ttn, matching ordinary numpy-style
         // semantics - and only build/return the underlying lazy ttnExpression when called inside
         // a `with pyttn.lazy():` scope (see python/lazy_context.hpp). This mirrors what was
         // previously done via a Python-side contextvars-gated monkey-patch in pyttn/lazy.py;
         // that indirection is now unnecessary since the eager/lazy decision is made right here.
         .def("__add__", [](const _ttn &a, const _ttn &b) -> py::object
              {
                   ttnExpression<T, backend> expr = a + b;
                   if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                   _ttn r; expr.evaluate(r); return py::cast(r);
              }, "Returns a+b - a concrete ttn by default, or a lazy ttnExpression inside a pyttn.lazy() scope.")
         .def("__sub__", [](const _ttn &a, const _ttn &b) -> py::object
              {
                   ttnExpression<T, backend> expr = a - b;
                   if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                   _ttn r; expr.evaluate(r); return py::cast(r);
              }, "Returns a-b - a concrete ttn by default, or a lazy ttnExpression inside a pyttn.lazy() scope.")
         .def("__add__", [](const _ttn &a, const ttnExpression<T, backend> &b) -> py::object
              {
                   ttnExpression<T, backend> expr = a + b;
                   if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                   _ttn r; expr.evaluate(r); return py::cast(r);
              }, "Returns a+b - a concrete ttn by default, or a lazy ttnExpression inside a pyttn.lazy() scope.")
         .def("__radd__", [](const _ttn &a, const ttnExpression<T, backend> &b) -> py::object
              {
                   ttnExpression<T, backend> expr = b + a;
                   if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                   _ttn r; expr.evaluate(r); return py::cast(r);
              }, "Returns b+a - a concrete ttn by default, or a lazy ttnExpression inside a pyttn.lazy() scope.")
         .def("__sub__", [](const _ttn &a, const ttnExpression<T, backend> &b) -> py::object
              {
                   ttnExpression<T, backend> expr = a - b;
                   if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                   _ttn r; expr.evaluate(r); return py::cast(r);
              }, "Returns a-b - a concrete ttn by default, or a lazy ttnExpression inside a pyttn.lazy() scope.")
         .def("__rsub__", [](const _ttn &a, const ttnExpression<T, backend> &b) -> py::object
              {
                   ttnExpression<T, backend> expr = b - a;
                   if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                   _ttn r; expr.evaluate(r); return py::cast(r);
              }, "Returns b-a - a concrete ttn by default, or a lazy ttnExpression inside a pyttn.lazy() scope.")
         .def("__mul__", [](const _ttn &a, const real_type &b) -> py::object
              {
                   ttnExpression<T, backend> expr; expr += ttn_scal_op<_ttn>(a, T(b));
                   if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                   _ttn r; expr.evaluate(r); return py::cast(r);
              }, "Returns a*b - a concrete ttn by default, or a lazy ttnExpression inside a pyttn.lazy() scope.")
         .def("__mul__", [](const _ttn &a, const numpy_type &b) -> py::object
              {
                   ttnExpression<T, backend> expr; expr += ttn_scal_op<_ttn>(a, T(b));
                   if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                   _ttn r; expr.evaluate(r); return py::cast(r);
              }, "For details see :meth:`pyttn.ttn_dtype.__mul__`")
         .def("__rmul__", [](const _ttn &a, const real_type &b) -> py::object
              {
                   ttnExpression<T, backend> expr; expr += ttn_scal_op<_ttn>(a, T(b));
                   if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                   _ttn r; expr.evaluate(r); return py::cast(r);
              }, "Returns b*a - a concrete ttn by default, or a lazy ttnExpression inside a pyttn.lazy() scope.")
         .def("__rmul__", [](const _ttn &a, const numpy_type &b) -> py::object
              {
                   ttnExpression<T, backend> expr; expr += ttn_scal_op<_ttn>(a, T(b));
                   if (python_bindings::is_lazy_active()) { return py::cast(expr); }
                   _ttn r; expr.evaluate(r); return py::cast(r);
              }, "For details see :meth:`pyttn.ttn_dtype.__rmul__`")

         .def("conj", &_ttn::conj, "For details see :meth:`pyttn.ttn_dtype.conj`")
         .def("random", &_ttn::random, "For details see :meth:`pyttn.ttn_dtype.random`")
         .def("zero", &_ttn::zero, "For details see :meth:`pyttn.ttn_dtype.zero`")

         .def("clear", &_ttn::clear, "For details see :meth:`pyttn.ttn_dtype.clear`")
         .def("__iter__", [](_ttn &s)
              { return py::make_iterator(s.begin(), s.end()); }, py::keep_alive<0, 1>(), "For details see :meth:`pyttn.ttn_dtype.__iter__`")

         .def("mode_dimensions", [](const _ttn &o)
              { return o.mode_dimensions(); }, "For details see :meth:`pyttn.ttn_dtype.mode_dimensions`")
         .def("dim", [](const _ttn &o, size_t i)
              { return o.dim(i); }, "For details see :meth:`pyttn.ttn_dtype.dim`")
         .def("nmodes", [](const _ttn &o)
              { return o.nmodes(); }, "For details see :meth:`pyttn.ttn_dtype.nmodes`")
         .def("is_purification", [](const _ttn &o)
              { return o.is_purification(); }, "For details see :meth:`pyttn.ttn_dtype.is_purification`")
         .def("is_ttndo", [](const _ttn &o)
              { return o.is_ttndo(); }, "For details see :meth:`pyttn.ttn_dtype.is_ttndo`")
         .def("ttndo_tilde_index", [](const _ttn &o, size_t standard_leaf_index)
              { return o.ttndo_tilde_index(standard_leaf_index); }, "For details see :meth:`pyttn.ttn_dtype.ttndo_tilde_index`")
         .def("ntensors", [](const _ttn &o)
              { return o.ntensors(); }, "For details see :meth:`pyttn.ttn_dtype.ntensors`")
         .def("nsites", [](const _ttn &o)
              { return o.ntensors(); }, "For details see :meth:`pyttn.ttn_dtype.nsites`")
         .def("nset", &_ttn::nset, "For details see :meth:`pyttn.ttn_dtype.nset`")
         .def("nelems", [](const _ttn &o)
              { return o.nelems(); }, "For details see :meth:`pyttn.ttn_dtype.nelems`")
         .def("__len__", [](const _ttn &o)
              { return o.nmodes(); }, "For details see :meth:`pyttn.ttn_dtype.__len__`")

         .def("compute_maximum_bond_entropy", &_ttn::compute_maximum_bond_entropy, "For details see :meth:`pyttn.ttn_dtype.compute_maximum_bond_entropy`")
         .def("maximum_bond_entropy", [](const _ttn &o)
              { return o.maximum_bond_entropy(); }, "For details see :meth:`pyttn.ttn_dtype.maximum_bond_entropy`")
         .def("bond_entropy", &_ttn::bond_entropy, "For details see :meth:`pyttn.ttn_dtype.bond_entropy`")
         .def("maximum_bond_dimension", [](const _ttn &o)
              { return o.maximum_bond_dimension(); }, "For details see :meth:`pyttn.ttn_dtype.maximum_bond_dimension`")
         .def("minimum_bond_dimension", [](const _ttn &o)
              { return o.minimum_bond_dimension(); }, "For details see :meth:`pyttn.ttn_dtype.minimum_bond_dimension`")

         .def("has_orthogonality_centre", [](const _ttn &o)
              { return o.has_orthogonality_centre(); }, "For details see :meth:`pyttn.ttn_dtype.has_orthogonality_centre`")
         .def("orthogonality_centre", [](const _ttn &o)
              { return o.orthogonality_centre(); }, "For details see :meth:`pyttn.ttn_dtype.orthogonality_centre`")
         .def("is_orthogonalised", [](const _ttn &o)
              { return o.is_orthogonalised(); }, "For details see :meth:`pyttn.ttn_dtype.is_orthogonalised`")
         .def("is_orthogonalised_at_root", [](const _ttn &o)
              { return o.is_orthogonalised_at_root(); }, "Whether this ttn has an orthogonality centre and it is the root - the "
              "precondition apply_operator(s)'s active-node restriction (restrict_active) checks before using any active mask.")

         .def("force_set_orthogonality_centre", static_cast<void (_ttn::*)(size_t)>(&_ttn::force_set_orthogonality_centre))
         .def("force_set_orthogonality_centre", static_cast<void (_ttn::*)(const std::list<size_t> &)>(&_ttn::force_set_orthogonality_centre), "For details see :meth:`pyttn.ttn_dtype.force_set_orthogoanlity_centre`")
         .def("shift_orthogonality_centre", &_ttn::shift_orthogonality_centre, py::arg(), py::arg("tol") = 0, py::arg("nchi") = 0, "For details see :meth:`pyttn.ttn_dtype.shift_orthogonality_centre`")
         .def("set_orthogonality_centre", static_cast<void (_ttn::*)(size_t, double, size_t)>(&_ttn::set_orthogonality_centre), py::arg(), py::arg("tol") = 0, py::arg("nchi") = 0)
         .def("set_orthogonality_centre", static_cast<void (_ttn::*)(const std::list<size_t> &, double, size_t)>(&_ttn::set_orthogonality_centre), py::arg(), py::arg("tol") = 0, py::arg("nchi") = 0, "For details see :meth:`pyttn.ttn_dtype.set_orthogonality_centre`")
         .def("orthogonalise", &_ttn::orthogonalise, py::arg("force") = false, "For details see :meth:`pyttn.ttn_dtype.orthogonalise`")
         .def("truncate", &_ttn::truncate, py::arg("tol") = 0, py::arg("nchi") = 0, py::arg("include_frozen") = false, "For details see :meth:`pyttn.ttn_dtype.truncate`")

         .def("generation", [](const _ttn &o)
              { return o.generation(); }, "Monotonic counter bumped whenever this ttn's tensor content/bond dimension changes - used by sweeping algorithms to detect out-of-band modification.")
         .def("mark_modified", [](_ttn &o)
              { o.mark_modified(); }, "Explicitly signal that this ttn's tensor content was changed by code this object cannot observe itself (e.g. direct mutation of a node-data reference obtained via .at()/.node()) - call after such a mutation so sweeping algorithms sharing this state correctly detect it as stale.")

         .def("normalise", &_ttn::normalise, "For details see :meth:`pyttn.ttn_dtype.normalise`")
         .def("norm", &_ttn::norm, "For details see :meth:`pyttn.ttn_dtype.norm`")

         .def("todense", [](const _ttn &o)
              { linalg::vector<T, backend> state; CALL_AND_RETHROW(to_dense(o, state)); return state; },
              "Contract this ttn down to its full dense amplitude vector (size = product of every leaf's own physical dimension, in left-to-right depth-first leaf order).  The root node's hrank must be 1 (a single, normalised quantum state).")

         .def("__str__", [](const _ttn &o)
              {std::stringstream oss;   oss << o; return oss.str(); })

         .def("__setitem__", [](_ttn &i, size_t ind, const _ttn_node_data &o)
               {
                    //first over write the orthogonality centre. 
                    i[ind]() = o; 
                    i.reset_orthogonality_centre();
               }, "For details see :meth:`pyttn.ttn_dtype.__setitem__`")
         .def("__getitem__", [](_ttn &i, size_t ind) -> _ttn_node_data &
              { return i[ind](); }, py::return_value_policy::reference, py::keep_alive<0, 1>(), "For details see :meth:`pyttn.ttn_dtype.resize`")
         .def("at", [](_ttn &i, const std::vector<size_t> &ind) -> _ttn_node_data &
              { return i.at(ind)(); }, py::return_value_policy::reference, py::keep_alive<0, 1>(), "For details see :meth:`pyttn.ttn_dtype.resize`")
         .def("node", [](_ttn &i, size_t ind) -> _ttn_node &
              { return i[ind]; }, py::return_value_policy::reference, py::keep_alive<0, 1>())
         .def("node_id", [](_ttn &i, const std::vector<size_t> &path)
              { CALL_AND_HANDLE(return i.at(path).id(), "Failed to return the id of the node at the given path."); },
              py::arg("path"),
              R"mydelim(
            The id of the node reached by following the given path of child indices from the root.

            :param path: The child index to take at each level, starting from the root.
            :type path: list[int]
            :returns: The node's id, the index :meth:`roll_nodes` and :meth:`node` refer to it by.
            :rtype: int
            )mydelim")
         .def("roll_nodes", [](_ttn &i, const std::vector<std::pair<size_t, size_t>> &moves, bool validate, long centre)
              { CALL_AND_HANDLE(ttns::roll_nodes(i, moves, validate, centre), "Failed to roll the nodes of the ttn."); },
              py::arg("moves"), py::arg("validate") = true, py::arg("centre") = -1,
              R"mydelim(
            Permute the tensors held by the nodes without copying any of them: each move
            (source, destination) sends node ``source``'s tensor to node ``destination``, the moves
            together forming a permutation.  The topology is unchanged and a tensor's axes stay
            attached to the same positions of its node, so every bond must agree on both sides
            afterwards.

            :param moves: (source, destination) pairs of node ids, see :meth:`node_id`.
            :type moves: list[tuple[int, int]]
            :param validate: Check every bond before moving anything. (Default: True)
            :type validate: bool, optional
            :param centre: The node the rolled tree is canonical about, which is recorded instead
                of clearing the centre; the caller is responsible for it being true. -1 clears it.
                (Default: -1)
            :type centre: int, optional
            )mydelim")
         .def("site_tensor", [](py::object self, size_t i)
              { _ttn &o = self.cast<_ttn &>();
                using ret_type = py::object;
                CALL_AND_HANDLE(return (node_data_to_python<T, backend, _ttn_node_data>(self, o.site_tensor(i))), "Failed to return site tensor.");
                return ret_type(); }, "For details see :meth:`pyttn.ttn_dtype.site_tensor`")
#ifdef PYTTN_BUILD_CUDA_NO
         .def("set_site_tensor", [](_ttn &self, size_t i, const linalg::matrix<T, otherbackend> &mat)
              { CALL_AND_HANDLE(self.site_tensor(i).set_matrix(mat), "Failed to set site tensor."); })
#endif
         .def("set_site_tensor", [](_ttn &self, size_t i, const linalg::matrix<T, backend> &mat)
              { CALL_AND_HANDLE(self.site_tensor(i).set_matrix(mat), "Failed to set site tensor."); })
         .def("set_site_tensor", [](_ttn &self, size_t i, py::buffer &mat)
              { linalg::matrix<T, backend> tmp;
                CALL_AND_HANDLE(conv::copy_to_tensor(mat, tmp), "Failed to set site tensor.");
                CALL_AND_HANDLE(self.site_tensor(i).set_matrix(tmp), "Failed to set site tensor."); }, "For details see :meth:`pyttn.ttn_dtype.set_site_tensor`")

         .def("measure_without_collapse", [](_ttn &o, size_t i)
              {
                    std::vector<real_type> p0;
                    o.measure_without_collapse(i, p0);
                    return p0; }, "For details see :meth:`pyttn.ttn_dtype.measure_without_collapse`")
     //.def(
     //        "measure_all_without_collapse",
     //        [](_ttn& o)
     //        {
     //            std::vector<std::vector<real_type>> p0;
     //            o.measure_all_without_collapse(p0);
     //            return p0;
     //        }
     //    )
     //
#ifdef PYTTN_BUILD_CUDA_NO
         .def("collapse_basis", [](_ttn &o, std::vector<linalg::matrix<T, otherbackend>> &U, bool truncate = true, real_type tol = real_type(0), size_t nchi = 0)
              {
                    std::vector<linalg::matrix<T, backend>> Uop(U.size());
                    for(size_t i = 0; i < U.size(); ++i)
                    {
                        Uop[i] = U[i];
                    }
                    std::vector<size_t> state;
                    real_type p = o.collapse_basis(Uop, state, truncate, tol, nchi); 
                    return std::make_pair(p, state); }, py::arg(), py::arg("truncate") = true, py::arg("tol") = real_type(0), py::arg("nchi") = 0)
#endif
         .def("collapse_basis", [](_ttn &o, std::vector<linalg::matrix<T, backend>> &U, bool truncate = true, real_type tol = real_type(0), size_t nchi = 0)
              {
                    std::vector<size_t> state;
                    real_type p = o.collapse_basis(U, state, truncate, tol, nchi); 
                    return std::make_pair(p, state); }, py::arg(), py::arg("truncate") = true, py::arg("tol") = real_type(0), py::arg("nchi") = 0)
         .def("collapse_basis", [](_ttn &o, std::vector<py::buffer> &U, bool truncate = true, real_type tol = real_type(0), size_t nchi = 0)
              {
                    std::vector<linalg::matrix<T, backend>> Uop(U.size());
                    for(size_t i = 0; i < U.size(); ++i)
                    {
                        conv::copy_to_tensor(U[i], Uop[i]);
                    }
                    std::vector<size_t> state;
                    real_type p = o.collapse_basis(Uop, state, truncate, tol, nchi); 
                    return std::make_pair(p, state); }, py::arg(), py::arg("truncate") = true, py::arg("tol") = real_type(0), py::arg("nchi") = 0, "For details see :meth:`pyttn.ttn_dtype.collapse_basis`")
         .def("collapse", [](_ttn &o, bool truncate = true, real_type tol = real_type(0), size_t nchi = 0)
              {
                    std::vector<size_t> state;
                    real_type p = o.collapse(state, truncate, tol, nchi); 
                    return std::make_pair(p, state); }, py::arg("truncate") = true, py::arg("tol") = real_type(0), py::arg("nchi") = 0, "For details see :meth:`pyttn.ttn_dtype.collapse`")

         .def("apply_one_body_operator", [](_ttn &o, const linalg::matrix<T, backend> &op, size_t index, bool shift_orthogonality)
              { CALL_AND_RETHROW(return o.apply_one_body_operator(op, index, shift_orthogonality)); }, py::arg(), py::arg(), py::arg("shift_orthogonality") = true)
         .def("apply_one_body_operator", [](_ttn &o, py::buffer &op, size_t index, bool shift_orthogonality)
              {
                    linalg::matrix<T, backend> mt;
                    conv::copy_to_tensor(op, mt);
                    CALL_AND_RETHROW(return o.apply_one_body_operator(mt, index, shift_orthogonality)); }, py::arg(), py::arg(), py::arg("shift_orthogonality") = true)
         .def("apply_one_body_operator", [](_ttn &o, siteop &op, bool shift_orthogonality)
              { CALL_AND_RETHROW(return o.apply_one_body_operator(op, shift_orthogonality)); }, py::arg(), py::arg("shift_orthogonality") = true)
         .def("apply_one_body_operator", [](_ttn &o, siteop &op, size_t index, bool shift_orthogonality)
              { CALL_AND_RETHROW(return o.apply_one_body_operator(op, index, shift_orthogonality)); }, py::arg(), py::arg(), py::arg("shift_orthogonality") = true, "For details see :meth:`pyttn.ttn_dtype.rapply_one_body_operator`")
         .def("apply_product_operator", [](_ttn &o, prodop &op, bool shift_orthogonality)
              { CALL_AND_RETHROW(return o.apply_product_operator(op, shift_orthogonality)); }, py::arg(), py::arg("shift_orthogonality") = true, "For details see :meth:`pyttn.ttn_dtype.apply_product_operator`")
         .def("apply_op", [](_ttn &o, Optype &op, real_type tol, size_t nchi, bool zipup)
              {CALL_AND_RETHROW(return o.apply_operator(op, tol, nchi,zipup));}, py::arg(), py::arg("tol")=-1.0, py::arg("nchi")=0, py::arg("zipup")=false)
         .def("apply_operator", [](_ttn &o, Optype &op, ttns::eval_mode mode, size_t nbond, real_type tol,
                                   size_t nsweeps, ttns::eval_mode als_guess, bool full_contraction,
                                   size_t nthreads, bool force_ttno, real_type tol_op, size_t nbond_op, bool dense,
                                   bool restrict_active)
              {
                    ttns::apply_options<T> a;
                    a.mode = mode; a.nbond = nbond; a.tol = tol; a.nsweeps = nsweeps;
                    a.als_guess = als_guess; a.full_contraction = full_contraction;
                    a.nthreads = nthreads; a.force_ttno = force_ttno; a.restrict_active = restrict_active;
                    a.op_opts.tol_op = tol_op; a.op_opts.nbond_op = nbond_op; a.op_opts.dense = dense;
                    CALL_AND_RETHROW(return ttns::apply_operator(o, op, a)); },
              py::arg("op"), py::arg("mode") = ttns::eval_mode::zipup, py::arg("nbond") = 0,
              py::arg("tol") = 0.0, py::arg("nsweeps") = 1, py::arg("als_guess") = ttns::eval_mode::none,
              py::arg("full_contraction") = false, py::arg("nthreads") = 1, py::arg("force_ttno") = false,
              py::arg("tol_op") = 0.0, py::arg("nbond_op") = 0, py::arg("dense") = true, py::arg("restrict_active") = true,
              "Apply a dense operator acting on any number of modes.  One- and two-body operators use "
              "the specialised in-place paths unless force_ttno is set; larger ones are decomposed into "
              "a ttno over the subtree spanning the modes they act on.  mode/nbond/tol control the "
              "approximation of the *result*; tol_op/nbond_op that of the *operator* itself (which for a "
              "unitary gate also breaks its unitarity, so both default to exact).  dense selects whether "
              "each branch node of that ttno is emitted as a single dense block or as sparse "
              "(index, coefficient) terms; ignored when mode is eval_mode.als, which always uses sparse "
              "cores.  restrict_active restricts the zipup/cbc/exact evaluation to the nodes the ttno "
              "actually acts on when self is root-canonical, copying every other node verbatim; on by "
              "default, exposed mainly to compare against the unrestricted path.")
         .def("apply_operators", [](_ttn &o, const std::vector<Optype> &ops, ttns::eval_mode mode, size_t nbond,
                                    real_type tol, size_t nsweeps, ttns::eval_mode als_guess, bool full_contraction,
                                    size_t nthreads, bool force_ttno, real_type tol_op, size_t nbond_op, size_t max_cluster_dim, bool dense,
                                    bool restrict_active)
              {
                    ttns::apply_options<T> a;
                    a.mode = mode; a.nbond = nbond; a.tol = tol; a.nsweeps = nsweeps;
                    a.als_guess = als_guess; a.full_contraction = full_contraction;
                    a.nthreads = nthreads; a.force_ttno = force_ttno; a.restrict_active = restrict_active;
                    a.op_opts.tol_op = tol_op; a.op_opts.nbond_op = nbond_op;
                    a.op_opts.max_cluster_dim = max_cluster_dim; a.op_opts.dense = dense;
                    CALL_AND_RETHROW(return ttns::apply_operators(o, ops, a)); },
              py::arg("ops"), py::arg("mode") = ttns::eval_mode::zipup, py::arg("nbond") = 0,
              py::arg("tol") = 0.0, py::arg("nsweeps") = 1, py::arg("als_guess") = ttns::eval_mode::none,
              py::arg("full_contraction") = false, py::arg("nthreads") = 1, py::arg("force_ttno") = false,
              py::arg("tol_op") = 0.0, py::arg("nbond_op") = 0, py::arg("max_cluster_dim") = 4096, py::arg("dense") = true,
              py::arg("restrict_active") = true,
              "Apply an ordered product of operators as a single ttno, in one sweep.  ops[0] acts first.  "
              "Operators acting on disjoint modes commute and cost nothing extra to combine, even when "
              "their paths through the tree overlap; operators sharing a mode are fused densely over the "
              "union of their supports, where the order matters.  When every operator is one body and "
              "targets a distinct mode, no ttno is built at all - force_ttno bypasses that short circuit.  "
              "restrict_active restricts the zipup/cbc/exact evaluation to the nodes the ttno actually "
              "acts on when self is root-canonical, copying every other node verbatim; on by default, "
              "exposed mainly to compare against the unrestricted path.")
         .def("apply_operator", [](_ttn &o, siteop &op, bool shift_orthogonality)
              { CALL_AND_RETHROW(return o.apply_operator(op, shift_orthogonality)); }, py::arg(), py::arg("shift_orthogonality") = true)
         .def("apply_operator", [](_ttn &o, prodop &op, bool shift_orthogonality)
              { CALL_AND_RETHROW(return o.apply_operator(op, shift_orthogonality)); }, py::arg(), py::arg("shift_orthogonality") = true, "For details see :meth:`pyttn.ttn_dtype.apply_operator`")

         .def("__imatmul__", [](_ttn &o, siteop &op)
              { CALL_AND_RETHROW(return o.apply_one_body_operator(op)); })
         .def("__imatmul__", [](_ttn &o, Optype &op)
              { CALL_AND_RETHROW(return ttns::apply_operator(o, op)); })
         .def("__imatmul__", [](_ttn &o, prodop &op)
              { CALL_AND_RETHROW(return o.apply_operator(op)); })
         .def("__imatmul__", [](_ttn &o, sop &op)
              {
                    _ttn i;
                    using contr = sop_ttn_contraction_engine<T, backend>;
                    CALL_AND_RETHROW(contr::sop_ttn_contraction(op, o, i, numpy_type(1)));
                    o = i;
                    return o; }, "For details see :meth:`pyttn.ttn_dtype.__imatmul__`")
         .def("__rmatmul__", [](const _ttn &o, siteop &op)
              {
                    _ttn i(o);
                    CALL_AND_RETHROW(return i.apply_one_body_operator(op)); })
         .def("__rmatmul__", [](const _ttn &o, Optype &op) -> py::object
              {
                    // Inside a lazy scope, op @ psi accumulates into a deferred application
                    // rather than contracting straight away, so a whole layer of gates can go
                    // on in one sweep.  Outside one it applies immediately, matching the
                    // eager-by-default behaviour of every other operator here.
                    if (python_bindings::is_lazy_active())
                    {
                         return py::cast(ttns::op_application<T, backend>(o, op));
                    }
                    _ttn i(o);
                    CALL_AND_RETHROW(ttns::apply_operator(i, op));
                    return py::cast(i); })
         .def("__rmatmul__", [](const _ttn &o, prodop &op)
              {
                    _ttn i(o);
                    CALL_AND_RETHROW(return i.apply_operator(op)); })
         .def("__rmatmul__", [](const _ttn &o, sop &op) -> py::object
              {
                    if (python_bindings::is_lazy_active())
                    {
                         ttnExpression<T, backend> expr;
                         expr += sop_ttn_contraction<_ttn>(op, o);
                         return py::cast(expr);
                    }
                    _ttn i;
                    using contr = sop_ttn_contraction_engine<T, backend>;
                    CALL_AND_RETHROW(contr::sop_ttn_contraction(op, o, i));
                    return py::cast(i); }, "Returns o @ op - a concrete ttn by default, or a lazy ttnExpression inside a pyttn.lazy() scope.")
         .def("__matmul__", [](const _ttn &o, siteop &op)
              {
                    _ttn i(o);
                    CALL_AND_RETHROW(return i.apply_one_body_operator(op)); })
         .def("__matmul__", [](const _ttn &o, Optype &op)
              {
                    _ttn i(o);
                    CALL_AND_RETHROW(return i.apply_operator(op)); })
         .def("__matmul__", [](const _ttn &o, prodop &op)
              {
                    _ttn i(o);
                    CALL_AND_RETHROW(return i.apply_operator(op)); })
         .def("__matmul__", [](const _ttn &o, sop &op) -> py::object
              {
                    if (python_bindings::is_lazy_active())
                    {
                         ttnExpression<T, backend> expr;
                         expr += sop_ttn_contraction<_ttn>(op, o);
                         return py::cast(expr);
                    }
                    _ttn i;
                    using contr = sop_ttn_contraction_engine<T, backend>;
                    CALL_AND_RETHROW(contr::sop_ttn_contraction(op, o, i));
                    return py::cast(i); }, "Returns o @ op - a concrete ttn by default, or a lazy ttnExpression inside a pyttn.lazy() scope.")
         .def("backend", [](const _ttn &)
              { return linalg::traits<backend>::label(); })
#ifdef CEREAL_LIBRARY_FOUND
         .def("save", 
            [](const _ttn & a, const std::string& ofname, bool as_binary){serialisation_utilities::save_obj(a, ofname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
        .def("load", 
            [](_ttn & a, const std::string& ifname, bool as_binary){serialisation_utilities::load_obj(a, ifname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
         .def(py::pickle(
            [](const _ttn& a){return serialisation_utilities::__getstate__(a);},
            [](py::tuple t){return serialisation_utilities::__setstate__<_ttn>(t);}
         ))
#endif

         .doc() = R"mydelim(
          The pybind11 wrapper class for handling a general tree tensor network
          )mydelim";

     m.def("apply_sop_to_ttn", [](const sop &Op, const _ttn &A, _ttn &B, numpy_type coeff, real_type cutoff)
           {
                using cont_eng = sop_ttn_contraction_engine<T, backend>;
                CALL_AND_RETHROW(cont_eng::sop_ttn_contraction(Op, A, B, T(coeff), cutoff)); 
          }, py::arg(), py::arg(), py::arg(), py::arg("coeff") = numpy_type(1), py::arg("cutoff") = real_type(1e-12));
}

template <typename real_type, typename backend>
void initialise_ttn_types(py::module &m)
{
     using complex_type = std::complex<real_type>;

#ifdef BUILD_REAL_TTN
     init_ttn<real_type, backend>(m, "real");
#endif
     init_ttn<complex_type, backend>(m, "complex");
}

#endif // PYTHON_BINDING_TTN_TPP
