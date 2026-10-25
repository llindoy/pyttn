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
#include <ttns_lib/ttn/node_policy.hpp>



namespace py = pybind11;

inline void initialise_decomposition_mode_enum(py::module &m)
{
    py::enum_<ttns::orthogonality::decomposition_mode>(m, "decomposition_mode")
        .value("gesvd", ttns::orthogonality::decomposition_mode::gesvd, "SVD")
        .value("qr_first", ttns::orthogonality::decomposition_mode::qr_first, "Householder QR followed by SVD of R.")
        .value("randomised", ttns::orthogonality::decomposition_mode::randomised, "Randomised SVD.")
        .value("gram", ttns::orthogonality::decomposition_mode::gram, "Eigendecomposition of Gram matrix.");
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
        numpy_type *ptr = (d0 == 0 || d1 == 0) ? nullptr : reinterpret_cast<numpy_type *>(mv.read_write());
        if (ptr == nullptr)
        {
            return py::array_t<numpy_type>(std::vector<py::ssize_t>{d0, d1});
        }
        return py::array_t<numpy_type>(std::vector<py::ssize_t>{d0, d1},
                                       std::vector<py::ssize_t>{d1 * es, es},
                                       ptr, owner);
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

     // B = coeff Op A, contracted exactly and orthogonalised
     auto contract = [](const sop &Op, const _ttn &A, _ttn &B, T coeff, real_type cutoff)
     {
          ttnExpression<T, backend> expr;
          expr += sop_ttn_contraction<_ttn>(Op, A, coeff, cutoff);
          CALL_AND_HANDLE(expr.evaluate(B), "Failed to contract the operator with the ttn.");
          CALL_AND_HANDLE(B.orthogonalise(true), "Failed to orthogonalise the ttn after the contraction.");
     };

#ifdef PYTTN_BUILD_CUDA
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
            :returns: The number of elements allocated for this node's tensor

            )mydelim")
         .def("max_capacity", &_ttn_node_data::logical_capacity, R"mydelim(
            :returns: The number of elements this node would have if allocated to its capacity. 
            :rtype: int

            )mydelim")
         .def("allocate_full", &_ttn_node_data::allocate_full, R"mydelim(
            :returns: Whether this node is at capacity.
            :rtype: bool

            )mydelim")
         .def("growth_factor", &_ttn_node_data::growth_factor, R"mydelim(
            :returns: The growth factor for reallocating buffers.
            :rtype: float

            )mydelim")
         .def("clear", &_ttn_node_data::clear)
         .def("__str__", [](const _ttn_node_data &o)
              {std::ostringstream oss; oss << o; return oss.str(); })

         .def("set_matrix", [](_ttn_node_data &i, const linalg::matrix<T, backend> &mat)
              { i.set_matrix(mat); })
#ifdef PYTTN_BUILD_CUDA_NO
         .def("set_matrix", [](_ttn_node_data &i, const linalg::matrix<T, otherbackend> &mat)
              { i.set_matrix(mat); })
#endif
         .def("set_matrix", [](_ttn_node_data &i, py::buffer &mat)
              {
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
            Set the node's tensor from an array whose axes are the node's modes.

            :param tensor: The node's new tensor, with one axis per mode and a final rank axis.
            :type tensor: numpy.ndarray
            )mydelim")
         // allow for setting of the elements
         .def(
             "as_matrix", [](py::object self)
             { _ttn_node_data &i = self.cast<_ttn_node_data &>();
               return node_data_to_python<T, backend>(self, i); }, R"mydelim(
            :returns: The node's (dimen, hrank) tensor.  
            )mydelim")
         .def("is_valid_on", [](const _ttn_node_data &i, const std::string &side)
              {
                  if (side == "host"){return i.as_matrix().valid_on(linalg::compute_side::host);}
                  if (side == "device"){return i.as_matrix().valid_on(linalg::compute_side::device);}
                  throw std::invalid_argument("Invalid compute side \"" + side + "\".  Expected one of \"host\" or \"device\"."); },
              py::arg("side"), R"mydelim(
            Whether the node's tensor data is currently valid on a side.  On the blas backend the data is only ever on the host.

            :param side: The side to query, "host" or "device"
            :type side: str
            :rtype: bool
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
            :returns: Whether or not this node is frozen 
            :rtype: bool

            )mydelim")
         .def("parent_bond_frozen", &_ttn_node::parent_bond_frozen, R"mydelim(
            :returns: Whether this node's parent is frozen while the node isn't

            )mydelim")
         .def("complex_dtype", [](const _ttn_node &){ return !std::is_same<T, real_type>::value; })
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
     //the heterogeneous residency placement rules
     bind_residency_policy(ttn_cls);
     ttn_cls
         .def(py::init())
         .def(py::init<const _ttn &>())
#ifdef BUILD_REAL_TTN
         .def(py::init<const ttn<real_type, backend> &>())
#endif

#ifdef PYTTN_BUILD_CUDA
         .def(py::init<const ttn<T, otherbackend> &>())
#ifdef BUILD_REAL_TTN
         .def(py::init<const ttn<real_type, otherbackend> &>())
#endif
#endif
         .def("to_host", [](const _ttn &o)
              { return ttn<T, linalg::blas_backend>(o); }, "Return a new ttn on the host (blas) backend holding a copy of this state: its tensors, bond dimensions and capacities, orthogonality centre and frozen node flags.  For a state that is already on the host this is a plain copy.")
#ifdef PYTTN_BUILD_CUDA
         .def("to_device", [](const _ttn &o, py::object gpu_threshold)
              {
                  ttn<T, linalg::cuda_backend> r(o);
                  if (!gpu_threshold.is_none()){r.gpu_threshold(gpu_threshold.cast<size_t>());}
                  return r; }, py::arg("gpu_threshold") = py::none(), "Return a new ttn on the device (cuda) backend holding a copy of this state: its tensors, bond dimensions and capacities, orthogonality centre and frozen node flags.  gpu_threshold, if given, sets the residency policy of the new state (see :attr:`gpu_threshold`); otherwise a state made from a host one has the default policy (default_gpu_threshold of pyttn.get_host_svd_costs) and one made from a device one keeps its policy.")
#else
         .def("to_device", [](const _ttn &, py::object) -> _ttn
              { throw std::runtime_error("to_device requires a pyTTN build with CUDA support (this build has no pyttn.ttnpp.cuda)."); }, py::arg("gpu_threshold") = py::none(), "Return a new ttn on the device (cuda) backend.  Not available in this build, which has no CUDA support.")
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
         .def("assign", [](_ttn &o, const _ttn &i)
              { o = i; })

#ifdef BUILD_REAL_TTN
         .def("assign", &_ttn::template operator= <real_type, backend, true>)
         .def("assign", &_ttn::template operator= <real_type, backend, false>, "For details see :meth:`pyttn.ttn_dtype.assign`")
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
            :returns: Whether every node of the tree is allocated to capacity
            :rtype: bool

            )mydelim")
         .def_property("growth_factor", [](const _ttn &o)
              { return o.growth_factor(); }, [](_ttn &o, double f)
              { o.set_growth_factor(f); }, R"mydelim(
            Growth factor for reallocations
            )mydelim")
         .def_property("decomposition_mode", [](const _ttn &o)
              { return o.orthogonality_engine().decomposition_mode(); }, [](_ttn &o, orthogonality::decomposition_mode m)
              { o.orthogonality_engine().decomposition_mode() = m; }, R"mydelim(
            How decompositions are performed.
            )mydelim")
         .def("randomised_statistics", [](const _ttn &o)
              { const auto &r = o.orthogonality_engine().randomised_stats(); py::dict d; d["accepted"] = r.accepted; d["declined"] = r.declined; d["retries"] = r.retries; d["skipped"] = r.skipped; return d; },
              "statistics for randomised svd.")
         .def("reset_randomised_statistics", [](_ttn &o)
              { o.orthogonality_engine().reset_randomised_stats(); },
              "Zero the randomised_statistics().")
         .def_property("minimum_truncated_bond", [](const _ttn &o)
              { return o.minimum_truncated_bond(); }, [](_ttn &o, size_t n)
              { o.set_minimum_truncated_bond(n); }, R"mydelim(
            Minimum bond dimension following a truncation.

            )mydelim")
         .def_property("truncation_mode", [](const _ttn &o)
              { return o.orthogonality_engine().truncation_mode(); }, [](_ttn &o, orthogonality::truncation_mode m)
              { o.orthogonality_engine().truncation_mode() = m; }, R"mydelim(
            Criteria used for determining how to truncate singular values.

            )mydelim")
         .def("total_capacity", [](const _ttn &o)
              { return o.total_capacity(); }, R"mydelim(
            :returns: The total number of tensor elements allocated across the tree.
            :rtype: int

            )mydelim")
         .def("total_max_capacity", [](const _ttn &o)
              { return o.total_max_capacity(); }, R"mydelim(
            :returns: The total number of elements if allocated to capacity.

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
            :returns: The allocated capacity of each node.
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

         .def("pad_to_bond_dimension", [](_ttn &o, size_t chi){ o.pad_to_bond_dimension(chi); }, py::arg("chi"), "Grow every bond of this state up to chi, or to its capacity where that is smaller, adding unoccupied orthonormal functions that leave the state unchanged.")
         .def("pad_to", [](_ttn &o, const ntree<size_t> &topology, bool collapse_bond_matrices)
              { o.pad_to(topology, collapse_bond_matrices); }, py::arg("topology"), py::arg("collapse_bond_matrices") = true)
         .def("pad_to", [](_ttn &o, const ntree<size_t> &topology, const ntree<size_t> &capacity, bool collapse_bond_matrices)
              { o.pad_to(topology, capacity, collapse_bond_matrices); }, py::arg("topology"), py::arg("capacity"), py::arg("collapse_bond_matrices") = true,
              R"mydelim()
              Grow every bond of this ttn up to the bond dimensions a target tree of bond dimensions gives rise to, adding unoccupied orthonormal functions that leave the state it holds unchanged.
              
              :param topology: The tree of target bond dimensions, of the same topology and local dimensions as this ttn
              :type topology: ntree
              :param capacity: The tree of bond capacities capping the target, the target tree itself when omitted
              :type capacity: ntree, optional
              :param collapse_bond_matrices: Whether the target tree is sanitised with its bond matrices collapsed. (Default: True)
              :type collapse_bond_matrices: bool, optional
               )mydelim")
         .def("pad_to", [](_ttn &o, const _ttn &other)
              { o.pad_to(static_cast<const ttn_base<ttn_node_data, T, backend> &>(other)); }, py::arg("other"),
              R"mydelim(
              Grow every bond of this ttn up to the values of another ttn
              :param other: The network whose bond dimensions are the target
              :type other: ttn_dtype
          )mydelim")

         .def("generation", [](const _ttn &o)
              { return o.generation(); }, "Counter for tracking if the ttn has been modified externally")
         .def("mark_modified", [](_ttn &o)
              { o.mark_modified(); }, "Flags that the state has been modified externally.")
         .def("refresh_frozen_state", [](_ttn &o)
              { o.refresh_true_dims_and_frozen_state(); }, "Recompute the true subtree dimensions and freeze flags.")

         .def("normalise", &_ttn::normalise, "For details see :meth:`pyttn.ttn_dtype.normalise`")
         .def("norm", &_ttn::norm, "For details see :meth:`pyttn.ttn_dtype.norm`")

         .def("todense", [](const _ttn &o)
              { linalg::vector<T, backend> state; CALL_AND_RETHROW(to_dense(o, state)); return state; },
              "Contract to dense vector.")

         .def("__str__", [](const _ttn &o)
              {std::stringstream oss;   oss << o; return oss.str(); })

         .def("__setitem__", [](_ttn &i, size_t ind, const _ttn_node_data &o)
               {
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
            Permute the tensors held by the nodes without copying any of them.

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
         .def("apply_op", [](_ttn &o, Optype &op, real_type tol, size_t nchi, bool zipup) -> _ttn &
              {
                    ttns::apply_options<T> a;
                    const bool truncating = tol > real_type(0) || nchi > 0;
                    a.expr.eval = truncating ? (zipup ? ttns::eval_mode::zipup : ttns::eval_mode::cbc) : ttns::eval_mode::exact;
                    a.expr.tol = truncating ? std::max(tol, real_type(0)) : real_type(0);
                    a.expr.nbond = nchi;
                    CALL_AND_RETHROW(return ttns::apply_operator(o, op, a)); },
              py::arg(), py::arg("tol")=-1.0, py::arg("nchi")=0, py::arg("zipup")=false,
              "Apply a one- or two-body operator.")
         .def("apply_operator", [](_ttn &o, Optype &op, ttns::eval_mode mode, size_t nbond, real_type tol,
                                   size_t nsweeps, ttns::eval_mode als_guess, bool full_contraction,
                                   size_t nthreads, bool force_ttno, real_type tol_op, size_t nbond_op, bool dense,
                                   bool restrict_active, real_type intermediate_bond_factor, orthogonality::decomposition_mode decomposition_mode,
                                   size_t randomised_min_dimension, real_type randomised_max_fraction,
                                   size_t randomised_oversampling, size_t randomised_power_iterations, real_type randomised_cap_factor) -> _ttn &
              {
                    ttns::apply_options<T> a;
                    a.expr.eval = mode; a.expr.nbond = nbond; a.expr.tol = tol; a.expr.nsweeps = nsweeps;
                    a.expr.als_guess = als_guess; a.expr.full_contraction = full_contraction;
                    a.expr.nthreads = nthreads; a.force_ttno = force_ttno; a.restrict_active = restrict_active;
                    a.expr.inter_bond_factor = intermediate_bond_factor;
                    a.op_opts.tol_op = tol_op; a.op_opts.nbond_op = nbond_op; a.op_opts.dense = dense;
                    a.expr.dmode = decomposition_mode; a.expr.rsvd_min_dim = randomised_min_dimension;
                    a.expr.rsvd_max_fraction = randomised_max_fraction; a.expr.rsvd_p = randomised_oversampling;
                    a.expr.rsvd_q = randomised_power_iterations; a.expr.rsvd_cap_factor = randomised_cap_factor;
                    CALL_AND_RETHROW(return ttns::apply_operator(o, op, a)); },
              py::return_value_policy::reference_internal, py::arg("op"), py::arg("mode") = ttns::eval_mode::zipup, py::arg("nbond") = 0,
              py::arg("tol") = 0.0, py::arg("nsweeps") = 1, py::arg("als_guess") = ttns::eval_mode::none,
              py::arg("full_contraction") = false, py::arg("nthreads") = 1, py::arg("force_ttno") = false,
              py::arg("tol_op") = 0.0, py::arg("nbond_op") = 0, py::arg("dense") = true, py::arg("restrict_active") = true,
              py::arg("intermediate_bond_factor") = real_type(0),
              py::arg("decomposition_mode") = orthogonality::decomposition_mode::qr_first,
              py::arg("randomised_min_dimension") = 64, py::arg("randomised_max_fraction") = real_type(-1),
              py::arg("randomised_oversampling") = 8, py::arg("randomised_power_iterations") = 1, py::arg("randomised_cap_factor") = real_type(0),
              "Apply a dense operator acting on any number of modes.")
         .def("apply_operators", [](_ttn &o, const std::vector<Optype> &ops, ttns::eval_mode mode, size_t nbond,
                                    real_type tol, size_t nsweeps, ttns::eval_mode als_guess, bool full_contraction,
                                    size_t nthreads, bool force_ttno, real_type tol_op, size_t nbond_op, bool dense,
                                    bool restrict_active, real_type intermediate_bond_factor, orthogonality::decomposition_mode decomposition_mode,
                                    size_t randomised_min_dimension, real_type randomised_max_fraction,
                                    size_t randomised_oversampling, size_t randomised_power_iterations, real_type randomised_cap_factor) -> _ttn &
              {
                    ttns::apply_options<T> a;
                    a.expr.eval = mode; a.expr.nbond = nbond; a.expr.tol = tol; a.expr.nsweeps = nsweeps;
                    a.expr.als_guess = als_guess; a.expr.full_contraction = full_contraction;
                    a.expr.nthreads = nthreads; a.force_ttno = force_ttno; a.restrict_active = restrict_active;
                    a.expr.inter_bond_factor = intermediate_bond_factor;
                    a.op_opts.tol_op = tol_op; a.op_opts.nbond_op = nbond_op;
                    a.op_opts.dense = dense;
                    a.expr.dmode = decomposition_mode; a.expr.rsvd_min_dim = randomised_min_dimension;
                    a.expr.rsvd_max_fraction = randomised_max_fraction; a.expr.rsvd_p = randomised_oversampling;
                    a.expr.rsvd_q = randomised_power_iterations; a.expr.rsvd_cap_factor = randomised_cap_factor;
                    CALL_AND_RETHROW(return ttns::apply_operators(o, ops, a)); },
              py::return_value_policy::reference_internal, py::arg("ops"), py::arg("mode") = ttns::eval_mode::zipup, py::arg("nbond") = 0,
              py::arg("tol") = 0.0, py::arg("nsweeps") = 1, py::arg("als_guess") = ttns::eval_mode::none,
              py::arg("full_contraction") = false, py::arg("nthreads") = 1, py::arg("force_ttno") = false,
              py::arg("tol_op") = 0.0, py::arg("nbond_op") = 0, py::arg("dense") = true,
              py::arg("restrict_active") = true, py::arg("intermediate_bond_factor") = real_type(0),
              py::arg("decomposition_mode") = orthogonality::decomposition_mode::qr_first,
              py::arg("randomised_min_dimension") = 64, py::arg("randomised_max_fraction") = real_type(-1),
              py::arg("randomised_oversampling") = 8, py::arg("randomised_power_iterations") = 1, py::arg("randomised_cap_factor") = real_type(0),
              "Apply a product of operators as a single ttno.")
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
         .def("__imatmul__", [contract](_ttn &o, sop &op)
              {
                    _ttn i;
                    CALL_AND_RETHROW(contract(op, o, i, T(1), real_type(1e-12)));
                    o = i;
                    return o; }, "For details see :meth:`pyttn.ttn_dtype.__imatmul__`")
         .def("__rmatmul__", [](const _ttn &o, siteop &op)
              {
                    _ttn i(o);
                    CALL_AND_RETHROW(return i.apply_one_body_operator(op)); })
         .def("__rmatmul__", [](const _ttn &o, Optype &op) -> py::object
              {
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
         .def("__rmatmul__", [contract](const _ttn &o, sop &op) -> py::object
              {
                    if (python_bindings::is_lazy_active())
                    {
                         ttnExpression<T, backend> expr;
                         expr += sop_ttn_contraction<_ttn>(op, o);
                         return py::cast(expr);
                    }
                    _ttn i;
                    CALL_AND_RETHROW(contract(op, o, i, T(1), real_type(1e-12)));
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
         .def("__matmul__", [contract](const _ttn &o, sop &op) -> py::object
              {
                    if (python_bindings::is_lazy_active())
                    {
                         ttnExpression<T, backend> expr;
                         expr += sop_ttn_contraction<_ttn>(op, o);
                         return py::cast(expr);
                    }
                    _ttn i;
                    CALL_AND_RETHROW(contract(op, o, i, T(1), real_type(1e-12)));
                    return py::cast(i); }, "Returns o @ op.")
         .def_property_readonly("state_kind", [](const _ttn &)
              { return std::string(node_policy<_ttn>::state_kind); }, "The kind of state, which the python layer dispatches on: \"dense\" for a ttn, \"multiset\" for an ms_ttn.")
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

     m.def("apply_sop_to_ttn", [contract](const sop &Op, const _ttn &A, _ttn &B, numpy_type coeff, real_type cutoff)
           {
                CALL_AND_RETHROW(contract(Op, A, B, T(coeff), cutoff)); 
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
