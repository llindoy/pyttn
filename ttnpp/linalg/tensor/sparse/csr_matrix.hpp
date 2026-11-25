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

#ifndef PYTTN_LINALG_TENSOR_SPARSE_CSR_MATRIX_BASE_HPP_
#define PYTTN_LINALG_TENSOR_SPARSE_CSR_MATRIX_BASE_HPP_

#include <vector>
#include <tuple>
#include <algorithm>

#include "../../linalg_forward_decl.hpp"
#include "../../linalg_type_traits.hpp"
#include "../../backends/blas/buffer.hpp"
#include "../../backends/buffer_view.hpp"
#include "../../backends/buffer_transfer.hpp"
#include "../../backends/dispatch.hpp"
#include "../../utils/serialisation.hpp"

#ifdef CEREAL_LIBRARY_FOUND
#include <cereal/types/array.hpp>
#endif

namespace linalg
{

    template <typename backend>
    class csr_topology_type
    {
    public:
        using backend_type = backend;
        using size_type = typename backend_type::size_type;
        using index_type = typename backend_type::index_type;
        using index_pointer = typename std::add_pointer<index_type>::type;
        using const_index_pointer = typename std::add_pointer<typename std::add_const<index_type>::type>::type;
        using shape_type = std::array<size_type, 2>;
        using self_type = csr_topology_type<backend_type>;
        using index_buffer_type = ::linalg::buffer<index_type, backend_type>;
        using index_storage_type = ::linalg::buffer_view<index_type, backend_type>;
        using const_index_storage_type = ::linalg::buffer_view<const index_type, backend_type>;

        template <typename U>
        friend class csr_matrix_base;
        template <typename U>
        friend class csr_topology_type;

    protected:
        //The buffer sizes are the number of non-zeros and the number of rows plus one.  Their capacities are the
        //maximum number of non-zeros and the maximum number of rows plus one.
        index_buffer_type m_colind; ///< The column indices of the values stored in the matrix
        index_buffer_type m_rowptr; ///< The cumulative number of elements in each row padded with an initial 0
        size_type m_nnz;            ///< The total number of non-zero elements in the csr matrix
        shape_type m_shape;         ///< A static array of size 2 that stores the shape of the csr_matrix

    public:
        csr_topology_type() : m_colind(), m_rowptr(), m_nnz{0}, m_shape{{0, 0}} {}
        csr_topology_type(size_type nnz, size_type nrows, size_type ncols) : m_colind(), m_rowptr(), m_nnz{0}, m_shape{{nrows, ncols}}
        {
            CALL_AND_HANDLE(m_colind.reserve(nnz), "Failed to construct csr topology object.  Column index buffer allocation failed.");
            CALL_AND_HANDLE(m_rowptr.resize_discard(nrows + 1), "Failed to construct csr topology object.  Row pointer buffer allocation failed.");
            m_rowptr.write(compute_side::host)[0] = 0;
        }

        // copy constructor
        csr_topology_type(const self_type &src) : csr_topology_type() { CALL_AND_HANDLE(copy_assign_impl(src), "Failed to copy construct csr topology object."); }
        template <typename bck, typename = typename std::enable_if<!std::is_same<bck, backend_type>::value, void>::type>
        csr_topology_type(const csr_topology_type<bck> &src) : csr_topology_type() { CALL_AND_HANDLE(copy_assign_impl(src), "Failed to copy construct csr topology object."); }

        // move constructor
        csr_topology_type(self_type &&src) noexcept : m_colind(std::move(src.m_colind)), m_rowptr(std::move(src.m_rowptr)), m_nnz{src.m_nnz}, m_shape(src.m_shape)
        {
            src.m_nnz = 0;
            src.m_shape = {{0, 0}};
        }

        ~csr_topology_type() = default;

        // copy assignment
        self_type &operator=(const self_type &src)
        {
            if (&src != this)
            {
                CALL_AND_HANDLE(copy_assign_impl(src), "Failed to copy assign csr topology base type.");
            }
            return *this;
        }
        template <typename bck, typename = typename std::enable_if<!std::is_same<bck, backend_type>::value, void>::type>
        inline self_type &operator=(const csr_topology_type<bck> &src)
        {
            CALL_AND_HANDLE(copy_assign_impl(src), "Failed to copy assign csr topology base type.");
            return *this;
        }

        inline self_type &swap(self_type &src) noexcept
        {
            using std::swap;
            if (this != &src)
            {
                swap(m_nnz, src.m_nnz);
                swap(m_shape, src.m_shape);
                m_colind.swap(src.m_colind);
                m_rowptr.swap(src.m_rowptr);
            }
            return *this;
        }

        ///////////////////////////////////////////////////////////////////////////////////////////
        //             Functions for allocating and deallocating csr topology buffers            //
        ///////////////////////////////////////////////////////////////////////////////////////////
        inline void deallocate()
        {
            m_rowptr.deallocate();
            m_colind.deallocate();
            m_nnz = 0;
            m_shape[0] = 0;
            m_shape[1] = 0;
        }

        inline void allocate(size_type nnz, size_type nrows)
        {
            ASSERT(!m_rowptr.is_allocated() && !m_colind.is_allocated(), "Unable to allocate csr topology object.  It has already been allocated.");
            CALL_AND_HANDLE(m_colind.reserve(nnz), "Failed to allocate csr matrix object.  Column index buffer allocation failed.");
            CALL_AND_HANDLE(m_rowptr.reserve(nrows + 1), "Failed to allocate csr matrix object.  Row pointer buffer allocation failed.");
        }

        inline void reallocate(size_type nnz, size_type nrows)
        {
            CALL_AND_HANDLE(deallocate(), "Failed to reallocate csr topology object.  Error when deallocating previously allocated csr topology object.");
            CALL_AND_HANDLE(allocate(nnz, nrows), "Failed to reallocate csr topology object.  Error when allocate new buffers.");
        }

        ///////////////////////////////////////////////////////////////////////////////////////////
        //                  Functions for resizing the csr matrix topology object                //
        ///////////////////////////////////////////////////////////////////////////////////////////
        inline void resize(size_type nrows, size_type ncols)
        {
            CALL_AND_HANDLE(set_size(m_rowptr, nrows + 1), "Failed to resize the csr topology object.  Failed to allocate the rowptr buffer.");
            m_shape[0] = nrows;
            m_shape[1] = ncols;
        }
        inline bool resize(size_type nnz)
        {
            const bool reallocated = nnz > m_colind.capacity();
            CALL_AND_HANDLE(set_size(m_colind, nnz), "Failed to resize the csr topology object.  Failed to allocate the colind buffer.");
            m_nnz = nnz;
            return reallocated;
        }
        inline void resize(size_type nnz, size_type nrows, size_type ncols)
        {
            CALL_AND_RETHROW(resize(nnz));
            CALL_AND_RETHROW(resize(nrows, ncols));
        }

        // Shrink all of the buffers so that their total capacity is the same as their size, keeping their contents.
        inline void shrink_to_fit()
        {
            CALL_AND_HANDLE(m_colind.shrink_to_fit(), "Failed to shrink the csr topology object colind buffer.");
            CALL_AND_HANDLE(m_rowptr.shrink_to_fit(), "Failed to shrink the csr topology object rowptr buffer.");
        }

        ///////////////////////////////////////////////////////////////////////////////////////////
        //      Functions for setting the values in the buffers of the csr topology object       //
        ///////////////////////////////////////////////////////////////////////////////////////////
        void set_colind(const std::vector<index_type> &colind)
        {
            ASSERT(colind.size() == m_nnz, "Failed to set csr topology colind from vector.  The two buffers are not the same size.");
            // check that this input colind array is correctly formated (with each row being sorted).
            const index_type *rowptr = m_rowptr.read(compute_side::host);
            for (size_type i = 0; i < m_shape[0]; ++i)
            {
                index_type pval = colind[rowptr[i]];
                for (index_type j = rowptr[i] + 1; j < rowptr[i + 1]; ++j)
                {
                    ASSERT(colind[j] > pval, "Failed to set csr topology colind from vector.  The colind array is not correctly formatted.");
                }
            }
            CALL_AND_HANDLE(copy_from_host_pointer(colind_storage(), colind.data(), m_nnz), "Failed to set csr topology colind from vector.  Failed when copying the current colind buffer into the new colind buffer.");
        }
        void set_rowptr(const std::vector<index_type> &rowptr)
        {
            ASSERT(rowptr.size() == m_shape[0] + 1, "Failed to set csr topology rowptr from vector.  The two buffers are not the same size.");
            for (size_type i = 0; i + 1 < rowptr.size(); ++i)
            {
                ASSERT(rowptr[i] <= rowptr[i + 1], "Failed to set csr topology rowptr from vector.  An element of the rowptr array is smaller than its proceeding value.");
            }
            CALL_AND_HANDLE(copy_from_host_pointer(rowptr_storage(), rowptr.data(), m_shape[0] + 1), "Failed to set csr topology rowptr from vector.  Failed when copying the current rowptr buffer into the new rowptr buffer.");
        }

        bool is_allocated() const { return m_rowptr.is_allocated(); }

        size_type max_nnz() const { return m_colind.capacity(); }
        size_type max_rows() const { return m_rowptr.capacity() == 0 ? 0 : m_rowptr.capacity() - 1; }

        index_storage_type colind_storage() { return index_storage_type(m_colind, 0, m_nnz); }
        const_index_storage_type colind_storage() const { return const_index_storage_type(m_colind, 0, m_nnz); }
        index_storage_type rowptr_storage() { return index_storage_type(m_rowptr, 0, m_rowptr.size()); }
        const_index_storage_type rowptr_storage() const { return const_index_storage_type(m_rowptr, 0, m_rowptr.size()); }

#ifdef CEREAL_LIBRARY_FOUND
        ///////////////////////////////////////////////////////////////////////////////////////////
        //         functions for serialising and deserialising the csr topology object.          //
        ///////////////////////////////////////////////////////////////////////////////////////////
        using ibuffer_reader_type = internal::buffer_reader_wrapper<index_type, backend_type>;
        using ibuffer_writer_type = internal::buffer_writer_wrapper<index_type, backend_type>;

        template <typename archive>
        void save(archive &ar) const
        {
            auto cind_writer = ibuffer_writer_type{colind_storage(), m_colind.capacity()};
            auto rptr_writer = ibuffer_writer_type{rowptr_storage(), m_rowptr.capacity()};
            CALL_AND_HANDLE(ar(cereal::make_nvp("colind", cind_writer)), "Failed to serialise csr topology object.  Error when serialising the colinds buffer.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("rowptr", rptr_writer)), "Failed to serialise csr topology object.  Error when serialising the rowptr buffer.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("shape", m_shape)), "Failed to serialise csr topology object.  Failed to serialise the csr topology shape.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("nnz", m_nnz)), "Failed to serialise csr topology object.  Error when serialising the number of non-zero elements in the matrix.");
        }

        template <typename archive>
        void load(archive &ar)
        {
            auto cind_reader = ibuffer_reader_type{&m_colind};
            auto rptr_reader = ibuffer_reader_type{&m_rowptr};
            CALL_AND_HANDLE(ar(cereal::make_nvp("colind", cind_reader)), "Failed to deserialise csr topology object.  Error when deserialising the colinds buffer.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("rowptr", rptr_reader)), "Failed to deserialise csr topology object.  Error when deserialising the rowptr buffer.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("shape", m_shape)), "Failed to deserialise csr topology object.  Failed to deserialise the csr topology shape.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("nnz", m_nnz)), "Failed to deserialise csr topology object.  Error when deserialising the number of non-zero elements in the matrix.");
            ASSERT(m_colind.size() == m_nnz, "Failed to deserialise csr topology object.  Colind array does not have the correct number of elements.");
            ASSERT(m_rowptr.size() == m_shape[0] + 1, "Failed to deserialise csr topology object.  Rowptr array does not have the correct number of elements.")
        }
#endif

        bool compare_topology(const self_type &other) const
        {
            if (m_nnz != other.m_nnz){return false;}
            if (m_shape != other.m_shape){return false;}
            bool is_equal;
            CALL_AND_HANDLE(is_equal = dispatch<backend_type>([&](auto ops){ return ops.is_equal(m_colind.read(), other.m_colind.read(), m_nnz); }), "Failed to compare two csr topology objects.  Failed to determine if the column indices arrays are equal.");
            if (!is_equal){return false;}
            CALL_AND_HANDLE(is_equal = dispatch<backend_type>([&](auto ops){ return ops.is_equal(m_rowptr.read(), other.m_rowptr.read(), m_shape[0] + 1); }), "Failed to compare two csr topology objects.  Failed to determine if the column indices arrays are equal.");
            return is_equal;
        }

    private:
        //set the size of a buffer, keeping its contents if the capacity is sufficient as resize always has
        static void set_size(index_buffer_type &buf, size_type n)
        {
            if (n <= buf.capacity()){buf.resize(n);}
            else{CALL_AND_RETHROW(buf.resize_discard(n));}
        }

        template <typename bck>
        inline bool copy_assign_impl(const csr_topology_type<bck> &src)
        {
            bool resized_buffers = src.m_nnz > max_nnz();
            m_colind.resize_discard(0);
            m_rowptr.resize_discard(0);
            CALL_AND_HANDLE(resize(src.m_nnz, src.m_shape[0], src.m_shape[1]), "Failed to copy assign csr topology object.  Failed to resize buffers so that they could fit the src matrix.");
            CALL_AND_HANDLE(copy_storage(colind_storage(), src.colind_storage(), m_nnz), "Failed to copy assign the csr topology object.  Failed when copying the src colind buffer into the int m_colind.");
            CALL_AND_HANDLE(copy_storage(rowptr_storage(), src.rowptr_storage(), m_shape[0] + 1), "Failed to copy assign the csr topology object.  Failed when copying the src rowptr buffer into the int m_rowptr.");
            return resized_buffers;
        }
    };

    template <typename backend>
    bool operator==(const csr_topology_type<backend> &a, const csr_topology_type<backend> &b) { CALL_AND_RETHROW(return a.compare_topology(b)); }

    template <typename csr_impl>
    class csr_matrix_base : public csr_matrix_type
    {
    public:
        using backend_type = typename traits<csr_impl>::backend_type;
        using topology_type = csr_topology_type<backend_type>;

        using value_type = typename traits<csr_impl>::value_type;
        using real_type = typename get_real_type<value_type>::type;
        using size_type = typename topology_type::size_type;
        using index_type = typename topology_type::index_type;
        using self_type = csr_matrix_base<csr_impl>;

        using pointer = typename std::add_pointer<value_type>::type;
        using const_pointer = typename std::add_pointer<typename std::add_const<value_type>::type>::type;

        using device_value_type = typename device_type<value_type, backend_type>::type;
        using device_pointer = typename std::add_pointer<device_value_type>::type;
        using const_device_pointer = typename std::add_pointer<typename std::add_const<device_value_type>::type>::type;

        using index_pointer = typename topology_type::index_pointer;
        using const_index_pointer = typename topology_type::const_index_pointer;

        static constexpr size_type rank = traits<csr_impl>::rank; ///< Returns the rank (dimensionality) of the csr_matrix
        using shape_type = std::array<size_type, rank>;

        // the classes used for memory storage and transfer
        using buffer_type = ::linalg::buffer<device_value_type, backend_type>;
        using storage_type = ::linalg::buffer_view<device_value_type, backend_type>;
        using const_storage_type = ::linalg::buffer_view<const device_value_type, backend_type>;
        using memfill = memory::filler<device_value_type, backend_type>;
        template <typename srcbck>
        using memtransfer = memory::transfer<srcbck, backend_type>;

        using coo_type = std::vector<std::tuple<index_type, index_type, value_type>>;
        template <typename U>
        friend class csr_matrix_base;

    protected:
        //The values of the matrix.  The size of the buffer is the number of non-zeros and its capacity is the maximum
        //number of non-zeros.
        buffer_type m_vals;
        topology_type m_topo;

    public:
        // Default constructor
        csr_matrix_base() : m_vals(), m_topo() {}
        csr_matrix_base(size_type _nnz, size_type _nrows, size_type _ncols = 0)
        try : m_vals(), m_topo(_nnz, _nrows, _ncols)
        {
            CALL_AND_HANDLE(m_vals.reserve(_nnz), "Failed to construct csr matrix object.  Value buffer allocation failed.");
        }
        catch (const std::exception &ex)
        {
            logging::error(ex.what());
            RAISE_EXCEPTION("Failed to construct csr matrix object.");
        }

        // need to update the copy assignment operators
        csr_matrix_base(const self_type &src) : csr_matrix_base() { CALL_AND_HANDLE(copy_assign_impl(src), "Failed to copy construct csr matrix base object."); }
        template <typename Container, typename = other_copy_constructable_type<Container, self_type>>
        csr_matrix_base(const Container &src) : csr_matrix_base() { CALL_AND_HANDLE(copy_assign_impl(src), "Failed to copy construct csr matrix base object."); }

        csr_matrix_base(self_type &&src) noexcept : m_vals(std::move(src.m_vals)), m_topo(std::move(src.m_topo)) {}
        template <typename Container, typename = other_move_constructable_type<Container, self_type>>
        csr_matrix_base(Container &&src) : csr_matrix_base() { CALL_AND_HANDLE(move_assign_impl(std::forward<Container>(src)), "Failed to construct csr matrix base object from expression."); }

        // construct from three std::vector containing the vals, colind and rowptr arrays and the number of columns.  This assumes that the
        // input csr matrix is a square matrix
        csr_matrix_base(const std::vector<value_type> &_vals, const std::vector<index_type> &_colinds, const std::vector<index_type> &_rowptr, size_type _ncols = 0) : csr_matrix_base()
        {
            CALL_AND_HANDLE(init(_vals, _colinds, _rowptr, _ncols), "Failed to construct csr_matrix_base object.  Error when constructing from vectors.");
        }

        csr_matrix_base(const std::vector<std::tuple<index_type, index_type, value_type>> &coo, size_type _nrows = 0, size_type _ncols = 0) : csr_matrix_base()
        {
            CALL_AND_HANDLE(init(coo, _nrows, _ncols), "Failed to construct csr_matrix_base object.  Error when constructing from coordinate list.");
        }

        ~csr_matrix_base() = default;

        self_type &operator=(const self_type &src)
        {
            if (&src != this)
            {
                CALL_AND_HANDLE(copy_assign_impl(src), "Failed to copy assign csr matrix base type.");
            }
            return *this;
        }
        template <typename Container>
        inline other_copy_assignable_type<Container, self_type> operator=(const Container &src)
        {
            CALL_AND_HANDLE(copy_assign_impl(src), "Failed to copy assign csr matrix base type.");
            return *this;
        }

        self_type &operator=(self_type &&src)
        {
            if (&src != this)
            {
                m_vals = std::move(src.m_vals);
                m_topo = std::move(src.m_topo);
            }
            return *this;
        }
        template <typename Container>
        inline other_move_assignable_type<Container, self_type> operator=(Container &&src) { CALL_AND_RETHROW(return move_assign_impl(std::forward<Container>(src))); }

        // we need to implement the move assignment operator here.

        inline self_type &swap(self_type &src) noexcept
        {
            if (this != &src)
            {
                m_vals.swap(src.m_vals);
                m_topo.swap(src.m_topo);
            }
            return *this;
        }

        ///////////////////////////////////////////////////////////////////////////////////////////
        //             Functions for allocating and deallocating csr matrix buffers              //
        ///////////////////////////////////////////////////////////////////////////////////////////
        inline void deallocate()
        {
            m_vals.deallocate();
            CALL_AND_HANDLE(m_topo.deallocate(), "Failed to deallocate csr matrix object. Failed to deallocate topology object.");
        }

        inline void allocate(size_type _nnz, size_type _nrows)
        {
            ASSERT(!m_vals.is_allocated(), "Unable to allocate csr matrix object.  It has already been allocated.");
            CALL_AND_HANDLE(m_topo.allocate(_nnz, _nrows), "Failed to allocate csr matrix object.  Failed to allocate topology object.");
            CALL_AND_HANDLE(m_vals.reserve(_nnz), "Failed to allocate csr matrix object.  Value buffer allocation failed.");
        }

        inline void reallocate(size_type _nnz, size_type _nrows)
        {
            CALL_AND_HANDLE(deallocate(), "Failed to reallocate csr matrix object.  Error when deallocating previously allocated csr matrix object.");
            CALL_AND_HANDLE(allocate(_nnz, _nrows), "Failed to reallocate csr matrix object.  Error when allocate new buffers.");
        }

        inline void clear() { CALL_AND_HANDLE(deallocate(), "Failed to clear csr matrix object."); }

        // reallocate will decrease the size of the array if it is not the correct size
        void resize(size_type _nnz)
        {
            CALL_AND_HANDLE(m_topo.resize(_nnz), "Failed to resize the csr matrix object.  Failed when resizing the topology array.");
            CALL_AND_RETHROW(resize_buffer(_nnz));
        }
        template <typename backend>
        void resize(const csr_topology_type<backend> &_topology)
        {
            CALL_AND_HANDLE(resize_buffer(_topology.m_nnz), "Failed to resize csr matrix object from topology object.  Failed to resize the values buffer.");
            CALL_AND_HANDLE(m_topo = _topology, "Failed to resize csr matrix object from topology object.  Topology assignment failed.");
        }
        void resize(size_type _nrows, size_type _ncols) { CALL_AND_HANDLE(m_topo.resize(_nrows, _ncols), "Failed to resize the csr matrix object.  Failed when resizing the topology array."); }
        void resize(size_type _nnz, size_type _nrows, size_type _ncols)
        {
            CALL_AND_RETHROW(resize(_nnz));
            CALL_AND_RETHROW(resize(_nrows, _ncols));
        }

        ///////////////////////////////////////////////////////////////////////////////////////////
        // Shrink all of the buffers so that their total capacity is the same as there size.  This//
        //                        keeps all of the values in the buffers.                         //
        ///////////////////////////////////////////////////////////////////////////////////////////
        inline void shrink_to_fit()
        {
            CALL_AND_HANDLE(m_vals.shrink_to_fit(), "Failed to shrink the csr matrix object values buffer.");
            CALL_AND_HANDLE(m_topo.shrink_to_fit(), "Failed to shrink the csr matrix object.  Error when shrinking the topology buffers.");
        }

        ///////////////////////////////////////////////////////////////////////////////////////////
        //        Functions for setting the values in the buffers of the csr matrix object       //
        ///////////////////////////////////////////////////////////////////////////////////////////
        void set_vals(const std::vector<value_type> &_vals)
        {
            ASSERT(_vals.size() == m_topo.m_nnz, "Failed to set csr matrix vals from vector.  The two buffers are not the same size.");
            CALL_AND_HANDLE(copy_from_host_pointer(storage(), _vals.data(), m_topo.m_nnz), "Failed to set csr matrix vals from vector.  Failed when copying the current vals buffer into the new vals buffer.");
        }
        void set_colind(const std::vector<index_type> &_colind) { CALL_AND_HANDLE(m_topo.set_colind(_colind), "Failed to set csr matrix colind from buffer.  The two buffers are not the same size."); }
        void set_rowptr(const std::vector<index_type> &_rowptr) { CALL_AND_HANDLE(m_topo.set_rowptr(_rowptr), "Failed to set csr matrix rowptr from buffer.  The two buffers are not the same size."); }

        ///////////////////////////////////////////////////////////////////////////////////////////
        //              functions for accessing the size of the csr matrix object.               //
        ///////////////////////////////////////////////////////////////////////////////////////////
        inline size_type capacity() const { return m_topo.max_nnz(); }
        inline size_type max_nnz() const { return m_topo.max_nnz(); }
        inline size_type max_rows() const { return m_topo.max_rows(); }

        inline const size_type &nnz() const { return m_topo.m_nnz; }
        inline const size_type &nelems() const { return m_topo.m_nnz; }
        inline const size_type &size() const { return m_topo.m_nnz; }

        inline const size_type &size(size_type i) const
        {
            ASSERT(i < rank, "Unable to access csr_matrix size element.  Index out of bounds.");
            return m_topo.m_shape[i];
        }
        inline const size_type &dims(size_type i) const
        {
            ASSERT(i < rank, "Unable to access csr_matrix size element.  Index out of bounds.");
            return m_topo.m_shape[i];
        }
        inline const size_type &shape(size_type i) const
        {
            ASSERT(i < rank, "Unable to access csr_matrix size element.  Index out of bounds.");
            return m_topo.m_shape[i];
        }

        inline const size_type &nrows() const { return m_topo.m_shape[0]; }
        inline size_type &ncols() { return m_topo.m_shape[1]; }
        inline const size_type &ncols() const { return m_topo.m_shape[1]; }

        inline const shape_type &dims() const { return m_topo.m_shape; }
        inline const topology_type &shape() const { return m_topo; }
        inline const topology_type &topology() const { return m_topo; }
        inline bool same_shape(const topology_type &_shape) const { return _shape == m_topo; }

#ifdef CEREAL_LIBRARY_FOUND
        ///////////////////////////////////////////////////////////////////////////////////////////
        //          functions for serialising and deserialising the csr matrix object.           //
        ///////////////////////////////////////////////////////////////////////////////////////////
        using buffer_reader_type = internal::buffer_reader_wrapper<device_value_type, backend_type>;
        using buffer_writer_type = internal::buffer_writer_wrapper<device_value_type, backend_type>;

        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("buffer", buffer_writer_type{storage(), m_vals.capacity()})), "Failed to serialise csr matrix object.  Error when serialising the data buffer.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("topology", m_topo)), "Failed to serialise csr matrix object.  Error when serialising the topology object.");
        }

        template <typename archive>
        void load(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("buffer", buffer_reader_type{&m_vals})), "Failed to deserialise csr matrix object.  Error when deserialising the data buffer.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("topology", m_topo)), "Failed to deserialise csr matrix object.  Error when deserialising the topology object.");
            ASSERT(m_vals.capacity() == m_topo.max_nnz(), "Failed do deserialise the values buffer and buffer object do not have the same maximum number of non-zeros.");
            ASSERT(m_vals.size() == m_topo.m_nnz, "Failed do deserialise the values buffer and buffer object do not have the same maximum number of non-zeros.");

        }
#endif

        ///////////////////////////////////////////////////////////////////////////////////////////
        //  functions for performing scalar multiplication and division on a csr matrix object.  //
        ///////////////////////////////////////////////////////////////////////////////////////////
        template <typename Vt>
        inline value_update_type<Vt, self_type> operator*=(const Vt &v)
        {
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.scal(m_topo.m_nnz, value_type(v), m_vals.read_write(), 1); }), "Failed to perform operator*= on csr matrix object.  scal call failed.");
            return *this;
        }
        template <typename Vt>
        inline value_update_type<Vt, self_type> operator/=(const Vt &v)
        {
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.scal(m_topo.m_nnz, value_type(1.0 / v), m_vals.read_write(), 1); }), "Failed to perform operator/= on csr matrix object.  scal call failed.");
            return *this;
        }

        ///////////////////////////////////////////////////////////////////////////////////////////
        //     functions providing access to the raw buffers storing the csr matrix object.      //
        ///////////////////////////////////////////////////////////////////////////////////////////
        //views of the storage holding the values of the matrix
        inline storage_type storage() { return storage_type(m_vals, 0, m_topo.m_nnz); }
        inline const_storage_type storage() const { return const_storage_type(m_vals, 0, m_topo.m_nnz); }

        //pointers to the values on the side selected by the active computeScope
        inline const_device_pointer read() const { return m_vals.read(); }
        inline device_pointer write() { return m_vals.write(); }
        inline device_pointer read_write() { return m_vals.read_write(); }

        inline index_pointer rowptr() { return m_topo.m_rowptr.read_write(); }
        inline const_index_pointer rowptr() const { return m_topo.m_rowptr.read(); }

        inline index_pointer colind() { return m_topo.m_colind.read_write(); }
        inline const_index_pointer colind() const { return m_topo.m_colind.read(); }

        inline bool valid_on(compute_side side) const { return m_vals.valid_on(side); }

        //make the values and the topology valid on side ahead of concurrent reads there
        inline void prepare_read(compute_side side) const
        {
            CALL_AND_RETHROW(m_vals.prepare_read(side));
            CALL_AND_RETHROW(m_topo.m_rowptr.prepare_read(side));
            CALL_AND_RETHROW(m_topo.m_colind.prepare_read(side));
        }

        ///////////////////////////////////////////////////////////////////////////////////////////
        // functions for initialising a csr matrix object from values, column indices and rowptr //
        //                                       arrays.                                         //
        ///////////////////////////////////////////////////////////////////////////////////////////
        void init(const std::vector<value_type> &_vals, const std::vector<index_type> &_colinds, const std::vector<index_type> &_rowptr, size_type _ncols = 0)
        {
            if (m_topo.is_allocated())
            {
                deallocate();
            }

            ASSERT(_vals.size() == _colinds.size(), "Failed to initialise csr_matrix_base object.  The input vals and colind vectors do not have the same size.");
            ASSERT(_rowptr[0] == 0, "Failed to initialise csr_matrix_base object.  The first element of the rowptr array is not zero.");
            ASSERT(_vals.size() == static_cast<size_type>(_rowptr[_rowptr.size() - 1]), "Failed to initialise csr_matrix_base object.  The final element of the rowptr array is not equal to the number of non-zeros.");

            size_type max_per_row = 0;
            // check that the rowptr array is nondecreasing
            for (size_type i = 0; i < _rowptr.size() - 1; ++i)
            {
                ASSERT(_rowptr[i] <= _rowptr[i + 1], "Failed to initialise csr_matrix_base object.  An element of the rowptr array is smaller than its proceeding value.");
                size_type ninrow = _rowptr[i + 1] - _rowptr[i];
                if (ninrow > max_per_row)
                {
                    max_per_row = ninrow;
                }
            }

            // first we assort the vals and colinds so that for a given row the specified colinds are sorted in ascending value (to allow for more efficient use of the csr_matrix.)
            // to do this we will allocate a small vector that helps us process each row.
            std::vector<index_type> row_indexer(max_per_row);
            std::vector<index_type> row_colinds(max_per_row);
            std::vector<value_type> row_vals(max_per_row);

            m_topo.m_shape[1] = _ncols;
            // now we validate that there are no duplicate column indices in a row
            for (size_type i = 0; i < _rowptr.size() - 1; ++i)
            {
                size_type ninrow = _rowptr[i + 1] - _rowptr[i];
                for (size_type j = 0; j < ninrow; ++j)
                {
                    row_indexer[j] = j;
                    row_colinds[j] = _colinds[j + _rowptr[i]];
                }

                // sort the row_colinds vector and search for any duplicates
                CALL_AND_HANDLE(std::sort(row_colinds.begin(), row_colinds.begin() + ninrow), "Failed to initialise csr_matrix_base object.  Failed to sort column indices when searching for duplicates.");

                index_type prev_val = row_colinds[0];
                row_colinds[0] = _colinds[_rowptr[i]];
                for (size_type j = 1; j < ninrow; ++j)
                {
                    ASSERT(row_colinds[j] != prev_val, "Failed to initialise csr_matrix_base object.  The colinds array contains duplicate column indices on the same row.");
                    prev_val = row_colinds[j];
                }
                for (size_type j = 0; j < ninrow; ++j)
                {
                    if (_ncols != 0)
                    {
                        ASSERT(static_cast<size_type>(row_colinds[j]) < _ncols, "Failed to initialise csr_matrix_base object.  The colinds array contains an element that is out of bounds.");
                    }
                    else
                    {
                        m_topo.m_shape[1] = static_cast<size_type>(row_colinds[j]) + 1 > m_topo.m_shape[1] ? row_colinds[j] + 1 : m_topo.m_shape[1];
                    }
                }
            }
            // now that we know that we have a valid format we can go ahead and create the csr matrix objects buffers
            CALL_AND_HANDLE(resize(_vals.size(), _rowptr.size() - 1, m_topo.m_shape[1]), "Failed to initialise csr_matrix_base object.  Failed to resize buffers to fit input.");

            // copy the rowptr buffer
            CALL_AND_HANDLE(copy_from_host_pointer(m_topo.rowptr_storage(), _rowptr.data(), _rowptr.size()), "Failed to initialise csr_matrix_base object.  Failed to copy row pointer buffer.");

            // the values and column indices with each row sorted by column index
            std::vector<value_type> sorted_vals(_vals.size());
            std::vector<index_type> sorted_colinds(_colinds.size());

            for (size_type i = 0; i < _rowptr.size() - 1; ++i)
            {
                size_type ninrow = _rowptr[i + 1] - _rowptr[i];
                for (size_type j = 0; j < ninrow; ++j)
                {
                    row_indexer[j] = j;
                    row_colinds[j] = _colinds[j + _rowptr[i]];
                }

                // now that we know there are no duplicates we can now sort the row_indexer array and use this to reorder our vals and colinds arrays
                CALL_AND_HANDLE(std::sort(row_indexer.begin(), row_indexer.begin() + ninrow, [&row_colinds](size_type lhs, size_type rhs)
                                          { return row_colinds[lhs] < row_colinds[rhs]; }),
                                "Failed to initialise csr_matrix_base object.   Failed to sort the column indices.");

                // now we set the row_colinds array to be correctly sorted
                for (size_type j = 0; j < ninrow; ++j)
                {
                    row_colinds[j] = _colinds[_rowptr[i] + row_indexer[j]];
                    row_vals[j] = _vals[_rowptr[i] + row_indexer[j]];
                }

                std::copy(row_vals.begin(), row_vals.begin() + ninrow, sorted_vals.begin() + _rowptr[i]);
                std::copy(row_colinds.begin(), row_colinds.begin() + ninrow, sorted_colinds.begin() + _rowptr[i]);
            }
            CALL_AND_HANDLE(copy_from_host_pointer(storage(), sorted_vals.data(), sorted_vals.size()), "Failed to initialise csr_matrix_base object.  Failed to copy src value buffer.");
            CALL_AND_HANDLE(copy_from_host_pointer(m_topo.colind_storage(), sorted_colinds.data(), sorted_colinds.size()), "Failed to initialise csr_matrix_base object.  Failed to copy src column index buffer.");
        }

        ///////////////////////////////////////////////////////////////////////////////////////////
        //     functions for initialising a csr matrix from a vector storing the coo format      //
        ///////////////////////////////////////////////////////////////////////////////////////////
        void init(const std::vector<std::tuple<index_type, index_type, value_type>> &_coo, size_type _nrows, size_type _ncols = 0)
        {
            if (m_topo.is_allocated())
            {
                deallocate();
            }

            // make a copy of the coo vector that we can actually sort
            std::vector<std::tuple<index_type, index_type, value_type>> coo(_coo);

            CALL_AND_HANDLE(std::sort(coo.begin(), coo.end(), [](const std::tuple<index_type, index_type, value_type> &lhs, const std::tuple<index_type, index_type, value_type> &rhs)
                                      {if(std::get<0>(lhs) != std::get<0>(rhs)){return (std::get<0>(lhs) < std::get<0>(rhs));}else{return (std::get<1>(lhs) < std::get<1>(rhs));} }),
                            "Failed to initialise csr_matrix_base object.  Failed to sort the coordinate form array array.");

            std::array<index_type, 2> coords{std::get<0>(coo[0]), std::get<1>(coo[0])};
            // now check to make sure the coo array forms a valid matrix
            for (size_type i = 1; i < coo.size(); ++i)
            {
                std::array<index_type, 2> coordsi{std::get<0>(coo[i]), std::get<1>(coo[i])};
                ASSERT(coords[0] >= 0 && coords[1] >= 0, "Failed to initialise csr_matrix_base_obect.  There was a negative coordinate index in the coordinate array.");
                ASSERT(coords != coordsi, "Failed to initialise csr_matrix_base object.  There is a repeated coordinate in the coordinate array.");
                coords = coordsi;
            }

            std::array<size_type, 2> _shape;
            _shape[0] = _nrows;
            _shape[1] = _ncols;
            for (size_type i = 0; i < coo.size(); ++i)
            {
                std::array<index_type, 2> coordsi{std::get<0>(coo[i]), std::get<1>(coo[i])};
                if (_ncols != 0)
                {
                    ASSERT(coordsi[1] < static_cast<index_type>(_ncols), "Failed to initialise csr_matrix_base object.  There is a column index which is out of bounds.");
                }
                else
                {
                    _shape[1] = static_cast<size_type>(coordsi[1] + 1 > static_cast<index_type>(_shape[1]) ? coordsi[1] + 1 : _shape[1]);
                }
                if (_nrows != 0)
                {
                    ASSERT(coordsi[0] < static_cast<index_type>(_nrows), "Failed to initialise csr_matrix_base object.  There is a row index which is out of bounds.");
                }
                else
                {
                    _shape[0] = static_cast<size_type>(coordsi[0] + 1 > static_cast<index_type>(_shape[0]) ? coordsi[0] + 1 : _shape[0]);
                }
            }

            // now that we have validated the inputs we can actually allocate the required buffers
            size_type _nnz = coo.size();
            CALL_AND_HANDLE(resize(_nnz, _shape[0], _shape[1]), "Failed to initialise csr_matrix_base object.  Failed to resize the underlying buffers.");

            // now we calculate the rowptr array and store it in a vector
            std::vector<index_type> _rowptr(_shape[0] + 1, 0);
            for (size_type i = 0; i < coo.size(); ++i)
            {
                ++_rowptr[std::get<0>(coo[i]) + 1];
            }
            for (size_type i = 0; i < _shape[0]; ++i)
            {
                _rowptr[i + 1] += _rowptr[i];
            }

            CALL_AND_HANDLE(copy_from_host_pointer(m_topo.rowptr_storage(), _rowptr.data(), _rowptr.size()), "Failed to initialise csr_matrix_base object.  Failed when copying the current rowptr buffer into the new rowptr buffer.");
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.transfer_coo_tuple_to_csr(coo, m_vals.write(), m_topo.m_colind.write()); }), "Failed to initialise csr_matrix_base object.  Failed when copying the vals and colinds from the coo tuple array.");
        }

    private:
        template <typename Container>
        inline typename std::enable_if<is_tensor<Container>::value && is_same_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type copy_assign_impl(const Container &src)
        {
            static_assert(traits<self_type>::is_mutable, "Failed to initialise copy assignment operator for csr matrix object.  The specified csr matrix is not mutable.");
            CALL_AND_HANDLE(m_topo.copy_assign_impl(src.m_topo), "Failed to copy assign csr_matrix_base object.  Failed when copy assigning the topology array.");
            CALL_AND_HANDLE(m_vals.resize_discard(src.nnz()), "Failed to copy assign csr_matrix_base object.  Failed to resize buffers so that they could fit the src matrix.");
            CALL_AND_HANDLE(copy_storage(storage(), src.storage(), m_topo.m_nnz), "Failed to shrink the csr matrix object.  Failed when copying the src value buffer into m_vals.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_tensor<Container>::value && is_real_to_complex_value<Container, self_type>::value, copy_assignable_type<Container, self_type>>::type copy_assign_impl(const Container &src)
        {
            static_assert(traits<self_type>::is_mutable, "Failed to initialise copy assignment operator for csr matrix object.  The specified csr matrix is not mutable.");
            static_assert(is_same_backend<Container, self_type>::value, "Unable to instantiate copy_assign_impl.");
            CALL_AND_HANDLE(m_topo.copy_assign_impl(src.m_topo), "Failed to copy assign csr_matrix_base object.  Failed when copy assigning the topology array.");
            CALL_AND_HANDLE(m_vals.resize_discard(src.nnz()), "Failed to copy assign csr_matrix_base object.  Failed to resize buffers so that they could fit the src matrix.");
            CALL_AND_HANDLE(dispatch<backend_type>([&](auto ops){ ops.copy_real_to_complex(src.read(), m_topo.m_nnz, m_vals.write()); }), "Failed to shrink the csr matrix object.  Failed when copying the src value buffer into m_vals.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, copy_assignable_type<Container, self_type>>::type copy_assign_impl(const Container &expr)
        {
            static_assert(traits<self_type>::is_mutable, "Failed to initialise copy assignment operator for csr matrix object.  The specified csr matrix is not mutable.");
            bool requires_resize;
            CALL_AND_HANDLE(requires_resize = !(expr.shape() == m_topo), "Copy assignment failed. Failed to determine whether the csr matrix requires resizing before evaluation of the input expression.");
            if (requires_resize)
            {
                CALL_AND_HANDLE(resize(expr.shape()), "Copy assignment failed.  Failed to resize the csr matrix object.");
            }
            CALL_AND_HANDLE(expr(*this), "Copy assignment failed.  Failed to evaluate the expression into the csr matrix object.");
            return *this;
        }

        template <typename Container>
        inline typename std::enable_if<is_expression<Container>::value, move_assignable_type<Container, self_type>>::type move_assign_impl(Container &&expr)
        {
            static_assert(traits<self_type>::is_mutable, "Failed to initialise copy assignment operator for csr matrix object.  The specified csr matrix is not mutable.");
            bool requires_resize;
            CALL_AND_HANDLE(requires_resize = !(expr.shape() == m_topo), "Copy assignment failed. Failed to determine whether the csr matrix requires resizing before evaluation of the input expression.");
            if (requires_resize)
            {
                CALL_AND_HANDLE(resize(expr.shape()), "Copy assignment failed.  Failed to resize the csr matrix object.");
            }
            CALL_AND_HANDLE(expr(*this), "Copy assignment failed.  Failed to evaluate the expression into the csr matrix object.");
            return *this;
        }

        //set the size of the values buffer, keeping its contents if the capacity is sufficient as resize always has
        void resize_buffer(size_type _nnz)
        {
            if (_nnz <= m_vals.capacity()){m_vals.resize(_nnz);}
            else{CALL_AND_HANDLE(m_vals.resize_discard(_nnz), "Failed to resize the csr matrix object.  Failed to allocate the values buffer.");}
        }
    }; // class csr_matrix_base

    template <typename T, typename backend>
    class csr_matrix : public csr_matrix_base<csr_matrix<T, backend>>
    {
    public:
        using self_type = csr_matrix<T, blas_backend>;
        using base_type = csr_matrix_base<self_type>;
        using coo_type = typename base_type::coo_type;
        using size_type = typename base_type::size_type;
        using real_type = typename base_type::real_type;
        using index_type = typename base_type::index_type;

        template <typename... Args>
        csr_matrix(Args &&...args);
        template <typename... Args>
        self_type &operator=(Args &&...args);
        inline size_type nnz_in_row(size_type i) const;
        inline void transpose(csr_matrix<T, blas_backend> &o, T alpha = T(1)) const;
        static inline void transpose(const csr_matrix<T, backend> &imat, csr_matrix<T, backend> &o, T alpha = T(1));
        inline tensor<T, 2, blas_backend> todense() const;
    };

    template <typename T, typename backend>
    std::ostream &operator<<(std::ostream &out, const csr_matrix<T, backend> &mat);

} // namespace linalg

#endif // PYTTN_LINALG_TENSOR_SPARSE_CSR_MATRIX_BASEHPP_//