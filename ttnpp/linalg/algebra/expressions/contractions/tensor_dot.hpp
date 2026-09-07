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

#ifndef PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_TENSOR_DOT_HPP_
#define PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_TENSOR_DOT_HPP_

#include <type_traits>
#include <utility>
#include <algorithm>
#include <array>
#include <cstdint>
#include <set>
#include <vector>


#include "../permutations/transpose_expression.hpp"
#include "../permutations/tensor_transpose.hpp"

namespace linalg
{

    namespace expression_templates
    {

        //////////////////////////////////////////////////////////////////////////////////////////
        //  Format policies for the tensordot expression.                                       //
        //                                                                                      //
        //  A format policy fully specifies the storage details of a tensordot contraction:     //
        //  the rank of the result (or the fact that it is only known at runtime), the          //
        //  containers used to store the result shape and the contraction index arrays, the     //
        //  type of the result object and the types of the transposition buffers.  The          //
        //  tensordot_expr class is written entirely in terms of these typedefs.                //
        //                                                                                      //
        //  Note: the dynamic_rank flag is a member of the format classes only.  It is          //
        //  deliberately not added to any traits<> specialisation.                              //
        //////////////////////////////////////////////////////////////////////////////////////////

        // format policy used whenever both operands have their rank known at compile time and
        // the contraction indices are passed as fixed size arrays.
        template <typename a_type, typename b_type, size_t D>
        class sta_tensordot_expr_format
        {
            static_assert(traits<a_type>::rank >= D && traits<b_type>::rank >= D, "Failed to construct tensordot_expr object.  The two input tensor have rank larger than the contraction index arrays.");

        public:
            using a_tensor_type = a_type;
            using b_tensor_type = b_type;

            static constexpr size_t rank = traits<a_tensor_type>::rank + traits<b_tensor_type>::rank - (2 * D);
            static constexpr bool dynamic_rank = false;

            using backend_type = typename traits<a_tensor_type>::backend_type;
            using size_type = typename traits<backend_type>::size_type;
            using shape_type = std::array<size_type, rank>;
            using inds_type = std::array<size_type, D>;

            using a_value_type = typename traits<a_tensor_type>::value_type;
            using b_value_type = typename traits<b_tensor_type>::value_type;
            using value_type = decltype(a_value_type() * b_value_type());

            using result_type = linalg::tensor<decltype(a_value_type() * b_value_type()), rank, backend_type>;

            using a_tensor_trans_type = linalg::tensor<typename std::remove_const<a_value_type>::type, traits<a_tensor_type>::rank, backend_type>;
            using b_tensor_trans_type = linalg::tensor<typename std::remove_const<b_value_type>::type, traits<b_tensor_type>::rank, backend_type>;

            // the shape and index containers are fixed size so there is nothing to resize
            template <typename Itype>
            static void resize(Itype & /*r*/, const size_type & /*d*/) {}

            static shape_type initial_shape() { return shape_type{{}}; }

            // a contraction over every index of both operands leaves no free indices at all.
            // For the static format the result rank is then 0 and the shape array is empty,
            // which is exactly the representation of a scalar, so there is nothing to fix up
            // here.  (No static destination of rank 0 exists, so this case is unreachable
            // through the static path in practice - the assignment would not compile.)
            static void set_scalar_shape(shape_type & /*s*/) {}

            static size_type tensor_rank_a(const a_tensor_type & /*A*/) { return traits<a_tensor_type>::rank; }
            static size_type tensor_rank_b(const b_tensor_type & /*B*/) { return traits<b_tensor_type>::rank; }
        };

        // format policy used whenever either of the operands only has its rank determined at
        // runtime, or whenever the contraction indices are passed as runtime sized containers.
        template <typename a_type, typename b_type>
        class dyn_tensordot_expr_format
        {
        public:
            using a_tensor_type = a_type;
            using b_tensor_type = b_type;

            static constexpr size_t rank = 0;
            static constexpr bool dynamic_rank = true;

            using backend_type = typename traits<a_tensor_type>::backend_type;
            using size_type = typename traits<backend_type>::size_type;
            using shape_type = std::vector<size_type>;
            using inds_type = std::vector<size_type>;

            using a_value_type = typename traits<a_tensor_type>::value_type;
            using b_value_type = typename traits<b_tensor_type>::value_type;
            using value_type = decltype(a_value_type() * b_value_type());

            using result_type = linalg::dynTensor<decltype(a_value_type() * b_value_type()), backend_type>;

            using a_tensor_trans_type = linalg::dynTensor<typename std::remove_const<a_value_type>::type, backend_type>;
            using b_tensor_trans_type = linalg::dynTensor<typename std::remove_const<b_value_type>::type, backend_type>;

            template <typename Itype>
            static void resize(Itype &r, const size_type &d) { r.resize(d); }

            static shape_type initial_shape() { return shape_type(); }

            // a contraction over every index of both operands leaves no free indices at all.
            // A dynamic rank tensor whose shape vector is empty stores no elements - the total
            // size of an empty shape is 0 and no buffer is allocated for it - so the single
            // element of a fully contracted product is stored as a rank 1, length 1 tensor
            // rather than as a rank 0 object.
            static void set_scalar_shape(shape_type &s) { s.assign(1, 1); }

            static size_type tensor_rank_a(const a_tensor_type &A) { return A.tensor_rank(); }
            static size_type tensor_rank_b(const b_tensor_type &B) { return B.tensor_rank(); }
        };

        //////////////////////////////////////////////////////////////////////////////////////////
        //  How a tensordot contraction is carried out on the host.                              //
        //                                                                                      //
        //  materialise_gemm is the general route: whichever operands do not already present     //
        //  their contracted modes as a block at one end of their index list are copied out      //
        //  under a permutation that makes them do so, and the contraction is then a single      //
        //  GEMM over the composite contracted index.                                            //
        //                                                                                      //
        //  batched_gemm covers the one pattern for which that copy is pure overhead: the        //
        //  contracted modes of BOTH operands split into a non empty leading block and a non     //
        //  empty trailing block with the free modes contiguous in between.  Neither operand     //
        //  is then a (free, k) or (k, free) matrix - so the general route copies both of them   //
        //  - but each one already is a contiguous batch of row major (free x ktrail) matrices,  //
        //  indexed by the leading block.  The contraction is the sum of the batch's individual  //
        //  products,                                                                            //
        //                                                                                      //
        //      C[a, b] = sum_t sum_c A[t, a, c] B[t, b, c],                                     //
        //                                                                                      //
        //  which is a loop of GEMMs into the same destination with beta = 1 after the first     //
        //  and no scratch at all.  The rank 3 {0, 2} against rank 3 {0, 2} contraction that the //
        //  mean field operator and the two site energy variations drive is the instance of it   //
        //  that matters; rank 4 {0, 3} and rank 4 {0, 1, 3} are covered by the same rule.       //
        //                                                                                      //
        //  This is the host route only.  On cuda the contraction is a single cutensorContract   //
        //  over the operands as they lie, which already handles an arbitrary mode order, so     //
        //  the strategy is never anything but materialise_gemm there.                           //
        //////////////////////////////////////////////////////////////////////////////////////////
        enum class tensordot_strategy
        {
            materialise_gemm,
            batched_gemm
        };

        //////////////////////////////////////////////////////////////////////////////////////////
        //  A non owning, runtime shaped window onto a slice of a bound workspace buffer.        //
        //                                                                                      //
        //  When a workspace has been bound to a tensordot expression the permuted copy of an    //
        //  operand is written into that buffer rather than into a buffer that the expression    //
        //  allocated for itself.  A transposition destination has to report a buffer, a shape   //
        //  and a stride, and the shape has to be at the rank of the operand - which, for the    //
        //  dynamic rank format, is only known at runtime, so none of the fixed rank views can   //
        //  serve both formats.  This is the smallest object that satisfies the transposition:   //
        //  it owns nothing, allocates nothing and simply describes a contiguous, row major      //
        //  window of a buffer that somebody else keeps alive.                                   //
        //                                                                                      //
        //  The shape and the stride are held by reference rather than copied.  A window is      //
        //  built on every evaluation of a materialising contraction, which is a hot path, and   //
        //  the two containers it needs are already sitting in the contraction plan; copying     //
        //  them would put a heap allocation back into exactly the path the workspace exists to  //
        //  take allocations out of.                                                             //
        //////////////////////////////////////////////////////////////////////////////////////////
        template <typename T, typename backend>
        class tensordot_workspace_view : public dense_type
        {
        public:
            using value_type = T;
            using backend_type = backend;
            using size_type = typename traits<backend_type>::size_type;
            using device_value_type = typename device_type<T, backend_type>::type;
            using device_pointer = typename std::add_pointer<device_value_type>::type;
            using const_device_pointer = typename std::add_pointer<typename std::add_const<device_value_type>::type>::type;
            using shape_type = std::vector<size_type>;

            tensordot_workspace_view(device_pointer buf, const shape_type &_shape, const shape_type &_stride, size_type _totsize)
                : m_buffer(buf), m_shape(_shape), m_stride(_stride), m_totsize(_totsize) {}

            device_pointer buffer() { return m_buffer; }
            const_device_pointer buffer() const { return m_buffer; }
            const shape_type &shape() const { return m_shape; }
            const shape_type &stride() const { return m_stride; }
            const size_type &shape(size_type i) const { return m_shape[i]; }
            const size_type &stride(size_type i) const { return m_stride[i]; }
            const size_type &size() const { return m_totsize; }
            size_type tensor_rank() const { return static_cast<size_type>(m_shape.size()); }

            // the row major stride of a contiguous tensor of the given shape
            static shape_type contiguous_stride(const shape_type &_shape)
            {
                const size_type D = static_cast<size_type>(_shape.size());
                shape_type st(D, 1);
                for (size_type i = 1; i < D; ++i)
                {
                    st[D - (i + 1)] = _shape[D - i] * st[D - i];
                }
                return st;
            }

        protected:
            device_pointer m_buffer;
            const shape_type &m_shape;
            const shape_type &m_stride;
            size_type m_totsize;
        };

        // tensordot expression parameterised by a format policy
        template <typename format>
        class tensordot_expr<format, void> : public tensor_contraction_expression, public expression_base<tensordot_expr<format>, true>, public dense_type
        {
            using a_tensor_type = typename format::a_tensor_type;
            using b_tensor_type = typename format::b_tensor_type;

            static_assert(is_same_value<a_tensor_type, b_tensor_type>::value, "Failed to construct tensordot_expr object.  The two input tensors must have the same value_type.");
            static_assert(is_same_backend<a_tensor_type, b_tensor_type>::value, "Failed to construct tensordot_expr object.  The two input tensors must have the same backend type.");

            static_assert(is_dense<a_tensor_type>::value && is_dense<b_tensor_type>::value, "Failed to construct tensordot_expr object.  The two input tensor must both be dense tensors.");

            using a_value_type = typename format::a_value_type;
            using b_value_type = typename format::b_value_type;

        public:
            using format_type = format;
            using base_type = expression_base<tensordot_expr<format>, true>;
            static constexpr size_t rank = format::rank;
            static constexpr bool dynamic_rank = format::dynamic_rank;
            using backend_type = typename format::backend_type;
            using size_type = typename format::size_type;
            using shape_type = typename format::shape_type;
            using inds_type = typename format::inds_type;
            using ttype = typename backend_type::transform_type;

            // the arithmetic type of the contraction.  This is the value type of the single
            // gemm the expression maps onto, and so also the type of the scalar prefactor and
            // of any workspace bound to the expression.  It is never const qualified, even
            // when the operands themselves are const views.
            using value_type = typename format::value_type;

            using result_type = typename format::result_type;

        protected:
            using a_tensor_trans_type = typename format::a_tensor_trans_type;
            using b_tensor_trans_type = typename format::b_tensor_trans_type;

            // the element type as the backend stores it, and the corresponding pointer types.
            // The two operands are constrained to share a value type, so a single set of
            // typedefs covers both of them as well as the workspace.
            using work_value_type = typename device_type<value_type, backend_type>::type;
            using work_pointer = typename std::add_pointer<work_value_type>::type;
            using const_work_pointer = typename std::add_pointer<typename std::add_const<work_value_type>::type>::type;

            // the window type used to materialise an operand into a bound workspace
            using workspace_view_type = tensordot_workspace_view<value_type, backend_type>;

            // the rank 2 views the two operands are handed to the gemm through.  These are
            // exactly the types the operands' own reinterpret_shape produces, so the
            // materialised and the elided routes end up in the same gemm instantiation.
            using a_mat_type = decltype(std::declval<const a_tensor_type &>().reinterpret_shape(std::declval<size_type>(), std::declval<size_type>()));
            using b_mat_type = decltype(std::declval<const b_tensor_type &>().reinterpret_shape(std::declval<size_type>(), std::declval<size_type>()));
            using product_type = matrix_matrix_product<a_mat_type, b_mat_type>;
            using product_value_type = typename product_type::value_type;

            // The buffers a permuted operand is written into when no workspace has been bound.
            // These are owned by the expression object and are only ever touched on that
            // fallback path - a bound workspace leaves them empty.
            a_tensor_trans_type _trans_a;
            b_tensor_trans_type _trans_b;

            const a_tensor_type &_A;
            const b_tensor_type &_B;

            inds_type _Ainds;
            inds_type _Binds;

            size_type _D;

            bool _conjA = false;
            bool _conjB = false;

        public:
            template <typename icontainer1, typename icontainer2>
            tensordot_expr(const a_tensor_type &A, const b_tensor_type &B, const icontainer1 &cindsa, const icontainer2 &cindsb, bool conjA = false, bool conjB = false) : base_type(format::initial_shape()), _A(A), _B(B), _conjA(conjA), _conjB(conjB), m_coeff(value_type(1.0)), m_working(nullptr), m_working_size(0), m_conj_working(nullptr), m_conj_working_size(0)
            {
                ASSERT(cindsa.size() == cindsb.size(), "Failed to compute tensordot.  Contraction indices are not the same length.");
                _D = cindsa.size();

                format::resize(_Ainds, _D);
                format::resize(_Binds, _D);

                const size_type arank = format::tensor_rank_a(A);
                const size_type brank = format::tensor_rank_b(B);

                // check that the index arrays are all valid
                for (size_type i = 0; i < _D; ++i)
                {
                    ASSERT(cindsa[i] >= 0, "Failed to compute tensordot, A contraction index out of bounds.");
                    ASSERT(cindsb[i] >= 0, "Failed to compute tensordot, B contraction index out of bounds.");

                    _Ainds[i] = cindsa[i];
                    _Binds[i] = cindsb[i];

                    ASSERT(_Ainds[i] < arank, "Failed to compute tensordot, A contraction index out of bounds.");
                    ASSERT(_Binds[i] < brank, "Failed to compute tensordot, B contraction index out of bounds.");
                }
                {
                    std::set<size_type> sA(_Ainds.begin(), _Ainds.end());
                    std::set<size_type> sB(_Binds.begin(), _Binds.end());
                    ASSERT(sA.size() == _Ainds.size(), "Failed to compute tensordot, repeated A contraction index.");
                    ASSERT(sB.size() == _Binds.size(), "Failed to compute tensordot, repeated B contraction index.");
                }

                // work out the size of the final contracted array. This makes use of the numpy result order so the result indices will be ordered
                // uncontracted indices of A in order followed by uncontracted indices of B in order
                format::resize(this->m_shape, arank + brank - (2 * _D));
                size_type counter = 0;
                for (size_type i = 0; i < arank; ++i)
                {
                    if (std::find(_Ainds.begin(), _Ainds.end(), i) == _Ainds.end())
                    {
                        this->m_shape[counter] = A.shape(i);
                        ++counter;
                    }
                }
                for (size_type i = 0; i < brank; ++i)
                {
                    if (std::find(_Binds.begin(), _Binds.end(), i) == _Binds.end())
                    {
                        this->m_shape[counter] = B.shape(i);
                        ++counter;
                    }
                }

                // a full contraction of both operands leaves no free indices.  How that scalar
                // result is stored depends on the format - see set_scalar_shape.
                if (counter == 0)
                {
                    format::set_scalar_shape(this->m_shape);
                }

                // Everything about how the contraction will be carried out follows from the
                // operand shapes and the contraction indices alone, so it is settled here
                // rather than at evaluation.  That is what lets requires_workspace() and
                // working_size() be answered before the expression has ever been evaluated.
                CALL_AND_HANDLE(compute_plan(arank, brank), "Failed to construct tensordot_expr object.  Failed to plan the contraction.");
            }

            // copy with an additional scalar prefactor folded into the expression.  The
            // permuted copy buffers are scratch and are deliberately not carried over; any
            // bound workspace is, since the copy contracts exactly the same operands in
            // exactly the same way and so needs exactly the same amount of scratch.
            tensordot_expr(const tensordot_expr &o, const value_type &factor)
                : base_type(o.shape()), _A(o._A), _B(o._B), _Ainds(o._Ainds), _Binds(o._Binds), _D(o._D), _conjA(o._conjA), _conjB(o._conjB), m_coeff(o.m_coeff * factor), m_working(o.m_working), m_working_size(o.m_working_size), m_conj_working(o.m_conj_working), m_conj_working_size(o.m_conj_working_size), m_plan(o.m_plan)
            {
                m_plan.evaluated = false;
                m_plan.a_buffer = nullptr;
                m_plan.b_buffer = nullptr;
            }

            size_type ncontracted() const { return _D; }
            const a_tensor_type &Atensor() const { return _A; }
            const b_tensor_type &Btensor() const { return _B; }
            const inds_type &contraction_inds_A() const { return _Ainds; }
            const inds_type &contraction_inds_B() const { return _Binds; }
            const value_type &coeff() const { return m_coeff; }

        public:
            //////////////////////////////////////////////////////////////////////////////////////
            //  Record of how this expression carries the contraction out.                       //
            //                                                                                   //
            //  needs_transpose_a / needs_transpose_b say whether the corresponding operand has  //
            //  to be materialised as a permuted copy, opA / opB are the GEMM operation flags    //
            //  that the two matrix views are handed to the backend with, and m, n, k are the    //
            //  extents of the single GEMM.  Nothing in the evaluation reads any of this back -  //
            //  the record exists so that callers and tests can assert that the transpose        //
            //  elision fast path is taken for a given contraction pattern, and so that the      //
            //  workspace protocol can be answered without evaluating anything.                  //
            //                                                                                   //
            //  Every field below is filled in by the constructor and is meaningful straight     //
            //  away.  The two exceptions are evaluated, which stays false until the expression  //
            //  has actually been applied to a destination, and a_buffer / b_buffer, which       //
            //  record the buffers the last GEMM read its operands out of and are null until     //
            //  then.                                                                            //
            //////////////////////////////////////////////////////////////////////////////////////
            struct contraction_plan
            {
                bool evaluated = false;
                bool needs_transpose_a = true;
                bool needs_transpose_b = true;
                ttype opA = backend_type::op_t;
                ttype opB = backend_type::op_n;
                size_type m = 0;
                size_type n = 0;
                size_type k = 0;

                // whether each operand enters the gemm transposed, and the extents of the two
                // rank 2 views as they are handed to it
                bool transA = true;
                bool transB = false;
                size_type arows = 0;
                size_type acols = 0;
                size_type brows = 0;
                size_type bcols = 0;

                // the number of elements each operand stores.  arows*acols == asize and
                // brows*bcols == bsize always hold - the two views are reinterpretations of
                // the whole of their operand.
                size_type asize = 0;
                size_type bsize = 0;

                //////////////////////////////////////////////////////////////////////////
                //  The route the host evaluation takes, and the extra extents the       //
                //  batched route needs.                                                 //
                //                                                                      //
                //  For materialise_gemm every field below is zero and none of them is   //
                //  read.  For batched_gemm the two operands are left where they lie -   //
                //  needs_transpose_a and needs_transpose_b are both false and the        //
                //  permutation vectors below stay empty - and each is treated as        //
                //  `batch` contiguous row major matrices, (m x kbatch) for the left     //
                //  operand and (n x kbatch) for the right, `stride_a` and `stride_b`    //
                //  elements apart.  k == batch * kbatch always holds: the composite     //
                //  contracted index of the general route splits into the leading block  //
                //  that indexes the batch and the trailing block that each individual   //
                //  gemm sums over.                                                      //
                //////////////////////////////////////////////////////////////////////////
                tensordot_strategy strategy = tensordot_strategy::materialise_gemm;
                size_type batch = 0;
                size_type kbatch = 0;
                size_type stride_a = 0;
                size_type stride_b = 0;

                // whether the single gemm needs a conjugation workspace, and if so whether it
                // holds the left or the right operand.  Only exactly one operand flagged op_c
                // needs one: two of them are handled by conjugating the result instead, and
                // for a real value type the flag is a no-op that the product drops.
                bool conj_workspace = false;
                bool conj_workspace_on_a = false;

                // the permutation each materialised operand is written out under, and the
                // shape and (contiguous, row major) stride it ends up with.  All of them are
                // empty for an elided operand.  The strides are kept here rather than worked
                // out at evaluation so that describing the destination of a transposition
                // costs no allocation.
                std::vector<size_type> aperm;
                std::vector<size_type> bperm;
                std::vector<size_type> ashape;
                std::vector<size_type> bshape;
                std::vector<size_type> astride;
                std::vector<size_type> bstride;

                // the buffers the last evaluation actually read the two operands out of.  For
                // an elided operand this is the operand's own buffer; for a materialised one
                // it is either the bound workspace or the expression's own transposition
                // buffer, which is what makes it possible to check that a bound workspace was
                // really used in place of an allocation.
                const void *a_buffer = nullptr;
                const void *b_buffer = nullptr;

                //////////////////////////////////////////////////////////////////////////
                //  The same contraction, described the way cuTENSOR wants it.           //
                //                                                                      //
                //  These are filled in only for the cuda backend (they stay empty, and  //
                //  so allocate nothing, on blas) and they describe the contraction over //
                //  the operands AS THEY LIE: extents and row major strides of the two   //
                //  operands and of the result, and a mode label per index.  The labels  //
                //  are what carry the contraction - a label shared between A and B is a //
                //  contracted pair, a label that survives into C is a free index - so   //
                //  no operand has to be permuted first and none of the transposition    //
                //  fields above are consulted on that path.                             //
                //                                                                      //
                //  cmodeC lists A's free indices in order followed by B's, which is the //
                //  numpy result ordering the constructor built m_shape under, so cextC  //
                //  is m_shape.  The one exception is a contraction with no free index   //
                //  at all: cuTENSOR is given a length one free mode appended to A (and  //
                //  so to C), which is the same single element that                      //
                //  dyn_tensordot_expr_format::set_scalar_shape asks the result to hold. //
                //////////////////////////////////////////////////////////////////////////
                std::vector<std::int64_t> cextA, cstrA;
                std::vector<std::int32_t> cmodeA;
                std::vector<std::int64_t> cextB, cstrB;
                std::vector<std::int32_t> cmodeB;
                std::vector<std::int64_t> cextC, cstrC;
                std::vector<std::int32_t> cmodeC;
            };

            const contraction_plan &plan() const { return m_plan; }

        public:
            //////////////////////////////////////////////////////////////////////////////////////
            //  Workspace protocol.                                                              //
            //                                                                                   //
            //  All sizes below are counted in elements of value_type, matching the convention   //
            //  of the rank 3 rank 3 contraction's working_size().                               //
            //                                                                                   //
            //  A single bound buffer serves the whole contraction.  It is carved up in this     //
            //  order, and only the blocks that are actually needed are present:                 //
            //                                                                                   //
            //      [ permuted A : asize ][ permuted B : bsize ][ conjugated operand : csize ]   //
            //                                                                                   //
            //  The first block is present only when the left operand has to be materialised,    //
            //  the second only when the right one has, and the third only when the gemm needs   //
            //  a conjugation workspace - in which case csize is asize or bsize according to     //
            //  which of the two operands carries the op_c flag.                                 //
            //                                                                                   //
            //  A conjugation workspace may instead be bound separately, in which case the       //
            //  third block is taken from it and the main buffer only has to cover the first     //
            //  two - so bind the conjugation workspace FIRST if both are to be bound, since     //
            //  that is what lets bind_workspace accept a buffer of only                         //
            //  transposition_working_size().  Whatever is not covered by a bound buffer falls   //
            //  back to a buffer the expression allocates for itself, so an expression with      //
            //  nothing bound behaves exactly as it did before the protocol existed.             //
            //                                                                                   //
            //  ON THE CUDA BACKEND NONE OF THAT APPLIES.  There the contraction is a            //
            //  single cutensorContract over the operands as they lie (see                       //
            //  apply_contraction_cutensor below): nothing is permuted, nothing is               //
            //  conjugated into a buffer, and the only scratch anybody needs is whatever         //
            //  cuTENSOR's own plan asks for - usually none.  working_size() therefore           //
            //  reports THAT requirement, rounded up to whole elements of value_type, so         //
            //  that a call site which pre-binds a workspace binds the buffer the device         //
            //  route will actually use rather than a pair of transposition buffers it will      //
            //  not.  The blas sizes stay available as gemm_*_working_size() and are what        //
            //  the host route asks for; a bound buffer too small for that route - which is      //
            //  the normal state of affairs on cuda - is simply not used by it.                  //
            //////////////////////////////////////////////////////////////////////////////////////

            // elements needed for the permuted copies of the operands, on the gemm route
            size_type gemm_transposition_working_size() const
            {
                return (m_plan.needs_transpose_a ? m_plan.asize : 0) + (m_plan.needs_transpose_b ? m_plan.bsize : 0);
            }

            // elements needed for the conjugation workspace, zero when the gemm does not need one
            size_type gemm_conjugation_working_size() const
            {
                if (!m_plan.conj_workspace)
                {
                    return 0;
                }
                return m_plan.conj_workspace_on_a ? m_plan.asize : m_plan.bsize;
            }

            // elements a single buffer has to provide to cover the whole gemm route
            size_type gemm_working_size() const { return gemm_transposition_working_size() + gemm_conjugation_working_size(); }

            // The advertised sizes.  These are the gemm sizes on every backend but cuda,
            // where the whole requirement is the cuTENSOR plan's own workspace and there is
            // no separate conjugation block at all.
            size_type transposition_working_size() const
            {
#ifdef PYTTN_BUILD_CUDA
                if constexpr (std::is_same<backend_type, cuda_backend>::value)
                {
                    return cutensor_working_size();
                }
#endif
                return gemm_transposition_working_size();
            }

            size_type conjugation_working_size() const
            {
#ifdef PYTTN_BUILD_CUDA
                if constexpr (std::is_same<backend_type, cuda_backend>::value)
                {
                    return 0;
                }
#endif
                return gemm_conjugation_working_size();
            }

            // elements a single buffer has to provide to cover the whole contraction
            size_type working_size() const { return transposition_working_size() + conjugation_working_size(); }

            bool requires_workspace() const { return working_size() != 0; }

            //////////////////////////////////////////////////////////////////////////////////////
            //  The size a single bound buffer has to have for the contraction never to           //
            //  allocate a buffer of its own, whichever of its two routes it ends up taking.      //
            //                                                                                    //
            //  working_size() is the requirement of the route the expression normally takes -    //
            //  the cuTENSOR plan's own scratch on cuda, the transposition and conjugation        //
            //  buffers on blas.  A cuda contraction whose operands happen to be host resident    //
            //  declines the device route (see apply_contraction_cutensor) and falls back to      //
            //  the gemm route, which asks for gemm_working_size() instead, and a buffer sized    //
            //  only for the cuTENSOR plan does not cover it.  On every other backend the two     //
            //  are the same number.                                                              //
            //                                                                                    //
            //  A call site inside a sweep cannot afford an owning allocation on either route,    //
            //  so it binds a buffer of THIS size rather than of working_size().                  //
            //////////////////////////////////////////////////////////////////////////////////////
            size_type bound_workspace_size() const { return std::max(working_size(), gemm_working_size()); }

            template <typename working_type>
            tensordot_expr &bind_workspace(working_type &working)
            {
                static_assert(is_dense<working_type>(), "Failed to bind a tensordot workspace.  The input temporary object type is not a dense tensor.");
                static_assert(std::is_same<typename std::remove_cv<typename working_type::value_type>::type, value_type>::value, "Failed to bind a tensordot workspace.  The working_type tensor must have the same value_type as the input tensors.");
                static_assert(std::is_same<typename working_type::backend_type, backend_type>::value, "Failed to bind a tensordot workspace.  The working_type tensor must have the same backend_type as the input tensors.");
                try
                {
                    ASSERT(m_working == nullptr, "A working buffer has already been bound.");
                    // a separately bound conjugation workspace already covers the third block
                    const size_type required = (m_conj_working != nullptr) ? transposition_working_size() : working_size();
                    ASSERT(working.size() >= required, "The workspace array is not large enough to store the temporary objects.");
                    m_working = working.buffer();
                    m_working_size = working.size();
                    return *this;
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to bind workspace buffer.");
                }
            }

            void unbind_workspace()
            {
                m_working = nullptr;
                m_working_size = 0;
            }

            template <typename conj_type>
            tensordot_expr &bind_conjugate_workspace(conj_type &cworking)
            {
                static_assert(is_dense<conj_type>(), "Failed to bind a tensordot conjugation workspace.  The input temporary object type is not a dense tensor.");
                static_assert(std::is_same<typename std::remove_cv<typename conj_type::value_type>::type, value_type>::value, "Failed to bind a tensordot conjugation workspace.  The conj_type tensor must have the same value_type as the input tensors.");
                static_assert(std::is_same<typename conj_type::backend_type, backend_type>::value, "Failed to bind a tensordot conjugation workspace.  The conj_type tensor must have the same backend_type as the input tensors.");
                try
                {
                    ASSERT(m_conj_working == nullptr, "A conjugate workspace buffer has already been bound.");
                    ASSERT(cworking.size() >= conjugation_working_size(), "The conjugate workspace array is not large enough to store the temporary objects.");
                    m_conj_working = cworking.buffer();
                    m_conj_working_size = cworking.size();
                    return *this;
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to bind conjugate workspace buffer.");
                }
            }

            void unbind_conjugate_workspace()
            {
                m_conj_working = nullptr;
                m_conj_working_size = 0;
            }

        public:
            // function for evaluating the tensordot expression.  This can be applied to any
            // dense destination that actually has indices: a fixed rank tensor of non zero
            // rank, or a dynamic rank tensor.  The latter is given a static rank of 0 and so
            // has to be admitted through the dynamic tag rather than through its rank.
            //
            // beta scales whatever the destination already holds and coeff_scale scales the
            // expression's own prefactor, exactly as they do for the matrix product this maps
            // onto.  The defaults overwrite the destination with the unscaled contraction.
            template <typename array_type>
            typename std::enable_if<is_dense<array_type>::value && (array_type::rank != 0 || is_dynamic_rank<array_type>::value), void>::type applicative(array_type &res, value_type beta = value_type(0.0), value_type coeff_scale = value_type(1.0))
            {
                apply_impl(res, beta, coeff_scale, std::integral_constant<bool, format::dynamic_rank>());
            }

            // res += expr and res -= expr.  These are a single gemm with beta = +-1 rather
            // than a contraction into a temporary followed by an accumulation, so nothing is
            // allocated for the result.  The destination is written in place and therefore has
            // to already have exactly the shape of the contraction.
            template <typename array_type>
            typename std::enable_if<is_dense<array_type>::value && (array_type::rank != 0 || is_dynamic_rank<array_type>::value), void>::type addition_applicative(array_type &res, value_type coeff_scale = value_type(1.0))
            {
                CALL_AND_HANDLE(assert_result_shape(res), "Failed to addition assign tensordot.");
                apply_impl(res, value_type(1.0), coeff_scale, std::integral_constant<bool, format::dynamic_rank>());
            }

            // Note the asymmetry with beta above: a subtraction is beta = +1 with the
            // prefactor negated, not beta = -1.  res -= expr has to leave the destination
            // holding res - expr, and a gemm forms coeff*op(A)op(B) + beta*res, so beta is
            // what multiplies the destination and it is the prefactor that carries the minus
            // sign.  The matrix product and contraction bases follow the same convention.
            template <typename array_type>
            typename std::enable_if<is_dense<array_type>::value && (array_type::rank != 0 || is_dynamic_rank<array_type>::value), void>::type subtraction_applicative(array_type &res, value_type coeff_scale = value_type(1.0))
            {
                CALL_AND_HANDLE(assert_result_shape(res), "Failed to subtraction assign tensordot.");
                apply_impl(res, value_type(1.0), -coeff_scale, std::integral_constant<bool, format::dynamic_rank>());
            }

        protected:
            //////////////////////////////////////////////////////////////////////////////////////
            //  Transpose elision.                                                               //
            //                                                                                   //
            //  The contraction is a single GEMM over the composite index k that runs over the   //
            //  contracted modes of both operands.  The order in which the individual modes are  //
            //  enumerated inside k is free - it is only a summation order - as long as the two  //
            //  operands agree on it.  order below is that choice, expressed as a permutation    //
            //  of the contraction pairs, and it is picked so that as many operands as possible  //
            //  can be handed to the GEMM without being copied first.                            //
            //                                                                                   //
            //  An operand can be used directly, out of its own buffer, when its contracted      //
            //  modes already form a contiguous block, in the chosen order, at one end of its    //
            //  index list:                                                                      //
            //    - block at the FRONT: the buffer already is the (k, free) row major matrix,    //
            //      so the operand enters the GEMM transposed;                                   //
            //    - block at the BACK : the buffer already is the (free, k) row major matrix,    //
            //      so the operand enters the GEMM untransposed.                                 //
            //  Either way the free modes are left in increasing order, which is exactly the     //
            //  numpy result ordering that the constructor assumed when it built the result      //
            //  shape.  Anything else still needs the permuted copy.                             //
            //////////////////////////////////////////////////////////////////////////////////////

            // If the contracted indices of an operand are exactly the block
            // [offset, offset + D) of that operand's index list, this fills order with the
            // unique permutation of the contraction pairs that lists them in increasing order
            // and returns true.  Otherwise it returns false and order is left unusable.
            static bool block_order(const inds_type &cinds, size_type D, size_type offset, std::vector<size_type> &order)
            {
                order.assign(D, 0);
                std::vector<bool> filled(D, false);
                for (size_type i = 0; i < D; ++i)
                {
                    const size_type c = cinds[i];
                    if (c < offset || (c - offset) >= D)
                    {
                        return false;
                    }
                    const size_type slot = c - offset;
                    if (filled[slot])
                    {
                        return false;
                    }
                    filled[slot] = true;
                    order[slot] = i;
                }
                return true;
            }

            // whether, when the contraction pairs are enumerated in the given order, the
            // contracted indices of an operand are the increasing block [offset, offset + D).
            static bool is_block(const inds_type &cinds, const std::vector<size_type> &order, size_type D, size_type offset)
            {
                for (size_type i = 0; i < D; ++i)
                {
                    if (cinds[order[i]] != offset + i)
                    {
                        return false;
                    }
                }
                return true;
            }

            //////////////////////////////////////////////////////////////////////////////////////
            //  The batched gemm pattern, one operand at a time.                                 //
            //                                                                                   //
            //  Returns the size p of the leading contracted block when the contracted modes of  //
            //  an operand of rank trank are exactly [0, p) together with [trank - q, trank),    //
            //  with p >= 1, q = D - p >= 1 and at least one free mode left between them.  That  //
            //  is precisely the shape for which the operand's own buffer is a contiguous batch  //
            //  of row major (free x trailing) matrices and no permuted copy is needed.          //
            //                                                                                   //
            //  Returns 0 for anything else, INCLUDING the two cases in which the contracted     //
            //  modes are an end block on their own (p == 0 or p == D): those are exactly the    //
            //  operands the general route can already use out of their own buffer, so they      //
            //  belong to it and not here.                                                       //
            //////////////////////////////////////////////////////////////////////////////////////
            static size_type split_block(const inds_type &cinds, size_type D, size_type trank)
            {
                // a leading and a trailing block plus at least one free mode
                if (D < 2 || trank < D + 1)
                {
                    return 0;
                }

                std::vector<size_type> sorted(D);
                for (size_type i = 0; i < D; ++i)
                {
                    sorted[i] = cinds[i];
                }
                std::sort(sorted.begin(), sorted.end());

                // the leading run 0, 1, 2, ...
                size_type p = 0;
                while (p < D && sorted[p] == p)
                {
                    ++p;
                }
                if (p == 0 || p == D)
                {
                    return 0;
                }

                // everything the leading run did not take has to be the trailing run
                const size_type q = D - p;
                for (size_type i = 0; i < q; ++i)
                {
                    if (sorted[p + i] != trank - q + i)
                    {
                        return 0;
                    }
                }
                return p;
            }

            //////////////////////////////////////////////////////////////////////////////////////
            //  Whether the two operands' splits describe the SAME batch and the same trailing   //
            //  summation index.                                                                 //
            //                                                                                   //
            //  Both operands present their contracted modes as a leading block [0, p) and a     //
            //  trailing block at the end.  For the batch index of the left operand to be the    //
            //  batch index of the right one, every contraction pair has to join a leading mode  //
            //  to a leading mode (and a trailing to a trailing), and the two blocks have to     //
            //  enumerate their modes in the same order.  Since the leading modes are exactly    //
            //  [0, p) on both sides, the only order preserving pairing between them is the      //
            //  identity, and likewise the trailing modes have to be paired off at equal offsets //
            //  from the end.  That is the whole test.                                           //
            //////////////////////////////////////////////////////////////////////////////////////
            static bool splits_agree(const inds_type &acinds, const inds_type &bcinds, size_type D,
                                     size_type p, size_type arank, size_type brank)
            {
                for (size_type i = 0; i < D; ++i)
                {
                    const bool alead = (acinds[i] < p);
                    const bool blead = (bcinds[i] < p);
                    if (alead != blead)
                    {
                        return false;
                    }
                    if (alead)
                    {
                        if (acinds[i] != bcinds[i])
                        {
                            return false;
                        }
                    }
                    else
                    {
                        // equal offsets from the end of each operand
                        if (arank - acinds[i] != brank - bcinds[i])
                        {
                            return false;
                        }
                    }
                }
                return true;
            }

            // Whether the batched route exists on this backend at all.  It is the host gemm
            // route specialised to one operand layout, and cuda never takes the gemm route
            // except as a host residency fallback - where the general route is the one that
            // has always run - so it is disabled there outright.
            static constexpr bool batched_strategy_available()
            {
#ifdef PYTTN_BUILD_CUDA
                if constexpr (std::is_same<backend_type, cuda_backend>::value)
                {
                    return false;
                }
#endif
                return true;
            }

            // The permutation that brings the contracted indices of an operand to the front of
            // the tensor - enumerated in the given pair order - leaving the uncontracted
            // indices behind them in their original order.  Applying this permutation makes
            // the operand a (k x free) row major matrix that the GEMM consumes directly, and it
            // is what makes the uncontracted indices of the result come out in the numpy order
            // that the constructor assumed when it built the result shape.
            //
            // This is deliberately kept separate from the materialisation of the permuted copy:
            // an operand is only pushed through here when the elision analysis above has
            // decided that its own buffer cannot be used as it stands.
            static std::vector<size_type> contraction_first_order(const inds_type &cinds, const std::vector<size_type> &order, size_type D, size_type trank)
            {
                std::vector<size_type> perm;
                perm.reserve(trank);
                for (size_type i = 0; i < D; ++i)
                {
                    perm.push_back(cinds[order[i]]);
                }
                for (size_type i = 0; i < trank; ++i)
                {
                    if (std::find(perm.begin(), perm.end(), i) == perm.end())
                    {
                        perm.push_back(i);
                    }
                }
                return perm;
            }

            //////////////////////////////////////////////////////////////////////////////////////
            //  Planning of the contraction.                                                     //
            //                                                                                   //
            //  This depends on nothing but the shapes of the two operands and the contraction    //
            //  indices, all of which the constructor already has, so it is done once there.      //
            //  The evaluation then only has to materialise whatever the plan says has to be      //
            //  materialised and issue the GEMM.                                                  //
            //////////////////////////////////////////////////////////////////////////////////////
            void compute_plan(size_type arank, size_type brank)
            {
                // the extent of the contracted block, and with it the two free extents.  The
                // agreement of the two operands on the contracted extents is a property of the
                // shapes rather than of the plan and is checked at evaluation, where it always
                // was; k is well defined from the left operand alone.
                size_type k = 1;
                for (size_type i = 0; i < _D; ++i)
                {
                    k *= _A.shape(_Ainds[i]);
                }

                m_plan.k = k;
                m_plan.asize = _A.size();
                m_plan.bsize = _B.size();
                m_plan.m = (k == 0 ? 0 : m_plan.asize / k);
                m_plan.n = (k == 0 ? 0 : m_plan.bsize / k);

                const size_type m = m_plan.m;
                const size_type n = m_plan.n;

                // step 1 - choose the order in which the contracted modes are enumerated
                std::vector<size_type> order(_D);
                for (size_type i = 0; i < _D; ++i)
                {
                    order[i] = i;
                }

                // the orders, if any, that would let each operand be used out of its own
                // buffer.  At most one such order exists per operand: the front and the back
                // blocks only coincide when the operand is contracted over every one of its
                // indices, and then they are the same order anyway.
                std::vector<size_type> aorder, border;
                const bool a_elidable = block_order(_Ainds, _D, 0, aorder) || block_order(_Ainds, _D, arank - _D, aorder);
                const bool b_elidable = block_order(_Binds, _D, 0, border) || block_order(_Binds, _D, brank - _D, border);

                if (a_elidable && b_elidable)
                {
                    // both operands could be used directly, but only if they agree on the
                    // enumeration order.  When they disagree only one of the two copies can be
                    // skipped, so skip the larger one.
                    order = (aorder == border || m >= n) ? aorder : border;
                }
                else if (a_elidable)
                {
                    order = aorder;
                }
                else if (b_elidable)
                {
                    order = border;
                }

                // step 2 - the layout of each operand under that order.  A materialised
                // operand always ends up with its contracted block at the front, so it shares
                // the front layout.
                const bool a_front = is_block(_Ainds, order, _D, 0);
                const bool a_back = !a_front && is_block(_Ainds, order, _D, arank - _D);
                const bool b_front = is_block(_Binds, order, _D, 0);
                const bool b_back = !b_front && is_block(_Binds, order, _D, brank - _D);

                m_plan.needs_transpose_a = !(a_front || a_back);
                m_plan.needs_transpose_b = !(b_front || b_back);

                m_plan.transA = !a_back;
                m_plan.transB = b_back;

                m_plan.arows = m_plan.transA ? k : m;
                m_plan.acols = m_plan.transA ? m : k;
                m_plan.brows = m_plan.transB ? n : k;
                m_plan.bcols = m_plan.transB ? k : n;

                // step 2b - the batched route.  When BOTH operands split into a leading and a
                // trailing contracted block around a contiguous run of free modes, and the two
                // splits describe the same batch, neither operand has to be copied: each one
                // already is a contiguous batch of row major matrices and the contraction is
                // the sum of their individual products.  See tensordot_strategy above.
                //
                // Nothing that the general route can already elide reaches this - split_block
                // rejects an end block outright - so this only ever replaces a route that would
                // have materialised BOTH operands.
                m_plan.strategy = tensordot_strategy::materialise_gemm;
                m_plan.batch = 0;
                m_plan.kbatch = 0;
                m_plan.stride_a = 0;
                m_plan.stride_b = 0;
                if constexpr (batched_strategy_available())
                {
                    const size_type ap = split_block(_Ainds, _D, arank);
                    const size_type bp = (ap == 0) ? 0 : split_block(_Binds, _D, brank);
                    if (ap != 0 && ap == bp && splits_agree(_Ainds, _Binds, _D, ap, arank, brank))
                    {
                        // the batch index is the leading block, the gemm's own contracted
                        // index is the trailing one.  k is their product, so one of them
                        // determines the other.
                        size_type nbatch = 1;
                        for (size_type i = 0; i < ap; ++i)
                        {
                            nbatch *= _A.shape(i);
                        }

                        if (nbatch != 0 && k % nbatch == 0)
                        {
                            m_plan.strategy = tensordot_strategy::batched_gemm;
                            m_plan.batch = nbatch;
                            m_plan.kbatch = k / nbatch;

                            // neither operand is copied, and each enters its gemm as a
                            // (free x kbatch) row major matrix: the left one untransposed and
                            // the right one transposed, which is the (m, kbatch) x (kbatch, n)
                            // product the destination wants.
                            m_plan.needs_transpose_a = false;
                            m_plan.needs_transpose_b = false;
                            m_plan.transA = false;
                            m_plan.transB = true;
                            m_plan.arows = m;
                            m_plan.acols = m_plan.kbatch;
                            m_plan.brows = n;
                            m_plan.bcols = m_plan.kbatch;
                            m_plan.stride_a = m * m_plan.kbatch;
                            m_plan.stride_b = n * m_plan.kbatch;
                        }
                    }
                }

                // step 3 - the operation flags.  The backends carry four of them rather than
                // the three of a plain BLAS gemm: op_n, op_t, op_h (conjugate transpose) and
                // op_c (conjugate, no transposition).  A conjugated operand that the GEMM
                // already transposes is therefore free - it becomes op_h.  A conjugated
                // operand that the GEMM does not transpose becomes op_c, which
                // matrix_matrix_product implements by conjugating that operand into a bound
                // workspace first (one extra pass over it), or, when both operands are op_c at
                // once, by conjugating the result of the unconjugated product instead, which
                // needs no workspace at all.  A conjugation is never dropped and never
                // silently forces a materialisation.
                m_plan.opA = m_plan.transA ? (_conjA ? backend_type::op_h : backend_type::op_t) : (_conjA ? backend_type::op_c : backend_type::op_n);
                m_plan.opB = m_plan.transB ? (_conjB ? backend_type::op_h : backend_type::op_t) : (_conjB ? backend_type::op_c : backend_type::op_n);

                const bool a_needs_workspace = (m_plan.opA == backend_type::op_c);
                const bool b_needs_workspace = (m_plan.opB == backend_type::op_c);
                m_plan.conj_workspace = is_complex<value_type>::value && (a_needs_workspace != b_needs_workspace);
                m_plan.conj_workspace_on_a = a_needs_workspace;

                // step 4 - the permutations, and the shapes they produce, for whichever
                // operands cannot be used out of their own buffer.  Note that the operands
                // need not be dynamic rank tensors themselves - a static rank operand
                // transposes just as well, the transpose expression is generic in the rank of
                // its argument.
                m_plan.aperm.clear();
                m_plan.ashape.clear();
                m_plan.astride.clear();
                m_plan.bperm.clear();
                m_plan.bshape.clear();
                m_plan.bstride.clear();
                if (m_plan.needs_transpose_a)
                {
                    CALL_AND_HANDLE(m_plan.aperm = contraction_first_order(_Ainds, order, _D, arank), "Failed to compute tensordot.  Failed to construct the permutation of the left operand.");
                    m_plan.ashape.resize(arank);
                    for (size_type i = 0; i < arank; ++i)
                    {
                        m_plan.ashape[i] = _A.shape(m_plan.aperm[i]);
                    }
                    m_plan.astride = workspace_view_type::contiguous_stride(m_plan.ashape);
                }
                if (m_plan.needs_transpose_b)
                {
                    CALL_AND_HANDLE(m_plan.bperm = contraction_first_order(_Binds, order, _D, brank), "Failed to compute tensordot.  Failed to construct the permutation of the right operand.");
                    m_plan.bshape.resize(brank);
                    for (size_type i = 0; i < brank; ++i)
                    {
                        m_plan.bshape[i] = _B.shape(m_plan.bperm[i]);
                    }
                    m_plan.bstride = workspace_view_type::contiguous_stride(m_plan.bshape);
                }

#ifdef PYTTN_BUILD_CUDA
                // step 5 - the cuTENSOR description of the same contraction.  This is the
                // only thing the cuda route reads out of the plan, and it is worked out
                // here, once, for the same reason everything else in the plan is.
                if constexpr (std::is_same<backend_type, cuda_backend>::value)
                {
                    CALL_AND_HANDLE(compute_cutensor_description(arank, brank), "Failed to compute tensordot.  Failed to construct the cutensor description of the contraction.");
                }
#endif
            }

            // the row major stride of a contiguous tensor of the given (int64) extents
            static std::vector<std::int64_t> contiguous_stride_64(const std::vector<std::int64_t> &ext)
            {
                const size_t D = ext.size();
                std::vector<std::int64_t> st(D, 1);
                for (size_t i = 1; i < D; ++i)
                {
                    st[D - (i + 1)] = ext[D - i] * st[D - i];
                }
                return st;
            }

            //////////////////////////////////////////////////////////////////////////////////////
            //  The mode labels that express this contraction to cuTENSOR.                       //
            //                                                                                   //
            //  One distinct label per index of the problem, handed out in this order:            //
            //    - the D contraction pairs, each pair getting ONE label that is written into     //
            //      both cmodeA[_Ainds[i]] and cmodeB[_Binds[i]].  A label appearing in A and B   //
            //      but not in C is precisely cuTENSOR's definition of a contracted mode, and     //
            //      writing it at _Ainds[i] / _Binds[i] is what pairs the indices POSITION for    //
            //      position, which is numpy's (and this class's) pairing rule.                   //
            //    - A's free indices in increasing order, then B's, each getting its own label    //
            //      which is also appended to cmodeC.  That makes C's index order the numpy       //
            //      result order the constructor already built m_shape under, so no permutation   //
            //      of the result is needed either.                                               //
            //                                                                                   //
            //  Because the labels carry the whole contraction, both operands are described       //
            //  exactly as they lie in memory - their own extents, contiguous row major strides   //
            //  - and no permutation buffer exists on this route.                                 //
            //////////////////////////////////////////////////////////////////////////////////////
            void compute_cutensor_description(size_type arank, size_type brank)
            {
                m_plan.cextA.resize(arank);
                m_plan.cmodeA.assign(arank, 0);
                m_plan.cextB.resize(brank);
                m_plan.cmodeB.assign(brank, 0);
                m_plan.cextC.clear();
                m_plan.cmodeC.clear();

                for (size_type i = 0; i < arank; ++i)
                {
                    m_plan.cextA[i] = static_cast<std::int64_t>(_A.shape(i));
                }
                for (size_type i = 0; i < brank; ++i)
                {
                    m_plan.cextB[i] = static_cast<std::int64_t>(_B.shape(i));
                }

                // labels start at 1 rather than 0 purely so that a zeroed mode array is
                // never mistakable for a filled one while debugging
                std::int32_t next = 1;
                for (size_type i = 0; i < _D; ++i)
                {
                    const std::int32_t label = next++;
                    m_plan.cmodeA[_Ainds[i]] = label;
                    m_plan.cmodeB[_Binds[i]] = label;
                }
                for (size_type i = 0; i < arank; ++i)
                {
                    if (std::find(_Ainds.begin(), _Ainds.end(), i) == _Ainds.end())
                    {
                        const std::int32_t label = next++;
                        m_plan.cmodeA[i] = label;
                        m_plan.cmodeC.push_back(label);
                        m_plan.cextC.push_back(m_plan.cextA[i]);
                    }
                }
                for (size_type i = 0; i < brank; ++i)
                {
                    if (std::find(_Binds.begin(), _Binds.end(), i) == _Binds.end())
                    {
                        const std::int32_t label = next++;
                        m_plan.cmodeB[i] = label;
                        m_plan.cmodeC.push_back(label);
                        m_plan.cextC.push_back(m_plan.cextB[i]);
                    }
                }

                // A full contraction leaves cuTENSOR with no result mode at all.  Rather
                // than rely on rank zero descriptor support, A (and so C) is given one
                // extra free mode of extent one: it changes no element of A - a length one
                // trailing mode leaves every stride of a row major tensor exactly as it was
                // - and gives C the single element shape that set_scalar_shape asks the
                // destination to have.
                if (m_plan.cmodeC.empty())
                {
                    const std::int32_t label = next++;
                    m_plan.cmodeA.push_back(label);
                    m_plan.cextA.push_back(1);
                    m_plan.cmodeC.push_back(label);
                    m_plan.cextC.push_back(1);
                }

                m_plan.cstrA = contiguous_stride_64(m_plan.cextA);
                m_plan.cstrB = contiguous_stride_64(m_plan.cextB);
                m_plan.cstrC = contiguous_stride_64(m_plan.cextC);
            }

            // the destination of an accumulation is written in place, so it has to already
            // have exactly the shape the contraction produces.  This mirrors the shape check
            // the tensor classes make before they hand an expression its destination.
            template <typename array_type>
            void assert_result_shape(const array_type &res) const
            {
                ASSERT(static_cast<size_type>(res.tensor_rank()) == static_cast<size_type>(this->m_shape.size()), "The result object does not have the same rank as the contraction.");
                for (size_type i = 0; i < static_cast<size_type>(this->m_shape.size()); ++i)
                {
                    ASSERT(res.shape(i) == this->m_shape[i], "The result object does not have the same shape as the contraction.");
                }
            }

            // Evaluation of the contraction.  This is shared by the fixed rank and the dynamic
            // rank paths - the only things that differ between them are the containers the
            // format policy provides, and those are already abstracted behind format.
            //
            //      res(m, n) = beta res(m, n) + coeff op(A)(m, k) op(B)(k, n)
            //
            // is a single GEMM, written into the result through a rank 2 reinterpretation of
            // its buffer.  For a plain assignment beta is zero and the result shape was fixed
            // by the constructor and the assignment machinery has resized the destination to
            // it before this is reached; for an accumulation beta is +-1 and the destination
            // was checked to already have that shape.  Either way nothing further is done to
            // the result here.
            //
            // Degenerate cases fall out of the same code.  D == 0 (an outer product) gives
            // k == 1 and an empty contracted block that is trivially at the front of both
            // operands, so the GEMM is an uncopied rank 1 update of shape (m, n).  A full
            // contraction of both operands gives m == n == 1 and a (k x 1)^T (k x 1) product
            // into the length 1 result that dyn_tensordot_expr_format::set_scalar_shape asked
            // for.
            template <typename array_type>
            void apply_contraction(array_type &res, value_type beta, value_type coeff_scale)
            {
                ASSERT(res.buffer() != _A.buffer() && res.buffer() != _B.buffer(), "tensordot does not support inplace products.");

                for (size_type i = 0; i < _D; ++i)
                {
                    ASSERT(_A.shape(_Ainds[i]) == _B.shape(_Binds[i]), "Failed to compute tensordot.  Tensor dimensions are incompatible.");
                }

                // the plan is fixed at construction, so a workspace that was large enough when
                // it was bound is still large enough now.  Checking it again here is what
                // catches a buffer that was bound to a different expression and handed on.
                if (m_working != nullptr)
                {
                    ASSERT(m_working_size >= ((m_conj_working != nullptr) ? transposition_working_size() : working_size()), "Failed to compute tensordot.  The bound workspace is not large enough to store the temporary objects.");
                }
                if (m_conj_working != nullptr)
                {
                    ASSERT(m_conj_working_size >= conjugation_working_size(), "Failed to compute tensordot.  The bound conjugation workspace is not large enough to store the temporary objects.");
                }

#ifdef PYTTN_BUILD_CUDA
                // The cuda route.  It declines - and says so, rather than throwing - when
                // the operands are currently host resident, in which case the contraction
                // falls through to the gemm route below and is dispatched to the host
                // exactly as it was before, so the heterogeneous residency behaviour of a
                // tensordot is unchanged.
                if constexpr (std::is_same<backend_type, cuda_backend>::value)
                {
                    bool done = false;
                    CALL_AND_HANDLE(done = apply_contraction_cutensor(res, beta, coeff_scale), "Failed to compute tensordot.");
                    if (done)
                    {
                        return;
                    }
                }
#endif
                CALL_AND_RETHROW(apply_contraction_gemm(res, beta, coeff_scale));
            }

#ifdef PYTTN_BUILD_CUDA
            //////////////////////////////////////////////////////////////////////////////////////
            //  The cuda route: one cutensorContract, no permutation, no temporary.              //
            //                                                                                   //
            //      res = coeff*coeff_scale * op(A) op(B) + beta * res                            //
            //                                                                                   //
            //  is a single cuTENSOR contraction over the operands as they lie.  The contraction  //
            //  itself is carried by the mode labels (see compute_cutensor_description), the      //
            //  conjugation of either operand by cuTENSOR's own elementwise operand operator -    //
            //  so no conjugation workspace exists here - and the accumulation by cuTENSOR's own  //
            //  beta, so res += / res -= is the SAME single call rather than a contraction into   //
            //  a temporary followed by an addition.  The subtraction convention is the one the   //
            //  gemm route uses: beta stays +1 and the prefactor carries the minus sign.          //
            //                                                                                   //
            //  Whatever workspace the plan asks for (usually none) is taken from a bound         //
            //  workspace when one is bound and large enough, and otherwise allocated - and       //
            //  released - by the backend.                                                        //
            //                                                                                   //
            //  @return false when the operands are host resident and the caller must use the    //
            //      gemm route instead; true when the contraction has been issued.               //
            //////////////////////////////////////////////////////////////////////////////////////
            template <typename array_type>
            bool apply_contraction_cutensor(array_type &res, value_type beta, value_type coeff_scale)
            {
                // A degenerate operand (an extent of zero anywhere) has no cuTENSOR
                // description worth building - it contracts to nothing - so it is left to
                // the gemm route, which already handles it as a zero sized gemm.
                if (m_plan.asize == 0 || m_plan.bsize == 0)
                {
                    return false;
                }

                const const_work_pointer aptr = _A.buffer();
                const const_work_pointer bptr = _B.buffer();
                const work_pointer cptr = res.buffer();

                const work_value_type alpha = to_device_scalar(m_coeff * coeff_scale);
                const work_value_type dbeta = to_device_scalar(beta);

                bool done = false;
                CALL_AND_HANDLE(done = backend_algebra<backend_type>::tensordot_contract(
                                    aptr, m_plan.cextA, m_plan.cstrA, m_plan.cmodeA, _conjA,
                                    bptr, m_plan.cextB, m_plan.cstrB, m_plan.cmodeB, _conjB,
                                    cptr, m_plan.cextC, m_plan.cstrC, m_plan.cmodeC,
                                    alpha, dbeta,
                                    static_cast<void *>(m_working), m_working_size * sizeof(work_value_type)),
                                "Failed to evaluate the cutensor contraction.");

                if (done)
                {
                    m_plan.evaluated = true;
                    m_plan.a_buffer = static_cast<const void *>(aptr);
                    m_plan.b_buffer = static_cast<const void *>(bptr);
                }
                return done;
            }

            // The plan's workspace requirement, in elements of value_type, memoised on
            // first query.  It depends on the shapes and on the operands' alignment, all
            // of which are fixed at construction; the destination's alignment is not known
            // until evaluation, so this asks for the 256 byte alignment of a base
            // allocation, which is what a whole-tensor destination has.
            size_type cutensor_working_size() const
            {
                if (!m_cutensor_ws_known)
                {
                    std::size_t bytes = 0;
                    const const_work_pointer aptr = _A.buffer();
                    const const_work_pointer bptr = _B.buffer();
                    CALL_AND_HANDLE(bytes = backend_algebra<backend_type>::tensordot_workspace(
                                        aptr, m_plan.cextA, m_plan.cstrA, m_plan.cmodeA, _conjA,
                                        bptr, m_plan.cextB, m_plan.cstrB, m_plan.cmodeB, _conjB,
                                        static_cast<const_work_pointer>(nullptr), m_plan.cextC, m_plan.cstrC, m_plan.cmodeC),
                                    "Failed to size the cutensor contraction workspace.");
                    m_cutensor_ws = (bytes + sizeof(work_value_type) - 1) / sizeof(work_value_type);
                    m_cutensor_ws_known = true;
                }
                return m_cutensor_ws;
            }
#endif

            // A host spelling scalar in the spelling the backend stores elements in.  The
            // two differ only for the cuda backend's complex types, which are layout
            // compatible with std::complex but a distinct type.
            static work_value_type to_device_scalar(const value_type &v)
            {
                if constexpr (is_complex<value_type>::value)
                {
                    return work_value_type(v.real(), v.imag());
                }
                else
                {
                    return work_value_type(v);
                }
            }

            //////////////////////////////////////////////////////////////////////////////////////
            //  The batched route: no permuted copy at all, one gemm per batch element.          //
            //                                                                                   //
            //      res(m, n) = beta res(m, n) + coeff sum_t A_t(m, kbatch) B_t(n, kbatch)^T      //
            //                                                                                   //
            //  Only the first gemm of the loop sees the caller's beta; the rest accumulate with  //
            //  beta = 1, so the destination is written exactly once per batch element and no     //
            //  temporary of any kind is involved.  That is the same call, in the same order,     //
            //  that backend_algebra<>::outer_contract has always issued for the rank 3 rank 3    //
            //  contraction this pattern generalises, so the summation order - and with it the    //
            //  floating point result - is that one.                                              //
            //                                                                                   //
            //  Conjugation is carried by the operation flags wherever a flag can carry it.  The  //
            //  right operand is transposed into the gemm, so a conjugated right operand is       //
            //  op_h and costs nothing.  The left operand is not, so a conjugated left operand is //
            //  op_c, which the backends do not implement directly: it is conjugated into a       //
            //  workspace of its own size first, which is what gemm_conjugation_working_size()    //
            //  reports and what the workspace protocol above hands out.  A real value type       //
            //  drops both flags.                                                                 //
            //////////////////////////////////////////////////////////////////////////////////////
            template <typename array_type>
            void apply_contraction_batched(array_type &res, value_type beta, value_type coeff_scale)
            {
                const value_type coeff = m_coeff * coeff_scale;

                ttype opA = m_plan.opA;
                ttype opB = m_plan.opB;

                const_work_pointer aptr = _A.buffer();
                const_work_pointer bptr = _B.buffer();

                // op_c on the left operand: conjugate it into a workspace and hand the gemm the
                // conjugated copy untransposed.  A separately bound conjugate workspace wins,
                // then the main workspace (whose transposition block is empty on this route, so
                // the conjugation block starts at its front), and failing both the expression
                // allocates one for itself.
                linalg::tensor<value_type, 1, backend_type> conj_owned;
                if (opA == backend_type::op_c)
                {
                    if constexpr (is_complex<value_type>::value)
                    {
                        const size_type csize = m_plan.asize;
                        work_pointer cbuff = nullptr;
                        if (m_conj_working != nullptr && m_conj_working_size >= csize)
                        {
                            cbuff = m_conj_working;
                        }
                        else if (m_working != nullptr && m_working_size >= gemm_working_size())
                        {
                            cbuff = m_working + gemm_transposition_working_size();
                        }
                        else
                        {
                            CALL_AND_HANDLE(conj_owned.resize(csize), "Failed to compute tensordot.  Failed to allocate the conjugation workspace.");
                            cbuff = conj_owned.buffer();
                        }
                        CALL_AND_HANDLE(backend_algebra<backend_type>::complex_conjugate(csize, aptr, cbuff), "Failed to compute tensordot.  Failed to conjugate the left operand.");
                        aptr = static_cast<const_work_pointer>(cbuff);
                    }
                    opA = backend_type::op_n;
                }

                m_plan.evaluated = true;
                m_plan.a_buffer = static_cast<const void *>(aptr);
                m_plan.b_buffer = static_cast<const void *>(bptr);

                // The backends express this as a column major product, so the two operands go in
                // the other way round: the (n x kbatch) right operand transposed against the
                // (m x kbatch) left operand, into the (m, n) row major destination whose leading
                // dimension is therefore n.  This is exactly the call the rank 3 rank 3
                // contraction makes.
                const work_value_type alpha_dev = to_device_scalar(coeff);
                const work_value_type beta_dev = to_device_scalar(beta);
                CALL_AND_HANDLE(
                    backend_algebra<backend_type>::outer_contract(
                        opB, opA, m_plan.n, m_plan.m, m_plan.kbatch,
                        alpha_dev,
                        bptr, m_plan.kbatch, m_plan.stride_b,
                        aptr, m_plan.kbatch, m_plan.stride_a,
                        beta_dev,
                        static_cast<work_pointer>(nullptr), m_plan.n, m_plan.m * m_plan.n,
                        m_plan.batch, res.buffer()),
                    "Failed to compute tensordot.  Failed to evaluate the batched contraction.");
            }

            // The host route.  This is the only route on the blas backend, and the host
            // resident fallback on cuda.  The batched strategy - which never copies anything -
            // is split off first; everything else transposes whatever cannot be used as it
            // lies and then issues a single gemm.
            template <typename array_type>
            void apply_contraction_gemm(array_type &res, value_type beta, value_type coeff_scale)
            {
                if (m_plan.strategy == tensordot_strategy::batched_gemm)
                {
                    CALL_AND_RETHROW(apply_contraction_batched(res, beta, coeff_scale));
                    return;
                }

                // Which buffer the permuted copies go into.  A bound workspace is used when
                // it covers what THIS route needs; on cuda it usually does not (it is sized
                // for the cuTENSOR plan, which needs no transposition buffers), and then
                // the expression falls back to buffers of its own exactly as it does with
                // nothing bound at all.
                work_pointer working = m_working;
                if (working != nullptr && m_working_size < ((m_conj_working != nullptr) ? gemm_transposition_working_size() : gemm_working_size()))
                {
                    working = nullptr;
                }

                const bool copy_a = m_plan.needs_transpose_a;
                const bool copy_b = m_plan.needs_transpose_b;

                const size_type arows = m_plan.arows;
                const size_type acols = m_plan.acols;
                const size_type brows = m_plan.brows;
                const size_type bcols = m_plan.bcols;

                // the layout of a bound workspace - see the workspace protocol above
                const size_type off_b = copy_a ? m_plan.asize : 0;
                const size_type off_conj = gemm_transposition_working_size();

                // step 1 - materialise only the operands whose own buffer cannot be used.
                // With a workspace bound this writes into a window of it and allocates
                // nothing; without one it falls back to a buffer of the expression's own.
                const_work_pointer aptr = nullptr;
                const_work_pointer bptr = nullptr;

                if (copy_a)
                {
                    if (working != nullptr)
                    {
                        workspace_view_type win(working, m_plan.ashape, m_plan.astride, m_plan.asize);
                        CALL_AND_HANDLE(tensor_transpose_expression<a_tensor_type>(_A, m_plan.aperm).applicative(win), "Failed to compute tensordot.  Failed to permute the left operand.");
                        aptr = win.buffer();
                    }
                    else
                    {
                        CALL_AND_HANDLE(_trans_a = tensor_transpose_expression<a_tensor_type>(_A, m_plan.aperm), "Failed to compute tensordot.  Failed to permute the left operand.");
                        aptr = _trans_a.buffer();
                    }
                }
                else
                {
                    aptr = _A.buffer();
                }

                if (copy_b)
                {
                    if (working != nullptr)
                    {
                        workspace_view_type win(working + off_b, m_plan.bshape, m_plan.bstride, m_plan.bsize);
                        CALL_AND_HANDLE(tensor_transpose_expression<b_tensor_type>(_B, m_plan.bperm).applicative(win), "Failed to compute tensordot.  Failed to permute the right operand.");
                        bptr = win.buffer();
                    }
                    else
                    {
                        CALL_AND_HANDLE(_trans_b = tensor_transpose_expression<b_tensor_type>(_B, m_plan.bperm), "Failed to compute tensordot.  Failed to permute the right operand.");
                        bptr = _trans_b.buffer();
                    }
                }
                else
                {
                    bptr = _B.buffer();
                }

                // step 2 - the rank 2 views handed to the GEMM.  Both operands are
                // reinterpretations of the whole of a buffer of their own value type, so the
                // materialised and the elided routes produce the same view type.
                a_mat_type amat(m_plan.asize, true, aptr, arows, acols);
                b_mat_type bmat(m_plan.bsize, true, bptr, brows, bcols);

                m_plan.evaluated = true;
                m_plan.a_buffer = static_cast<const void *>(aptr);
                m_plan.b_buffer = static_cast<const void *>(bptr);

                // step 3 - the single GEMM
                product_type prod(static_cast<product_value_type>(m_coeff), amat, bmat, m_plan.transA, m_plan.transB, _conjA, _conjB);

                // the conjugation workspace, when the gemm needs one.  A separately bound
                // conjugate workspace wins, then the tail of the main workspace, and failing
                // both the expression allocates one for itself.
                linalg::tensor<product_value_type, 2, backend_type> conj_owned;
                if (m_plan.conj_workspace)
                {
                    const size_type crows = m_plan.conj_workspace_on_a ? arows : brows;
                    const size_type ccols = m_plan.conj_workspace_on_a ? acols : bcols;

                    work_pointer cbuff = nullptr;
                    if (m_conj_working != nullptr)
                    {
                        cbuff = m_conj_working;
                    }
                    else if (working != nullptr)
                    {
                        cbuff = working + off_conj;
                    }

                    if (cbuff != nullptr)
                    {
                        reinterpreted_tensor<product_value_type, 2, backend_type> conj_view(crows * ccols, true, cbuff, crows, ccols);
                        CALL_AND_HANDLE(prod.bind_conjugate_workspace(conj_view), "Failed to compute tensordot.  Failed to bind the conjugation workspace.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(conj_owned.resize(crows, ccols), "Failed to compute tensordot.  Failed to allocate the conjugation workspace.");
                        CALL_AND_HANDLE(prod.bind_conjugate_workspace(conj_owned), "Failed to compute tensordot.  Failed to bind the conjugation workspace.");
                    }
                }

                auto resmat = res.reinterpret_shape(m_plan.m, m_plan.n);
                CALL_AND_HANDLE(prod.applicative(resmat, static_cast<product_value_type>(beta), static_cast<product_value_type>(coeff_scale)), "Failed to compute tensordot.  Failed to evaluate the matrix product.");
            }

            // The two evaluation paths.  They are kept as separate tag dispatched overloads so
            // that the fixed rank and the dynamic rank cases remain independently
            // specialisable, but the contraction itself is written once - the format policy
            // already abstracts every difference between them - so the two cannot drift apart.
            template <typename array_type>
            void apply_impl(array_type &res, value_type beta, value_type coeff_scale, std::true_type)
            {
                CALL_AND_RETHROW(apply_contraction(res, beta, coeff_scale));
            }

            template <typename array_type>
            void apply_impl(array_type &res, value_type beta, value_type coeff_scale, std::false_type)
            {
                CALL_AND_RETHROW(apply_contraction(res, beta, coeff_scale));
            }

        protected:
            value_type m_coeff;

            work_pointer m_working;
            size_type m_working_size;
            work_pointer m_conj_working;
            size_type m_conj_working_size;

            contraction_plan m_plan;

            // cuda only: the memoised cuTENSOR workspace requirement, in elements of
            // value_type.  Not part of the contraction's state - it is a cached answer to a
            // question about the plan - so it is mutable and is deliberately not carried
            // across by the scaled copy constructor, which recomputes it if it is asked.
            mutable bool m_cutensor_ws_known = false;
            mutable size_type m_cutensor_ws = 0;

        }; // tensordot

        //////////////////////////////////////////////////////////////////////////////////////////
        //  Selection of the format policy to use for a given pair of operands and a given pair  //
        //  of contraction index containers.  The static format is only used when the indices    //
        //  are passed as fixed size arrays and both operands have a compile time rank.          //
        //                                                                                       //
        //  A tensordot_expr built on the dynamic format can only be assigned to a dynamic rank  //
        //  destination.  The traits below give such an expression a static rank of 0, and the   //
        //  assignment predicates admit a mismatched rank only when one of the two objects is    //
        //  tagged dynamic_type, which the expression is not (it is an expression, not a         //
        //  dynamic rank tensor).  Assigning one to a fixed rank tensor - for instance           //
        //      linalg::tensor<double, 2> t = linalg::tensordot(dynA, dynB, v, v);               //
        //  therefore finds no viable operator= or constructor at all and is rejected at         //
        //  compile time rather than failing at runtime on a shape check.                        //
        //////////////////////////////////////////////////////////////////////////////////////////
        template <typename a_tensor_type, typename b_tensor_type, typename i1_type, typename i2_type>
        class tensordot_format
        {
        public:
            using type = dyn_tensordot_expr_format<a_tensor_type, b_tensor_type>;
        };

        template <typename a_tensor_type, typename b_tensor_type, typename i1type, typename i2type, size_t D>
        class tensordot_format<a_tensor_type, b_tensor_type, std::array<i1type, D>, std::array<i2type, D>>
        {
        public:
            using type = typename std::conditional<
                is_dynamic_rank<a_tensor_type>::value || is_dynamic_rank<b_tensor_type>::value,
                dyn_tensordot_expr_format<a_tensor_type, b_tensor_type>,
                sta_tensordot_expr_format<a_tensor_type, b_tensor_type, D>>::type;
        };

    } // namespace expression_templates

    template <typename format>
    struct traits<expression_templates::tensordot_expr<format>>
    {
        using value_type = typename format::a_value_type;
        using backend_type = typename format::backend_type;
        using device_value_type = typename device_type<value_type, backend_type>::type;

        static constexpr size_t rank = format::rank;
        using shape_type = typename format::shape_type;
        using const_shape_reference = const shape_type &;
    };
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_TENSOR_DOT_HPP_
