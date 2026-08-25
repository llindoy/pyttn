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

// Tests for op_layer: an ordered product of operators applied as a single ttno.  The oracle is
// always the same gates applied one after another, which is what the layer has to reproduce.
//
// The three groups matter for different reasons:
//   * disjoint supports AND disjoint paths - the case that must cost nothing extra;
//   * disjoint supports but SHARED paths - these still commute, so no ordering is involved, but
//     the bond dimension on the shared bonds is the product.  Easy to get wrong by conflating
//     support overlap with path overlap;
//   * overlapping supports - these do NOT commute, so the layer must respect append order.

#include <ttns_lib/ttns.hpp>
#include <ttns_lib/operators/apply_op.hpp>
#include <ttns_lib/ttn/ttn_to_dense.hpp>
#include <iostream>
#include <iomanip>
#include <random>

using namespace ttns;
using T = std::complex<double>;
using backend_type = linalg::blas_backend;
static int failures = 0;

std::vector<T> dense_state(const ttn<T, backend_type> &A)
{ linalg::vector<T, backend_type> v; to_dense(A, v); std::vector<T> o(v.size());
  for (size_t i=0;i<v.size();++i) o[i]=v(i); return o; }
double maxdiff(const std::vector<T>&a,const std::vector<T>&b)
{ double m=0; for(size_t i=0;i<a.size();++i) m=std::max(m,std::abs(a[i]-b[i])); return m; }

Op<T, backend_type> rand_op(const std::vector<size_t>& modes, std::mt19937& rng)
{
    std::normal_distribution<double> nd(0,1);
    size_t D = 1; std::vector<size_t> d;
    for (size_t i=0;i<modes.size();++i){ D*=2; d.push_back(2);}
    linalg::matrix<T> M(D,D);
    for (size_t i=0;i<D;++i) for (size_t j=0;j<D;++j) M(i,j)=T(nd(rng),nd(rng));
    return Op<T, backend_type>(M, modes, d);
}

// layer applied in one go must equal the same gates applied one after another
void check_layer(const std::string& label, ntree<size_t> topo, size_t N,
                 const std::vector<std::vector<size_t>>& gates, std::mt19937& rng)
{
    std::vector<Op<T, backend_type>> ops;
    for (auto& g : gates) ops.push_back(rand_op(g, rng));

    int seed = 13;
    ttn<T, backend_type> A(topo); A.set_seed(seed); A.random(); A.normalise();

    // sequential
    ttn<T, backend_type> S(A);
    apply_options<T> o; o.force_ttno = true;
    for (auto& op : ops) apply_operator(S, op, o);

    // one layer
    op_layer<T, backend_type> layer;
    for (auto& op : ops) layer.append(op);
    std::vector<bool> active;
    auto W = layer.build(A, op_ttno_options<T>(), &active);
    ttn<T, backend_type> L(A);
    apply_detail::apply_ttno(L, W, o);

    size_t nact = 0; for (bool b : active) nact += b?1:0;
    double err = maxdiff(dense_state(S), dense_state(L));
    std::cout << std::setw(34) << std::left << label
              << " active=" << nact << "/" << active.size()
              << " err(layer vs sequential)=" << std::scientific << std::setprecision(3) << err << std::endl;
    if (!(err < 1e-10)) { ++failures; std::cout << "  FAIL: " << label << std::endl; }
}

int main()
{
    std::mt19937 rng(21);
    std::vector<size_t> d8(8,2), d4(4,2);
    auto mps8 = ntree_builder<size_t>::mps_tree(d8, size_t(64));
    ntree<size_t> bal4b("(1(8(8(2))(8(2)))(8(8(2))(8(2))))");
    ntree<size_t> bal8("(1(16(8(8(2))(8(2)))(8(8(2))(8(2))))(16(8(8(2))(8(2)))(8(8(2))(8(2)))))");

    std::cout << "--- disjoint supports, disjoint paths ---" << std::endl;
    check_layer("mps8 {0,1} {4,5}", mps8, 8, {{0,1},{4,5}}, rng);
    check_layer("bal8 {0,1} {2,3} {4,5} {6,7}", bal8, 8, {{0,1},{2,3},{4,5},{6,7}}, rng);

    std::cout << "--- disjoint supports, SHARED paths ---" << std::endl;
    check_layer("bal4b {0,3} {1,2}", bal4b, 4, {{0,3},{1,2}}, rng);
    check_layer("bal8 {0,7} {3,4}", bal8, 8, {{0,7},{3,4}}, rng);
    check_layer("mps8 {0,6} {2,4}", mps8, 8, {{0,6},{2,4}}, rng);

    std::cout << "--- overlapping supports (order matters) ---" << std::endl;
    check_layer("mps8 {0,1} {1,2}", mps8, 8, {{0,1},{1,2}}, rng);
    check_layer("bal8 3-cycle {0,1}{1,2}{2,0}", bal8, 8, {{0,1},{1,2},{0,2}}, rng);
    check_layer("mps8 {2,3} {2,3}", mps8, 8, {{2,3},{2,3}}, rng);

    std::cout << "--- mixed ---" << std::endl;
    check_layer("mps8 {0,1}{1,2} + {5,6}", mps8, 8, {{0,1},{1,2},{5,6}}, rng);
    check_layer("bal8 1-body ladder", bal8, 8, {{0},{2},{5},{7}}, rng);
    check_layer("mps8 3-body + disjoint 2", mps8, 8, {{1,3,5},{6,7}}, rng);

    std::cout << (failures ? "\nFAILURES" : "\nALL PASSED") << std::endl;
    return failures;
}
