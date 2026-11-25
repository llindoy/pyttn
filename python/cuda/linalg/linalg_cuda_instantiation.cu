// Compiles the cuda tensordot planner and dense matrix product once (the bindings build declares it extern).
#undef PYTTN_EXTERN_LINALG
#include <linalg/linalg.cuh>
#include <linalg/linalg.hpp>

namespace linalg
{
    template void expression_templates::plan_tensordot<cuda_backend>(expression_templates::tensordot_plan<cuda_backend> &, const std::vector<std::size_t> &,
                                                                      const std::vector<std::size_t> &, const std::size_t *, const std::size_t *, std::size_t, bool, bool, bool);
    template void expression_templates::evaluate_dense_product<std::complex<double>, cuda_backend>(expression_templates::dense_product_operands<std::complex<double>, cuda_backend> &,
                                                                                                    const expression_templates::dense_product_result<std::complex<double>, cuda_backend> &,
                                                                                                    std::complex<double>, std::complex<double>);
}
