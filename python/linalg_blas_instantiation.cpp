// Compiles the common instantiations of the heaviest blas_backend kernels, the tensordot planner and the dense matrix product once (the bindings build declares them extern).
#undef PYTTN_EXTERN_LINALG
#include <linalg/linalg.hpp>

namespace linalg
{
    using blas_algebra = backend_algebra<blas_backend>;
    using cd = std::complex<double>;
    using it = blas_algebra::int_type;
    using st = blas_algebra::size_type;
    using tt = blas_algebra::transform_type;

    template void blas_algebra::transpose<cd>(bool, it, it, const cd &, const cd *, const cd &, cd *);
    template void blas_algebra::dgmv<cd, cd, cd, cd, cd>(bool, bool, it, it, cd, const cd *, it, const cd *, it, cd, cd *, it);
    template void blas_algebra::dgmm_kernel_selector<cd, cd, cd, cd, cd>(size_t, size_t, bool, tt, tt, st, st, st, cd, const cd *, st, const cd *, st, cd, cd *, st);
    template void blas_algebra::dgmm_kernel_selector<cd, double, cd, cd, cd>(size_t, size_t, bool, tt, tt, st, st, st, cd, const double *, st, const cd *, st, cd, cd *, st);
    template void blas_algebra::default_batched_gemm<cd>(tt, tt, it, it, it, cd, const cd *, it, size_t, const cd *, it, size_t, cd, cd *, it, size_t, size_t);

    template void expression_templates::plan_tensordot<blas_backend>(expression_templates::tensordot_plan<blas_backend> &, const std::vector<std::size_t> &,
                                                                      const std::vector<std::size_t> &, const std::size_t *, const std::size_t *, std::size_t, bool, bool, bool);
    template void expression_templates::evaluate_dense_product<cd, blas_backend>(expression_templates::dense_product_operands<cd, blas_backend> &,
                                                                                  const expression_templates::dense_product_result<cd, blas_backend> &, cd, cd);
}
