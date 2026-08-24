#include <cmath>
#include <complex>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include <cereal/archives/binary.hpp>
#include <ttns_lib/ttns.hpp>
#include <ttns_lib/sop/multiset_SOP.hpp>
#include <ttns_lib/sop/multiset_sSOP.hpp>
#include <ttns_lib/sop/multiset_sSOP.hpp>
#include <ttns_lib/sop/system_information.hpp>
#include <ttns_lib/operators/multiset_sop_operator.hpp>
#include <ttns_lib/ttn/ttnAlgebra/ms_sop_ttn_contraction.hpp>
#include <ttns_lib/ttn/ttn_to_dense.hpp>
#include <ttns_lib/sop/toDense.hpp>
#include <ttns_lib/sop/toDense.hpp>

using namespace ttns;

template <typename object_type>
std::string snapshot(const object_type &object)
{
    std::ostringstream stream;
    cereal::BinaryOutputArchive archive(stream);
    archive(object);
    return stream.str();
}

int main()
{
    using value_type = std::complex<double>;
    using backend = linalg::blas_backend;

    try
    {
        // small multiset boson problem shaped like the DNTT/Holstein use case:
        // every diagonal block carries the identical bare-boson Hamiltonian
        // H_B plus one block-local linear term; off-diagonal blocks couple
        // neighbouring sets with constant + linear terms.
        const size_t nset = 4;
        const size_t nmodes = 2 * nset;
        const size_t d = 3;
        const auto topology = ntree_builder<size_t>::mps_tree(std::vector<size_t>(nmodes, d), 3);
        system_modes sys(nmodes);
        for (size_t mode = 0; mode < nmodes; ++mode)
        {
            sys[mode] = boson_mode(d);
        }

        // the set-independent part
        SOP<value_type> HB(nmodes);
        for (size_t mode = 0; mode < nmodes; ++mode)
        {
            HB += value_type(0.31 + 0.07 * mode) * sOP("n", mode);
        }

        // residual multiset part (block-local + couplings)
        multiset_SOP<value_type> Hres(nset, nmodes);
        multiset_SOP<value_type> Hfull(nset, nmodes);
        for (size_t s = 0; s < nset; ++s)
        {
            Hres(s, s) += value_type(0.45) * (sOP("adag", 2 * s) + sOP("a", 2 * s));
            Hfull(s, s) += value_type(0.45) * (sOP("adag", 2 * s) + sOP("a", 2 * s));
            size_t sp = (s + 1) % nset;
            Hres(s, sp) += value_type(0.2);
            Hfull(s, sp) += value_type(0.2);
            Hres(s, sp) += value_type(0.05) * (sOP("adag", 2 * s + 1) + sOP("a", 2 * s + 1));
            Hfull(s, sp) += value_type(0.05) * (sOP("adag", 2 * s + 1) + sOP("a", 2 * s + 1));
        }
        // fold H_B explicitly into every diagonal block of the full operator
        for (size_t s = 0; s < nset; ++s)
        {
            for (size_t mode = 0; mode < nmodes; ++mode)
            {
                Hfull(s, s) += value_type(0.31 + 0.07 * mode) * sOP("n", mode);
            }
        }

        ms_ttn<value_type, backend> A(nset, topology);
        int seed = 23;
        A.set_seed(seed);
        A.random();

        multiset_sop_operator<value_type, backend> op_full(Hfull, A, sys, true, true, true, 1);
        multiset_sop_operator<value_type, backend> op_common;
        op_common.initialise(Hres, A, sys, true, true, true, 1, &HB);

        // the common channel adds exactly one extra diagonal entry per row
        for (size_t row = 0; row < nset; ++row)
        {
            bool found = false;
            for (size_t entry = 0; entry < op_common.nrow(row); ++entry)
            {
                if (op_common.column_index(row, entry) == row)
                {
                    found = true;
                }
            }
            if (!found)
            {
                throw std::runtime_error("common-diagonal entry missing from a row");
            }
        }

        auto apply_dense = [&](multiset_sop_operator<value_type, backend> &op,
                               linalg::matrix<value_type, backend> &dense)
        {
            ms_sop_ttn_contraction<value_type, backend> action(op, A);
            ms_ttn<value_type, backend> result(nset, topology);
            action.evaluate(result);
            to_dense(result, dense);
        };

        linalg::matrix<value_type, backend> full_dense;
        linalg::matrix<value_type, backend> common_dense;
        apply_dense(op_full, full_dense);
        apply_dense(op_common, common_dense);
        if (full_dense.shape(0) != common_dense.shape(0) || full_dense.shape(1) != common_dense.shape(1))
        {
            throw std::runtime_error("full and common-channel action shapes differ");
        }
        double max_error = 0;
        double max_val = 0;
        for (size_t i = 0; i < full_dense.shape(0); ++i)
        {
            for (size_t j = 0; j < full_dense.shape(1); ++j)
            {
                max_error = std::max(max_error, std::abs(full_dense(i, j) - common_dense(i, j)));
                max_val = std::max(max_val, std::abs(full_dense(i, j)));
            }
        }
        std::cout << "max |H_full A - H_common A| = " << max_error << " (scale " << max_val << ")\n";
        if (max_error > 1e-12 * std::max(max_val, 1.0))
        {
            throw std::runtime_error("full and common-channel operator actions differ");
        }

        // update_coefficients must not detach the shared payloads (visit-once
        // fast path); the action must be unchanged afterwards
        op_common.update_coefficients(0.5);
        linalg::matrix<value_type, backend> after_update;
        apply_dense(op_common, after_update);
        double update_error = 0;
        for (size_t i = 0; i < full_dense.shape(0); ++i)
        {
            for (size_t j = 0; j < full_dense.shape(1); ++j)
            {
                update_error = std::max(update_error, std::abs(after_update(i, j) - common_dense(i, j)));
            }
        }
        if (update_error > 1e-14)
        {
            throw std::runtime_error("update_coefficients changed the shared common blocks");
        }

        // the symbolic tagged route: the set-identity component carried on
        // the multiset_SOP itself, consumed through the UNCHANGED constructor
        multiset_SOP<value_type> Htag(nset, nmodes);
        for (size_t s = 0; s < nset; ++s)
        {
            Htag(s, s) += value_type(0.45) * (sOP("adag", 2 * s) + sOP("a", 2 * s));
            size_t sp = (s + 1) % nset;
            Htag(s, sp) += value_type(0.2);
            Htag(s, sp) += value_type(0.05) * (sOP("adag", 2 * s + 1) + sOP("a", 2 * s + 1));
        }
        for (size_t mode = 0; mode < nmodes; ++mode)
        {
            // the user-facing algebra: tagged terms promote on +=
            Htag += set_identity() * (value_type(0.31 + 0.07 * mode) * sOP("n", mode));
        }
        multiset_sop_operator<value_type, backend> op_tagged(Htag, A, sys, true, true, true, 1);
        linalg::matrix<value_type, backend> tagged_dense;
        apply_dense(op_tagged, tagged_dense);
        double tag_error = 0;
        for (size_t i = 0; i < full_dense.shape(0); ++i)
        {
            for (size_t j = 0; j < full_dense.shape(1); ++j)
            {
                tag_error = std::max(tag_error, std::abs(full_dense(i, j) - tagged_dense(i, j)));
            }
        }
        std::cout << "max |H_full A - H_tagged A| = " << tag_error << "\n";
        if (tag_error > 1e-12 * std::max(max_val, 1.0))
        {
            throw std::runtime_error("tagged set-identity operator action differs from the full operator");
        }

        // the string-level container: multiset_sSOP with promoted tagged
        // terms must densify identically to the manually expanded version.
        // Deliberately a TINY standalone system: convert_to_dense builds the
        // full (nset*d^nmodes)^2 operator matrix, which is ~11 GB on the main
        // test system above — the promotion algebra it checks is size-blind.
        const size_t nset_s = 2;
        const size_t nmodes_s = 3;
        const size_t d_s = 2;
        system_modes sys_s(nmodes_s);
        for (size_t mode = 0; mode < nmodes_s; ++mode)
        {
            sys_s[mode] = boson_mode(d_s);
        }
        multiset_sSOP<value_type> Hs(nset_s, nmodes_s);
        multiset_sSOP<value_type> Hs_expanded(nset_s, nmodes_s);
        for (size_t s = 0; s < nset_s; ++s)
        {
            Hs(s, s) += value_type(0.45) * (sOP("adag", s) + sOP("a", s));
            Hs_expanded(s, s) += value_type(0.45) * (sOP("adag", s) + sOP("a", s));
            for (size_t mode = 0; mode < nmodes_s; ++mode)
            {
                Hs_expanded(s, s) += value_type(0.31 + 0.07 * mode) * sOP("n", mode);
            }
        }
        // promotion algebra: single terms, a composed sSOP, and merging of
        // identity-only objects all land in the set-identity component
        sSOP<value_type> tail;
        for (size_t mode = 2; mode < nmodes_s; ++mode)
        {
            tail += value_type(0.31 + 0.07 * mode) * sOP("n", mode);
        }
        multiset_sSOP<value_type> idonly = set_identity() * (value_type(0.31) * sOP("n", 0));
        idonly += set_identity() * (value_type(0.38) * sOP("n", 1));
        Hs += idonly;
        Hs += tail * set_identity();
        linalg::matrix<value_type> hs_dense;
        linalg::matrix<value_type> hs_expanded_dense;
        convert_to_dense(Hs, sys_s, hs_dense);
        convert_to_dense(Hs_expanded, sys_s, hs_expanded_dense);
        double ssop_error = 0;
        for (size_t i = 0; i < hs_dense.shape(0); ++i)
        {
            for (size_t j = 0; j < hs_dense.shape(1); ++j)
            {
                ssop_error = std::max(ssop_error, std::abs(hs_dense(i, j) - hs_expanded_dense(i, j)));
            }
        }
        std::cout << "max |dense(msSOP promoted) - dense(msSOP expanded)| = " << ssop_error << "\n";
        if (ssop_error > 1e-12)
        {
            throw std::runtime_error("multiset_sSOP set-identity promotion densifies incorrectly");
        }

        // serialisation of shared payloads (cereal shared_ptr aliasing) must
        // succeed and be deterministic across identical constructions
        multiset_sop_operator<value_type, backend> op_common2;
        op_common2.initialise(Hres, A, sys, true, true, true, 1, &HB);
        if (snapshot(op_common.contraction_info()) != snapshot(op_common2.contraction_info()))
        {
            throw std::runtime_error("common-channel construction is nondeterministic");
        }

        std::cout << "common diagonal channel verification passed\n";
        return 0;
    }
    catch (const std::exception &ex)
    {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
