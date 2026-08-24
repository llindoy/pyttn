#include <cmath>
#include <complex>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include <cereal/archives/binary.hpp>
#include <ttns_lib/ttns.hpp>
#include <ttns_lib/sop/multiset_SOP.hpp>
#include <ttns_lib/sop/system_information.hpp>
#include <ttns_lib/operators/multiset_sop_operator.hpp>
#include <ttns_lib/ttn/ttnAlgebra/ms_sop_ttn_contraction.hpp>
#include <ttns_lib/ttn/ttn_to_dense.hpp>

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
        const size_t nmodes = 4;
        const size_t nset = 3;
        const auto topology = ntree_builder<size_t>::mps_tree(std::vector<size_t>(nmodes, 2), 2);
        system_modes sys(nmodes);
        for (size_t mode = 0; mode < nmodes; ++mode)
        {
            sys[mode] = spin_mode(2);
        }

        multiset_SOP<value_type> H(nset, nmodes);
        H(0, 0) += value_type(0.5) * sOP("sx", 0);
        H(0, 0) += value_type(-0.25) * sOP("sz", 1);
        H(0, 1) += value_type(0.2) * sOP("sx", 2);
        H(0, 1) += value_type(0.1) * sOP("sz", 3);
        H(0, 2) += value_type(-0.3);
        H(1, 0) += value_type(0.4) * sOP("sz", 0);
        H(1, 1) += value_type(0.7) * sOP("sx", 1);
        H(2, 1) += value_type(-0.15) * sOP("sx", 2);
        H(2, 2) += value_type(0.9) * sOP("sz", 3);

        ms_ttn<value_type, backend> A(nset, topology);
        int seed = 19;
        A.set_seed(seed);
        A.random();

        multiset_flat_layout layout;
        layout.blocks.resize(nset);
        size_t layout_offset = 0;
        for (size_t id = 0; id < nset; ++id)
        {
            layout.blocks[id].global_set_id = id;
            layout.blocks[id].offset = layout_offset;
            layout.blocks[id].size = A[A.orthogonality_centre()]()[id].size();
            layout.blocks[id].shape = {A[A.orthogonality_centre()]()[id].size(0), A[A.orthogonality_centre()]()[id].size(1)};
            layout_offset += layout.blocks[id].size;
        }
        layout.total_size = layout_offset;
        layout.validate();
        multiset_action_selection all_active;
        all_active.bind_all_active(layout);
        {
            auto scope = A.scoped_execution_selection(layout, all_active, 17);
            if (A.active_selection() == nullptr || !A.active_selection()->all_active()) throw std::runtime_error("state context selection was not visible through nodes");
            ms_ttn<value_type, backend> copied(A);
            if (copied.active_selection() != nullptr) throw std::runtime_error("copied state inherited active selection");
        }
        if (A.active_selection() != nullptr) throw std::runtime_error("RAII selection scope did not clear state context");

        multiset_sop_operator<value_type, backend> serial(H, A, sys, true, true, true, 1);
        multiset_sop_operator<value_type, backend> parallel(H, A, sys, true, true, true, 4);
        if (snapshot(serial.contraction_info()) != snapshot(parallel.contraction_info()))
        {
            throw std::runtime_error("serial and parallel multiset operator initialisation differ");
        }

        for (size_t row = 0; row < nset; ++row)
        {
            if (serial.nrow(row) != parallel.nrow(row))
            {
                throw std::runtime_error("serial and parallel row indexing differs");
            }
            for (size_t entry = 0; entry < serial.nrow(row); ++entry)
            {
                if (serial.column_index(row, entry) != parallel.column_index(row, entry))
                {
                    throw std::runtime_error("serial and parallel column indexing differs");
                }
            }
        }

        ms_sop_ttn_contraction<value_type, backend> serial_action(serial, A);
        ms_sop_ttn_contraction<value_type, backend> parallel_action(parallel, A);
        ms_ttn<value_type, backend> serial_result(nset, topology);
        ms_ttn<value_type, backend> parallel_result(nset, topology);
        serial_action.evaluate(serial_result);
        parallel_action.evaluate(parallel_result);

        linalg::matrix<value_type, backend> serial_dense;
        linalg::matrix<value_type, backend> parallel_dense;
        to_dense(serial_result, serial_dense);
        to_dense(parallel_result, parallel_dense);
        if (serial_dense.shape(0) != parallel_dense.shape(0) || serial_dense.shape(1) != parallel_dense.shape(1))
        {
            throw std::runtime_error("serial and parallel action shapes differ");
        }
        double max_error = 0;
        for (size_t i = 0; i < serial_dense.shape(0); ++i)
        {
            for (size_t j = 0; j < serial_dense.shape(1); ++j)
            {
                const value_type serial_value = serial_dense(i, j);
                const value_type parallel_value = parallel_dense(i, j);
                max_error = std::max(max_error, std::abs(serial_value - parallel_value));
            }
        }
        if (max_error > 1e-12)
        {
            throw std::runtime_error("serial and parallel operator actions differ");
        }

        multiset_sop_operator<value_type, backend> repeat(H, A, sys, true, true, true, 4);
        if (snapshot(parallel.contraction_info()) != snapshot(repeat.contraction_info()))
        {
            throw std::runtime_error("parallel multiset operator initialisation is nondeterministic");
        }

        const std::string preserved_state = snapshot(parallel.contraction_info());
        bool exception_caught = false;
        try
        {
            system_modes invalid_sys(nmodes - 1);
            parallel.initialise(H, A, invalid_sys, true, true, true, 4);
        }
        catch (const std::exception &)
        {
            exception_caught = true;
        }
        if (!exception_caught || snapshot(parallel.contraction_info()) != preserved_state)
        {
            throw std::runtime_error("failed multiset initialisation changed the existing object");
        }

        multiset_SOP<value_type> empty(nset, nmodes);
        multiset_sop_operator<value_type, backend> empty_operator(empty, A, sys, true, true, true, 4);
        for (size_t row = 0; row < nset; ++row)
        {
            if (empty_operator.nrow(row) != 0)
            {
                throw std::runtime_error("empty multiset operator was not initialised empty");
            }
        }

        std::cout << "multiset initialise native verification passed\n";
        return 0;
    }
    catch (const std::exception &ex)
    {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
