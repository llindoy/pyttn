#define TIMING

#define TTNS_REGISTER_COMPLEX_DOUBLE_OPERATOR

#ifdef CEREAL_LIBRARY_FOUND
#include <cereal/archives/json.hpp>
#include <cereal/archives/xml.hpp>
#include <cereal/archives/binary.hpp>
#endif

#include <common/timing_macro.hpp>
#include <ttns_lib/ttns.hpp>

#include <map>
#include <fstream>
#include <sstream>
#include <random>
#include <iostream>
#include <iomanip>
#include <cstdint>
#include <algorithm>

#include <utils/orthopol.hpp>
#include <utils/io/input_wrapper.hpp>

using namespace ttns;

int main(int argc, char* argv[])
{
    try
    {
        using real_type = double;
        using complex_type = std::complex<real_type>;
        using backend_type = linalg::blas_backend;
        using size_type = typename backend_type::size_type;
        backend_type::initialise();

        //start constructing the tree topology.  
        size_type nbranch = 2;

        //determine the partitioning of the N modes into nblocks so that they all have roughly the same numbers of states.
        size_t nblocks = 1e2;
        std::vector<size_t> nmodes(nblocks);
        std::vector<size_t> mode_dimensions(nblocks+1);
        mode_dimensions[0] = 2;

        size_t seed = 0;
        size_t nspf = 2;
        size_t nspf_lower = 2;

        size_t nspf_cap = 2;
        size_t nspf_lower_cap = 2;

        for(size_t i=0; i<nblocks; ++i)
        {
            size_t nstates = 2;
            nmodes[i] = nstates;
            mode_dimensions[i+1] = nstates;
        }

        //now we build the topology tree for 
        ntree<size_type> topology{};    topology.insert(1);
        topology().insert(mode_dimensions[0]);        topology()[0].insert(mode_dimensions[0]);
        topology().insert(mode_dimensions[0]);

        size_type nlevels = static_cast<size_type>(std::log2(nmodes.size()));
        ntree_builder<size_type>::htucker_subtree(topology()[1], nmodes, nbranch, 
        [nspf, nspf_lower, nlevels](size_type l)
        {
            size_type ret = 0;
            if( l >= nlevels){ret = nspf_lower;}
            else if(l == 0){ret = nspf;}
            else
            {
                real_type rmax = std::log2(nspf);
                real_type rmin = std::log2(nspf_lower);
                ret = static_cast<size_type>(std::pow(2.0, ((nlevels-l)*static_cast<real_type>(rmax-rmin))/nlevels+rmin));
            }
            return ret;
        }
        );
        ntree_builder<size_type>::sanitise_tree(topology);

        ntree<size_type> capacity{};    capacity.insert(1);
        capacity().insert(mode_dimensions[0]);        capacity()[0].insert(mode_dimensions[0]);
        capacity().insert(mode_dimensions[0]);

        ntree_builder<size_type>::htucker_subtree(capacity()[1], nmodes, nbranch, 
        [nspf_cap, nspf_lower_cap, nlevels](size_type l)
        {
            size_type ret = 0;
            if( l >= nlevels){ret = nspf_lower_cap;}
            else if(l == 0){ret = nspf_cap;}
            else
            {
                real_type rmax = std::log2(nspf_cap);
                real_type rmin = std::log2(nspf_lower_cap);
                ret = static_cast<size_type>(std::pow(2.0, ((nlevels-l)*static_cast<real_type>(rmax-rmin))/nlevels+rmin));
            }
            return ret;
        }
        );
        ntree_builder<size_type>::sanitise_tree(capacity);
        std::cerr << "tree topology constructed" << std::endl;

        
        std::cerr << std::setprecision(16) << std::endl;
        //now we can construct our initial ttns representation of the wavefunction

        
        ms_ttn<complex_type, backend_type> msA(2, topology, capacity);
        
        ttn<complex_type, backend_type> A(topology, capacity);  
        A.set_seed(seed);
        A.random();
            

        ttn<complex_type, backend_type> B(topology, capacity);  B.set_state(std::vector<size_type>(B.nmodes(), 0));
        ttn<complex_type, backend_type> Cc(topology, capacity); Cc.set_state(std::vector<size_type>(Cc.nmodes(), 0));

        std::cout << topology() << std::endl;

        linalg::matrix<complex_type, backend_type> sx(2, 2);    sx.fill_zeros();
        sx(0, 1) = 1.0; sx(1, 0) = 1.0;            
        Op<complex_type, backend_type> op(sx, {0}, {2});


        matrix_element<complex_type, backend_type> mel(A);
        A.orthogonalise();
        B.orthogonalise();
        INIT_TIMER;

        B.apply_operator(op);
        START_TIMER;
        std::cout << mel(Cc, B) << std::endl;
        STOP_TIMER("Matrix Element Evaluation");
        B.apply_operator(op);
        std::cout << mel(Cc, B) << std::endl;
        B.apply_operator(op);
        std::cout << mel(Cc, B) << std::endl;
        B.apply_operator(op);
        std::cout << mel(Cc, B) << std::endl;
        B.apply_operator(op);
        std::cout << mel(Cc, B) << std::endl;
        B.apply_operator(op);
        std::cout << mel(Cc, B) << std::endl;


        A.normalise();
        B.normalise();

        auto C = A;
        auto D = B;


        std::cout << mel(A, true) << std::endl;
        std::cout << mel(B, true) << std::endl;
        std::cout << "ab overlap" << mel(A, B) << std::endl;

        A.truncate(1e-4, 16);
        B.truncate(1e-4, 16);
        A.normalise();
        B.normalise();

        std::cout << mel(A, true) << std::endl;
        std::cout << mel(B, true) << std::endl;
        std::cout << "ac overlap" << mel(A, C) << std::endl;
        std::cout << "bd overlap" << mel(B, D) << std::endl;
    }
    catch(const std::exception& ex)
    {
        logging::error(ex.what());
        return 1;
    }

}




