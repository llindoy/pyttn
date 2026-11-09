#include <catch2/catch_test_macros.hpp>

#include <sstream>
#include <string>
#include <complex>

#include <ttns_lib/ttn/tree/ntree_builder.hpp>
#include <ttns_lib/ttn/ttn.hpp>
#include <ttns_lib/ttn/multiset_helpers/multiset_action_selection.hpp>

ttns::ntree<size_t> generate_topology(size_t nsys, const std::vector<size_t>& nmodes, size_t nspf, size_t nspfl, size_t nbranch)
{
    //now we build the topology tree for 
    ttns::ntree<size_t> topology{};    topology.insert(1);
    topology().insert(nsys);        topology()[0].insert(nsys);
    topology().insert(nsys);
    
    size_t nlevels = static_cast<size_t>(std::log2(nmodes.size()));
    ttns::ntree_builder<size_t>::htucker_subtree(topology()[1], nmodes, nbranch, 
    [nspf, nspfl, nlevels](size_t l)
    {
        size_t ret = 0;
        if( l >= nlevels){ret = nspfl;}
        else if(l == 0){ret = nspf;}
        else
        {
            double rmax = std::log2(nspf);
            double rmin = std::log2(nspfl);
            ret = static_cast<size_t>(std::pow(2.0, ((nlevels-l)*static_cast<double>(rmax-rmin))/nlevels+rmin));
        }
        return ret;
    }
    );
    ttns::ntree_builder<size_t>::sanitise_tree(topology);
    return topology;
}


TEST_CASE("ttn", "[ttn]")
{

}

TEST_CASE("multiset action selections retain stable masked rows", "[multiset][selection]")
{
    ttns::block_layout layout;
    layout.blocks.resize(4);
    for (std::size_t id = 0; id < layout.blocks.size(); ++id)
    {
        layout.blocks[id].key = id;
        layout.blocks[id].offset = id * 2;
        layout.blocks[id].size = 2;
        layout.blocks[id].shape = {2, 1};
    }
    layout.total_size = 8;
    layout.validate();

    ttns::multiset_action_selection selection;
    selection.bind_active_subset(layout, {1, 3});

    REQUIRE(!selection.all_active());
    REQUIRE(selection.active_output_count() == 2);
    REQUIRE(selection.active_output_rows()[0] == 1);
    REQUIRE(selection.active_output_rows()[1] == 3);
    REQUIRE(!selection.input_active(0));
    REQUIRE(selection.input_active(1));
    REQUIRE(!selection.input_active(2));
    REQUIRE(selection.input_active(3));
    REQUIRE(!selection.output_active(0));
    REQUIRE(selection.output_active(1));
    REQUIRE(!selection.output_active(2));
    REQUIRE(selection.output_active(3));

    ttns::multiset_action_selection owned_selection;
    ttns::multiset_action_selection::mask_type input = {1, 0, 1, 0};
    ttns::multiset_action_selection::mask_type output = {1, 0, 1, 0};
    owned_selection.bind(layout, input, output);
    input[0] = 0;
    output[2] = 0;
    REQUIRE(owned_selection.input_active(0));
    REQUIRE(owned_selection.output_active(2));
}
