#########
Tutorials
#########

These tutorials introduce pyTTN from the ground up: how to describe a tree, how to build an
operator on it, how to apply that operator to a state, and how to prepare the state you want to
start from.

pyTTN currently provides two ways of setting a calculation up, and both are documented here.

The **current interface** describes a system by *label*.  Modes are given names, operators are
written in terms of those names, and pyTTN works out the index bookkeeping - which leaf a label
lives on, what Jordan-Wigner string a fermionic operator needs, how a bath's modes attach to the
tree.  This is the recommended starting point.

The **old interface** addresses modes by their integer index directly.  It is fully supported, it
is what the published pyTTN paper describes, and it is what the majority of the
:doc:`examples <Examples/index>` still use, so it is worth being able to read.  Everything the
label-based interface does is ultimately expressed in these terms.

.. tab-set::

    .. tab-item:: Current interface

        .. grid:: 1 2 2 2
            :gutter: 3

            .. grid-item-card:: Tree topologies
                :link: tree_topologies_v2
                :link-type: doc

                Describing the tree a calculation runs on: degree, bond dimensions, mode
                combination, and the helpers that build the standard topologies.

            .. grid-item-card:: Operator generation
                :link: operator_generation_v2
                :link-type: doc

                Writing Hamiltonians in terms of named modes, with the operator algebra,
                fermionic operators, and automatic Jordan-Wigner ordering.

            .. grid-item-card:: Operations on TTNs
                :link: ttn_operations_v2
                :link-type: doc

                Arithmetic on states, applying operators to any number of modes, controlling the
                cost of an application, observables, and lazy evaluation of large expressions.

            .. grid-item-card:: Operator layers
                :link: operator_layers
                :link-type: doc

                Accumulating an ordered product of dense gates and applying the whole layer in a
                single sweep - the building block a circuit simulation needs.

            .. grid-item-card:: State preparation
                :link: state_preparation_v2
                :link-type: doc

                Product states, superpositions, random states, and preparing a state by
                imaginary-time evolution or by optimisation.

            .. grid-item-card:: Tensor cross interpolation
                :link: tensor_cross_interpolation
                :link-type: doc

                Building a TTN representation of a function of indices from a small number of
                evaluations, without ever forming the full tensor.

    .. tab-item:: Old interface

        .. grid:: 1 2 2 2
            :gutter: 3

            .. grid-item-card:: Tree topologies
                :link: tree_topologies
                :link-type: doc

                The index-based description of a tree, and the ``ntree``/``ntreeBuilder``
                interface used to construct one.

            .. grid-item-card:: Operator generation
                :link: operator_generation
                :link-type: doc

                Building sum-of-product operators from ``sOP``/``sPOP``/``sSOP`` over integer
                mode indices.

            .. grid-item-card:: Operations on TTNs
                :link: ttn_operations
                :link-type: doc

                State arithmetic, one- and two-body operator application, and observables,
                addressed by mode index.

            .. grid-item-card:: State preparation
                :link: state_preparation
                :link-type: doc

                Setting up initial states over integer mode indices.

.. toctree::
    :hidden:
    :caption: Current interface
    :maxdepth: 1

    tree_topologies_v2
    operator_generation_v2
    ttn_operations_v2
    operator_layers
    state_preparation_v2
    tensor_cross_interpolation

.. toctree::
    :hidden:
    :caption: Old interface
    :maxdepth: 1

    tree_topologies
    operator_generation
    ttn_operations
    state_preparation
