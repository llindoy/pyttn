Package Overview
================

pyTTN: An Open Source Toolbox for Quantum Dynamics Simulations Using Tree Tensor Networks.


Objectives
----------

| This package is intended to provide an easy-to-use and scalable method
  for simulating ground state and dynamics properties of quantum states
  relevant to materials science and quantum computing applications
  through the use of tree tensor network (and related multi-set) ansatz
  for representing the quantum state. In order to address this aim the
  following key features were identified as requirements for the
  package: 1. The package provides the required functionality to handle
  tree tensor network states, providing several key algorithms for
  creating, accessing properties of, and editting such states, that
  enable the implementation of more advanced algorithms on top of these
  data structures.
| 2. The package provides implementations of several key algorithms
  including the Density Matrix Renormalisation Group (DMRG) and
  Time-Dependent Variational Principle (TDVP) based time evolution that
  enable the preparation of ground states and time evolution of states,
  two key aspects of the pipeline required for application of these
  methods to representing quantum states of interest in materials
  science applications. 3. The package provides an easy-to-use interface
  for constructing generic Hamiltonian operators required for defining a
  new physical problem that provides a straightforward process for
  defining standard problems but also allows for easy extension to more
  general problems. 4. The package provides a python interface that
  simplifies the process of setting up new problems that avoids the need
  for direct interaction with the underlying C++ library, except in the
  case of significant extensions of the library beyond the scope
  outlined above. 5. In the instance of significant extensions of the
  library, the C++ interface is developed in a modular way enabling easy
  extension of core algorithms and data structures.

In addition to the core features developed above, which will be kept
stable following release, a key focus of this package is in supporting
the research activities within the Quantum Software and Modelling team,
this software is developed iteratively based on continuously adapted
functionality requirements. This software contributes to WPs 1 and 3 of
the EPSRC Digital Twins project which focus on the development and use
of scalable classical methods for use as quantum digital twins, and the
application of the resultant methods to develop hybrid classical and
quantum approaches relevant to the simulation of quantum impurity models
relevant to materials systems.

General Software Layout
-----------------------

The core data structures and algorithms for creating, accessing
properties of, and editting Tree Tensor Network States are implemented
in C++ with Python wrappers provided through the use of the
`Pybind11 <https://github.com/pybind/pybind11>`__ library. The C++
library (ttnpp) is a header only, template library that provides an
extensible framework for constructing new tree tensor network data
structures and algorithms acting on these data structures. The source
code for this library can be found in `include/ <include/>`__ directory.
Example usage of this library within C++ are provided in the
`src/ <src/>`__ directory. The python wrapper is provided in the
`python <python/>`__ file and provides wrappers of all core
functionality provided by the C++ library with explicit instantiation of
all template classes with the use of a double precision floating point
numbers as default. Finally the `pyttn <pyttn/>`__ folder provides
additional Python interfaces to the underlying library, simplifying use
of the overall package, and provides additional Python only
functionality helpful in setting up specific types of models.

Implementation Details (Code Design)
------------------------------------

The core Tree Tensor Network Library (ttnpp) has been developed in C++
with pyTTN using `Pybind11 <https://github.com/pybind/pybind11>`__ to
create a python wrapper to expose the core functionality to python. The
core ttnpp library is a header only C++ library and it is
straightforward to compile pure C++ programs using this library, for
details see ```ttnpp`` Library <#ttnpp-library-compilation>`__.

The ttnpp library contains several key components in order to implement
the require functionality. These are - The ``ntree`` template class that
is used for the specification of tree topologies - The ``system_modes``
object defining the types of physical degrees of freedom in the system
of interest. - The ``SOP`` class providing an easy-to-use interface for
representing generic Hamiltonian operators - The ``ttn_base`` template
class that acts as a base class for creation of explicit tree tensor
network objects - The ``sop_operator`` class providing efficient
representation of generic operators for use within the various updating
schemes used for Tree Tensor Network States - The ``sweeping_algorithm``
template class that accepts as template parameters functions
implementing core functionality required for implementing sweeping
algorithms on tree tensor networks - The ``matrix_element`` class that
provides efficient evaluation of generic expectation values of operators
using Tree Tensor Network States

A typical calculation will use implementations of each of these base
objects as follows, we note that unless a specific dependency is
specified the order of object creation can be interchanged: - An
``ntree`` object defining the tree structure needs to be constructed - A
``system_modes`` object is created defining the types of modes present
in the system of interest. - A ``SOP`` object needs to be constructed
representing the Hamiltonian for the system of interest - A Tree Tensor
Network Object (a specific implementation of the ``ttn_base`` CRTP base
class) will then be created an instantiated from the ``ntree`` object. -
Given the ``SOP`` and Tree Tensor Network Object (a specific
implementation of the ``ttn_base`` CRTP base class) we construct a
``sop_operator`` object specifying a representation of the Hamiltonian
that can be efficiently applied to the Tree Tensor Network. - A specific
instance of the ``sweeping_algorithm`` is created using the instance of
the ``ttn_base`` and the ``sop_operator`` object. - A ``matrix_element``
object is created using the instance of the ``ttn_base`` object. - The
instance of the ``sweeping_algorithm`` is repeatedly applied to the
instance of the ``ttn_base`` object and properties are measured using
the ``matrix_element`` object.

Below we discuss each component and additional tooling associated with
it in more detail.

The ``ntree`` class
~~~~~~~~~~~~~~~~~~~

Within pyTTN the specification of tree topologies is controlled by the
``ntree`` class. This class represents a general tree where each node
(an ``ntreeNode`` object) stores a single data value and has an
arbitrary number of child nodes. This class provides functions for
accessing nodes in the tree, inserting nodes at various positions, and
traversing the nodes in various objects. When combined with the
``ntreeBuilder`` class, which provides several helper functions for
constructing trees with certain structures, the ``ntree`` class provides
a convenient interface for defining connectivities of tree tensor
networks, and additionally defining the bond dimension associated with
the bonds connecting the nodes. For further details on the use of
``ntree`` objects within the pyTTN Python interface please see the
tutorial on :doc:`tree topologies </Tutorials/tree_topologies_v2>`.

The ``system_modes`` class
~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``system_modes`` class provides an interface for defining the types
of physical degrees of freedom and their local Hilbert space dimensions.
Within the ``ttnpp`` library several types of degree of freedom are
supported these are - ``fermion_mode`` for fermionic degrees of freedom
with a local Hilbert space dimension of 2 - ``boson_mode`` for bosonic
degrees of freedom that allow for a user defined truncation of the local
Hilbert space dimension - ``spin_mode`` for a spin degree of freedom
with a user defined :math:`S` - ``tls_mode`` for a two level system
degree of freedom - ``generic_mode`` for a mode that is not of any of
the above and allows for a user defined truncation of the local Hilbert
space dimension.

For the first four of these types a set of predefined dictionaries that
map string representations of operators to operators are provided. For
``generic_mode``\ s the user must define an ``operator_dictionary``
object that maps string labels to operators. For further details on the
use of these tools within the python interface see the tutorial on
:doc:`operator generation </Tutorials/operator_generation_v2>`.

The ``SOP`` class
~~~~~~~~~~~~~~~~~

The ``SOP`` class is the primary tool used for user definitions of
Hamiltonians for use within the core pyTTN algorithms. This class
provides a compact representation of a generic operator represented as a
Sum-Of-Product of individual site operators, which here are each
represented by a string labelling the term This class depends on several
other classes: - The ``coeff`` class containing a potentially
time-dependent scalar - The ``sOP`` class defining a string operator
acting on a single physical degree of freedom - The ``sPOP`` class a
product of ``sOP`` objects. - The ``sNBO`` class the product of a
``sPOP`` object with a ``coeff`` object. - The ``sSOP`` class containing
a sum-of-product operator representation, that is easier to apply
operations to than the ``SOP`` class but is less compact.

Within the ``ttnpp`` library (and consequently pyTTN as a whole) it is
possible to add and multiply arbitrary combinations of these 5 classes
to construct a new operator objects. Adding these to a ``SOP`` class
provides a compact representation of the sum-of-product operator that
can then be used to construct ``sop_operator`` objects for use within
calculations. An analogous class exists for defining Hamiltonian objects
that are to be applied to multiset Tree Tensor Networks, namely the
``multiset_SOP``. For further details on the generation of operators
using the python interface to the ``SOP`` class see the tutorial on
:doc:`operator generation </Tutorials/operator_generation_v2>`.

The ``ttn_base`` class
~~~~~~~~~~~~~~~~~~~~~~

The ``ttn_base`` class is a base class for representing Tree Tensor
Network objects that allows for easy extension of the information stored
at each site tensor in the network. This class provides an
implementation of many of the core functions needed for a useful
implementation of tree tensor network states but leaves implementation
of operations acting on individual site tensors to the ``node_type``
object.

Within the ``ttnpp`` library two classes deriving from ``ttn_base`` are
provided namely: - The ``ttn`` class providing a general implementation
of Tree Tensor Network ansatz that makes use of a ``ttn_node`` as its
``node_type`` - The ``ms_ttn`` class providing an implementation of the
multiset Tree Tensor Network ansatz that makes use of a ``ms_ttn_node``
as its ``node_type``

The ``sop_operator`` class
~~~~~~~~~~~~~~~~~~~~~~~~~~

Provides an efficient representation of a generic operator for use
within the various updating schemes used for Tree Tensor Network states.
This object optimise the representation of a ``SOP`` object given a
``ttn`` to provide a reduced bond dimension representation of the
``SOP``. This is done using the bipartite graph decomposition approach
that is implemented within the ``autoSOP`` class. An analogous class
exists for handling multiset Hamiltonian objects, namely the
``multiset_sop_operator`` class.

Applying dense operators: the ``op_layer`` class
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``sop_operator`` class covers operators that are naturally written as a sum of products of
single-mode terms. A dense matrix acting jointly on several modes - a gate, a rotation, a small
numerically-computed propagator - is not of that form, and is represented instead by the ``Op``
class, which holds the matrix together with the modes it acts on and their local dimensions. Its
row and column indices are a compressed multi-index over those modes.

Such an operator is applied by first decomposing it into a tree tensor network operator laid out on
the state's own tree, and then contracting that with the state through the same machinery any other
operator uses. The decomposition fuses each mode's row and column legs and reorders the modes into
the tree's depth-first order in a single pass, after which every split is a contiguous bipartition
and the operator can be built by recursive singular value decomposition. The resulting bond
dimensions are exact and minimal, so an operator that is already a product across modes decomposes
to bond dimension one.

Two properties of this construction are what make it worth using for more than one operator at a
time, and are exposed through the ``op_layer`` class:

-  Nodes of the tree with no acted-on mode beneath them carry a single identity term at bond
   dimension one. Their tensors cannot change, so the application never has to descend into them
   and its cost scales with the support of the operators rather than with the size of the tree.
   ``op_layer.active_nodes`` reports this classification.
-  Operators whose supports are disjoint commute, so they can be merged into one operator by an
   outer product at each node, with no ordering to respect and no cost beyond the bond dimension
   they genuinely need. Ordering matters only within a group of operators that share a mode, and
   such a group is fused densely over the union of its supports before being decomposed.

Together these mean that a whole layer of local gates can be applied to a state in a single sweep.
``op_layer`` accumulates the layer as an ordered product and builds the operator representing it;
the ``op_application`` class defers the application itself, accumulating operators as they are
composed and evaluating them all at once. This is the mechanism a circuit simulation is built on,
where each layer of the circuit becomes one application.

The ``sweeping_algorithm`` class
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``sweeping_algorithm`` class provides the core functionality for
classes that sweep over a Tree Tensor Network and update individual site
tensors, and through template specialisation provides a convenient tool
for defining various common algorithms for updating a TTN. This class
takes four template parameters: 1. The template class representing the
TTN object the specific instantiation of the class can be applied to. 2.
A callable template class that implements the action to be applied to
each site tensor in the TTN. 3. A template class for storing the
environment tensors of the system, this allows for substitution of the
sum-of-product form used as standard with alternative Hamiltonian
representations. 4. A callable template class for updating the tensors
across a bond when shifting the orthogonality between sites, allowing
for expansion of bond dimension at this step.

Within the ``ttnpp`` library several specialisations of this base class
are provided. In particular, the single and adaptive single-site DMRG
and TDVP algorithms for both TTNs and multiset TTNs are provided as
specific instantiations of these classes.

The ``matrix_element`` class
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The final core class within the ``ttnpp`` package is the
``matrix_element`` class. This class handles all temporary storage and
logic required to efficiently evaluate expectation values involving
tensor networks and sop_operators. In particular, this class has been
implemented to where possible (and in particular when there is an
orthogonality centre within the Tensor Networks being considered) to
exploit sparsity in the representation of operators to avoid evaluation
of trivial contractions. For the evaluation of expectation values of
single-body interactions this is essential for efficiency, leading to
asymptotic improvements in cost over direct contractions.

For details on the use of this class within the pyTTN Python library
please see the tutorial on :doc:`ttn operations </Tutorials/ttn_operations_v2>`
that provides an overview
of the evaluation of generic expectation values within pyTTN.

The ``pyTTN`` Wrapper (Code Design)
-----------------------------------

| In order to provide a convenient scripting interface for the ``ttnpp``
  library and to simplify the use of these tools, we have provided a
  Python wrapper for the core functionality outlined above, the
  ```pyTTN`` <pyttn/>`__ package. This package has been designed to
  expose the core functionality of the ``ttnpp`` library required for
  useful calculations with Tree Tensor Networks. In particular,
  specialisations of all the core ``ttnpp`` features are exposed through
  this wrapper allowing for both real (``double``) and complex
  (``complex<double>``) data types throughout. Within the ``pyTTN``
  interface several factory functions have been provided to provide a
  more pythonic interface for accessing these classes. In particular,
  when multiple class specialisations are exposed through Pybind11, we
  have provided a factory function that allows as optional keywords
  arguments allowing for specification of specific instances.
| As an example the creation of Tree Tensor Networks is controlled
  through the ``ttn`` function, which expose all constructors of the
  base ``ttn<T>`` class and allows for selection of different data types
  ``T`` through the specification of the dtype = {``np.float64``,
  ``np.complex128``} to select between real and complex ``ttn``\ s.