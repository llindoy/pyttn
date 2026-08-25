Method Builders
===============

An :class:`~pyttn.oqs.OQSModel` describes an open system problem without committing to a way of
solving it: a system, its Hamiltonian, and one or more baths, all in terms of labelled modes.
:class:`~pyttn.oqs.MethodBuilder` turns that description into everything a calculation needs -
a tree topology, a generator, the label-to-leaf site map, and (for the Liouville-space methods) the
trace state used to evaluate :math:`\mathrm{Tr}[\rho]` - for whichever method is asked for.

Because the model is method-agnostic, switching between a discretised bath propagated unitarily,
a chain-mapped bath, and a bath represented by a fitted correlation function is a change of one
argument.

.. autoclass:: pyttn.oqs.OQSModel
   :members:
   :special-members: __init__,__call__,__copy__,__deepcopy__,__iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.oqs.MethodBuilder
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

:meth:`~pyttn.oqs.MethodBuilder.build` returns a :class:`~pyttn.simulation.BuildResult`, the same
type the closed-system :class:`~pyttn.simulation.ModelBuilder` produces; it is documented under
:doc:`pyttn.simulation`.

.. autoclass:: pyttn.oqs.BuildResult
   :members:
   :special-members: __init__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:
   :no-index:

.. autoclass:: pyttn.oqs.Method
   :members:
   :undoc-members:

Per-Method Builders
-------------------

:class:`~pyttn.oqs.MethodBuilder` dispatches to one of these according to its ``method`` argument.
They can also be constructed directly when a method-specific option is needed.

.. autoclass:: pyttn.oqs.HamiltonianBathMethodBuilder
   :members:
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.oqs.LiouvilleUnitaryMethodBuilder
   :members:
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.oqs.HEOMMethodBuilder
   :members:
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.oqs.PseudomodeMethodBuilder
   :members:
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.oqs.BathPhaseSpaceMethodBuilder
   :members:
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.oqs.LiouvillePhaseSpaceMethodBuilder
   :members:
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

Multiset Variants
-----------------

.. autoclass:: pyttn.oqs.MultisetHamiltonianBathMethodBuilder
   :members:
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.oqs.MultisetLiouvilleUnitaryMethodBuilder
   :members:
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.oqs.MultisetHEOMMethodBuilder
   :members:
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.oqs.MultisetPseudomodeMethodBuilder
   :members:
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:
