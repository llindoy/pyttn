Simulation
==========

The pieces below sit above the sweeping algorithms: they run a calculation, decide what to measure
and when, and collect the results.  A :class:`~pyttn.simulation.Simulation` owns a state, a
generator and a sweep, steps it, and evaluates a list of
:class:`~pyttn.simulation.Observable` at a chosen stride.

Running a Calculation
---------------------

.. autoclass:: pyttn.simulation.Simulation
   :members:
   :special-members: __init__,__call__,__iter__,__len__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.simulation.TDVPSimulation
   :members:
   :special-members: __init__,__call__,__iter__,__len__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.simulation.DMRGSimulation
   :members:
   :special-members: __init__,__call__,__iter__,__len__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

Observables and Results
-----------------------

.. autoclass:: pyttn.simulation.Observable
   :members:
   :special-members: __init__,__call__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.simulation.ResultsBuffer
   :members:
   :special-members: __init__,__getitem__,__len__,__iter__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autofunction:: pyttn.simulation.compile_operator

Batches of Calculations
-----------------------

.. autoclass:: pyttn.simulation.Pipeline
   :members:
   :special-members: __init__,__call__,__iter__,__len__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.simulation.Ensemble
   :members:
   :special-members: __init__,__call__,__iter__,__len__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

Building a Model
----------------

The closed-system counterpart of :class:`~pyttn.oqs.MethodBuilder`: a labelled description of a
system and its Hamiltonian, turned into a topology, a generator and a site map.

.. autoclass:: pyttn.simulation.ModelBuilder
   :members:
   :special-members: __new__,__init__,__call__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.simulation.MultisetModelBuilder
   :members:
   :special-members: __new__,__init__,__call__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.simulation.ModelBuilderBase
   :members:
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.simulation.BuildResult
   :members:
   :special-members: __init__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

Liouville Space
---------------

Promotes a Hilbert-space model to a density-operator description, independently of how any bath in
it is represented.

.. autofunction:: pyttn.simulation.promote_to_liouville

.. autoclass:: pyttn.simulation.LiouvilleBuild
   :members:
   :special-members: __init__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autofunction:: pyttn.simulation.ttndo_trace
