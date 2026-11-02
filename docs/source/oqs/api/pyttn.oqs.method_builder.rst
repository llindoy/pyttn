Method Builders
===============

An :class:`~pyttn.oqs.OQSModel` describes an open system problem without committing to a way of
solving it: a system, its Hamiltonian, and one or more baths, all in terms of labelled modes.
:class:`~pyttn.oqs.MethodBuilder` turns that description into everything a calculation needs -
a tree topology, a generator, the label-to-leaf site map, and (for the Liouville-space methods) the
trace state used to evaluate :math:`\mathrm{Tr}[\rho]` - for whichever method is asked for.

Because the model is method-agnostic, switching between a discretised bath propagated unitarily,
a chain-mapped bath, and a bath represented by a fitted correlation function is a change of one
argument: the method object, which holds all of the numerical options.

.. code-block:: python

    model = oqs.OQSModel(system_info=sysinfo, system_generator=H)
    model.add_bath(bath, coupling, tag="phonon")

    heom = oqs.HEOM(oqs.ExpFitOptions(oqs.ESPRITDecomposition(K=4, tmax=10.0, Nt=1000), utils.DepthTruncation(10)))
    build = oqs.MethodBuilder(model, heom).build(chi=(8, 32), initial_state=InitialState.product({"spin": 0}))
    sim = Simulation.from_build(build, dt=0.01, nstep=1000)

The first argument of a method object gives the options of every bath, and ``baths={"tag": options}``
overrides them for individual baths, so one model can mix decompositions. ``build(multiset=True)`` builds the multiset form, with the system promoted to the set index.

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
:doc:`/pyttn/pyttn.simulation`.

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

Methods
-------

Each method is a frozen dataclass naming a method and holding its numerical options.

.. autoclass:: pyttn.oqs.OQSMethod
   :members:
   :exclude-members: __module__,__annotations__
   :show-inheritance:

.. autoclass:: pyttn.oqs.Unitary
   :members:
   :exclude-members: __module__,__annotations__
   :show-inheritance:

.. autoclass:: pyttn.oqs.TEDOPA
   :members:
   :exclude-members: __module__,__annotations__
   :show-inheritance:

.. autoclass:: pyttn.oqs.LiouvilleUnitary
   :members:
   :exclude-members: __module__,__annotations__
   :show-inheritance:

.. autoclass:: pyttn.oqs.HEOM
   :members:
   :exclude-members: __module__,__annotations__
   :show-inheritance:

.. autoclass:: pyttn.oqs.Pseudomode
   :members:
   :exclude-members: __module__,__annotations__
   :show-inheritance:

.. autoclass:: pyttn.oqs.TEMPO
   :members:
   :exclude-members: __module__,__annotations__
   :show-inheritance:

.. autofunction:: pyttn.oqs.methods

Bath Options
------------

How a method represents one bath; :class:`~pyttn.oqs.Unitary`, :class:`~pyttn.oqs.TEDOPA` and
:class:`~pyttn.oqs.LiouvilleUnitary` take :class:`~pyttn.oqs.DiscreteOptions`, :class:`~pyttn.oqs.HEOM`
and :class:`~pyttn.oqs.Pseudomode` take :class:`~pyttn.oqs.ExpFitOptions`, and :class:`~pyttn.oqs.TEMPO`
takes :class:`~pyttn.oqs.InfluenceOptions`.

.. autoclass:: pyttn.oqs.DiscreteOptions
   :members:
   :exclude-members: __module__,__annotations__
   :show-inheritance:

.. autoclass:: pyttn.oqs.ExpFitOptions
   :members:
   :exclude-members: __module__,__annotations__
   :show-inheritance:

.. autoclass:: pyttn.oqs.InfluenceOptions
   :members:
   :exclude-members: __module__,__annotations__
   :show-inheritance:

Per-Method Builders
-------------------

:class:`~pyttn.oqs.MethodBuilder` dispatches to one of these according to the type of its method object.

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

.. autoclass:: pyttn.oqs.TEMPOMethodBuilder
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
