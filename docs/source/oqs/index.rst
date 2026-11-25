############################
Open Quantum System Dynamics
############################

The ``pyttn.oqs`` subpackage adds open quantum system dynamics to pyTTN: setting up a
system-plus-bath problem once (:class:`~pyttn.oqs.OQSModel`) and then solving it with whichever
method fits - discretised baths propagated unitarily (as a star or a chain, via TEDOPA/T-TEDOPA),
the Hierarchical Equations of Motion, the Generalised Pseudomode method, or TEMPO - by changing the
method object (e.g. :class:`~pyttn.oqs.HEOM`) passed to :class:`~pyttn.oqs.MethodBuilder`. It also
provides the spectral-density and bath-fitting tools (orthogonal-polynomial discretisation,
AAA/ESPRIT rational fitting) those methods are built from.

It is installed with pyTTN and needs no separate import beyond

.. code:: python

   from pyttn import oqs

Tutorials
---------
.. toctree::
   :maxdepth: 2

   Tutorials </oqs/Tutorials/index>

API
---
.. toctree::
   :maxdepth: 1

   Baths </oqs/api/pyttn.oqs.baths>
   Spectral Density </oqs/api/pyttn.oqs.spectral_density>
   Bath Fitting </oqs/api/pyttn.oqs.bath_fitting>
   Method Builders </oqs/api/pyttn.oqs.method_builder>
   Unitary </oqs/api/pyttn.oqs.unitary>
   HEOM </oqs/api/pyttn.oqs.heom>
