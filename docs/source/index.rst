#########################################################################################
pyTTN: An Open Source Toolbox for Quantum Dynamics Simulations Using Tree Tensor Networks
#########################################################################################

|DOI| |ArXiv| |Python| |Contributor Covenant| |License|

Welcome to the pyTTN documentation.  pyTTN is a python library for performing calculations with Tree Tensor Network states.  
It is designed to make getting started with TTNs quick and easy.  

-  GitHub: https://github.com/pyttn/pyTTN
-  Gitlab: https://gitlab.npl.co.uk/qsm/pyttn
-  Documentation: https://llindoy.github.io/pyttn
-  Paper: https://doi.org/10.1063/5.0301775
-  arXiv (preprint): https://arxiv.org/abs/2503.15460
-  National Physical Laboratory: https://www.npl.co.uk/

About pyTTN
-----------
This open source project aims to provide an easy to use python interface for working with generic Tree Tensor Networks States to efficiently compute dynamics properties of quantum systems.  A key focus of this library is the easy setup of calculations employing either single or multiset tensor networks with generic tree structured connectivity.  Easy setup of Hamiltonians for arbitrary problems, with the ability to automatically apply techniques such as mode combination to reduce the total number of modes present in the system. Additionally, this library includes several tools to help facilitate applications of these approaches to study the dynamics of quantum systems that are strongly coupled to structured environment using both unitary methods (e.g. TEDOPA, T-TEDOPA and other representations of the system-bath Hamiltonian) as well as non-unitary approaches (e.g. Hierarchical Equations of Motion and Generalised Pseudomode method).

.. image::  images/pyttn_schematic_light.svg
   :target: https://gitlab.npl.co.uk/qsm/pyttn/
   :align: center
   :class: only-light

.. image::  images/pyttn_schematic_dark.svg
   :target: https://gitlab.npl.co.uk/qsm/pyttn/
   :align: center
   :class: only-dark


Citing pyTTN
------------

If you publish working using pyTTN, please cite the paper

-  **[pyTTN]** L.P. Lindoy, D. Rodrigo-Albert, Y. Rath, I. Rungger
   *pyTTN: An open-source toolbox for open and closed system quantum
   dynamics simulations using tree tensor networks*,
   `J. Chem. Phys. 163, 202501 (2025) <https://pubs.aip.org/aip/jcp/article/163/20/202501/3373189/pyTTN-An-open-source-toolbox-for-open-and-closed>`__,
   `doi:10.1063/5.0301775 <https://doi.org/10.1063/5.0301775>`__.

.. code-block::

    @article{11.1063/5.0301775,
        author = {Lindoy, Lachlan P. and Rodrigo-Albert, Daniel and Rath, Yannic and Rungger, Ivan},
        title = {pyTTN: An open-source toolbox for open and closed system quantum dynamics simulations using tree tensor networks},
        journal = {The Journal of Chemical Physics},
        volume = {163},
        number = {20},
        pages = {202501},
        year = {2025},
        month = {11},
        issn = {0021-9606},
        doi = {10.1063/5.0301775},
    }


Installation
------------
.. toctree::
   :maxdepth: 2

   Installation </Installation/index>

Add-on packages
---------------

Three application layers are developed in their own repositories and plug into
pyTTN as add-ons.  Each is importable as a ``pyttn.<name>`` subpackage once
installed, is documented on its own site, and links back here.  ``pyttn-oqs`` is
bundled with pyTTN by default; the other two are optional (``pip install
'pyttn[circuit]'`` / ``'pyttn[molecule]'``, or build pyTTN with
``PYTTN_BUILD_CIRCUIT=1`` / ``PYTTN_BUILD_MOLECULE=1``).

.. grid:: 1 1 3 3
   :gutter: 3

   .. grid-item-card:: pyTTN-oqs
      :link: https://llindoy.github.io/pyttn-oqs

      ``pyttn.oqs`` - open quantum system dynamics: HEOM, pseudomodes, unitary
      chain mappings, bath fitting and the :class:`~pyttn.oqs.MethodBuilder`
      interface.  Installed with pyTTN by default.

      +++
      `GitHub <https://github.com/llindoy/pyttn-oqs>`__

   .. grid-item-card:: pyTTN-circuit
      :link: https://llindoy.github.io/pyttn-circuit

      ``pyttn.circuit`` - quantum circuit simulation on tree tensor network
      states: gate library, layer compilation, circuit-informed topologies,
      sampling and OpenQASM import/export.

      +++
      `GitHub <https://github.com/llindoy/pyttn-circuit>`__

   .. grid-item-card:: pyTTN-molecule
      :link: https://llindoy.github.io/pyttn-molecule

      ``pyttn.molecule`` - molecular vibrational Hamiltonians: internal
      coordinates, DVR grids, exact kinetic energy operator TTNOs and potential
      energy surface decomposition.

      +++
      `GitHub <https://github.com/llindoy/pyttn-molecule>`__

Tutorials
---------
.. toctree::
   :maxdepth: 2

   Tutorials </Tutorials/index>

Examples
--------
.. toctree::
   :maxdepth: 2

   Examples </Tutorials/Examples/index>

API
---
.. toctree::
   :maxdepth: 1

   Package Structure </PackageStructure/package_structure> 
   pyTTN </pyttn/index>
   TTNPP </ttnpp/ttnpp>


Indices and Tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`


.. |DOI| image:: https://img.shields.io/badge/DOI-10.1063%2F5.0301775-blue
   :target: https://doi.org/10.1063/5.0301775
.. |ArXiv| image:: https://img.shields.io/badge/arXiv-2503.15460-red
   :target: https://arxiv.org/abs/2503.15460
.. |Python| image:: https://img.shields.io/badge/python-3.9%20|%203.10%20|%203.11%20|%203.12%20|%203.13-blue.svg
   :target: https://gitlab.npl.co.uk/qsm/pyttn
.. |Contributor Covenant| image:: https://img.shields.io/badge/Contributor%20Covena nt-v2.0%20adopted-ff69b4.svg
   :target:  https://gitlab.npl.co.uk/qsm/pyttn/-/blob/main/CODE_OF_CONDUCT.md
.. |License| image:: https://img.shields.io/badge/License-Apache_2.0-blue.svg
   :target: https://opensource.org/licenses/Apache-2.0
