#########################################################################################
pyTTN: An Open Source Toolbox for Quantum Dynamics Simulations Using Tree Tensor Networks
#########################################################################################

|DOI| |ArXiv| |Python| |Contributor Covenant| |License|

Welcome to the pyTTN documentation.  pyTTN is a python library for performing calculations with Tree Tensor Network states.  
It is designed to make getting started with TTNs quick and easy.  

-  GitHub: `pyTTN repository <pyttn-github_>`__
-  Gitlab: https://gitlab.npl.co.uk/qsm/pyttn
-  Documentation: `pyTTN documentation <pyttn-docs_>`__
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

If you publish work using pyTTN, please cite the paper

-  **[pyTTN]** L.P. Lindoy, D. Rodrigo-Albert, Y. Rath, I. Rungger, 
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


For the adaptive multiset Tree Tensor Network states, please cite

-  **[AMTTN]** L.P. Lindoy, I. Rungger,
   *Adaptive Multiset Tree Tensor Networks for Large-Scale Exciton Dynamics*,
   `arXiv:2611.28181 <https://arxiv.org/html/2611.28181v1>`__.

.. code-block::

    @misc{lindoy2026adaptivemultisettreetensor,
        title={Adaptive Multiset Tree Tensor Networks for Large-Scale Exciton Dynamics},
        author={Lachlan P Lindoy and Ivan Rungger},
        year={2026},
        eprint={2611.28181},
        archivePrefix={arXiv},
        primaryClass={physics.chem-ph},
        url={https://arxiv.org/abs/2611.28181},
    }

Installation
------------
.. toctree::
   :maxdepth: 2

   Installation </Installation/index>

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

Open Quantum Systems
--------------------
.. toctree::
   :maxdepth: 2

   Open Quantum Systems </oqs/index>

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
