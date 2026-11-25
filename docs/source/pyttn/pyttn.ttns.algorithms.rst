Algorithms
==========

Ground State
------------



.. autoclass:: pyttn.ttns.algorithms.DMRG
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.algorithms.OneSiteDMRG
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.algorithms.SubspaceExpansionDMRG
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

Interior Eigenstates
--------------------

DMRG converges to the extremal eigenvalue of an operator.  To target an eigenstate in the interior
of the spectrum instead, the shift-invert variants sweep on :math:`(H - \sigma)^{-1}`, whose
extremal eigenvalue is the eigenvalue of :math:`H` closest to the shift :math:`\sigma`.  The local
inverse is applied iteratively rather than formed, so the cost per sweep is that of a small number
of DMRG-like local solves.

.. autoclass:: pyttn.ttns.algorithms.ShiftInvertDMRG
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.algorithms.SubspaceExpansionShiftInvertDMRG
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

Tensor Cross Interpolation
--------------------------

Builds a tree tensor network representation of a function of indices by evaluating it at a small,
adaptively chosen set of index tuples, rather than by decomposing a tensor that has been formed in
full.

.. autoclass:: pyttn.ttns.algorithms.TCI
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

Dynamics
--------



.. autoclass:: pyttn.ttns.algorithms.TDVP
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.algorithms.OneSiteTDVP
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.algorithms.SubspaceExpansionTDVP
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

Aliases
-------
.. autoclass:: pyttn.ttns.algorithms.dmrg
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:   

.. autoclass:: pyttn.ttns.algorithms.tdvp
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.algorithms.shift_invert_dmrg
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.algorithms.tci
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance: