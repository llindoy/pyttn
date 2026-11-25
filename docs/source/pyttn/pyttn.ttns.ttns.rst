Tree Tensor Networks
====================

States
------

.. autoclass:: pyttn.ttns.ttns.ttn
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.ttns.msttn
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.ttns.msttnSlice
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

Reading Entries
---------------

A single entry of the tensor a network represents is the overlap with a product basis state, which
:class:`~pyttn.ttns.matrix_element` will compute.  When many entries are wanted - plotting an
interpolant from :class:`~pyttn.ttns.algorithms.TCI`, or checking one against a reference -
:class:`~pyttn.ttns.TTNSampler` is substantially faster: it caches the node tensors once and
contracts a whole batch of multi-indices in a single vectorised sweep, rather than rebuilding a
basis state and running a fresh contraction per point.

.. autoclass:: pyttn.ttns.TTNSampler
   :members:
   :special-members: __new__,__init__,__call__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autofunction:: pyttn.ttns.ttn_values

Nodes
-----

.. autoclass:: pyttn.ttns.ttns.ttnNode
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.ttns.ttnNodeData
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:


.. autoclass:: pyttn.ttns.ttns.msttnNode
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__itruediv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

Lazy Evaluation
---------------

.. autoclass:: pyttn.ttns.ttns.ttnExpression
   :members:
   :special-members: __new__,__iadd__,__isub__,__add__,__sub__,__radd__,__rsub__,__mul__,__rmul__,__matmul__,__rmatmul__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.ttns.ttn_scal_op
   :members:
   :special-members: __new__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.ttns.sop_ttn_contraction
   :members:
   :special-members: __new__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.ttns.msttnExpression
   :members:
   :special-members: __new__,__iadd__,__isub__,__add__,__sub__,__radd__,__rsub__,__mul__,__rmul__,__matmul__,__rmatmul__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.ttns.ms_ttn_scal_op
   :members:
   :special-members: __new__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.ttns.ms_sop_ttn_contraction_term
   :members:
   :special-members: __new__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttnpp.eval_mode
   :members:
   :undoc-members:

.. autoclass:: pyttn.lazy.lazy
   :members:
   :special-members: __new__,__init__,__call__,__enter__,__exit__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

Helper Functions
----------------
.. autofunction:: pyttn.ttns.ttns.available_backends

Aliases
-------
.. autoclass:: pyttn.ttns.ttns.ttn_node
.. autoclass:: pyttn.ttns.ttns.ttn_node_data

.. autoclass:: pyttn.ttns.ttns.ms_ttn
.. autoclass:: pyttn.ttns.ttns.ms_ttn_node
.. autoclass:: pyttn.ttns.ttns.ms_ttn_slice

.. autoclass:: pyttn.ttns.ttns.multiset_ttn
.. autoclass:: pyttn.ttns.ttns.multiset_ttn_node
.. autoclass:: pyttn.ttns.ttns.multiset_ttn_slice

