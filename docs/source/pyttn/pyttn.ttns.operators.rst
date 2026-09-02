Operators
=========

Low Rank Representations
------------------------
.. autoclass:: pyttn.ttns.SiteOperator
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__idiv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.ProductOperator
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__idiv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.SOPOperator
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__idiv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.MultisetSOPOperator
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__idiv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

Multimode Dense Operators
-------------------------

.. autoclass:: pyttn.ttns.Op
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__idiv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.lOp
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__idiv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

Operator Layers and Deferred Application
----------------------------------------

An :class:`~pyttn.ttns.Op` acting on several modes is applied by decomposing it into a tree tensor
network operator laid out on the state's own tree and contracting that with the state.  When more
than one operator is to be applied, doing this once for the whole group is cheaper than doing it
per operator: operators whose supports do not overlap commute, so they combine at no cost beyond
the bond dimension they genuinely need, and subtrees that no operator acts on are left untouched.

:class:`~pyttn.ttns.OpLayer` accumulates such a group as an ordered product and builds the single
operator representing it.  :class:`~pyttn.ttns.OpApplication` defers the application itself, and is
what ``op @ psi`` produces inside a :func:`pyttn.lazy` scope; further operators accumulate onto it
and the whole layer is applied in one sweep by
:meth:`~pyttn.ttns.OpApplication.evaluate`.

Both are dispatchers: constructing one with ``dtype`` and ``backend`` returns the corresponding
compiled type (``op_layer_complex``, ``op_layer_real``, and their ``pyttn.ttnpp.cuda``
counterparts).  Which of those exist depends on how the extension was configured - the real-valued
types require ``BUILD_REAL_TTN`` and the cuda types require a cuda build - and the dispatcher
raises with an explanatory message when an unavailable combination is asked for.

.. autoclass:: pyttn.ttns.OpLayer
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__idiv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

.. autoclass:: pyttn.ttns.OpApplication
   :members:
   :special-members: __new__,__init__,__call__,__copy__,__deepcopy__,__radd__,__rsub__,__rdiv__,__rmul__,__add__,__sub__,__div__,__mul__,__iadd__,__isub__,__idiv__,__imul__, __iter__,__len__,__setitem__,__getitem__,__str__
   :exclude-members: __module__,__annotations__
   :undoc-members:
   :show-inheritance:

Converting a TTN to an Operator
-------------------------------

The inverse direction: taking a tree tensor network and presenting it as an operator.
:func:`~pyttn.ttns.ttn_to_sop` recovers a sum-of-product form, while
:func:`~pyttn.ttns.to_dense_ttno` and :func:`~pyttn.ttns.to_sparse_ttno` build the tree tensor
network operator directly, with dense or sparse node tensors.  The ``msttno`` variants do the same
for a multiset network.

.. autofunction:: pyttn.ttns.ttn_to_sop
.. autofunction:: pyttn.ttns.ttn_to_sop_options

.. autoclass:: pyttn.ttns.ttn_to_sop_report
   :members:
   :undoc-members:

.. autofunction:: pyttn.ttns.ms_ttn_to_sop

.. autoclass:: pyttn.ttns.ms_ttn_to_sop_report
   :members:
   :undoc-members:

.. autofunction:: pyttn.ttns.to_dense_ttno
.. autofunction:: pyttn.ttns.to_sparse_ttno
.. autofunction:: pyttn.ttns.to_dense_msttno
.. autofunction:: pyttn.ttns.to_sparse_msttno
.. autofunction:: pyttn.ttns.combine
.. autofunction:: pyttn.ttns.ms_combine

Rounding a summed operator
--------------------------

:func:`~pyttn.ttns.combine` concatenates term lists, so summing N operators adds their bond
dimensions with no recompression at all - and on a Hamiltonian assembled from a few hundred
low-rank summands it is that additive bond, not the term count, that dominates the sweep cost.
:func:`~pyttn.ttns.compress_ttno` rounds it back down with an SVD sweep, to a tolerance or a hard
bond cap.  :func:`~pyttn.ttns.combine` also takes those arguments directly, so a long sum can be
accumulated without the bond growing additively at every step.

.. autofunction:: pyttn.ttns.compress_ttno

.. autoclass:: pyttn.ttns.ttno_compress_report
   :members:
   :undoc-members:

Aliases
-------
.. autoclass:: pyttn.ttns.site_operator
.. autoclass:: pyttn.ttns.product_operator
.. autoclass:: pyttn.ttns.sop_operator
.. autoclass:: pyttn.ttns.multiset_sop_operator
.. autoclass:: pyttn.ttns.ms_sop_operator
.. autoclass:: pyttn.ttns.op
.. autoclass:: pyttn.ttns.op_layer
.. autoclass:: pyttn.ttns.op_application