Multi-GPU parallelization
=========================

.. admonition:: Status

   Design. Device selection is implemented (:mod:`rans_warp.runtime`);
   the partitioned solver is planned for M7.

Single-node model
-----------------

One Python process drives all GPUs of the node. Each GPU holds one mesh
partition. Data move between GPUs with direct peer-to-peer copies when the
hardware supports them (:func:`rans_warp.runtime.enable_peer_access`);
otherwise Warp stages copies through host memory.

Partitioning
------------

Nodes are split into contiguous partitions (recursive coordinate bisection by
default; METIS optionally). Each partition owns its nodes and stores:

* every element touching an owned node (elements on the interface are
  duplicated), so that the residual and Jacobian rows of owned nodes are
  computed without communication;
* one layer of **halo** nodes: the non-owned nodes of those elements, whose
  values are copied from their owners before each residual evaluation or
  matrix-vector product.

Distributed operations
----------------------

* **Residual / Jacobian**: halo exchange, then purely local element loops.
* **Matrix-vector product**: halo exchange of the input vector, then local
  BSR product on each GPU, all GPUs working concurrently on their own
  streams.
* **Dot products and norms**: local reductions on each GPU, summed on the
  host.

Development without GPUs
------------------------

Several partitions can be mapped to the same device
(:func:`rans_warp.runtime.assign_partitions_to_devices`). The full
partitioned algorithm then runs on a CPU-only machine, and tests compare it
with the unpartitioned solver to round-off. Real multi-GPU runs and scaling
tests use tests marked ``multigpu``.
