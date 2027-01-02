Star cluster with Barnes--Hut gravity
=====================================

A star cluster is a group of stars that only their mutual gravity holds
together. This example simulates 256 equal masses in a plane with
``BarnesHutGravity`` and compares the energy error for several opening angles.
See :ref:`barnes-hut-gravity` for the method.

.. image:: ../_static/barnes_hut_cluster.png
   :alt: Stars at the start with the squares of the tree, stars at the end, and the energy error against the opening angle
   :width: 100%

**Initial state.** The stars are dense in the centre and sparse outside. Each
one starts with the speed of a circular orbit at its position, but in a random
direction. The cluster is therefore not in exact equilibrium, but it roughly
keeps its size.

**The tree.** The squares on the left come from ``build_tree()``. The tree
divides a square until every star has its own, so the squares are small where
the stars are dense.

**Energy error.** At an opening angle of 0, the tree gives the exact pairwise
sum, and the remaining error of about ``2e-5`` is that of the time steps. Larger
angles add the error of the approximation: about 0.2 % at the default of 0.5, and
1 % at 1. The energy itself is always calculated with the exact pairwise sum.

**Softening.** The stars sample a smooth mass distribution, so the example
softens their gravity with a length of 0.05. Without it, a few close encounters
would change the total energy by far more than its own value, even with exact
forces. Opening angles could then not be compared at all.

.. literalinclude:: ../../../examples/barnes_hut_cluster.py
   :language: python
