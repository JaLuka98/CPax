Mechanics
=========

The ``cpax.mechanics`` package provides ``NewtonianSystem``,
``ForcedNewtonianSystem``, ``HamiltonianSystem``, canonical
``PhaseSpaceState``, a Newtonian gravitational potential with optional
softening, and a Barnes--Hut approximation of its force in two dimensions.
For runnable pendulum, coupled-oscillator and Duffing demonstrations, see
:doc:`../examples/mechanics`.

Newtonian potentials and parameters
-----------------------------------

For a potential energy ``V(q)``, CPax differentiates the supplied
JAX-compatible function to obtain the force ``F(q) = -grad(V)(q)``.
With a mass ``m`` and canonical momentum ``p``, the equations are
``dq/dt=p/m`` and ``dp/dt=F(q)``.

For the conservative Duffing oscillator:

.. code-block:: python

   from cpax.mechanics import NewtonianSystem, PhaseSpaceState

   system = NewtonianSystem(
       potential=lambda q: -q**2 / 2 + q**4 / 4,
       mass=1.0,
   )
   initial = PhaseSpaceState(q=-1.0, p=0.2)
   force = system.force(initial.q)
   energy = system.energy(initial)

The potential has two stable minima and a barrier at ``q=0``.
Initial states below the barrier energy stay in one well; trajectories
above it can travel across both.

A parameterised function can receive a parameter PyTree stored in the
system, without requiring a special potential class:

.. code-block:: python

   import jax.numpy as jnp

   def quartic(q, params):
       return params["a"] * q**2 / 2 + params["b"] * q**4 / 4

   model = NewtonianSystem(
       potential=quartic,
       mass=1.0,
       params={"a": jnp.array(-1.0), "b": jnp.array(1.0)},
   )

With ``params=None`` (the default), CPax calls ``potential(q)``.
Otherwise it calls ``potential(q, params)``. In particular,
``params={}`` does not mean the same thing as ``params=None``.
Potential functions must return a *single real floating-point scalar*
even when ``q`` is a vector or matrix; sum particle energies where
appropriate, for example with ``jnp.sum``.

The mass must be positive and finite. Supported combinations are:

* Scalar coordinate ``q``: scalar mass.
* Vector ``q`` of shape ``(D,)``: scalar mass or mass shape ``(D,)``.
* Matrix ``q`` of shape ``(N, D)``: scalar mass, per-particle
  ``(N,)`` mass, or per-coordinate ``(N, D)`` mass.

A ``(N,)`` mass is interpreted as one mass per particle and broadcast
over the ``D`` coordinate components, including when ``N == D``.
``PhaseSpaceState(q, p)`` requires the same shape and dtype for
both arrays, with floating-point values. The ``p`` field contains
momentum, *not velocity*. For independent simulations, use
``jax.vmap`` instead of assuming that an extra leading axis in
``q`` automatically denotes a batch.

The methods ``force(q)``, ``kinetic_energy(state)``,
``potential_energy(state)``, and ``energy(state)`` are available.
For a saved trajectory, ``jax.vmap(system.energy)(solution.ys)``
evaluates its energy at every saved point.

Force calculations and the gradient contract
--------------------------------------------

A ``NewtonianSystem`` separates *what* the model is from *how* its force is
evaluated. The required ``potential`` is the **reference potential**
``V(q)``: it defines the model, its energy, and the force that every force
evaluation aims to reproduce. The optional ``force_calculation`` is a
``ForceCalculation`` strategy that evaluates ``F(q)`` and *declares* how that
force relates to ``-grad(V)(q)``. CPax relies on that declaration to decide
which guarantees hold. It cannot verify the declaration for user-supplied
calculations.

``ForceCalculation`` is abstract. Every concrete calculation belongs to one of
two contract tiers:

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Tier
     - Relation to the reference potential
     - Examples
   * - ``ExactGradientForce``
     - ``F(q) = -grad(V)(q)`` on the physical domain, up to round-off
     - ``AutodiffForce`` (default), ``ExplicitConservativeForce``
   * - ``ApproximateGradientForce``
     - ``F(q) ≈ -grad(V)(q)`` with a method-specific, controllable error
     - ``BarnesHutGravity``; other hierarchical N-body methods such as fast
       multipole methods (FMM)

Barnes--Hut and FMM are *examples* of the approximate tier; neither is
privileged by the interface. Approximate hierarchical forces are generally
not curl-free and can be discontinuous in ``q`` (when tree cells are opened
or particles change cells), so they are not the gradient of *any* potential.
The tier therefore changes which statements about the model remain true:

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * - Property
     - ``ExactGradientForce``
     - ``ApproximateGradientForce``
   * - ``energy(state)``
     - Conserved by the exact flow
     - Reference energy; its drift reflects force errors as well as
       integration errors
   * - Total momentum (translation-invariant ``V``)
     - Conserved
     - Conserved only if the class declares ``momentum_conserving = True``
       (e.g. symmetric FMM); ``BarnesHutGravity`` violates Newton's third law
   * - ``VelocityVerlet``
     - Symplectic
     - Explicit opt-in only; time-reversible and volume-preserving, **not**
       symplectic
   * - Adaptive Runge--Kutta
     - Smooth right-hand side for smooth ``V``
     - Force discontinuities can cause step rejections and degrade error
       estimates
   * - Derivatives (JAX autodiff, Lyapunov analysis)
     - Symmetric Hessian of ``V``
     - Derivatives of the approximation: asymmetric Jacobians that are
       only piecewise defined

Each ``Solution`` of a ``NewtonianSystem`` records the contract it was
computed under in ``metadata["force_calculation"]`` (the class name) and
``metadata["exact_gradient_force"]``.

Exact gradients
~~~~~~~~~~~~~~~

By default, ``NewtonianSystem`` uses ``AutodiffForce``, which computes
``-jax.grad(potential)(q)`` and is exact by construction. For
performance-sensitive workloads, a user-supplied analytical force can replace
that evaluation through ``ExplicitConservativeForce``, or equivalently the
``force_fn`` shorthand. The potential remains **required** and is still used by
``potential_energy(state)`` and ``energy(state)``.

.. code-block:: python

   import jax
   import jax.numpy as jnp
   import numpy as np
   from cpax.mechanics import ExplicitConservativeForce, NewtonianSystem

   def potential(q):
       return 0.5 * jnp.sum(q**2)

   def analytical_force(q):
       return -q

   system = NewtonianSystem(
       potential=potential,
       force_calculation=ExplicitConservativeForce(analytical_force),
       mass=1.0,
   )
   # Shorthand with the same meaning:
   system = NewtonianSystem(potential=potential, force_fn=analytical_force, mass=1.0)

   # Recommended numerical consistency check at relevant coordinates:
   q = jnp.array([0.3, -0.7])
   np.testing.assert_allclose(
       system.force(q), -jax.grad(potential)(q),
       rtol=1e-5, atol=1e-6,
   )

With ``params=None``, the callback signature is ``force_fn(q)``.
When ``params`` is supplied, it is ``force_fn(q, params)``.
Callbacks must be JAX-compatible for use with JIT, vectorisation, and
differentiable simulations.

**Physics requirement:** An explicit force must equal
``-jax.grad(potential)(q)`` on the relevant physical domain. CPax checks the
output shape and dtype, **not** its mathematical consistency with the
potential. If your force only *approximates* the gradient, declare it as an
``ApproximateGradientForce`` instead, so that solvers and diagnostics do not
assume guarantees it cannot provide. For arbitrary applied or
velocity-dependent forces, use ``ForcedNewtonianSystem``. Numerical tests at
representative configurations are recommended but do not prove global
equivalence. An opt-in consistency-checking utility is tracked in
`issue #75 <https://github.com/JaLuka98/CPax/issues/75>`_.

Analytical forces can be faster for some interactions, particularly dense
particle systems, but are **not necessarily faster** than automatic
differentiation. Benchmark representative complete simulations in the
required precision and on the intended hardware.

Implementing a force calculation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A calculation is an Equinox module that subclasses one of the two tiers and
implements ``__call__(q, potential, params)``. ``potential`` is the system's
reference potential with its parameters bound; ``params`` is the system's
parameter PyTree (``None`` when absent). Its array fields, for example an
opening angle or masses, take part in JIT compilation and differentiation
like any other Equinox field.

Every calculation must satisfy the following contract:

* It is a **deterministic function of** ``q``, its own fields, and
  ``params``. It must not carry state between evaluations, such as a tree
  reused from a previous step. Otherwise the equations of motion are not an
  autonomous ODE in ``(q, p)`` and Velocity Verlet loses time reversibility.
* It returns **generalised forces** conjugate to ``q`` (``m_i a_i`` for
  particles, not accelerations), with exactly the shape and dtype of ``q``.
* Approximate calculations declare ``momentum_conserving`` as a class
  attribute. Instantiation fails while a declaration is missing.
* Approximate calculations should document their accuracy parameters and
  reproduce the exact force in their exact limit (for example opening angle
  zero), so that convergence towards ``-grad(V)`` can be tested.
* The reference potential must describe the *same* model that the
  calculation approximates: the same gravitating masses, gravitational
  constant and softening.

``BarnesHutGravity`` is a complete example of an approximate calculation; see
:ref:`barnes-hut-gravity`. A fast multipole method would subclass
``ApproximateGradientForce`` in the same way, declaring
``momentum_conserving = True`` only if its interactions are symmetrised. In
JAX, such methods need statically bounded tree sizes (maximum depth or node
count) to remain compatible with ``jit`` and ``vmap``.

General Hamiltonians
--------------------

``HamiltonianSystem`` accepts a real scalar autonomous Hamiltonian
``H(q,p)`` or ``H(q,p,params)``. It obtains the canonical equations
``dq/dt = dH/dp`` and ``dp/dt = -dH/dq`` by differentiation,
including for nonseparable Hamiltonians with mixed position-momentum
terms.

.. code-block:: python

   from cpax.mechanics import HamiltonianSystem

   system = HamiltonianSystem(
       hamiltonian=lambda q, p: (q**2 + p**2) / 2,
   )

Unlike ``NewtonianSystem``, a general Hamiltonian has no uniquely
defined kinetic/potential decomposition, so ``HamiltonianSystem``
exposes ``energy(state)`` rather than a force method.

Gravitational interactions
--------------------------

``gravitational_potential(masses)`` returns the pairwise Newtonian
potential for ``(N,D)`` positions and ``(N,)`` masses. Its default
gravitational constant is ``4*pi**2``, corresponding to astronomical
units, solar masses and years; another value may be supplied explicitly.

.. code-block:: python

   from cpax.mechanics import gravitational_potential
   import jax.numpy as jnp

   masses = jnp.array([1.0, 3e-6])
   gravity = NewtonianSystem(
       potential=gravitational_potential(masses),
       mass=masses,
   )

The diagonal self-interaction terms are excluded before differentiating
the pairwise distances. Two *distinct* bodies at the same coordinates
are still physically singular, unless the interaction is softened (see below).
The :doc:`../examples/advanced` page illustrates a planetary system. For many
particles in a plane, :ref:`barnes-hut-gravity` approximates the same force
without storing all pairs.

Softening
~~~~~~~~~

Gravity is unsoftened by default. The optional ``softening`` length ``ε``
replaces the distance ``r`` of every pair by ``sqrt(r**2 + ε**2)`` (Plummer
softening):

.. math::

   V_\varepsilon(q) = -G \sum_{i<j}
   \frac{m_i m_j}{\sqrt{r_{ij}^2 + \varepsilon^2}}.

.. code-block:: python

   softened = NewtonianSystem(
       potential=gravitational_potential(masses, softening=0.05),
       mass=masses,
   )

At separations much larger than ``ε``, this is Newtonian gravity. At smaller
separations, the force stays bounded and vanishes at ``r = 0``. Each particle
then attracts the others like a sphere of size ``ε`` (a Plummer sphere) and not
like a point.

* **Use it for collisionless systems** such as galaxies, star clusters or
  dark-matter haloes, where the particles sample a smooth mass distribution.
  Close encounters of two such particles are artefacts of the sampling: they
  scatter the particles and require tiny time steps.
* **Do not use it for real point masses** such as planets or a binary star. It
  changes their orbits.

The choice of ``ε`` is a compromise. A larger value reduces the noise and allows
larger time steps, but it makes the force too weak at separations up to a few
``ε``. CPax does not choose ``ε`` for you. To see whether a result depends on
it, repeat the simulation with a smaller and a larger value.

The softened force is still the exact gradient of a smooth potential, so
``VelocityVerlet`` remains symplectic. ``system.energy(state)`` contains the
softening as well: it is the energy that the softened model conserves.

.. _barnes-hut-gravity:

Barnes--Hut gravity in two dimensions
-------------------------------------

``gravitational_potential`` sums over all pairs of particles, so its time and
memory grow as ``O(N^2)``. ``BarnesHutGravity`` approximates the same force
with a tree code [BarnesHut1986]_ for positions of shape ``(N, 2)``. The
particles move in a plane, but the interaction is still the ``1/r`` potential
of three-dimensional space. Every force evaluation does the following:

1. It divides a square that contains all particles into four quadrants, and
   each quadrant again, until every cell holds at most one particle.
2. It computes the total mass and the centre of mass of every cell.
3. For every particle, it walks through the tree from the root. A cell that is
   far enough away acts like a single mass at its centre of mass. A cell that
   is too close is opened, and its four children are examined instead.

.. code-block:: python

   import cpax
   import jax
   import jax.numpy as jnp
   from cpax.mechanics import BarnesHutGravity, NewtonianSystem, PhaseSpaceState
   from cpax.solvers import VelocityVerlet

   masses = jnp.full(64, 1 / 64)
   positions = jax.random.normal(jax.random.key(0), (64, 2))
   momenta = jnp.zeros_like(positions)

   gravity = BarnesHutGravity(masses, opening_angle=0.5)
   system = NewtonianSystem(
       potential=gravity.reference_potential(),  # Same masses and G as the tree.
       mass=masses,
       force_calculation=gravity,
   )
   problem = cpax.IVP(system, PhaseSpaceState(q=positions, p=momenta), (0.0, 0.01))
   solution = cpax.solve(
       problem,
       solver=VelocityVerlet(allow_approximate_force=True),
       dt0=1e-4,
   )

Only the masses are required. ``reference_potential()`` returns
``gravitational_potential`` with the same masses, gravitational constant and
softening, so the model and its approximation cannot disagree. The
gravitational constant is ``4*pi**2`` by default, as in
``gravitational_potential``. The :doc:`../examples/barnes_hut_cluster` example
simulates a star cluster.

.. warning::

   ``BarnesHutGravity`` calculates the mutual gravity of its ``masses`` and
   nothing else. It ignores every further term in the system's ``potential``,
   for example an external field. Such a term changes ``system.energy(state)``
   but not the motion, and CPax does not report the mismatch. The same holds for
   a potential with other masses, another gravitational constant or another
   softening length. Pass ``reference_potential()`` as the potential, and see
   :ref:`barnes-hut-external-fields` for further forces.

**When to use it.** Barnes--Hut pays off for about ten thousand particles or
more. We compared it with direct summation on a CPU, in single precision and
with the default opening angle. For 1024 particles, direct summation was
several times faster. For 4096 particles, both took about the same time. For
16384 particles, Barnes--Hut was four to eight times faster.
It also needs much less memory, about 20 MB instead of 1 GB for 16384 particles,
because ``gravitational_potential`` stores all pairs. Most of the time goes into
the walk through the tree, and building the tree takes about a tenth. The
scripts and the full results are in the `benchmarks directory
<https://github.com/JaLuka98/CPax/tree/main/benchmarks>`_ of the repository.

Accuracy and the opening angle
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A cell of side ``s`` acts as a single mass on a particle if

.. math::

   d > \frac{s}{\theta} + \delta,

where ``d`` is the distance from the particle to the cell's centre of mass,
and ``θ`` is the ``opening_angle`` between 0 and 1. The offset ``δ`` is the
distance between the cell's centre of mass and its geometric centre. It avoids
large errors for cells whose mass is concentrated near an edge
[SalmonWarren1994]_.

Smaller angles are more accurate and slower. At ``θ = 0``, every cell is
opened, and the result is the exact pairwise sum up to round-off. The table
shows the relative force error for 512 equal masses in single precision without
softening. It covers 60 random samples: 20 each of a uniform distribution, a
Gaussian and four clusters. The first number is typical (the median of the
samples), and the range in brackets contains all samples:

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - ``opening_angle``
     - Median error of the particles
     - 99 % of the particles are below
   * - 0.25
     - 0.1 % (0.06 to 0.2 %)
     - 1 % (0.6 to 2 %)
   * - 0.5 (default)
     - 0.7 % (0.5 to 0.9 %)
     - 7 % (4 to 19 %)
   * - 0.75
     - 1.9 % (1.4 to 2.3 %)
     - 18 % (11 to 37 %)
   * - 1
     - 3.7 % (2.7 to 4.4 %)
     - 37 % (21 to 71 %)

The largest relative errors belong to particles on which the forces of the
others nearly cancel. The errors depend only weakly on the number of particles.
For 16384 particles and the default angle, the median was about 1 %, and 99 % of
the particles were below about 10 %.

To choose an angle for your own system, compare it with the exact limit. The
opening angle is an array field, so ``jax.vmap`` evaluates several values at
once:

.. code-block:: python

   def force(opening_angle):
       gravity = BarnesHutGravity(masses, opening_angle=opening_angle)
       return NewtonianSystem(
           potential=gravity.reference_potential(),
           mass=masses,
           force_calculation=gravity,
       ).force(positions)

   exact, *approximate = jax.vmap(force)(jnp.array([0.0, 0.25, 0.5, 1.0]))

``BarnesHutGravity(masses, softening=...)`` softens the force as described
above, for single particles and for whole cells. The opening criterion does not
depend on the softening.

.. _barnes-hut-external-fields:

External fields
~~~~~~~~~~~~~~~

To add a further force, such as the field of a fixed halo, write a small force
calculation that adds it to the one of the tree. The potential needs the same
term, so that the energy matches the motion:

.. code-block:: python

   from cpax.mechanics import ApproximateGradientForce

   def halo_potential(q):
       return 0.5 * jnp.sum(masses[:, None] * q**2)

   class GravityInHalo(ApproximateGradientForce):
       gravity: BarnesHutGravity
       momentum_conserving = False

       def __call__(self, q, potential, params):
           return self.gravity(q, potential, params) - jax.grad(halo_potential)(q)

   self_gravity = gravity.reference_potential()
   system_in_halo = NewtonianSystem(
       potential=lambda q: self_gravity(q) + halo_potential(q),
       mass=masses,
       force_calculation=GravityInHalo(gravity),
   )

To check such a calculation, set the opening angle to 0. ``system.force(q)``
must then agree with ``-jax.grad`` of the potential up to round-off.

Conservation laws and solvers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For ``θ > 0``, particle A may feel the cell that contains particle B, while B
feels A directly. The two forces then do not cancel, so total momentum and
angular momentum are not conserved exactly. Monitor them together with the
energy.

``VelocityVerlet`` is not symplectic with an approximate force and therefore
requires ``allow_approximate_force=True``; see :doc:`../concepts/solvers`. The
adaptive Runge--Kutta methods never claim to be symplectic and need no opt-in.

``system.energy(state)`` evaluates the reference potential, which takes
``O(N^2)`` time and memory. For many particles, evaluate it at a few saved
points, one after the other with ``jax.lax.map`` instead of ``jax.vmap``.

Node capacity and failures
~~~~~~~~~~~~~~~~~~~~~~~~~~

JAX needs arrays of fixed size, so the tree has room for ``max_nodes`` nodes
and at most ``max_depth`` levels. The default depth resolves the coordinates
to the precision of their dtype. The default capacity is
``1 + 4 * max_depth + 8 * N``, while scattered particles need about 3 nodes
per particle. Close pairs need more: a pair that is ``k`` times closer than
its neighbours adds about ``4 * log2(k)`` nodes.

The number of nodes changes as the particles move, so the initial positions do
not tell you how many a simulation will need. If the default is not enough,
``worst_case_max_nodes`` returns a capacity that suffices for all positions. It
is several times larger than the default, so a force evaluation needs more
memory and takes somewhat longer, especially under ``jax.vmap``. If you set
``max_depth``, pass it here as well:

.. code-block:: python

   max_nodes = BarnesHutGravity.worst_case_max_nodes(len(masses))
   gravity = BarnesHutGravity(masses, max_nodes=max_nodes)

A tree that cannot be built raises an error that names the cause:

* **Node capacity exceeded:** increase ``max_nodes``.
* **Maximum depth exceeded:** two particles coincide or are too close to be
  separated. Neither more nodes nor softening changes that. If they are
  distinct, increase ``max_depth`` or use double precision.

The cause depends on the positions, so the error appears while the compiled
code runs. This has some consequences:

* ``cpax.solve(..., throw=False)`` does not suppress the error, and no partial
  solution is returned.
* Under ``jax.vmap``, one failing configuration stops the whole batch.
* If the environment variable ``EQX_ON_ERROR=nan`` is set before Python starts,
  the forces become NaN instead. It changes *all* error checks of Equinox in
  that process.
* NaN or infinite positions are not an error. They give NaN forces for all
  particles, so that an adaptive solver can reject the step.

Inspecting the tree
~~~~~~~~~~~~~~~~~~~

``build_tree(q)`` returns the tree that a force evaluation at ``q`` uses, as a
read-only ``SpatialTree``. Only its first ``num_nodes`` entries are in use. For
example, these are the squares of all occupied leaves, ready for plotting:

.. code-block:: python

   from cpax.mechanics import TreeStatus

   tree = gravity.build_tree(positions)
   assert tree.status == TreeStatus.SUCCESS

   occupied = tree.particle_index != -1
   side = 2 * tree.half_width[occupied]
   lower_left = tree.center[occupied] - side[:, None] / 2

Unlike a force evaluation, ``build_tree`` does not raise an error if the tree
cannot be built: ``tree.status`` names the cause, and the tree contains only its
root. Use ``equinox.filter_jit`` to compile it.

Derivatives
~~~~~~~~~~~

Derivatives of the force are those of the approximation. They need forward mode
(``jax.jvp`` or ``jax.jacfwd``), because JAX cannot differentiate the while
loops of the tree in reverse mode; ``jax.grad`` raises an error. A complete
simulation through ``cpax.solve`` cannot be differentiated with this force at
present, because ``cpax.solve`` supports reverse mode only. Use direct summation
for that.

.. [BarnesHut1986] J. Barnes and P. Hut, "A hierarchical O(N log N)
   force-calculation algorithm", *Nature* 324, 446--449 (1986),
   `doi:10.1038/324446a0 <https://doi.org/10.1038/324446a0>`_.
.. [SalmonWarren1994] J. K. Salmon and M. S. Warren, "Skeletons from the
   treecode closet", *Journal of Computational Physics* 111, 136--155 (1994),
   `doi:10.1006/jcph.1994.1050 <https://doi.org/10.1006/jcph.1994.1050>`_.

Scope and numerical accuracy
----------------------------

``NewtonianSystem`` and ``HamiltonianSystem`` support autonomous
conservative models (for ``NewtonianSystem``, with an exact-gradient force
calculation); ``ForcedNewtonianSystem`` also supports damping and
external driving. General mass matrices, hard constraints, and collision
events are outside the current scope. Non-None ``IVP.args`` are rejected
for all three mechanics models; use ``system.params``.

Physical domains are not automatically enforced. CPax does not clip
positions, and it does not regularise singular potentials unless you ask for
it, as with the ``softening`` of gravity. An exact autonomous
Hamiltonian conserves energy, but adaptive Runge--Kutta integration
generally does not conserve either energy or symplectic structure
exactly. Inspect drift and convergence; for suitable separable
Hamiltonians, fixed-step ``VelocityVerlet`` through ``cpax.solve`` offers a
symplectic alternative. See :doc:`../concepts/solvers` for its restrictions.

Applied forces and driven mechanics
-----------------------------------

``ForcedNewtonianSystem`` describes constant-diagonal-mass systems with
canonical momenta ``p``, velocities ``v = p / mass``, and the equations

.. math::

   \dot q = p/m, \qquad \dot p = -\nabla_q V(q) + F_{\mathrm{applied}}(t,q,v).

The potential is optional, autonomous, and scalar-valued. When absent,
it contributes zero energy and zero conservative force. Generalised
applied forces may depend on time, position, and velocity, including
torques for angular coordinates. The potential must be differentiable
by ``jax.grad``; applied force callbacks must be JAX-compatible and return
a real floating-point array with *exactly* the shape of ``q``.
Implicit broadcasting of a scalar force over vector coordinates is not
supported. Each state coordinate and momentum leaf must use the same
floating-point dtype.

With ``params=None``, callback signatures are ``potential(q)`` and
``applied_force(t, q, velocity)``. With non-None parameters they are
``potential(q, params)`` and ``applied_force(t, q, velocity, params)``.
Parameters belong to the system, not ``IVP.args``. The applied force
receives *velocity*, not momentum. Identical mass shapes and broadcasting
rules to ``NewtonianSystem`` apply. All forces must be generalised
forces conjugate to the coordinates (torque for angle), in units consistent
with the mass/inertia and potential. Use ``jax.vmap`` for independent
problems instead of treating the coordinate axis as a batch axis.

.. code-block:: python

   import cpax
   import jax.numpy as jnp
   from cpax.mechanics import ForcedNewtonianSystem, PhaseSpaceState

   system = ForcedNewtonianSystem(
       mass=1.0,
       potential=lambda q: 0.5 * q**2,
       applied_force=lambda t, q, v: -0.1 * v + 0.2 * jnp.cos(t),
   )
   problem = cpax.IVP(system, PhaseSpaceState(1.0, 0.0), (0.0, 10.0))
   solution = cpax.solve(problem, saveat=cpax.SaveAt.linspace(101))

The instantaneous methods ``kinetic_energy(state)``,
``potential_energy(state)``, and ``mechanical_energy(state)``
return scalar energies, while ``applied_power(t, state)`` gives
the instantaneous work rate. For smooth autonomous potentials and
constant diagonal mass, exact trajectories satisfy

.. math::

   \frac{dE_{\mathrm{mech}}}{dt} = \sum_i v_i F_{\mathrm{applied},i}.

Thus mechanical energy generally is *not* conserved. For viscous damping,
the energy derivative is non-positive without external driving.
Saved-point finite differences or numerical quadrature may introduce
errors into energy-balance checks. Adaptive Runge--Kutta integration
does not preserve symplectic structure, and strongly damped problems
can require stiffness-aware methods. No clipping or regularisation is
performed. JAX transformations are supported for suitable differentiable
callbacks and parameter PyTrees, not for every piecewise or singular force.

``VelocityVerlet`` intentionally rejects ``ForcedNewtonianSystem``,
including the zero-force limit: use ``NewtonianSystem`` if you need
the established conservative symplectic contract. ``cpax.solve``
continues to default to Tsit5 without inferring geometric structure.
