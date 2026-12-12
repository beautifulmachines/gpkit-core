Examples
********

A Trivial GP
============
The most trivial GP we can think of:
minimize :math:`x` subject to the constraint :math:`x \ge 1`.

.. literalinclude:: examples/x_greaterthan_1.py

Of course, the optimal value is 1. Output:

.. literalinclude:: examples/x_greaterthan_1_output.txt
    :language: breakdowns

Air Tank
========
A spherical tank for a set mass of compressed air, at whatever pressure makes it lightest. For a thin wall, the tank's mass doesn't depend on pressure, so the minimum gauge and thick-wall effects set the optimum:

.. literalinclude:: examples/air_tank.gpm
    :language: text

The output is:

.. literalinclude:: examples/air_tank_output.txt
    :language: breakdowns

Simple Wing
===========
This example comes from Section 3 of `Geometric Programming for Aircraft Design Optimization <http://web.mit.edu/~whoburg/www/papers/hoburgabbeel2014.pdf>`_, by W. Hoburg and P. Abbeel.

.. literalinclude:: examples/simpleflight.py

The output is:

.. literalinclude:: examples/simpleflight_output.txt
    :language: breakdowns

Simple Beam
===========
In this example we consider a beam subjected to a uniformly distributed transverse force along its length. The beam has fixed geometry so we are not optimizing its shape, rather we are simply solving a discretization of the Euler-Bernoulli beam bending equations using GP.

.. literalinclude:: examples/beam.py

The output is:

.. literalinclude:: examples/beam_output.txt
    :language: breakdowns

By plotting the deflection, we can see that the agreement between the analytical solution and the GP solution is good.

.. figure:: examples/beam.svg
   :width: 500 px
   :align: center
