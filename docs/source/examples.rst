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

Beam
====
A 6 ft aluminum cantilever holding 200 lb at its tip, made of solid round segments, each with its own radius, and carrying its own weight. The lightest beam that sags at most 1 in is sized by stiffness: its stress stays well under the allowable.

.. literalinclude:: examples/beam.gpm
    :language: text

The output is:

.. literalinclude:: examples/beam_output.txt
    :language: breakdowns
