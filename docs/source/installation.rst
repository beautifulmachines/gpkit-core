.. _installation:

Installation
************

1. If you are on Mac or Windows, we recommend installing `Anaconda <https://www.anaconda.com>`_. Alternatively, `install pip and create a virtual environment <https://packaging.python.org/en/latest/guides/installing-using-pip-and-virtual-environments/>`_.
2. (optional) Install MOSEK as described below
3. Run ``pip install gpkit-core`` in the appropriate terminal or command prompt.
4. Open a Python prompt and run ``import gpkit`` to verify installation.

If you encounter any bugs please
`raise a GitHub issue <https://github.com/beautifulmachines/gpkit-core/issues/new>`_.


Installing MOSEK
================
GPkit interfaces with two off the shelf solvers: cvxopt, and MOSEK (version 9 or later).
Cvxopt is open source and installed by default; MOSEK requires a commercial license or (free)
academic license, and supports :ref:`migp`.

  - Run ``pip install Mosek``.
  - If applicable, request an `academic license file <https://www.mosek.com/products/academic-licenses/>`_ and put it in ``~/mosek/`` (on Windows, ``C:\Users\(your_username)\mosek\``).

Debugging your installation
===========================

You may need to rebuild GPkit if any of the following occur:
  - You install MOSEK after installing GPkit, or
  - A solve that doesn't name a solver fails with ``Unknown solver``

To rebuild GPkit run ``python -c "import gpkit; gpkit.build()"``.

If that doesn't solve your issue then try the following:
  - ``pip uninstall gpkit-core``
  - ``pip install --no-cache-dir --no-deps gpkit-core``
  - ``make test``
  - If any tests fail, please `raise a GitHub issue <https://github.com/beautifulmachines/gpkit-core/issues/new>`_.


Bleeding-edge installations
===========================

Active developers may wish to install the `latest GPkit <https://github.com/beautifulmachines/gpkit-core>`_ directly from Github. To do so,

  1. ``git clone https://github.com/beautifulmachines/gpkit-core.git``
  2. ``cd gpkit-core && uv sync`` to create an isolated environment and install all dependencies.
  3. ``make test`` to verify your installation.
