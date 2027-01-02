Getting Started
===============

This page shows how to install phonlab, how to check that it works,
and how to cite it.  Phonlab requires Python 3.11 or newer.

We recommend installing phonlab in an environment of its own, so that
the versions of the packages that it needs do not interfere with your
other Python projects.  Follow the instructions for `conda
<https://docs.conda.io/>`_ **or** for `uv <https://docs.astral.sh/uv/>`_.
If you already manage your own environment, ``pip install phonlab`` is
all that you need.


Installing with conda
---------------------

If you do not have conda, install `Miniforge
<https://github.com/conda-forge/miniforge>`_ or `Miniconda
<https://docs.anaconda.com/miniconda/>`_ first.

The phonlab repository has a file, `phonlab_env.yaml
<https://github.com/phonetics-projects/phonlab/blob/master/phonlab_env.yaml>`_,
that describes an environment with phonlab, its dependencies, and
Jupyter.  Download that file, and then in a terminal, in the folder
where you saved it, type::

    conda env create --file phonlab_env.yaml
    conda activate phonlab

Or, to make a smaller environment without the file::

    conda create --name phonlab --channel conda-forge python=3.12 pip jupyter
    conda activate phonlab
    pip install phonlab

Start Jupyter with::

    jupyter lab

Each time you open a new terminal, type ``conda activate phonlab``
before you start Jupyter.


Installing with uv
------------------

First `install uv <https://docs.astral.sh/uv/getting-started/installation/>`_.
A uv *project* is a folder that keeps its own environment.  To make one
for your work with phonlab, type::

    uv init --python 3.12 phonetics-work
    cd phonetics-work
    uv add phonlab jupyter
    uv run jupyter lab

Later, you only need to go to the folder and type ``uv run jupyter lab``.

.. note::

   Do not name the project folder ``phonlab``.  uv would give your
   project that name too, and then ``uv add phonlab`` fails with an
   error saying that self-dependencies are not permitted.

If you would rather have an environment without a project, use
``uv venv``.  On macOS or Linux::

    uv venv --python 3.12
    source .venv/bin/activate
    uv pip install phonlab jupyter

On Windows, activate the environment with ``.venv\Scripts\activate``
instead.


Check the installation
----------------------

In a Jupyter notebook, or in ``python``, run:

.. code-block:: python

    import phonlab as phon
    print(phon.__version__)

The examples in this documentation assume that phonlab has been
imported as ``phon``.  The first time you use some functions, they are
slow to respond while code is compiled.

Next, try the :doc:`vignettes`, starting with
:doc:`vignettes/visualizing_audio`.


Upgrading
---------

To get the newest release, type the command for the kind of environment
that you made:

* conda (or pip): ``pip install --upgrade phonlab``
* uv project: ``uv lock --upgrade-package phonlab`` and then ``uv sync``
* ``uv venv``: ``uv pip install --upgrade phonlab``


How to Cite
-----------

If you use this software in published research please cite it in a way that directs readers to the documentation.


    Phonlab Development Team (2027). `Phonlab: A collection of python functions for doing Phonetics`.  Version 0.3.x. https://phonlab.readthedocs.io/
