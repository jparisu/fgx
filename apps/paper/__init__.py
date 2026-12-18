"""Reproduce every figure of the paper with the public fgx API.

The paper is *Distribution-Aware Feature Response Explanations*. Its eleven
figures are built by :mod:`apps.paper.figures`, one function per figure, from
the datasets of :mod:`apps.paper.datasets` and the models of
:mod:`apps.paper.models`. Every value (seed, sample sizes, grids, fonts, model
settings) lives in :mod:`apps.paper.settings` and is the value of the published
figures.

Run all of them from the repository root with::

    python apps/paper/reproduce.py --output-dir paper_figures
"""
