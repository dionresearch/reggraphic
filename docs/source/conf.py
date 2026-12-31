"""Configuration for RegGraphic docs."""

# Configuration file for the Sphinx documentation builder.
# See https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys

# Add the package directory to sys.path
sys.path.insert(0, os.path.abspath("../.."))

import reggraphic  # NOQA:E402

# -- Project information -----------------------------------------------------
project = "RegGraphic"
copyright = "2021-2026, Dion Research LLC"
author = "Francois Dion"

# The full version, including alpha/beta/rc tags
release = reggraphic.__version__

# -- General configuration ---------------------------------------------------
extensions = ["myst_parser", "sphinx.ext.autodoc", "sphinx.ext.napoleon"]
napoleon_google_docstring = True
templates_path = ["_templates"]
exclude_patterns = []

# -- Options for HTML output -------------------------------------------------
html_theme = "bootstrap"
html_static_path = ["_static"]
latex_engine = "xelatex"
