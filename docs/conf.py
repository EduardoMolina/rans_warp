"""Sphinx configuration for the rans_warp documentation."""

import os
import sys
from datetime import date

import warp as wp

sys.path.insert(0, os.path.abspath("../src"))

wp.config.quiet = True

import rans_warp  # noqa: E402

project = "rans_warp"
author = "rans_warp developers"
copyright = f"{date.today().year}, {author}"
release = rans_warp.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.todo",
    "sphinxcontrib.bibtex",
]

templates_path = ["_templates"]
exclude_patterns = ["_build"]

# -- API reference -----------------------------------------------------------
autosummary_generate = True
autosummary_imported_members = False
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
    "member-order": "bysource",
}
autodoc_typehints = "description"
autodoc_typehints_format = "short"
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_rtype = False
# Render "Attributes" sections as field lists so dataclass fields are not
# documented twice (once by napoleon, once by autodoc).
napoleon_use_ivar = True

# -- Cross references --------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "warp": ("https://nvidia.github.io/warp/stable", None),
    "pyvista": ("https://docs.pyvista.org", None),
}
# Fetching inventories needs network. For offline builds set
# RANS_WARP_DOCS_OFFLINE=1 (cross-links to external docs are then omitted).
if os.environ.get("RANS_WARP_DOCS_OFFLINE"):
    intersphinx_mapping = {}
intersphinx_timeout = 5

# -- Bibliography --------------------------------------------------------------
bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "unsrt"
bibtex_reference_style = "author_year"

# -- Math --------------------------------------------------------------------
math_number_all = False
numfig = True

todo_include_todos = True

# -- HTML --------------------------------------------------------------------
html_theme = "pydata_sphinx_theme"
html_title = f"rans_warp {release}"
html_static_path = ["_static"]
html_theme_options = {
    "navigation_depth": 3,
    "show_toc_level": 2,
    "navbar_align": "left",
    "secondary_sidebar_items": ["page-toc", "sourcelink"],
}
