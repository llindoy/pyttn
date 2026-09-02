# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

from importlib.metadata import PackageNotFoundError, version as _pkg_version

project = 'pyTTN'
copyright = '2025, Lachlan Lindoy'
author = 'Lachlan Lindoy'

# pyttn must be installed for autodoc to import it; take the version from that
# same installation rather than repeating it here.
try:
    release = _pkg_version("pyttn")
except PackageNotFoundError:
    release = "0.1.0"
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.viewcode',
    'sphinx.ext.napoleon',
    'sphinx.ext.mathjax',
    'nbsphinx',
    'nbsphinx_link',
    "sphinx_autodoc_typehints",
    "sphinx_design",
    "sphinx.ext.intersphinx",
    ]

autosummary_generate=True

# Cross-references into the add-on packages' documentation.  The open quantum
# system, quantum circuit and molecular layers live in their own repositories
# and document themselves under the public pyttn.<name> spelling, so e.g.
# :class:`~pyttn.oqs.MethodBuilder` resolves through these inventories.
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pyttn_oqs": ("https://llindoy.github.io/pyttn-oqs", None),
    "pyttn_circuit": ("https://llindoy.github.io/pyttn-circuit", None),
    "pyttn_molecule": ("https://llindoy.github.io/pyttn-molecule", None),
}
intersphinx_timeout = 10

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', '**.ipynb_checkpoints']

add_module_names = False

# Tutorial notebooks are committed with their outputs, and several of them run
# real dynamics that take minutes.  Render what is stored rather than executing.
nbsphinx_execute = "never"

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'pydata_sphinx_theme'
html_static_path = ['_static']
html_context = {
   # ...
   "default_mode": "auto"
}

html_theme_options = {
    "github_url": "https://github.com/pyttn/pyTTN",
    "icon_links": [
        {
            "name": "GitLab",
            "url": "https://gitlab.npl.co.uk/qsm/pyttn",
            "icon": "fa-brands fa-gitlab",
        },
        {
            "name": "Paper",
            "url": "https://doi.org/10.1063/5.0301775",
            "icon": "fa-solid fa-book",
        },
    ],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "show_version_warning_banner": True,
}
