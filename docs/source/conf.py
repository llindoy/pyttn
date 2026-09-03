# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import os
import re
import subprocess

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

# -- Mirror-aware URLs --------------------------------------------------------
# The pyTTN repositories are mirrored between accounts (e.g. github.com/llindoy
# and the pyttn organisation), with each mirror publishing its own GitHub Pages
# site.  Links between the family's documentation sites are therefore written
# as root-relative URLs (/pyttn-oqs/ etc.): every mirror's sites are siblings
# under the same *.github.io host, so the same built HTML points at the right
# family wherever it is served.  Links to the GitHub repositories themselves
# cannot be relative (different host); they are derived here from the
# repository the build is running in -- GITHUB_REPOSITORY in CI, the origin
# remote locally -- and exposed to the .rst sources as rst_epilog link targets.


def _detect_repository(default="llindoy/pyttn"):
    repo = os.environ.get("GITHUB_REPOSITORY")
    if repo:
        return repo
    try:
        url = subprocess.check_output(
            ["git", "remote", "get-url", "origin"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return default
    match = re.search(r"github\.com[:/]([^/]+)/(.+?)(?:\.git)?/?$", url)
    return f"{match.group(1)}/{match.group(2)}" if match else default


_repository = _detect_repository()
_owner, _repo_name = _repository.split("/")
_github_base = f"https://github.com/{_owner}"
_pages_base = f"https://{_owner}.github.io"

rst_epilog = f"""
.. _pyttn-github: https://github.com/{_repository}
.. _pyttn-docs: {_pages_base}/{_repo_name}
.. _oqs-github: {_github_base}/pyttn-oqs
"""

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

# Cross-references into the pyTTN-oqs add-on's documentation, which lives in
# its own repository and documents itself under the public pyttn.oqs spelling,
# so e.g. :class:`~pyttn.oqs.MethodBuilder` resolves through this inventory.
# The link target is root-relative (see the mirror-aware URLs note above); the
# inventory is fetched from the mirror being built, falling back to the
# canonical site.
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pyttn_oqs": (
        "/pyttn-oqs/",
        (
            f"{_pages_base}/pyttn-oqs/objects.inv",
            "https://llindoy.github.io/pyttn-oqs/objects.inv",
        ),
    ),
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
    "github_url": f"https://github.com/{_repository}",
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
