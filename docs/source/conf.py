#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Copyright 2024 Diamond Light Source Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either ecpress or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ---------------------------------------------------------------------------
# Created By  : Tomography Team at DLS <scientificsoftware@diamond.ac.uk>

# -- General configuration ------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html

from pathlib import Path
import subprocess
import sys
from datetime import date

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

project = "HTTomo Backends"
author = "the Imaging Team"
copyright = f"{date.today().year}, Diamond Light Source"

# Specify a base language to help assistive technology
language = "en"


# Save the commit hash, this is displayed in the page title
def _git_version(*args):
    result = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip()


release = _git_version("rev-parse", "HEAD")

# Set version as the latest tag in the current branch
version = _git_version("describe", "--tags", "--abbrev=0")

# Add any Sphinx extension module names here, as strings. They can be extensions
# coming with Sphinx (named 'sphinx.ext.*') or your custom ones.
extensions = [
    # Generates api files
    "sphinx.ext.autodoc",
    # Generates a short summary from docstring
    "sphinx.ext.autosummary",
    # Allows parsing of google style docstrings
    "sphinx.ext.napoleon",
    # Add links to highlighted source code
    "sphinx.ext.viewcode",
    # Allows a grid layout and dropdown boxes
    "sphinx_design",
    # copy to clipboard button
    "sphinx_copybutton",
    "sphinx.ext.githubpages",
    # Generate .nojekyll file for git pages build
]

autosummary_generate = True
numfig = True
nitpicky = True
templates_path = ["_templates"]
# Older builds generated package autodoc stubs here. The reference now uses
# the YAML catalogue; ignore leftover stubs so existing and fresh checkouts
# build the same pages without importing optional processing dependencies.
exclude_patterns = [
    "**/.ipynb_checkpoints",
    "**/.virtual_documents",
    "api/httomo_backends*.rst",
]
napoleon_use_ivar = True
add_module_names = False
autodoc_typehints = "none"
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = "sphinx"

# -- Options for HTML output --------------------------------------------------

html_theme = "sphinx_book_theme"
html_title = "HTTomo Backends Documentation"
html_copy_source = True
html_last_updated_fmt = ""
html_static_path = ["_static"]
html_css_files = ["css/general.css"]
html_codeblock_linenos_style = "table"
html_logo = "_static/logo-httomo-backends-light.svg"

html_theme_options = {
    "navbar_persistent": [],
    "logo": {
        "image_light": "_static/logo-httomo-backends-light.svg",
        "image_dark": "_static/logo-httomo-backends-dark.svg",
        "alt_text": "HTTomo Backends",
    },
    "show_toc_level": 1,
    "repository_url": "https://github.com/DiamondLightSource/httomo-backends",
    "repository_branch": "main",
    "path_to_docs": "docs/source",
    "use_repository_button": True,
    "use_issues_button": True,
    "show_navbar_depth": 1,
    "collapse_navigation": True,
}


html_context = {
    "github_user": "DiamondLightSource",
    "github_repo": "httomo-backends",
    "github_version": "main",
    "doc_path": "docs/source",
}
