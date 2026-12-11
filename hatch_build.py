"""Puts the built web app in the wheel, as ``kerteriz/_site``, for ``kerteriz ui``.

The site is the build in ``web/dist`` (``npm ci`` and ``npm run build`` in ``web``). Only what
the local engine serves goes in: the page and its assets. The files of the engine that runs in
the browser (``web/dist/engine``: Pyodide, its packages and a kerteriz wheel) are left out.

The environment variable ``KERTERIZ_WHEEL_SITE`` decides:

- unset or empty: the site goes in when ``web/dist`` holds a build, else the wheel has none;
- ``require``: the build fails without a built site (the release workflow and CI set it);
- ``skip``: no site (the wheel the browser engine loads, built by ``npm run engine``).

A wheel built from the source distribution has no site: the source distribution holds no
build. See docs/ui.md.
"""

from __future__ import annotations

import os
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

VARIABLE = "KERTERIZ_WHEEL_SITE"
SITE = Path("web") / "dist"
TARGET = "kerteriz/_site"
#: the folders of the build that belong to the browser engine
LEFT_OUT = ("engine",)


class SiteHook(BuildHookInterface):
    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict) -> None:
        # an editable install (uv sync) serves web/dist of the checkout itself
        if self.target_name != "wheel" or version == "editable":
            return
        mode = os.environ.get(VARIABLE, "").strip().lower()
        if mode not in ("", "require", "skip"):
            raise ValueError(f"{VARIABLE} must be empty, require or skip, not {mode!r}")
        if mode == "skip":
            return
        site = Path(self.root) / SITE
        if not (site / "index.html").is_file():
            if mode == "require":
                raise FileNotFoundError(
                    f"{VARIABLE}=require and the web app is not built: run `npm ci` and "
                    "`npm run build` in the web folder first"
                )
            return
        for path in sorted(site.rglob("*")):
            relative = path.relative_to(site)
            if not path.is_file() or relative.parts[0] in LEFT_OUT:
                continue
            build_data["force_include"][str(path)] = f"{TARGET}/{relative.as_posix()}"
