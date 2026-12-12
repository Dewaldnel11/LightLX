"""Single source of truth for LightLX package version and User-Agent."""

from __future__ import annotations

try:
    from importlib.metadata import version as _pkg_version

    VERSION = _pkg_version("lightlx")
except Exception:
    VERSION = "0.2.1"

USER_AGENT = f"lightlx/{VERSION}"
