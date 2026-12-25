# SPDX-License-Identifier: Apache-2.0
"""Every CONNEX_* environment variable the supported code mentions is listed
in docs/configuration.md (issue #26), so the reference does not drift."""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "configuration.md"

# Legacy modules: not part of the supported path, their knobs are not documented.
LEGACY = {"directory_server", "elastic", "ucx_transport", "cutover_fsm", "route_table",
          "mooncake_integration", "gpu_fastpath"}
LEGACY_PREFIXES = ("mobility_",)

# A whole name, not the tail of an identifier such as _CONNEX_PP_DEBUG.
NAME = re.compile(r"(?<![A-Za-z0-9_])CONNEX_[A-Z0-9_]*[A-Z0-9]")


def _supported_sources():
    for p in sorted((ROOT / "connex").rglob("*")):
        if not p.is_file() or p.suffix not in (".py", ".sh"):
            continue
        if p.stem in LEGACY or p.stem.startswith(LEGACY_PREFIXES):
            continue
        yield p
    yield ROOT / "docker" / "launch_stage.sh"


def _names(text):
    return set(NAME.findall(text))


def test_every_connex_env_var_is_documented():
    documented = _names(DOC.read_text())
    used = {}
    for p in _supported_sources():
        for name in _names(p.read_text(errors="replace")):
            used.setdefault(name, p.relative_to(ROOT).as_posix())
    assert used, "no CONNEX_* names found: wrong root?"
    missing = sorted(n for n in used if n not in documented)
    assert not missing, (
        "CONNEX_* variables not documented in docs/configuration.md:\n"
        + "\n".join(f"  {n}  ({used[n]})" for n in missing))
