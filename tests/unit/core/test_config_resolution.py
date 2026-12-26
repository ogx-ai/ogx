# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from pathlib import Path

import pytest

from ogx.core.utils import config_resolution
from ogx.core.utils.config_resolution import _get_distro_config_path, resolve_config_or_distro


def test_get_distro_config_path_defaults_only_when_empty():
    assert _get_distro_config_path("starter") == config_resolution.DISTRO_DIR / "starter" / "config.yaml"
    assert _get_distro_config_path("starter", None) == config_resolution.DISTRO_DIR / "starter" / "config.yaml"
    assert _get_distro_config_path("starter", "") == config_resolution.DISTRO_DIR / "starter" / "config.yaml"
    assert _get_distro_config_path("starter", "bad-name") == config_resolution.DISTRO_DIR / "starter" / "bad-name"
    assert _get_distro_config_path("starter", "custom.yaml") == config_resolution.DISTRO_DIR / "starter" / "custom.yaml"


def test_resolve_distro_invalid_config_name_does_not_fallback_to_config_yaml(tmp_path: Path, monkeypatch):
    distro_dir = tmp_path / "distributions"
    starter = distro_dir / "starter"
    starter.mkdir(parents=True)
    (starter / "config.yaml").write_text("version: 2\n")

    monkeypatch.setattr(config_resolution, "DISTRO_DIR", distro_dir)
    monkeypatch.setattr(config_resolution, "DISTRIBS_BASE_DIR", tmp_path / "built")

    # Missing/non-yaml config name must raise ValueError instead of loading config.yaml
    with pytest.raises(ValueError, match="Could not resolve config or distribution"):
        resolve_config_or_distro("starter::nonexistent")

    # Extra "::" segments must raise ValueError instead of unpacking error
    with pytest.raises(ValueError, match="Could not resolve config or distribution"):
        resolve_config_or_distro("starter::a::b")

    # Valid default distro name still resolves config.yaml
    assert resolve_config_or_distro("starter") == starter / "config.yaml"
