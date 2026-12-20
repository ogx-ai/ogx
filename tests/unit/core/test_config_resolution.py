# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Unit tests for config file and distribution config resolution."""

from pathlib import Path

import pytest

from ogx.core.utils import config_dirs, config_resolution
from ogx.core.utils.config_resolution import _get_distro_config_path, resolve_config_or_distro

CONFIG_CONTENT = "version: 2\ndistro_name: test\napis: []\nproviders: {}\n"


def _write_config(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(CONFIG_CONTENT)
    return path


@pytest.fixture
def distro_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    distro_dir = tmp_path / "distributions"
    distribs_base_dir = tmp_path / "built-distributions"
    distro_dir.mkdir()
    distribs_base_dir.mkdir()

    _write_config(distro_dir / "starter" / "config.yaml")
    _write_config(distro_dir / "starter" / "run-with-postgres-store.yaml")
    _write_config(distribs_base_dir / "ogx-built" / "built-config.yaml")
    _write_config(distribs_base_dir / "other-built" / "config.yaml")

    monkeypatch.setattr(config_resolution, "DISTRO_DIR", distro_dir)
    monkeypatch.setattr(config_resolution, "DISTRIBS_BASE_DIR", distribs_base_dir)
    monkeypatch.setattr(config_dirs, "DISTRIBS_BASE_DIR", distribs_base_dir)
    monkeypatch.chdir(tmp_path)
    return distro_dir, distribs_base_dir


class TestGetDistroConfigPath:
    def test_resolves_named_config_inside_distro_dir(self, distro_dirs: tuple[Path, Path]) -> None:
        distro_dir, _ = distro_dirs

        result = _get_distro_config_path("starter", "run-with-postgres-store.yaml")

        assert result == distro_dir / "starter" / "run-with-postgres-store.yaml"

    @pytest.mark.parametrize("path", [None, "", "not-a-yaml-name"])
    def test_defaults_to_config_yaml(self, distro_dirs: tuple[Path, Path], path: str | None) -> None:
        distro_dir, _ = distro_dirs

        assert _get_distro_config_path("starter", path) == distro_dir / "starter" / "config.yaml"

    @pytest.mark.parametrize(
        ("distro_name", "path"),
        [
            ("..", "config.yaml"),
            ("../outside", "config.yaml"),
            ("starter", "../../outside.yaml"),
            ("starter", "../../../pyproject.yaml"),
            ("/tmp", "outside.yaml"),
        ],
    )
    def test_rejects_paths_that_escape_distro_dir(
        self, distro_dirs: tuple[Path, Path], distro_name: str, path: str
    ) -> None:
        with pytest.raises(ValueError, match="outside"):
            _get_distro_config_path(distro_name, path)

    def test_allows_dotdot_that_stays_inside_distro_dir(self, distro_dirs: tuple[Path, Path]) -> None:
        distro_dir, _ = distro_dirs

        result = _get_distro_config_path("starter", "../starter/config.yaml")

        assert result.resolve() == (distro_dir / "starter" / "config.yaml").resolve()

    def test_rejects_symlinked_distro_that_escapes_distro_dir(
        self, distro_dirs: tuple[Path, Path], tmp_path: Path
    ) -> None:
        distro_dir, _ = distro_dirs
        outside = _write_config(tmp_path / "outside" / "config.yaml")
        (distro_dir / "evil").symlink_to(outside.parent, target_is_directory=True)

        with pytest.raises(ValueError, match="outside"):
            _get_distro_config_path("evil")

    def test_rejects_symlinked_config_that_escapes_distro_dir(
        self, distro_dirs: tuple[Path, Path], tmp_path: Path
    ) -> None:
        distro_dir, _ = distro_dirs
        outside = _write_config(tmp_path / "outside.yaml")
        (distro_dir / "starter" / "evil.yaml").symlink_to(outside)

        with pytest.raises(ValueError, match="outside"):
            _get_distro_config_path("starter", "evil.yaml")


class TestResolveConfigOrDistro:
    def test_existing_distros_still_resolve(self, distro_dirs: tuple[Path, Path]) -> None:
        distro_dir, distribs_base_dir = distro_dirs

        assert resolve_config_or_distro("starter") == distro_dir / "starter" / "config.yaml"
        assert (
            resolve_config_or_distro("starter::run-with-postgres-store.yaml")
            == distro_dir / "starter" / "run-with-postgres-store.yaml"
        )
        assert resolve_config_or_distro("built") == distribs_base_dir / "ogx-built" / "built-config.yaml"
        assert resolve_config_or_distro("other-built") == distribs_base_dir / "other-built" / "config.yaml"

    def test_existing_file_path_still_resolves(self, distro_dirs: tuple[Path, Path], tmp_path: Path) -> None:
        config = _write_config(tmp_path / "local.yaml")

        assert resolve_config_or_distro(str(config)) == config.resolve()

    def test_distro_name_traversal_is_rejected(self, distro_dirs: tuple[Path, Path], tmp_path: Path) -> None:
        _write_config(tmp_path / "outside" / "config.yaml")

        with pytest.raises(ValueError, match="outside"):
            resolve_config_or_distro("../outside")

    def test_distro_qualified_traversal_is_rejected(self, distro_dirs: tuple[Path, Path], tmp_path: Path) -> None:
        _write_config(tmp_path / "outside" / "config.yaml")

        with pytest.raises(ValueError, match="outside"):
            resolve_config_or_distro("../outside::config.yaml")

    def test_symlinked_distro_escape_is_rejected(self, distro_dirs: tuple[Path, Path], tmp_path: Path) -> None:
        distro_dir, _ = distro_dirs
        outside = _write_config(tmp_path / "outside" / "config.yaml")
        (distro_dir / "linked-outside").symlink_to(outside.parent, target_is_directory=True)

        with pytest.raises(ValueError, match="outside"):
            resolve_config_or_distro("linked-outside")

    def test_symlink_inside_distro_dir_still_resolves(self, distro_dirs: tuple[Path, Path]) -> None:
        distro_dir, _ = distro_dirs
        (distro_dir / "linked-inside").symlink_to(distro_dir / "starter", target_is_directory=True)

        assert resolve_config_or_distro("linked-inside").resolve() == (distro_dir / "starter" / "config.yaml").resolve()

    def test_distro_config_directory_is_not_returned(self, distro_dirs: tuple[Path, Path]) -> None:
        distro_dir, _ = distro_dirs
        (distro_dir / "dir-distro" / "config.yaml").mkdir(parents=True)

        with pytest.raises(ValueError, match="Could not resolve"):
            resolve_config_or_distro("dir-distro")

    def test_distro_qualified_config_directory_is_not_returned(self, distro_dirs: tuple[Path, Path]) -> None:
        distro_dir, _ = distro_dirs
        (distro_dir / "starter" / "dir-config.yaml").mkdir()

        with pytest.raises(ValueError, match="Could not resolve"):
            resolve_config_or_distro("starter::dir-config.yaml")

    def test_built_distro_named_config_directory_is_not_returned(self, distro_dirs: tuple[Path, Path]) -> None:
        _, distribs_base_dir = distro_dirs
        (distribs_base_dir / "ogx-dir-built" / "dir-built-config.yaml").mkdir(parents=True)

        with pytest.raises(ValueError, match="Could not resolve"):
            resolve_config_or_distro("dir-built")

    def test_built_distro_config_directory_is_not_returned(self, distro_dirs: tuple[Path, Path]) -> None:
        _, distribs_base_dir = distro_dirs
        (distribs_base_dir / "dir-built-two" / "config.yaml").mkdir(parents=True)

        with pytest.raises(ValueError, match="Could not resolve"):
            resolve_config_or_distro("dir-built-two")

    def test_empty_config_name_raises_value_error(self, distro_dirs: tuple[Path, Path]) -> None:
        with pytest.raises(ValueError):
            resolve_config_or_distro("")
