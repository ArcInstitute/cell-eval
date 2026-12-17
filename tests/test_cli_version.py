import importlib.metadata
import sys

import pytest

from cell_eval.__main__ import get_args


@pytest.mark.parametrize("subcommand", ["", "prep", "run", "baseline", "score"])
def test_version(subcommand, monkeypatch, capsys):
    command = ["cell-eval", subcommand] if subcommand else ["cell-eval"]
    monkeypatch.setattr(sys, "argv", [*command, "--version"])
    with pytest.raises(SystemExit) as exc:
        get_args()
    assert exc.value.code == 0
    captured = capsys.readouterr()
    version = importlib.metadata.version("cell-eval")
    assert captured.out.strip() == f"{' '.join(command)} {version}"
    assert captured.err == ""


def _hide_package_metadata(monkeypatch):
    """Make only cell-eval's metadata lookup fail, as in an uninstalled checkout."""
    real_version = importlib.metadata.version

    def fake_version(name: str) -> str:
        if name.replace("-", "_") == "cell_eval":
            raise importlib.metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", fake_version)


def test_version_falls_back_when_metadata_is_missing(monkeypatch, capsys):
    _hide_package_metadata(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["cell-eval", "--version"])
    with pytest.raises(SystemExit) as exc:
        get_args()
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == "cell-eval unknown"
    assert captured.err == ""


def test_subcommand_parses_without_package_metadata(monkeypatch, capsys):
    """A missing distribution must not break subcommands.

    The version is read while the parser is built, so an unguarded lookup
    takes down every subcommand, not only --version.
    """
    _hide_package_metadata(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["cell-eval", "run", "--help"])
    with pytest.raises(SystemExit) as exc:
        get_args()
    assert exc.value.code == 0
    assert "usage: cell-eval run" in capsys.readouterr().out
