"""Smoke tests for CLI parser and package imports."""

from music_extractors import __version__
from music_extractors.cli import main


def test_version_and_cli_help():
    assert __version__ == "0.1.0"
    try:
        main(["--help"])
        raise AssertionError("Expected SystemExit")
    except SystemExit as exc:
        assert exc.code == 0
