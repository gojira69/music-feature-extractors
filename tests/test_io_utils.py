"""Unit tests for atomic JSON I/O utilities."""

from pathlib import Path

from music_extractors.utils.io import atomic_write_json, load_json


def test_atomic_write_and_load_json(tmp_path: Path):
    target = tmp_path / "nested" / "state.json"
    payload = {"records": {"1": {"status": "ok"}}}
    atomic_write_json(target, payload)
    assert load_json(target) == payload
    assert load_json(tmp_path / "missing.json", default={}) == {}
