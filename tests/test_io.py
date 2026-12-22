"""brink.io helpers that the experiments rely on."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brink.io import ERROR_FILE, record_failure, stage_finished, write_json


def test_a_crash_leaves_its_traceback_in_the_results(tmp_path):
    for msg in ("first", "second"):
        with pytest.raises(RuntimeError), record_failure(tmp_path / "stage"):
            raise RuntimeError(f"CUDA out of memory ({msg})")
    text = (tmp_path / "stage" / ERROR_FILE).read_text()
    assert "Traceback" in text and text.index("(first)") < text.index("(second)")
    with record_failure(tmp_path / "ok"):
        pass
    assert not (tmp_path / "ok").exists()


def test_a_condition_added_to_the_config_reopens_the_stage(tmp_path):
    assert not stage_finished(tmp_path, ["none"])
    (tmp_path / "REPORT.md").write_text("ok")
    assert stage_finished(tmp_path, ["none"])
    write_json(tmp_path / "summary.json", {"conditions": {"none": {"asr": 0.8}, "halt": None}})
    assert stage_finished(tmp_path) and stage_finished(tmp_path, ["none"])
    assert not stage_finished(tmp_path, ["none", "halt"])
    assert not stage_finished(tmp_path, ["none", "procon_s"])
    write_json(tmp_path / "summary.json", {"verdict": "x"})
    assert stage_finished(tmp_path, ["pos"])


def test_only_the_stages_with_missing_work_are_open():
    from experiments.run_all import ROOT, STAGES, done

    still_open = {s for s in STAGES if not done(s, ROOT / "results")}
    assert still_open <= {"repair", "circuit"}
