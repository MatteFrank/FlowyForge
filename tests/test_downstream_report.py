"""Saved-aggregate reporting: no model, accelerator or event data required."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from flowyforge.analysis.classification_report import generate_downstream_report
from flowyforge.data_plugins.collide_v2.provenance import sha256_file

REPO = Path(__file__).resolve().parents[1]


def snapshot(path):
    return {str(p.relative_to(path)): sha256_file(p) for p in path.rglob("*") if p.is_file()}


@pytest.fixture
def saved_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    metrics = {"view": "L1T", "downstream": {"version": 1, "mode": "finetune"},
               "config": {"downstream": {"mode": "finetune"}, "data": {"view": "L1T"}},
               "label_map": {"background": 0, "signal": 1}, "best_epoch": 1, "best_validation_loss": .5,
               "history": [{"epoch": 1, "train_loss": .6, "validation": {"loss": .5}}],
               "validation": {"num_events": 4, "loss": .5, "accuracy": None, "binary": None},
               "test": {"num_events": 4, "loss": .4, "macro_f1": None}}
    (run / "metrics.json").write_text(json.dumps(metrics))
    (run / "history.json").write_text(json.dumps(metrics["history"]))
    (run / "checkpoint.pt").write_bytes(b"not loaded by reporting")
    return run, metrics


def test_aggregate_only_cli_preserves_unavailable_values_and_source(saved_run, tmp_path):
    run, metrics = saved_run
    before = snapshot(run)
    output = tmp_path / "report"
    command = [sys.executable, str(REPO / "scripts/report_downstream.py"),
               "--run-dir", str(run), "--output-dir", str(output)]
    completed = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    report = json.loads((output / "report.json").read_text())
    assert report["metrics"] == metrics
    assert report["mode"] == "finetune" and report["view"] == "L1T"
    assert report["availability"]["test"]["roc_auc"] is False
    assert report["availability"]["validation"]["accuracy"] is False
    assert ",0.5,,," in (output / "summary.csv").read_text()
    assert "data:image/png;base64," in (output / "downstream_report.html").read_text()
    assert snapshot(run) == before
    assert not (output / "plots/roc_test.png").exists()
    repeated = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    assert repeated.returncode == 1 and "overwrite" in repeated.stderr


def test_overwrite_ownership_determinism_and_unrelated_files(saved_run, tmp_path):
    run, _ = saved_run
    result = generate_downstream_report(run)
    output = Path(result["html"]).parent
    before = snapshot(output)
    (output / "notes.txt").write_text("keep me")
    generate_downstream_report(run, overwrite=True)
    assert {name: snapshot(output)[name] for name in before} == before
    assert (output / "notes.txt").read_text() == "keep me"
    (output / "summary.csv").write_text("user-edited")
    with pytest.raises(ValueError, match="modified"):
        generate_downstream_report(run, overwrite=True)
    other = tmp_path / "other"
    other.mkdir()
    (other / "checkpoint.pt").write_text("untouched")
    with pytest.raises(ValueError, match="reporter-owned"):
        generate_downstream_report(run, output_dir=other, overwrite=True)
    assert (other / "checkpoint.pt").read_text() == "untouched"


@pytest.mark.parametrize("destination", ["self", "inside", "ancestor", "symlink"])
def test_source_directory_protection(saved_run, tmp_path, destination):
    run, _ = saved_run
    paths = {"self": run, "inside": run / "plots", "ancestor": run.parent}
    if destination == "symlink":
        paths[destination] = tmp_path / "alias"
        paths[destination].symlink_to(run, target_is_directory=True)
    before = snapshot(run)
    with pytest.raises(ValueError, match="separate"):
        generate_downstream_report(run, output_dir=paths[destination], overwrite=True)
    assert snapshot(run) == before


@pytest.mark.parametrize("corruption", ["missing", "json", "mode", "history", "best", "nonfinite", "evaluation", "matrix"])
def test_missing_incompatible_or_malformed_artifacts(saved_run, tmp_path, corruption):
    run, metrics = saved_run
    path = run / "metrics.json"
    if corruption == "missing":
        path.unlink()
    elif corruption == "json":
        path.write_text("{")
    else:
        if corruption == "mode":
            metrics["downstream"]["mode"] = "scratch"
        elif corruption == "history":
            metrics["history"][0]["train_loss"] = .7
        elif corruption == "best":
            metrics["best_epoch"] = 2
        elif corruption == "nonfinite":
            metrics["test"]["loss"] = float("nan")
        elif corruption == "evaluation":
            del metrics["test"]
        else:
            metrics["test"].update(confusion_matrix=[[2, 0], [0, 2]], accuracy=.1)
        path.write_text(json.dumps(metrics))
    with pytest.raises((ValueError, FileNotFoundError), match="artifacts|metrics.json"):
        generate_downstream_report(run, output_dir=tmp_path / "report")
    assert not (tmp_path / "report").exists()


def test_embedded_history_fallback_and_null_not_recomputed(saved_run):
    run, metrics = saved_run
    (run / "history.json").unlink()  # evaluate_run outputs embed history in metrics.json.
    metrics["validation"]["confusion_matrix"] = [[2, 0], [0, 2]]
    (run / "metrics.json").write_text(json.dumps(metrics))
    result = generate_downstream_report(run)
    assert result["metrics"]["validation"]["accuracy"] is None
    summary = Path(result["html"]).parent / "summary.csv"
    assert ",0.5,,," in summary.read_text()


def test_overwrite_rejects_symlink_and_unowned_collision(saved_run, tmp_path):
    run, _ = saved_run
    result = generate_downstream_report(run)
    output = Path(result["html"]).parent
    marker = json.loads((output / "report.json").read_text())
    del marker["artifacts"]["summary.csv"]
    (output / "report.json").write_text(json.dumps(marker))
    before = snapshot(output)
    with pytest.raises(FileExistsError, match="unowned"):
        generate_downstream_report(run, overwrite=True)
    assert snapshot(output) == before
    external = tmp_path / "external.csv"
    external.write_text("protected")
    (output / "summary.csv").unlink()
    (output / "summary.csv").symlink_to(external)
    with pytest.raises(ValueError, match="symlink"):
        generate_downstream_report(run, overwrite=True)
    assert external.read_text() == "protected"


def test_insufficient_background_operating_point_is_unavailable(saved_run):
    from flowyforge.analysis.classification_report import compute_binary_metrics

    run, metrics = saved_run
    binary = compute_binary_metrics([.1, .4, .4, .9], [0, 0, 1, 1], signal_label=1)
    binary.update(signal_process="signal", background_process="background")
    metrics["test"]["binary"] = binary
    (run / "metrics.json").write_text(json.dumps(metrics))
    report = generate_downstream_report(run)
    assert report["metrics"]["test"]["binary"] == binary
    assert report["availability"]["test"]["roc_auc"] is True
    assert report["availability"]["test"]["signal_efficiency"] is False
    assert binary["operating_point"]["signal_efficiency"] is None
    assert (Path(report["html"]).parent / "plots/roc_test.pdf").is_file()
