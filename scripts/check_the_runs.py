#!/usr/bin/env python3
r"""Inspect an existing FlowyForge pretraining or classification/downstream run.

USAGE (from the FlowyForge repository root, or with absolute paths):

    python check_the_runs.py outputs/perceiver/pretraining_up_fullreco
    python check_the_runs.py outputs/terabit/pretrain_1m/fullreco
    python check_the_runs.py outputs/terabit/scratch/fullreco
    python check_the_runs.py outputs/terabit/finetune/l1t --show-classes

    # Verify an expected 100k-event sample (60k train, 20k val, 20k test):
    python check_the_runs.py outputs/terabit/pretrain_1m/fullreco \
        --expect-total-events 100000 --expect-train-events 60000

    # Include a read-only check of the saved partition metadata:
    python check_the_runs.py outputs/terabit/pretrain_1m/fullreco \
        --verify-partitions

    # Machine-readable output, without writing into the training directory:
    python check_the_runs.py outputs/terabit/pretrain_1m/fullreco \
        --json-out run_check.json

REQUIREMENTS:
    Python >= 3.9 and PyYAML (normally installed in the FlowyForge venv).
    No torch, CUDA, PyArrow, filesystem hashing, or training data is needed.

WHAT IT CHECKS:
    - Reads the run's resolved_config.yaml (not the CURRENT repository config).
    - Identifies masked pretraining vs scratch/linear_probe/finetune/legacy.
    - Reports data sources, split counts, per-epoch train/validation counts,
      selected epoch, losses, and available checkpoints.
    - Accounts for downstream.max_train_events (per class, train only).
    - Separately reports the number of validation events used by the
      pretraining diagnostic plots (reporting.max_events).
    - Checks consistency of counts/IDs metadata and partition fingerprints
      when available; DOES NOT perform byte-level checkpoint/dataset validation.

EXIT CODES:
    0 = no errors (warnings are possible)
    1 = inconsistent run or a failed --expect-* assertion
    2 = invalid arguments, inaccessible directory, or unreadable essential files

Read-only: does not modify an experiment or regenerate plots/checkpoints.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as exc:
    raise SystemExit("PyYAML is required: install it in your FlowyForge environment") from exc


def as_mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> list:
    return value if isinstance(value, list) else []


def number(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if math.isfinite(value):
            return f"{value:.6g}"
        return str(value)
    return str(value)


def read_json(path: Path, issues: list, required: bool = False) -> Any:
    if not path.is_file():
        if required:
            issues.append(("error", f"File mancante: {path.name}"))
        return None
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        issues.append(("error", f"Impossibile leggere {path.name}: {exc}"))
        return None


def read_yaml(path: Path, issues: list) -> Any:
    if not path.is_file():
        issues.append(("error", "Manca resolved_config.yaml: non posso conoscere il protocollo effettivo"))
        return None
    try:
        with path.open(encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        if not isinstance(data, dict):
            raise ValueError("Il YAML deve contenere una mappa")
        return data
    except (OSError, UnicodeDecodeError, yaml.YAMLError, ValueError) as exc:
        issues.append(("error", f"Impossibile leggere resolved_config.yaml: {exc}"))
        return None


def add_check(issues: list, condition: bool, message: str) -> None:
    if not condition:
        issues.append(("error", message))


def split_dict(value: Any) -> dict:
    return {k: v for k, v in as_mapping(value).items() if k in ("train", "validation", "test")}


def detect_kind(config: dict, metrics: dict, history: list) -> str:
    if metrics.get("kind") == "masked_pretraining" or "pretraining" in config:
        return "pretraining"
    if "downstream" in config or "downstream" in metrics:
        return "downstream"
    if "evaluation" in config or history:
        return "classification_legacy"
    return "unknown"


def inspect_run(run: Path, *, expect_total: int | None, expect_train: int | None,
                verify_partitions: bool, show_classes: bool) -> dict:
    issues: list[tuple[str, str]] = []
    config = as_mapping(read_yaml(run / "resolved_config.yaml", issues))
    metrics = as_mapping(read_json(run / "metrics.json", issues))
    history_data = read_json(run / "history.json", issues)
    history = as_list(history_data)
    preflight = as_mapping(read_json(run / "preflight.json", issues))
    manifest = as_mapping(read_json(run / "dataset_manifest.json", issues))

    kind = detect_kind(config, metrics, history)
    if kind == "unknown":
        issues.append(("warning", "Tipo di run non identificato: directory incompleta o non standard"))
    elif not metrics:
        issues.append(("warning", "metrics.json assente: run solo inspect, ancora in corso, o finale interrotto"))
    if history_data is None and (run / "checkpoint.pt").exists():
        issues.append(("warning", "Checkpoint presente ma history.json assente: possibile run parziale"))

    configured = as_mapping(config.get("training"))
    cfg_data = as_mapping(config.get("data"))
    source = as_mapping(config.get("source"))
    downstream_config = as_mapping(config.get("downstream"))
    downstream_metrics = as_mapping(metrics.get("downstream"))
    report_config = as_mapping(config.get("reporting"))

    # Counts in saved artifacts are authoritative; never assume that the
    # current YAML or a 50k preparation was used for this particular run.
    splits = split_dict(preflight.get("split_counts")) or split_dict(manifest.get("split_counts"))
    manifest_splits = split_dict(manifest.get("split_counts"))
    if splits and manifest_splits:
        for split in ("train", "validation", "test"):
            if split in splits and split in manifest_splits:
                add_check(issues, splits[split] == manifest_splits[split],
                          f"Conteggio {split} diverso tra preflight e dataset_manifest")
    total = sum(v for v in splits.values() if type(v) is int) if splits else None
    expected_train = splits.get("train")
    expected_validation = splits.get("validation")
    expected_test = splits.get("test")

    training_subset = as_mapping(metrics.get("downstream_training")) or as_mapping(preflight.get("downstream_training"))
    selected_per_class = as_mapping(training_subset.get("counts_per_class"))
    if kind == "downstream" and selected_per_class:
        expected_train = sum(v for v in selected_per_class.values() if type(v) is int)
    elif kind == "downstream" and downstream_config.get("max_train_events") is not None:
        # If run is missing its selection metadata, do NOT incorrectly assume
        # that it used the full manifest train split.
        expected_train = None
        issues.append(("warning", "Manca downstream_training: impossibile confermare il sottoinsieme train"))

    observed_train = observed_validation = None
    best = metrics.get("best_epoch")
    loss_train = loss_val = baseline = None
    epochs = len(history)
    if history:
        seen_train, seen_val = set(), set()
        for i, record in enumerate(history, start=1):
            if not isinstance(record, dict):
                issues.append(("error", f"history[{i}] non e' un oggetto"))
                continue
            if record.get("epoch", i) != i:
                issues.append(("warning", f"history[{i}].epoch non corrisponde alla posizione"))
            if kind == "pretraining":
                observed = as_mapping(record.get("train")).get("num_events")
                validation = as_mapping(record.get("validation")).get("num_events")
            else:
                observed = record.get("train_num_events")
                validation = as_mapping(record.get("validation")).get("num_events")
            if type(observed) is int:
                seen_train.add(observed)
            if type(validation) is int:
                seen_val.add(validation)
        if len(seen_train) > 1:
            issues.append(("warning", f"Eventi train/epoca non costanti: {sorted(seen_train)}"))
        if len(seen_val) > 1:
            issues.append(("warning", f"Eventi validation/epoca non costanti: {sorted(seen_val)}"))
        if len(seen_train) == 1:
            observed_train = next(iter(seen_train))
        if len(seen_val) == 1:
            observed_validation = next(iter(seen_val))
        selected = history[-1]
        if type(best) is int and 1 <= best <= epochs:
            selected = history[best - 1]
        if kind == "pretraining":
            loss_train = as_mapping(selected.get("train")).get("loss")
            validation = as_mapping(selected.get("validation"))
            loss_val = validation.get("loss")
            baseline = as_mapping(validation.get("training_constant")).get("loss")
        else:
            loss_train = selected.get("train_loss")
            loss_val = as_mapping(selected.get("validation")).get("loss")
    if observed_train is not None and expected_train is not None:
        add_check(issues, observed_train == expected_train,
                  f"Train/epoca={observed_train}, ma il manifest/sottoinsieme indica {expected_train}")
    if observed_validation is not None and expected_validation is not None:
        add_check(issues, observed_validation == expected_validation,
                  f"Validation/epoca={observed_validation}, ma il manifest indica {expected_validation}")
    if metrics.get("history") is not None and history_data is not None:
        add_check(issues, metrics["history"] == history, "metrics.history e history.json differiscono")
    if metrics and not history:
        issues.append(("warning", "Metriche finali presenti, ma cronologia di training vuota/assente"))
    if metrics and history and (not isinstance(best, int) or not 1 <= best <= len(history)):
        issues.append(("error", f"best_epoch fuori intervallo: {best!r}"))
    if kind == "pretraining" and metrics.get("test_used") is not False and metrics:
        issues.append(("warning", "Pretraining: campo test_used non confermato come False"))

    # Cross-check metadata, not content hashes. The partition manifest can be
    # enormous (event IDs, split assignment, provenance); load only on request.
    fingerprints = {"config_partition": config.get("partition_manifest"),
                    "preflight_sha256": preflight.get("partition_sha256"),
                    "manifest_sha256": manifest.get("partition_sha256"),
                    "metrics_sha256": metrics.get("partition_sha256")}
    digests = {v for k, v in fingerprints.items() if k.endswith("sha256") and v is not None}
    if len(digests) > 1:
        issues.append(("error", "Fingerprint partizioni divergente fra artefatti salvati"))
    partition_details = {}
    if verify_partitions:
        saved_partitions = as_mapping(read_json(run / "partitions.json", issues, required=True))
        psplits = split_dict(saved_partitions.get("split_counts"))
        partition_details = {"sha256": saved_partitions.get("sha256"),
                             "split_counts": psplits,
                             "version": saved_partitions.get("version")}
        if psplits and splits:
            add_check(issues, psplits == splits, "split_counts partizioni diverso da preflight/manifest")
        if digests and saved_partitions.get("sha256") is not None:
            add_check(issues, saved_partitions["sha256"] in digests,
                      "Fingerprint di partitions.json diverso da quello registrato nel run")
        if not saved_partitions:
            issues.append(("warning", "Verifica partizioni non eseguita: file non disponibile"))

    classes = {}
    if show_classes:
        for process in as_list(manifest.get("processes")):
            if isinstance(process, dict) and process.get("name"):
                classes[process["name"]] = {
                    "split_counts": split_dict(process.get("split_counts")),
                    "rows_source": process.get("num_rows"),
                    "rows_selected": process.get("selected_rows"),
                    "files": len(as_list(process.get("files"))),
                }

    # Report is independent from training; validate ONLY the report metadata.
    report = as_mapping(read_json(run / "pretraining_report" / "report.json", issues)) if kind == "pretraining" else {}
    report_options = as_mapping(report.get("options"))
    inference = as_mapping(report.get("inference"))
    report_used = as_mapping(inference.get("counts")).get("events")
    if kind == "pretraining":
        if not report:
            issues.append(("warning", "Nessun pretraining_report/report.json nella posizione standard"))
        if report_options.get("max_events") and report_used is not None:
            add_check(issues, 0 <= report_used <= report_options["max_events"],
                      "Report: eventi diagnosticati maggiori di reporting.max_events")
        if inference.get("status") not in (None, "ok"):
            issues.append(("warning", f"Diagnostica pretraining: {inference.get('status')}: {inference.get('reason', '')}"))
        if report and report.get("partition_sha256") and digests:
            add_check(issues, report["partition_sha256"] in digests,
                      "Report e run riferiti a fingerprint delle partizioni differenti")

    if kind != "pretraining":
        val_eval = as_mapping(metrics.get("validation"))
        test_eval = as_mapping(metrics.get("test"))
        for split, result, expected in (("validation", val_eval, expected_validation),
                                        ("test", test_eval, expected_test)):
            if result and expected is not None:
                observed = result.get("num_events")
                if isinstance(observed, int):
                    add_check(issues, observed == expected,
                              f"Final {split}: {observed} eventi anziche' {expected}")
        if kind == "downstream" and downstream_config.get("mode") == "linear_probe":
            freezing = downstream_metrics.get("freezing")
            if freezing and freezing != "encoder_frozen_eval":
                issues.append(("error", "linear_probe senza encoder_frozen_eval registrato"))

    if expect_total is not None:
        if total is None:
            issues.append(("error", "--expect-total-events non verificabile: mancano split_counts"))
        else:
            add_check(issues, total == expect_total,
                      f"Dataset totale={total}, attesi={expect_total}")
    if expect_train is not None:
        if observed_train is None:
            issues.append(("error", "--expect-train-events non verificabile: history priva di num_events"))
        else:
            add_check(issues, observed_train == expect_train,
                      f"Train effettivo per epoca={observed_train}, attesi={expect_train}")

    files = {
        "encoder.pt": (run / "encoder.pt").is_file(),
        "checkpoint.pt": (run / "checkpoint.pt").is_file(),
        "last_checkpoint.pt": (run / "last_checkpoint.pt").is_file(),
        "report.html": (run / "report.html").is_file(),
        "pretraining_report/pretraining_report.html": (run / "pretraining_report" / "pretraining_report.html").is_file(),
    }
    if history and kind == "pretraining" and not files["encoder.pt"]:
        issues.append(("warning", "Pretraining addestrato ma encoder.pt non trovato"))
    if history and kind in ("downstream", "classification_legacy") and not files["last_checkpoint.pt"]:
        issues.append(("warning", "last_checkpoint.pt assente: resume potrebbe non essere possibile"))

    summary = {
        "directory": str(run),
        "kind": kind,
        "view": cfg_data.get("view") or metrics.get("view") or preflight.get("view"),
        "downstream_mode": downstream_config.get("mode") if kind == "downstream" else None,
        "data": {
            "input_mode": config.get("mode"),
            "sources": source,
            "partition_manifest_path": config.get("partition_manifest"),
            "split_counts_full_dataset": splits,
            "total_events_full_dataset": total,
            "per_class": classes,
            "partition_fingerprints": fingerprints,
            "saved_partitions": partition_details,
        },
        "model": config.get("model"),
        "training": {
            "settings": configured,
            "seed": config.get("seed"),
            "epochs_completed": epochs,
            "epochs_requested": configured.get("epochs"),
            "best_epoch": best,
            "train_events_per_epoch_expected": expected_train,
            "train_events_per_epoch_observed": observed_train,
            "validation_events_per_epoch_expected": expected_validation,
            "validation_events_per_epoch_observed": observed_validation,
            "selected_epoch_train_loss": loss_train,
            "selected_epoch_validation_loss": loss_val,
            "selected_epoch_constant_huber": baseline,
            "downstream_training": training_subset,
            "downstream_parameters": as_mapping(downstream_metrics.get("parameters")),
        },
        "reporting": {
            "settings": report_config,
            "report_options_used": report_options,
            "status": inference.get("status"),
            "validation_events_diagnostic": report_used,
            "directory": str(run / "pretraining_report") if kind == "pretraining" else None,
        },
        "files": files,
        "issues": [{"severity": level, "message": msg} for level, msg in issues],
        "status": "ERROR" if any(level == "error" for level, _ in issues) else
                  ("WARNING" if issues else "OK"),
    }
    return summary


def print_summary(info: dict, show_classes: bool) -> None:
    d, t, r = info["data"], info["training"], info["reporting"]
    print(f"\nRUN: {info['directory']}")
    print(f"TIPO: {info['kind']}" + (f" / {info['downstream_mode']}" if info["downstream_mode"] else ""))
    print(f"VISTA: {info['view'] or 'n/a'}")
    print(f"MODELLO: {info['model'] or 'n/a'}")
    print(f"SORGENTE: {d['sources']}")
    print(f"PARTITION MANIFEST: {d['partition_manifest_path'] or 'n/a'}")
    print(f"FINGERPRINT PARTITIONS: {d['partition_fingerprints']['metrics_sha256'] or d['partition_fingerprints']['preflight_sha256'] or 'n/a'}")
    print("\nDATI (dataset completo)")
    for key in ("train", "validation", "test"):
        print(f"  {key:>10}: {number(d['split_counts_full_dataset'].get(key))}")
    print(f"  {'totale':>10}: {number(d['total_events_full_dataset'])}")
    if show_classes and d["per_class"]:
        print("  CLASSI:")
        for name, stats in sorted(d["per_class"].items()):
            print(f"    {name}: split={stats['split_counts']}, file={stats['files']}")
    print("\nTRAINING")
    print(f"  epoche: {number(t['epochs_completed'])} / {number(t['epochs_requested'])}; best: {number(t['best_epoch'])}")
    print(f"  train per epoca: {number(t['train_events_per_epoch_observed'])} (attesi: {number(t['train_events_per_epoch_expected'])})")
    print(f"  validation per epoca: {number(t['validation_events_per_epoch_observed'])} (attesi: {number(t['validation_events_per_epoch_expected'])})")
    print(f"  loss train/validation epoca selezionata: {number(t['selected_epoch_train_loss'])} / {number(t['selected_epoch_validation_loss'])}")
    if t['selected_epoch_constant_huber'] is not None:
        print(f"  Huber baseline costante (validation): {number(t['selected_epoch_constant_huber'])}")
    print(f"  batch_size={t['settings'].get('batch_size')}  lr={t['settings'].get('learning_rate')}  "
          f"device={t['settings'].get('device')}  workers={t['settings'].get('num_workers')}")
    if info["kind"] == "downstream":
        limit = as_mapping(t["downstream_training"]).get("requested_per_class")
        print(f"  limite train downstream per classe: {number(limit)} (n/a = nessun limite)")
        if t["downstream_parameters"]:
            print(f"  parametri: {t['downstream_parameters']}")
    if info["kind"] == "pretraining":
        print("\nREPORTING (NON e' il training)")
        print(f"  YAML max_events: {number(r['settings'].get('max_events'))}")
        print(f"  report max_events effettivo: {number(r['report_options_used'].get('max_events'))}")
        print(f"  eventi validation diagnostica: {number(r['validation_events_diagnostic'])}")
        print(f"  stato inferenza report: {r['status'] or 'non disponibile'}")
    print("\nCHECKPOINT / REPORT")
    for name, available in info["files"].items():
        if available:
            print(f"  presente: {name}")
    print(f"\nESITO: {info['status']}")
    for issue in info["issues"]:
        print(f"  [{issue['severity'].upper()}] {issue['message']}")
    print("Nota: validazione di metadati; non rilegge Parquet o tensori .pt e non prova l'accuratezza del modello.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Directory che contiene resolved_config.yaml")
    parser.add_argument("--expect-total-events", type=int, metavar="N",
                        help="Fallisci se il totale train+validation+test non e' N")
    parser.add_argument("--expect-train-events", type=int, metavar="N",
                        help="Fallisci se il train realmente letto per epoca non e' N")
    parser.add_argument("--verify-partitions", action="store_true",
                        help="Leggi anche partitions.json (puo' essere molto grande)")
    parser.add_argument("--show-classes", action="store_true",
                        help="Mostra conteggi per ogni processo fisico")
    parser.add_argument("--json", action="store_true", help="Stampa soltanto JSON")
    parser.add_argument("--json-out", type=Path,
                        help="Salva un riepilogo JSON nel percorso scelto, senza alterare la run")
    args = parser.parse_args(argv)
    if any(v is not None and v < 0 for v in (args.expect_total_events, args.expect_train_events)):
        parser.error("--expect-* deve essere >= 0")
    run = args.run_dir.expanduser().resolve()
    if not run.is_dir():
        print(f"ERRORE: directory inesistente: {run}", file=sys.stderr)
        return 2
    info = inspect_run(run, expect_total=args.expect_total_events,
                       expect_train=args.expect_train_events,
                       verify_partitions=args.verify_partitions,
                       show_classes=args.show_classes)
    config_issue = any(x["severity"] == "error" and "resolved_config.yaml" in x["message"]
                       for x in info["issues"])
    if config_issue:
        info["status"] = "ERROR"
    if args.json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
    else:
        print_summary(info, args.show_classes)
    if args.json_out:
        path = args.json_out.expanduser().resolve()
        if path.is_relative_to(run):
            print("ERRORE: --json-out deve essere FUORI dalla directory del run", file=sys.stderr)
            return 2
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            if not args.json:
                print(f"Riepilogo JSON: {path}")
        except OSError as exc:
            print(f"ERRORE: impossibile scrivere JSON: {exc}", file=sys.stderr)
            return 2
    if config_issue:
        return 2
    return 1 if info["status"] == "ERROR" else 0


if __name__ == "__main__":
    sys.exit(main())
