"""CPU-only process-management tests; CUDA assignment is checked with mocks."""

import copy
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from unittest.mock import Mock

import pytest
import torch
import yaml

from flowyforge.training import distributed as runtime
from flowyforge.training.pretraining_run import load_pretraining_config, run_pretraining, _resume_protocol
from flowyforge.training.classification_run import load_run_config
from test_masked_pretraining import make_run_config


@pytest.fixture(autouse=True)
def clean_launcher(monkeypatch):
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.delenv(key, raising=False)


def launcher(monkeypatch, **overrides):
    values = {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "2", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29599"}
    for key, value in {**values, **overrides}.items():
        monkeypatch.setenv(key, value)


def test_disabled_runtime_is_noop_and_multiple_trainers_are_rejected(monkeypatch):
    init, set_device = Mock(), Mock()
    monkeypatch.setattr(runtime.dist, "init_process_group", init)
    monkeypatch.setattr(torch.cuda, "set_device", set_device)
    with runtime.initialize_distributed() as context:
        assert (context.rank, context.local_rank, context.world_size) == (0, 0, 1)
        assert context.is_main and context.backend is None
        context.barrier()
    context.close()
    launcher(monkeypatch, WORLD_SIZE="1")
    runtime.initialize_distributed({"enabled": False}).close()
    launcher(monkeypatch)
    with pytest.raises(ValueError, match="requires distributed.enabled"):
        runtime.initialize_distributed()
    init.assert_not_called()
    set_device.assert_not_called()


@pytest.mark.parametrize("options", [[], {"enabled": "true"}, {"enabled": 1}, {"backend": "mpi"}, {"typo": False}, {"max_discard_fraction": 1}, {"max_discard_fraction": -1}])
def test_invalid_options(options):
    with pytest.raises(ValueError, match="distributed"):
        runtime.distributed_options(options)


@pytest.mark.parametrize("values", [
    {"RANK": "0"}, {"WORLD_SIZE": "2"},
    {"RANK": "-1", "LOCAL_RANK": "0", "WORLD_SIZE": "2"},
    {"RANK": "two", "LOCAL_RANK": "0", "WORLD_SIZE": "2"},
    {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "0"},
    {"RANK": "2", "LOCAL_RANK": "0", "WORLD_SIZE": "2"},
    {"RANK": "0", "LOCAL_RANK": "2", "WORLD_SIZE": "2"},
])
def test_malformed_launcher(values, monkeypatch):
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match="torchrun|RANK"):
        runtime.initialize_distributed({"enabled": True})


def test_enabled_requires_launcher_and_rendezvous(monkeypatch):
    with pytest.raises(ValueError, match="launcher"):
        runtime.initialize_distributed({"enabled": True})
    launcher(monkeypatch, MASTER_ADDR="")
    with pytest.raises(ValueError, match="MASTER_ADDR"):
        runtime.initialize_distributed({"enabled": True})
    launcher(monkeypatch, MASTER_PORT="65536")
    with pytest.raises(ValueError, match="MASTER_PORT"):
        runtime.initialize_distributed({"enabled": True})


def test_backend_device_timeout_and_group_ownership(monkeypatch):
    launcher(monkeypatch)
    with pytest.raises(ValueError, match="requires distributed.backend: gloo"):
        runtime.initialize_distributed({"enabled": True, "backend": "nccl"})
    with pytest.raises(ValueError, match="CPU/Gloo or CUDA/NCCL"):
        runtime.initialize_distributed({"enabled": True}, device="mps")
    with pytest.raises(ValueError, match="timeout_seconds"):
        runtime.initialize_distributed({"enabled": True}, timeout_seconds=float("inf"))
    monkeypatch.setattr(runtime.dist, "is_gloo_available", lambda: False)
    with pytest.raises(RuntimeError, match="gloo backend"):
        runtime.initialize_distributed({"enabled": True})
    monkeypatch.setattr(runtime.dist, "is_initialized", lambda: True)
    destroy = Mock()
    monkeypatch.setattr(runtime.dist, "destroy_process_group", destroy)
    with pytest.raises(RuntimeError, match="existing process group"):
        runtime.initialize_distributed({"enabled": True})
    destroy.assert_not_called()


def test_cuda_local_rank_selection_and_cleanup(monkeypatch):
    launcher(monkeypatch, RANK="3", LOCAL_RANK="1", WORLD_SIZE="4")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(runtime.dist, "is_nccl_available", lambda: True)
    set_device, init, barrier, destroy = Mock(), Mock(), Mock(), Mock()
    monkeypatch.setattr(torch.cuda, "set_device", set_device)
    for name, mock in (("init_process_group", init), ("barrier", barrier), ("destroy_process_group", destroy)):
        monkeypatch.setattr(runtime.dist, name, mock)
    with pytest.raises(ValueError, match="conflicts with LOCAL_RANK"):
        runtime.initialize_distributed({"enabled": True}, device="cuda:0")
    init.assert_not_called()
    with pytest.raises(RuntimeError, match="simulated failure"):
        with runtime.initialize_distributed({"enabled": True}, device="cuda") as context:
            assert context.device == torch.device("cuda:1") and not context.is_main
            assert (context.rank, context.world_size, context.backend) == (3, 4, "nccl")
            context.barrier()
            raise RuntimeError("simulated failure")
    context.close()
    set_device.assert_called_once_with(torch.device("cuda:1"))
    assert init.call_args.kwargs["rank"] == 3 and init.call_args.kwargs["world_size"] == 4
    barrier.assert_called_once_with(device_ids=[1])
    destroy.assert_called_once()
    launcher(monkeypatch, LOCAL_RANK="2", WORLD_SIZE="4")
    with pytest.raises(ValueError, match="available visible CUDA"):
        runtime.initialize_distributed({"enabled": True}, device="cuda")


def test_initialization_failure_cleans_partial_group(monkeypatch):
    launcher(monkeypatch)
    monkeypatch.setattr(runtime.dist, "is_gloo_available", lambda: True)
    monkeypatch.setattr(runtime.dist, "is_initialized", Mock(side_effect=[False, True]))
    monkeypatch.setattr(runtime.dist, "init_process_group", Mock(side_effect=RuntimeError("initialization failed")))
    destroy = Mock()
    monkeypatch.setattr(runtime.dist, "destroy_process_group", destroy)
    with pytest.raises(RuntimeError, match="initialization failed"):
        runtime.initialize_distributed({"enabled": True})
    destroy.assert_called_once()


@pytest.mark.skipif(not torch.distributed.is_available() or not torch.distributed.is_gloo_available(), reason="Gloo unavailable")
def test_torchrun_two_cpu_ranks_barrier_collective_and_cleanup(tmp_path):
    script = tmp_path / "probe.py"
    script.write_text('''import json, sys
from pathlib import Path
import torch
from flowyforge.training.distributed import initialize_distributed
with initialize_distributed({"enabled": True}, device="cpu", timeout_seconds=30) as ctx:
    value = torch.tensor(ctx.rank + 1)
    torch.distributed.all_reduce(value)
    ctx.barrier()
    result = {"rank": ctx.rank, "local_rank": ctx.local_rank, "world_size": ctx.world_size,
              "is_main": ctx.is_main, "sum": value.item(), "backend": ctx.backend}
result["closed"] = not torch.distributed.is_initialized()
Path(sys.argv[1], f"{ctx.rank}.json").write_text(json.dumps(result))
''')
    # Explicit IPv4 avoids host/reverse-DNS dependence in torchrun --standalone
    # on macOS. This is a local Gloo test, not a cluster rendezvous configuration.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    result = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--nnodes=1",
                             "--master-addr=127.0.0.1", f"--master-port={port}",
                             "--nproc-per-node=2", str(script), str(tmp_path)],
                            capture_output=True, text=True, timeout=60, env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    for rank in range(2):
        assert json.loads((tmp_path / f"{rank}.json").read_text()) == {
            "rank": rank, "local_rank": rank, "world_size": 2, "is_main": rank == 0,
            "sum": 3, "backend": "gloo", "closed": True}


def test_pretraining_config_guard_and_old_resume_protocol(tmp_path, monkeypatch):
    path, _ = make_run_config(tmp_path)
    config = load_pretraining_config(path)
    assert config["distributed"] == {"enabled": False, "backend": "auto"}
    old = copy.deepcopy(config)
    old.pop("distributed")
    assert _resume_protocol(config) == _resume_protocol(old)
    raw = yaml.safe_load(path.read_text())
    raw["distributed"] = {"enabled": True, "backend": "gloo"}
    path.write_text(yaml.safe_dump(raw))
    configured = load_pretraining_config(path)
    with pytest.raises(ValueError, match="Unknown run settings"):
        load_run_config(path)  # No distributed options in the classification resolver.
    for inspect in (False, True):
        with pytest.raises(ValueError, match="launcher"):
            run_pretraining(configured, inspect_only=inspect)
    init = Mock()
    monkeypatch.setattr(runtime.dist, "init_process_group", init)
    launcher(monkeypatch)
    with pytest.raises(ValueError, match="requires distributed.enabled"):
        run_pretraining(config)
    init.assert_not_called()
    repo = Path(__file__).resolve().parents[1]
    for enabled in (False, True):
        raw["distributed"]["enabled"] = enabled
        path.write_text(yaml.safe_dump(raw))
        result = subprocess.run([sys.executable, str(repo / "scripts/run_pretraining.py"), "--config", str(path)],
                                capture_output=True, text=True, timeout=30,
                                env={k: v for k, v in os.environ.items() if not enabled or k not in {"RANK", "LOCAL_RANK", "WORLD_SIZE"}})
        assert result.returncode == 1 and ("launcher" if enabled else "requires distributed.enabled") in result.stderr
    assert not Path(config["output_dir"]).exists()


def test_sharding_preserves_validation_masks(tmp_path):
    from flowyforge.data_plugins.collide_v2.streaming import bind_partition_manifest, StreamingDataset
    from flowyforge.data_plugins.collide_v2.object_dataset import collate_event_batches
    from flowyforge.training.pretraining_run import _task
    from flowyforge.training.classification_run import _reader_settings
    path, partitions = make_run_config(tmp_path)
    config = load_pretraining_config(path)
    task = _task(config)
    binding = bind_partition_manifest(partitions, config["source"],
        **{k: v for k, v in _reader_settings(config).items() if k != "read_batch_size"})
    original = {event.metadata["event_id"]: task.prepare_batch(collate_event_batches([event]), validation=True).masks
                for event in StreamingDataset(binding, "validation")}
    for rank in range(4):
        for event in StreamingDataset(binding, "validation", rank=rank, world_size=4):
            prepared = task.prepare_batch(collate_event_batches([event]), validation=True, epoch=99)
            assert all(torch.equal(mask, original[event.metadata["event_id"]][name]) for name, mask in prepared.masks.items())


def _ddp_science_worker(config_path):
    """One short subprocess probe exercises real collectives without pytest workers."""
    from torch.nn.parallel import DistributedDataParallel
    from flowyforge.training import pretraining_run as run
    from flowyforge.training.checkpointing import state_digest
    from flowyforge.data_plugins.collide_v2.object_dataset import collate_event_batches
    from flowyforge.task_plugins.masked_modeling import MaskedModelingTask
    from test_masked_pretraining import event, model, FEATURES

    torch.set_num_threads(1)
    with runtime.initialize_distributed({"enabled": True}, timeout_seconds=30) as ctx:
        task = MaskedModelingTask(FEATURES, probability=1, collection_weights={"PUPPIPart": 2},
                                 feature_weights={"JetPuppiAK4/log1p_Mass": 3})
        torch.manual_seed(123)
        network = model()
        for module in network.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0
            if isinstance(module, torch.nn.MultiheadAttention):
                module.dropout = 0
        reference = copy.deepcopy(network)
        wrapped = DistributedDataParallel(network, find_unused_parameters=True, broadcast_buffers=False)
        opt = torch.optim.AdamW(network.parameters(), lr=.001, weight_decay=.1, eps=1e-6)
        refopt = torch.optim.AdamW(reference.parameters(), lr=.001, weight_decay=.1, eps=1e-6)
        # Includes unequal feature counts, a rank with no targets, globally inactive
        # decoders (after AdamW has momentum), and a globally empty step.
        cases = [(event(0, 3), event(1, 1)), (event(2, 0), event(3, 2)),
                 (event(4, 2), event(5, 1)), (event(6, 0), event(7, 0))]
        for index, pair in enumerate(cases):
            if index == 2:
                for item in pair:
                    item.objects["JetPuppiAK4"].feature_valid.fill_(False)
            result = run._epoch(wrapped, [collate_event_batches([pair[ctx.rank]])], task, ctx.device,
                                epoch=1, baseline=None, optimizer=opt, runtime=ctx)
            expected = run._epoch(reference, [collate_event_batches(list(pair))], task, ctx.device,
                                  epoch=1, baseline=None, optimizer=refopt)
            assert result["loss"] == pytest.approx(expected["loss"], rel=2e-6), (index, result["loss"], expected["loss"])
            assert result["features"].keys() == expected["features"].keys()
            for key, stats in expected["features"].items():
                assert result["features"][key]["masked_count"] == stats["masked_count"]
            for actual, wanted in zip(network.parameters(), reference.parameters()):
                if wanted.grad is not None:
                    torch.testing.assert_close(actual.grad, wanted.grad, rtol=2e-4, atol=2e-7)
            for key, value in network.state_dict().items():
                torch.testing.assert_close(value, reference.state_dict()[key], rtol=2e-4, atol=2e-6)
            assert len(set(runtime.gather(ctx, state_digest(network.state_dict())))) == 1
            assert result["optimizer_steps"] == (0 if index == 3 else 1)
        local = [collate_event_batches([event(10 + ctx.rank)])] * (ctx.rank + 1)
        result = run._epoch(wrapped, local, task, ctx.device, epoch=2, baseline=None,
                            optimizer=opt, runtime=ctx, max_discard_fraction=.4)
        assert result["discarded_events"] == result["discarded_batches"] == 1
        assert result["num_events"] == 2 and result["optimizer_steps"] == 1
        with pytest.raises(ValueError, match="imbalance"):
            run._epoch(wrapped, local, task, ctx.device, epoch=3, baseline=None,
                       optimizer=opt, runtime=ctx, max_discard_fraction=.1)
        baseline = run.fit_training_constant(local, task, ctx)
        validation = run._epoch(network, local, task, ctx.device, epoch=3, baseline=baseline, runtime=ctx)
        all_batches = [collate_event_batches([event(10)])] + [collate_event_batches([event(11)])] * 2
        expected = run._epoch(reference, all_batches, task, ctx.device, epoch=3, baseline=baseline)
        assert validation["num_events"] == 3
        assert validation["training_constant"] == expected["training_constant"]

        # Classifier gradients use the global event count, including unequal local batches.
        from flowyforge.training.classification_run import _run_epoch
        from flowyforge.model_plugins.foundation_encoder import EventClassificationModel
        classifier = EventClassificationModel(copy.deepcopy(reference.encoder), 2, head_type="linear")
        twin = copy.deepcopy(classifier)
        ddp_classifier = DistributedDataParallel(classifier, find_unused_parameters=True, broadcast_buffers=False)
        left = [event(20), event(21)]
        right = [event(22)]
        actual = _run_epoch(ddp_classifier, [collate_event_batches(left if ctx.rank == 0 else right)],
            ctx.device, {"a": 0, "b": 1}, distributed=ctx,
            optimizer=torch.optim.SGD(classifier.parameters(), lr=.01))
        expected = _run_epoch(twin, [collate_event_batches(left + right)], ctx.device, {"a": 0, "b": 1},
            optimizer=torch.optim.SGD(twin.parameters(), lr=.01))
        assert actual["loss"] == pytest.approx(expected["loss"], rel=1e-6)
        assert actual["confusion_matrix"] == expected["confusion_matrix"]
        for a, b in zip(classifier.parameters(), twin.parameters()):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
        local_validation = [collate_event_batches(left + right)] if ctx.rank == 0 else []
        actual = _run_epoch(classifier, local_validation, ctx.device, {"a": 0, "b": 1}, distributed=ctx)
        expected = _run_epoch(twin, [collate_event_batches(left + right)], ctx.device, {"a": 0, "b": 1})
        for key in ("loss", "accuracy", "macro_f1"):
            assert actual[key] == pytest.approx(expected[key], rel=1e-6)
        assert actual["confusion_matrix"] == expected["confusion_matrix"]

        config = run.load_pretraining_config(config_path)
        config["distributed"] = {"enabled": True, "backend": "gloo", "max_discard_fraction": .4}
        config["training"].update(epochs=2, batch_size=4)
        rank = runtime.launcher_environment()[0]
        # Audit every artifact path and reader split; diagnostics are tested separately.
        for name in ("_save_checkpoint", "_write_json", "export_encoder"):
            original = getattr(run, name)
            def writer(*args, _original=original, **kwargs):
                assert rank == 0, "Nonzero rank wrote run artifacts"
                return _original(*args, **kwargs)
            setattr(run, name, writer)
        original_loader = run._loader
        def loader(manifest, cfg, split, **kwargs):
            assert split in ("train", "validation")
            return original_loader(manifest, cfg, split, **kwargs)
        run._loader = loader
        def report(cfg):
            assert rank == 0
            from flowyforge.analysis.pretraining_report import selected_model_state
            state = torch.load(Path(cfg["output_dir"]) / "checkpoint.pt", weights_only=True)
            selected_model_state(state)  # Existing v1 report reader accepts DDP output.
        run._report = report
        root = Path(config["output_dir"]).parent
        config["output_dir"] = str(root / "continuous")
        uninterrupted = run._run_pretraining(config, runtime=ctx)
        # All ranks finished writing before return; report is rank zero only.
        full = torch.load(root / "continuous/checkpoint.pt", weights_only=True)
        config["output_dir"] = str(root / "interrupted")
        original_prepare = MaskedModelingTask.prepare_batch
        def interrupted(self, batch, **kwargs):
            if rank == 1 and kwargs.get("epoch") == 2 and not kwargs.get("validation", False):
                raise RuntimeError("simulated epoch interruption")
            return original_prepare(self, batch, **kwargs)
        MaskedModelingTask.prepare_batch = interrupted
        with pytest.raises(RuntimeError, match="simulated epoch interruption"):
            run._run_pretraining(config, runtime=ctx)
        MaskedModelingTask.prepare_batch = original_prepare
        checkpoint_path = root / "interrupted/checkpoint.pt"
        saved = torch.load(checkpoint_path, weights_only=True)
        assert saved["epoch"] == 1 and saved["version"] == 1 and len(saved["rng_by_rank"]) == 2
        for setting in ("world", "batch"):
            bad = copy.deepcopy(config)
            if setting == "world":
                # Modify an in-memory load, never race writes to the shared checkpoint.
                original_load = torch.load
                def changed(*args, **kwargs):
                    state = original_load(*args, **kwargs)
                    state["distributed"]["world_size"] = 4
                    return state
                torch.load = changed
            else:
                bad["training"]["batch_size"] = 2
            with pytest.raises(RuntimeError, match="Incompatible"):
                run._run_pretraining(bad, resume=checkpoint_path, runtime=ctx)
            if setting == "world":
                torch.load = original_load
        resumed = run._run_pretraining(config, resume=checkpoint_path, runtime=ctx)
        final = torch.load(checkpoint_path, weights_only=True)
        assert resumed["history"] == uninterrupted["history"]
        for key in ("model_state_dict", "optimizer_state_dict", "best_model_state_dict", "rng_by_rank"):
            assert state_digest(final[key]) == state_digest(full[key]), key
        assert final["best_epoch"] == full["best_epoch"]
        assert final["history"][-1]["validation"]["num_events"] == 8
        assert final["constant_baseline"]["features"]["PUPPIPart/log1p_PT"]["count"] == 72
        assert resumed["test_used"] is False
        if rank == 0:
            run._report(config)
        Path(root, f"ddp_success_{rank}.txt").write_text("passed")


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo unavailable")
def test_distributed_masked_updates_metrics_tails_and_interrupted_resume(tmp_path):
    config_path, _ = make_run_config(tmp_path)
    script = tmp_path / "science_probe.py"
    script.write_text("import sys\nsys.path.insert(0, " + repr(str(Path(__file__).parent)) + ")\n"
                      "from test_distributed import _ddp_science_worker\n_ddp_science_worker(sys.argv[1])\n")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    result = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--nnodes=1",
        "--master-addr=127.0.0.1", f"--master-port={port}", "--nproc-per-node=2", str(script), str(config_path)],
        capture_output=True, text=True, timeout=120, env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert all((tmp_path / f"ddp_success_{rank}.txt").exists() for rank in range(2))


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo unavailable")
def test_distributed_cli_single_report_and_statistics(tmp_path):
    path, _ = make_run_config(tmp_path)
    config = yaml.safe_load(path.read_text())
    config["distributed"] = {"enabled": True, "max_discard_fraction": .4}
    config["training"]["batch_size"] = 4
    config["reporting"] = {"max_events": 4, "bins": 3, "min_bin_count": 2}
    path.write_text(yaml.safe_dump(config))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    result = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--nnodes=1",
        "--master-addr=127.0.0.1", f"--master-port={port}", "--nproc-per-node=2",
        str(Path(__file__).resolve().parents[1] / "scripts/run_pretraining.py"), "--config", str(path)],
        capture_output=True, text=True, timeout=60, env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("Pretraining diagnostics:") == 1
    assert result.stdout.count("Best epoch:") == 1
    output = Path(config["output_dir"])
    assert (output / "computation_stats.md").read_text().count("## Invocation ") == 1
    report = json.loads((output / "pretraining_report/report.json").read_text())
    assert report["inference"]["status"] == "ok"
    assert report["inference"]["epoch"] == 1
    assert torch.load(output / "checkpoint.pt", weights_only=True)["distributed"]["world_size"] == 2


def _classification_worker(path, resume):
    from flowyforge.training import classification_run as run
    from flowyforge.training.checkpointing import state_digest
    config = run.load_run_config(path)
    rank = runtime.launcher_environment()[0]
    for name in ("_save_checkpoint", "_write_json", "write_classification_report", "_archive_run"):
        original = getattr(run, name)
        def writer(*args, _original=original, **kwargs):
            assert rank == 0, "Only rank zero writes artifacts"
            return _original(*args, **kwargs)
        setattr(run, name, writer)
    epoch = run._run_epoch
    def checked(model, loader, device, labels, **kwargs):
        if loader.dataset.split == "test":
            assert rank == 0 and not torch.distributed.is_initialized()
        training = kwargs.get("optimizer") is not None
        if training:
            before = state_digest(model.module.head.state_dict())
            frozen = model.module.freeze_encoder
            encoder = state_digest(model.module.encoder.state_dict())
        result = epoch(model, loader, device, labels, **kwargs)
        if training:
            assert before != state_digest(model.module.head.state_dict())
            assert (encoder == state_digest(model.module.encoder.state_dict())) == frozen
            if frozen:
                assert not any(m.training for m in model.module.encoder.modules())
                assert not any(p.requires_grad for p in model.module.encoder.parameters())
            assert len(set(runtime.gather(kwargs["distributed"], state_digest(model.module.state_dict())))) == 1
        return result
    run._run_epoch = checked
    run.run_classification(config, resume=Path(config["output_dir"]) / "last_checkpoint.pt" if resume else None,
                           record_statistics=True)


@pytest.mark.parametrize("mode", ["scratch", "linear_probe", "finetune", "legacy"])
def test_ddp_classification_modes_resume_and_scores(tmp_path, mode):
    from flowyforge.training.pretraining_run import _model, _task
    from flowyforge.model_plugins.foundation_encoder import encoder_contract, export_encoder
    from flowyforge.training.classification_run import evaluate_run
    path, partitions = make_run_config(tmp_path)
    pretrain = load_pretraining_config(path)
    # Synthetic encoder export with valid provenance, not a claimed scientific pretraining result.
    encoder = _model(pretrain, _task(pretrain)).encoder
    export_encoder(tmp_path / "encoder.pt", encoder, encoder_contract(pretrain["model"], pretrain["data"]),
        {"partition_sha256": partitions["sha256"], "pretraining_split": "train",
         "checkpoint_selection_split": "validation", "test_used": False})
    raw = yaml.safe_load(path.read_text())
    raw.pop("pretraining")
    raw["distributed"] = {"enabled": True, "max_discard_fraction": .4}
    raw["evaluation"] = {"signal_process": "ttbar", "min_background_events": 1}
    raw["training"]["batch_size"] = 2
    if mode != "legacy":
        raw["downstream"] = {"mode": mode, "max_train_events": 5}
        if mode != "scratch":
            raw["downstream"]["encoder_checkpoint"] = str(tmp_path / "encoder.pt")
    script = tmp_path / "classification_probe.py"
    script.write_text("import sys\nsys.path.insert(0, " + repr(str(Path(__file__).parent)) + ")\n"
                      "from test_distributed import _classification_worker\n_classification_worker(sys.argv[1], sys.argv[2] == '1')\n")
    original_output = raw["output_dir"]
    for attempt, resume in enumerate((False, True, False) if mode == "scratch" else (False, True)):
        raw["training"]["epochs"] = 2 if resume or attempt == 2 else 1
        if attempt == 2:
            raw["output_dir"] = str(tmp_path / "continuous")
        path.write_text(yaml.safe_dump(raw))
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        result = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--nnodes=1",
            "--master-addr=127.0.0.1", f"--master-port={port}", "--nproc-per-node=2", str(script), str(path), str(int(resume))],
            capture_output=True, text=True, timeout=60, env={**os.environ, "OMP_NUM_THREADS": "1"})
        assert result.returncode == 0, result.stdout + result.stderr
    output = Path(original_output)
    saved = torch.load(output / "last_checkpoint.pt", weights_only=True)
    if mode == "scratch":
        from flowyforge.training.checkpointing import state_digest
        continuous = torch.load(tmp_path / "continuous/last_checkpoint.pt", weights_only=True)
        for key in ("model_state_dict", "optimizer_state_dict", "rng_by_rank"):
            assert state_digest(saved[key]) == state_digest(continuous[key]), key
        assert [h["validation"]["loss"] for h in saved["history"]] == [h["validation"]["loss"] for h in continuous["history"]]
    assert saved["epoch"] == 2 and len(saved["rng_by_rank"]) == 2
    assert saved["distributed"]["world_size"] == 2
    if mode != "legacy":
        assert saved["initial_metadata"]["downstream_training"]["counts_per_class"] == {"Wjets": 5, "ttbar": 5}
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["validation"]["num_events"] == metrics["test"]["num_events"] == 8
    assert metrics["training_run"]["resumed"]
    evaluated = evaluate_run(output / "checkpoint.pt", output_dir=tmp_path / "evaluation", device="cpu")
    assert evaluated["distributed"] == metrics["distributed"]
    assert evaluated["test"]["confusion_matrix"] == metrics["test"]["confusion_matrix"]


def test_large_preset_parameter_counts():
    from flowyforge.training.pretraining_run import _model, _task
    config = load_pretraining_config("configs/runs/collide_pretraining.yaml",
                                    {"model_config": "configs/models/foundation_large.yaml"})
    model = _model(config, _task(config))
    assert sum(p.numel() for p in model.encoder.parameters()) == 16094208
    assert sum(p.numel() for p in model.decoders.parameters()) == 328390
    assert sum(p.numel() for p in model.parameters()) == 16422598
