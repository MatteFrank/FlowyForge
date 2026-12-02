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


@pytest.mark.parametrize("options", [[], {"enabled": "true"}, {"enabled": 1}, {"backend": "mpi"}, {"typo": False}])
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
        with pytest.raises(RuntimeError, match="Step 2"):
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
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 1 and ("Step 2" if enabled else "requires distributed.enabled") in result.stderr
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
