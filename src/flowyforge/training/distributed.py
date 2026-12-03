"""Optional torchrun process management and small collective helpers.

Initialize in the parent trainer only, never in DataLoader workers. The returned
context owns its process group; use it as a context manager for cleanup on error.
"""

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
import math
import os

import torch
import torch.distributed as dist


def distributed_options(options=None):
    """Validate the common optional distributed YAML section."""
    if options is None:
        options = {}
    if not isinstance(options, Mapping) or set(options) - {"enabled", "backend", "max_discard_fraction"}:
        raise ValueError("distributed accepts only enabled, backend and max_discard_fraction.")
    result = {"enabled": False, "backend": "auto", **options}
    if type(result["enabled"]) is not bool:
        raise ValueError("distributed.enabled must be a boolean.")
    if result["backend"] not in ("auto", "gloo", "nccl"):
        raise ValueError("distributed.backend must be auto, gloo or nccl.")
    if result["enabled"] or "max_discard_fraction" in result:
        fraction = result.setdefault("max_discard_fraction", 0.1)
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not math.isfinite(fraction) or not 0 <= fraction < 1:
            raise ValueError("distributed.max_discard_fraction must be finite in [0, 1).")
    return result


def launcher_environment():
    """Return (rank, local_rank, world_size); partial torchrun environments fail."""
    keys = ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    present = [key in os.environ for key in keys]
    if not any(present):
        return 0, 0, 1
    if not all(present):
        raise ValueError("Incomplete torchrun environment: RANK, LOCAL_RANK and WORLD_SIZE are required together.")
    if any(not os.environ[key].isascii() or not os.environ[key].isdecimal() for key in keys):
        raise ValueError("RANK, LOCAL_RANK and WORLD_SIZE must be non-negative decimal integers.")
    rank, local_rank, world_size = (int(os.environ[key]) for key in keys)
    if world_size < 1 or rank >= world_size or local_rank >= world_size:
        raise ValueError("Invalid torchrun ranks: require WORLD_SIZE >= 1 and 0 <= RANK, LOCAL_RANK < WORLD_SIZE.")
    return rank, local_rank, world_size


def _check_disabled(options, world_size):
    if not options["enabled"] and world_size > 1:
        raise ValueError("torchrun WORLD_SIZE > 1 requires distributed.enabled: true; independent trainers are unsafe.")
    if dist.is_available() and dist.is_initialized():
        raise RuntimeError("An existing process group is active; refusing to adopt or replace it.")


@dataclass
class DistributedRuntime:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    backend: str | None = None
    _owns_group: bool = field(default=False, repr=False)

    @property
    def is_main(self):
        return self.rank == 0

    def barrier(self):
        if self._owns_group:
            if self.backend == "nccl":
                dist.barrier(device_ids=[self.local_rank])
            else:
                dist.barrier()

    def close(self):
        # No implicit barrier: a failed peer may never reach one. Never destroy
        # a process group owned by another caller. Repeated close is harmless.
        if self._owns_group:
            dist.destroy_process_group()
            self._owns_group = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def initialize_distributed(options=None, *, device="cpu", timeout_seconds=120):
    """Opt-in env:// initialization: NCCL/CUDA or Gloo/CPU, with bounded timeout.

    CUDA indices are LOCAL_RANK within torchrun's visible devices. An explicit
    conflicting cuda:N is rejected; CUDA_VISIBLE_DEVICES is never changed.
    Disabled calls do not initialize groups or change the current CUDA device.
    """
    options = distributed_options(options)
    rank, local_rank, world_size = launcher_environment()
    _check_disabled(options, world_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if str(device) == "auto" else torch.device(device)
    runtime = DistributedRuntime(rank, local_rank, world_size, device)
    if not options["enabled"]:
        return runtime
    if "RANK" not in os.environ:
        raise ValueError("Enabled distributed runtime requires a torchrun launcher environment.")
    if not os.environ.get("MASTER_ADDR", "").strip():
        raise ValueError("torchrun MASTER_ADDR is required for env:// initialization.")
    port = os.environ.get("MASTER_PORT", "")
    if not port.isascii() or not port.isdecimal() or not 1 <= int(port) <= 65535:
        raise ValueError("torchrun MASTER_PORT must be an integer in [1, 65535].")
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and positive.")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Distributed runtime supports CPU/Gloo or CUDA/NCCL only.")
    backend = "nccl" if device.type == "cuda" else "gloo"
    if options["backend"] not in ("auto", backend):
        raise ValueError(f"Device {device.type} requires distributed.backend: {backend} (or auto).")
    if not dist.is_available() or not (dist.is_nccl_available() if backend == "nccl" else dist.is_gloo_available()):
        raise RuntimeError(f"This PyTorch build does not provide the {backend} backend.")
    if device.type == "cuda":
        if not torch.cuda.is_available() or local_rank >= torch.cuda.device_count():
            raise ValueError("LOCAL_RANK does not identify an available visible CUDA device.")
        if device.index is not None and device.index != local_rank:
            raise ValueError("Explicit CUDA device index conflicts with LOCAL_RANK; use device: cuda.")
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    try:
        dist.init_process_group(backend=backend, init_method="env://", rank=rank,
                                world_size=world_size, timeout=timedelta(seconds=timeout_seconds))
    except Exception:
        if dist.is_initialized():
            dist.destroy_process_group()
        raise
    runtime.device, runtime.backend, runtime._owns_group = device, backend, True
    return runtime


def gather(runtime, value):
    """Gather small metadata only; never events, model weights or predictions."""
    if runtime is None:
        return [value]
    result = [None] * runtime.world_size
    dist.all_gather_object(result, value)
    return result


@contextmanager
def collective_phase(runtime, label):
    """Propagate local preparation/IO failures before entering the next collective.

    Use only around local work: a rank must not skip a collective inside the body.
    Failures inside DDP/collectives are bounded by the process-group timeout.
    """
    if runtime is None:
        yield
        return
    error = None
    try:
        yield
    except Exception as exc:
        error = f"rank {runtime.rank}: {type(exc).__name__}: {exc}"
    errors = [item for item in gather(runtime, error) if item]
    if errors:
        raise RuntimeError(f"Distributed {label} failed: " + "; ".join(errors))


def reduce_statistics(runtime, task, statistics):
    """Sum detached feature numerators/counts in a common deterministic order."""
    if runtime is None:
        return statistics
    keys = [task.key(name, feature) for name, features in task.targets.items() for feature in features]
    values = torch.tensor([statistics.get(key, (0., 0)) for key in keys],
                          dtype=torch.float64, device=runtime.device)
    dist.all_reduce(values)
    return {key: (total, int(count)) for key, (total, count) in zip(keys, values.cpu().tolist()) if count}


def synchronized_batches(loader, runtime, counts):
    """Stop at the shortest stream, drain/count tails without duplication or padding."""
    iterator = iter(loader)
    while True:
        with collective_phase(runtime, "loading training batch"):
            batch = next(iterator, None)
        available = gather(runtime, batch is not None)
        if not all(available):
            with collective_phase(runtime, "counting discarded training tail"):
                while batch is not None:
                    counts["discarded_events"] += batch.metadata["batch_size"]
                    counts["discarded_batches"] += 1
                    batch = next(iterator, None)
            return
        yield batch


def is_main(runtime):
    return runtime is None or runtime.is_main


def checkpoint_metadata(runtime, options, *, optimization):
    if runtime is None:
        return None
    return {"world_size": runtime.world_size, "backend": runtime.backend,
            "device_type": runtime.device.type, "optimization": optimization,
            "max_discard_fraction": distributed_options(options)["max_discard_fraction"]}


def validate_resume_distributed(saved, metadata):
    if saved is None:
        return
    if saved.get("distributed") != metadata:
        raise ValueError("Incompatible distributed resume: world size/backend/optimization protocol changed.")
    if metadata is not None and len(saved.get("rng_by_rank", [])) != metadata["world_size"]:
        raise ValueError("Incomplete distributed checkpoint: per-rank RNG states are required.")


def checkpoint_rng(runtime, device, loaders):
    from flowyforge.training.checkpointing import _rng_state
    states = gather(runtime, _rng_state(device, loaders, local_cuda_only=runtime is not None))
    return {"rng": states[0], **({"rng_by_rank": states} if runtime is not None else {})}


def wrap_model(model, runtime):
    if runtime is None:
        return model
    from torch.nn.parallel import DistributedDataParallel
    return DistributedDataParallel(model, find_unused_parameters=True, broadcast_buffers=False,
        device_ids=[runtime.local_rank] if runtime.device.type == "cuda" else None)


def reduce_epoch_counts(runtime, counts, max_discard_fraction):
    ranks = gather(runtime, counts)
    combined = {key: sum(rank[key] for rank in ranks) for key in counts}
    combined["optimizer_steps"] = counts["optimizer_steps"]
    combined["per_rank"] = ranks
    available = combined["num_events"] + combined["discarded_events"]
    fraction = combined["discarded_events"] / available if available else 0.
    combined["discard_fraction"] = fraction
    if fraction > max_discard_fraction:
        raise ValueError(f"Distributed training imbalance: discarded {combined['discarded_events']}/{available} "
                         f"events ({fraction:.3%}), exceeding max_discard_fraction={max_discard_fraction}. "
                         "Epoch not saved; reduce batch size/workers/ranks or explicitly revise the tail tolerance.")
    return combined
