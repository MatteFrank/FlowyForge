"""Exercise batch dispatch with fake Slurm, including real tiny CPU runners."""

import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys

import pytest
import torch
import yaml

from test_masked_pretraining import make_run_config

REPO = Path(__file__).resolve().parents[1]
BATCH = REPO / "scripts/slurm/run.sbatch"
STATUS = REPO / "scripts/slurm/status.sh"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="Slurm scripts require Bash")


@pytest.fixture
def cluster(tmp_path):
    config, _ = make_run_config(tmp_path)
    bin_dir = tmp_path / "fake-bin"
    bin_dir.mkdir()
    # Record the exact argv that srun would launch. Optionally execute the real
    # CPU CLI, without requesting cluster resources or launching other workers.
    srun = bin_dir / "srun"
    srun.write_text(f"#!{sys.executable}\n" + '''import json, os, sys
args = sys.argv[1:]
while args and args[0].startswith("--"):
    args = args[1:]
with open(os.environ["CAPTURE"], "w") as f:
    json.dump({"args": args, "slurm": sys.argv[1:len(sys.argv)-len(args)], "omp": os.environ["OMP_NUM_THREADS"]}, f)
if os.environ.get("EXECUTE") == "1":
    os.execv(args[0], args)
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
''')
    srun.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
           "SLURM_JOB_ID": "123", "SLURM_ARRAY_JOB_ID": "123", "SLURM_ARRAY_TASK_ID": "0",
           "SLURM_CPUS_PER_TASK": "6", "SLURM_NTASKS": "1", "SLURM_JOB_NUM_NODES": "1",
           "SLURM_SUBMIT_DIR": str(REPO), "FLOWYFORGE_REPO": str(REPO),
           "FLOWYFORGE_PYTHON": sys.executable, "FLOWYFORGE_RESUME": "0",
           "FLOWYFORGE_SETUP": "", "CAPTURE": str(tmp_path / "argv.json")}
    return config, tmp_path / "outputs with spaces", env, bin_dir


def launch(cluster, runner="classification", extra=(), device="cpu", **updates):
    config, output, env, _ = cluster
    return subprocess.run(["bash", str(BATCH), runner, str(config), str(output), device, *extra],
                          env={**env, **updates}, text=True, capture_output=True)


@pytest.mark.parametrize("index,view", [("0", "FullReco"), ("1", "L1T")])
@pytest.mark.parametrize("suffix", ["", "trial-1_v2.0"])
def test_array_dispatch_and_literal_paths(cluster, index, view, suffix):
    result = launch(cluster, extra=["--encoder-checkpoint", "outputs/enc/{view}/encoder.pt", "--num-workers", "2",
                                   "--max-train-events-downstream", "5"] + (["--out_run_flag", suffix] if suffix else []),
                    SLURM_ARRAY_TASK_ID=index)
    assert result.returncode == 0, result.stderr
    _, output, env, _ = cluster
    saved = json.loads(Path(env["CAPTURE"]).read_text())
    args = saved["args"]
    assert args[args.index("--view") + 1] == view
    directory = output / (view.lower() + (f"_{suffix}" if suffix else ""))
    assert args[args.index("--output-dir") + 1] == str(directory)
    assert "--out_run_flag" not in args
    assert args[args.index("--encoder-checkpoint") + 1] == f"outputs/enc/{view.lower()}/encoder.pt"
    assert args[args.index("--max-train-events-downstream") + 1] == "5"
    assert saved["omp"] == "1"
    log = (directory / f"slurm/123_{index}/run.txt").read_text()
    assert "exit_code=0" in log and f"output={directory}\n" in log


def test_defaults_without_extra_arguments(cluster):
    result = launch(cluster)
    assert result.returncode == 0, result.stderr
    assert "unbound variable" not in result.stderr
    args = json.loads(Path(cluster[2]["CAPTURE"]).read_text())["args"]
    assert args[-2:] == ["--device", "cpu"]


@pytest.mark.parametrize("selection", ["cli", "environment", "default"])
@pytest.mark.parametrize("runner,index,view", [("classification", "0", "FullReco"), ("pretraining", "1", "L1T")])
def test_python_selection_precedence_and_all_invocations(cluster, tmp_path, selection, runner, index, view):
    _, output, env, _ = cluster
    # Isolate the default venv from the developer's real checkout/environment.
    repo = tmp_path / "checkout with spaces"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts/run_classification.py").touch()
    env.update(FLOWYFORGE_REPO=str(repo), SLURM_ARRAY_TASK_ID=index)
    env.pop("FLOWYFORGE_PYTHON")
    selected = repo / ".venv/bin/python" if selection == "default" else tmp_path / f"{selection} venv/bin/python"
    selected.parent.mkdir(parents=True)
    calls = tmp_path / "python calls.txt"
    selected.write_text("#!/bin/bash\n" +
                        f"printf '%s\\n' \"$1\" >> {shlex.quote(str(calls))}\n" +
                        f"exec {shlex.quote(sys.executable)} \"$@\"\n")
    selected.chmod(0o755)
    extra = ["--epochs", "2"]
    if selection == "cli":
        # An invalid environment default must not be checked before the override.
        env["FLOWYFORGE_PYTHON"] = str(tmp_path / "missing environment python")
        extra += ["--python", str(selected)]
    elif selection == "environment":
        env["FLOWYFORGE_PYTHON"] = str(selected)
    extra += ["--num-workers", "0"]
    result = launch(cluster, runner, extra)
    assert result.returncode == 0, result.stdout + result.stderr
    args = json.loads(Path(env["CAPTURE"]).read_text())["args"]
    assert args[:3] == [str(selected), "-u", f"scripts/run_{runner}.py"]
    assert "--python" not in args
    assert args[args.index("--epochs") + 1] == "2"
    assert args[args.index("--num-workers") + 1] == "0"
    assert args[args.index("--view") + 1] == view
    assert args[args.index("--output-dir") + 1] == str(output / view.lower())
    assert calls.read_text().splitlines() == ["-", "--version"]  # Preflight and version use the same interpreter.
    log = (output / view.lower() / f"slurm/123_{index}/run.txt").read_text()
    assert f"python={selected}\n" in log and f"python={selected}\n" in result.stdout


@pytest.mark.parametrize("kind", ["missing_value", "missing_file", "not_executable", "empty"])
def test_invalid_python_override_never_starts_training(cluster, tmp_path, kind):
    selected = tmp_path / "invalid python"
    if kind == "not_executable":
        selected.write_text("#!/bin/bash\nexit 0\n")
        selected.chmod(0o644)
    extra = ["--python"] if kind == "missing_value" else ["--python", "" if kind == "empty" else str(selected)]
    result = launch(cluster, extra=extra)
    assert result.returncode == 2
    assert ("Missing value for --python" if kind == "missing_value" else "Python is not executable") in result.stderr
    assert not Path(cluster[2]["CAPTURE"]).exists()


@pytest.mark.parametrize("runner,checkpoint", [("classification", "last_checkpoint.pt"), ("pretraining", "checkpoint.pt")])
@pytest.mark.parametrize("suffix", ["", "resume_test"])
def test_explicit_resume_and_failure_exit_preserved(cluster, runner, checkpoint, suffix):
    _, output, env, _ = cluster
    directory = output / ("fullreco" + (f"_{suffix}" if suffix else ""))
    directory.mkdir(parents=True)
    (directory / checkpoint).write_text("dispatch test only")
    result = launch(cluster, runner, ["--epochs", "20"] + (["--out_run_flag", suffix] if suffix else []),
                    FLOWYFORGE_RESUME="1", FAKE_EXIT="7")
    assert result.returncode == 7
    args = json.loads(Path(env["CAPTURE"]).read_text())["args"]
    assert args[-2:] == ["--resume", str(directory / checkpoint)]
    assert "--out_run_flag" not in args
    assert "exit_code=7" in (directory / "slurm/123_0/run.txt").read_text()


@pytest.mark.parametrize("extra,env,expected", [
    (["--out_run_flag"], {}, "Missing value"),
    (["--out_run_flag", ""], {}, "Invalid --out_run_flag"),
    (["--out_run_flag", "../other"], {}, "Invalid --out_run_flag"),
    (["--num-workers", "6"], {}, "cpus-per-task"),
    ([], {"SLURM_ARRAY_TASK_ID": "2"}, "Only array indices"),
    ([], {"SLURM_NTASKS": "2"}, "one task"),
    ([], {"FLOWYFORGE_RESUME": "1"}, "Missing resume checkpoint"),
    (["--output-dir", "collision"], {}, "managed option"),
    (["--stage", "evaluate"], {}, "Only train/inspect"),
    (["--max-events-per-class", "10"], {}, "managed option"),
])
def test_invalid_dispatch_never_starts_training(cluster, extra, env, expected):
    result = launch(cluster, extra=extra, **env)
    assert result.returncode != 0
    assert expected in result.stderr
    assert not Path(cluster[2]["CAPTURE"]).exists()


def test_pretraining_rejects_downstream_subsampling(cluster):
    result = launch(cluster, "pretraining", ["--max-train-events-downstream", "5"])
    assert result.returncode == 2 and "requires classification/downstream" in result.stderr
    assert not Path(cluster[2]["CAPTURE"]).exists()


@pytest.mark.parametrize("runner,stage,index", [
    ("classification", "train", "0"), ("pretraining", "inspect", "1"), ("pretraining", "train", "1"),
])
def test_real_cpu_runner_through_batch_wrapper(cluster, runner, stage, index):
    config, output, _, _ = cluster
    if runner == "classification":
        raw = yaml.safe_load(config.read_text())
        raw.pop("pretraining")
        config.write_text(yaml.safe_dump(raw))
    result = launch(cluster, runner, ["--stage", stage, "--python", sys.executable], EXECUTE="1",
                    SLURM_ARRAY_TASK_ID=index, FLOWYFORGE_PYTHON="/missing/default/python")
    assert result.returncode == 0, result.stdout + result.stderr
    directory = output / ("fullreco" if index == "0" else "l1t")
    assert (directory / "computation_stats.md").exists()
    assert (directory / ("metrics.json" if stage == "train" else "preflight.json")).exists()


@pytest.mark.skipif(torch.cuda.is_available(), reason="Requires CPU-only environment to test missing CUDA")
def test_gpu_request_cannot_silently_fall_back_to_cpu(cluster):
    result = launch(cluster, device="cuda")
    assert result.returncode != 0
    assert "exactly one visible GPU" in result.stderr
    assert not Path(cluster[2]["CAPTURE"]).exists()


def test_status_saves_queries_and_does_not_hide_failed_job(cluster, tmp_path):
    _, _, env, bin_dir = cluster
    for name in ("squeue", "sacct", "sstat", "scontrol"):
        path = bin_dir / name
        path.write_text("#!/bin/bash\nprintf '%s\\n' '123_1 TIMEOUT 0:15'\n")
        path.chmod(0o755)
    result = subprocess.run(["bash", str(STATUS), "123_1"], capture_output=True, text=True,
                            env={**env, "FLOWYFORGE_STATUS_DIR": str(tmp_path / "logs")})
    assert result.returncode == 0  # Status query succeeded; NOT a training-success exit code.
    report, = (tmp_path / "logs").glob("status-*.txt")
    content = report.read_text()
    assert "TIMEOUT 0:15" in content and "NOT mean success" in content
    assert "sacct" in content and "sstat" in content and "MaxRSS" in content
    assert "-X" not in content


@pytest.fixture
def gpu_cluster(cluster, tmp_path):
    # Mock only hardware discovery; use real YAML/runtime option parsing.
    fake = tmp_path / "fake-python-hardware"
    fake.mkdir()
    (fake / "sitecustomize.py").write_text("import os, torch\n"
        "torch.cuda.is_available = lambda: int(os.environ.get('FAKE_GPUS', '0')) > 0\n"
        "torch.cuda.device_count = lambda: int(os.environ.get('FAKE_GPUS', '0'))\n")
    cluster[2]["PYTHONPATH"] = str(fake) + os.pathsep + os.environ.get("PYTHONPATH", "")
    cluster[2].update(FAKE_GPUS="4", SLURM_GPUS_PER_NODE="4", SLURM_GPUS_ON_NODE="4",
                      SLURM_JOB_NODELIST="gpu[01-02]")
    scontrol = cluster[3] / "scontrol"
    scontrol.write_text("#!/bin/bash\nprintf 'gpu01\n'\nif [[ ${SLURM_JOB_NUM_NODES:-1} == 2 ]]; then printf 'gpu02\n'; fi\n")
    scontrol.chmod(0o755)
    return cluster


@pytest.mark.parametrize("nodes,gpus,enabled", [(1, 1, False), (1, 4, True), (2, 4, True)])
def test_gpu_ddp_topologies_and_rendezvous(gpu_cluster, nodes, gpus, enabled):
    config, output, env, _ = gpu_cluster
    raw = yaml.safe_load(config.read_text())
    raw["distributed"] = {"enabled": enabled}
    config.write_text(yaml.safe_dump(raw))
    result = launch(gpu_cluster, "pretraining", device="cuda", extra=["--rdzv-port", "29931"],
        SLURM_JOB_NUM_NODES=str(nodes), SLURM_NTASKS=str(nodes), SLURM_NTASKS_PER_NODE="1",
        SLURM_TASKS_PER_NODE="1" if nodes == 1 else "1(x2)", FAKE_GPUS=str(gpus),
        SLURM_GPUS_PER_NODE=str(gpus), SLURM_GPUS_ON_NODE=str(gpus))
    assert result.returncode == 0, result.stdout + result.stderr
    saved = json.loads(Path(env["CAPTURE"]).read_text())
    args = saved["args"]
    if enabled:
        assert f"--nnodes={nodes}" in args and "--nproc-per-node=4" in args
        assert "--rdzv-backend=c10d" in args and "--rdzv-endpoint=gpu01:29931" in args
        assert "--rdzv-id=flowyforge-123-123-0-0" in args
        assert "--max-restarts=0" in args
        assert "--standalone" not in args and not any("node-rank" in a for a in args)
        assert f"--ntasks={nodes}" in saved["slurm"] and "--ntasks-per-node=1" in saved["slurm"]
        assert "--kill-on-bad-exit=1" in saved["slurm"] and "--gpu-bind=none" in saved["slurm"]
        assert args[1] == "-c" and "torch.cuda.device_count" in args[2]  # every node checks CUDA
    else:
        assert args[:3] == [sys.executable, "-u", "scripts/run_pretraining.py"]
    assert "--rdzv-port" not in args


@pytest.mark.parametrize("updates,error", [
    ({"SLURM_NTASKS": "4"}, "one launcher task per node"),
    ({"SLURM_JOB_NUM_NODES": "2", "SLURM_NTASKS": "2", "SLURM_TASKS_PER_NODE": "2,0"}, "one launcher task per node"),
    ({"SLURM_GPUS_PER_NODE": "2"}, "Visible CUDA"),
    ({"SLURM_GPUS_PER_TASK": "1"}, "GPU binding"),
    ({"FAKE_GPUS": "0"}, "Visible CUDA"),
    ({"SLURM_CPUS_PER_TASK": "3"}, "cpus-per-task"),
    ({"FLOWYFORGE_RDZV_PORT": "70000"}, "Rendezvous port"),
])
def test_invalid_ddp_topologies_fail_before_srun(gpu_cluster, updates, error):
    raw = yaml.safe_load(gpu_cluster[0].read_text())
    raw["distributed"] = {"enabled": True}
    gpu_cluster[0].write_text(yaml.safe_dump(raw))
    result = launch(gpu_cluster, device="cuda", **updates)
    assert result.returncode != 0 and error in result.stderr
    assert not Path(gpu_cluster[2]["CAPTURE"]).exists()


def test_ddp_failure_exit_and_array_specific_port(gpu_cluster):
    raw = yaml.safe_load(gpu_cluster[0].read_text())
    raw["distributed"] = {"enabled": True}
    gpu_cluster[0].write_text(yaml.safe_dump(raw))
    ports, ids = [], []
    for index in ("0", "1"):
        result = launch(gpu_cluster, device="cuda", SLURM_ARRAY_TASK_ID=index, FAKE_EXIT="7")
        assert result.returncode == 7
        args = json.loads(Path(gpu_cluster[2]["CAPTURE"]).read_text())["args"]
        ports.append(next(a for a in args if a.startswith("--rdzv-endpoint=")))
        ids.append(next(a for a in args if a.startswith("--rdzv-id=")))
    assert ports[0] != ports[1] and ids[0] != ids[1]
