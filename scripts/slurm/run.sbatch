#!/bin/bash
# FlowyForge on TERABIT/HPC Bubble: ONE independent run per array element.
# Submit from the repository root; create outputs/slurm_logs BEFORE sbatch.
# CNAF settings supplied by the user (login: ui-terabit.cr.cnaf.infn.it).
# Override account/QOS/partition on the sbatch command line for another project/site.
# CLI sbatch options override these conservative defaults. No GPU is requested
# here: for CUDA add --gres=gpu:1 and pass "cuda" as the fourth script argument.
# Human-readable name shown by squeue and substituted into log filenames (%x).
#SBATCH --job-name=flowyforge
# Project allocation and scheduling QoS; these are not the SSH login username.
#SBATCH --account=kamiknows
#SBATCH --qos=kamiknows
# #SBATCH --account=icsc_bologan
# #SBATCH --qos=icsc_bologan
# CPU default matches the no-GPU resource default below. Preferred ML GPU runs:
# sbatch --partition=bare-metal-GPU --gres=gpu:1 ... run.sbatch ... cuda
# CNAF also provides all-nodes (site default); choose an explicit partition here.
#SBATCH --partition=bare-metal-nodes
# Default: one node. Override --nodes=N for fixed-size DDP.
#SBATCH --nodes=1
# One task per node: a trainer when DDP is off, a torchrun agent when on.
# For N nodes override BOTH --nodes=N --ntasks=N --ntasks-per-node=1.
#SBATCH --ntasks=1
# CPUs shared by Torch threads and data-loading workers within that trainer.
#SBATCH --cpus-per-task=6
# Host RAM per node, independent of GPU VRAM; a limit, not measured usage.
#SBATCH --mem=16G
# Wall-clock limit, including input/output and final evaluation/report creation.
#SBATCH --time=24:00:00
# # SBATCH --time=INFINITE
# One FullReco run by default. --array=0-1%2 runs both views concurrently.
#SBATCH --array=0%1
# %x = job name, %A = array job ID, %a = array index; no collisions between jobs.
#SBATCH --output=outputs/slurm_logs/%x-%A_%a.out
#SBATCH --error=outputs/slurm_logs/%x-%A_%a.err
# Keep logs if a site administrator requeues; never implicitly restart weights.
#SBATCH --open-mode=append
#SBATCH --no-requeue

# Fail on missing variables/failed commands, including commands in pipelines.
set -euo pipefail
if (( $# < 4 )); then
    echo "Usage: sbatch [Slurm options] scripts/slurm/run.sbatch classification|pretraining CONFIG OUTPUT_ROOT cpu|cuda [--out_run_flag SUFFIX] [--python PATH] [runner options]" >&2
    exit 2
fi
: "${SLURM_JOB_ID:?Submit with sbatch; do not train on the login node}"
: "${SLURM_CPUS_PER_TASK:?Missing CPU allocation}"
runner=$1; config=$2; output_root=$3; device=$4
shift 4
case "$runner" in classification|pretraining) ;; *) echo "Invalid runner: $runner" >&2; exit 2;; esac
case "$device" in cpu|cuda) ;; *) echo "Device must be cpu or cuda (no silent fallback)." >&2; exit 2;; esac
# Array membership changes ONLY the view/output directory, never event splits.
# A single L1T run uses --array=1%1. Higher indices are deliberately rejected.
case "${SLURM_ARRAY_TASK_ID:-0}" in
    0) view=FullReco; view_dir=fullreco;;
    1) view=L1T; view_dir=l1t;;
    *) echo "Only array indices 0 (FullReco) and 1 (L1T) are supported." >&2; exit 2;;
esac
# Slurm copies this batch file into its spool directory; use the submission
# directory, NOT dirname "$0", to locate the checkout and relative data paths.
cd "${FLOWYFORGE_REPO:-$SLURM_SUBMIT_DIR}"
[[ -f scripts/run_classification.py ]] || { echo "Submit from the FlowyForge root." >&2; exit 2; }
# Extract the wrapper-only suffix BEFORE creating logs. Keep other option/value
# pairs for the existing parser; never forward --out_run_flag to Python.
# Use a single directory component (letters, digits, dot, underscore or hyphen).
out_run_flag=""; remaining=()
while (( $# )); do
    (( $# >= 2 )) || { echo "Missing value for $1" >&2; exit 2; }
    if [[ $1 == --out_run_flag ]]; then
        [[ $2 =~ ^[a-zA-Z0-9._-]+$ ]] || { echo "Invalid --out_run_flag: use a nonempty suffix containing only letters, digits, ., _ or -." >&2; exit 2; }
        out_run_flag=$2
    else
        remaining+=("$1" "$2")
    fi
    shift 2
done
set -- ${remaining[@]+"${remaining[@]}"}
output="${output_root}/${view_dir}"
[[ -z $out_run_flag ]] || output="${output}_${out_run_flag}"
job_tag="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$output/slurm/$job_tag"
job_log="$output/slurm/$job_tag/run.txt"
started=$SECONDS

# Record wrapper completion even on Python/setup failure. SIGKILL, node failure
# and some timeouts cannot run this trap: sacct is the authoritative job status.
finish() {
    rc=$?
    trap - EXIT
    printf 'finished_utc=%s\nexit_code=%s\nwrapper_wall_seconds=%s\n' \
        "$(date -u +%FT%TZ)" "$rc" "$((SECONDS - started))" | tee -a "$job_log"
    exit "$rc"  # Preserve failure for Slurm; never hide it behind tee/echo.
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
printf 'started_utc=%s\njob=%s\nnode=%s\nrunner=%s\nview=%s\ndevice=%s\noutput=%s\n' \
    "$(date -u +%FT%TZ)" "$job_tag" "$(hostname)" "$runner" "$view" "$device" "$output" | tee -a "$job_log"

# Optional trusted site setup: e.g. module load <site-python> <site-cuda>.
# No module names are guessed and no packages/downloads are installed in a job.
if [[ -n ${FLOWYFORGE_SETUP:-} ]]; then source "$FLOWYFORGE_SETUP"; fi
python_bin=${FLOWYFORGE_PYTHON:-"$PWD/.venv/bin/python"}

# Pass supported options as Bash array elements (no eval, safe paths with spaces).
# View/device/output/resume are controlled here to prevent array jobs colliding.
# Options use TWO tokens: --epochs 20, not --epochs=20. {view} expands to the
# lower-case view name in encoder paths (without out_run_flag), allowing separate
# pretrained views to be reused by runs with different output suffixes.
extra=(); worker_override=""; stage=train; rdzv_port=${FLOWYFORGE_RDZV_PORT:-}
while (( $# )); do
    (( $# >= 2 )) || { echo "Missing value for $1" >&2; exit 2; }
    option=$1; value=$2; shift 2
    case "$option" in
        # Wrapper-only override: never forward this option to either Python CLI.
        --python) python_bin=$value; continue;;
        --rdzv-port) rdzv_port=$value; continue;;
        --epochs|--batch-size|--seed|--partition-manifest|--data-root|--mode|--model-config|--process|--process-name|--downstream-mode) ;;
        --max-train-events-downstream)
            [[ $runner == classification ]] || { echo "--max-train-events-downstream requires classification/downstream." >&2; exit 2; };;
        --num-workers) worker_override=$value;;
        --stage) stage=$value; [[ $stage == train || $stage == inspect ]] || { echo "Only train/inspect are supported." >&2; exit 2; };;
        --encoder-checkpoint) value=${value//\{view\}/$view_dir};;
        *) echo "Unsupported/managed option: $option; see README Slurm section." >&2; exit 2;;
    esac
    extra+=("$option" "$value")
done

# Resolve precedence before validation: CLI > environment > repository venv.
# Log even an invalid selection, so setup failures identify the attempted path.
printf 'python=%s\n' "$python_bin" | tee -a "$job_log"
[[ -x "$python_bin" ]] || { echo "Python is not executable: $python_bin. Use --python PATH or FLOWYFORGE_PYTHON." >&2; exit 2; }

# Respect training.cpu_threads from the EXISTING YAML; OMP alone cannot override
# torch.set_num_threads in the runner. Reject an undersized allocation. Worker
# count is a loading parallelism control, not a number of training processes.
settings=$("$python_bin" - "$config" "$worker_override" "$SLURM_CPUS_PER_TASK" "$device" "$rdzv_port" <<'PY'
import sys, os, re, hashlib
import yaml
import torch
with open(sys.argv[1], encoding="utf-8") as stream:
    config = yaml.safe_load(stream) or {}
    training = config.get("training", {})
from flowyforge.training.distributed import distributed_options
ddp = distributed_options(config.get("distributed"))["enabled"]
threads = training.get("cpu_threads", 4)
workers = int(sys.argv[2]) if sys.argv[2] else training.get("num_workers", 0)
if type(threads) is not int or type(workers) is not int or threads < 1 or workers < 0:
    raise SystemExit("cpu_threads must be positive and num_workers non-negative integers.")
nodes = int(os.environ.get("SLURM_JOB_NUM_NODES", "1"))
tasks = int(os.environ.get("SLURM_NTASKS", "1"))
if nodes < 1 or tasks < 1:
    raise SystemExit("Invalid Slurm node/task allocation.")
if not ddp and (nodes != 1 or tasks != 1):
    raise SystemExit("DDP OFF requires one task on one node.")
if ddp:
    if tasks != nodes or os.environ.get("SLURM_NTASKS_PER_NODE", "1") != "1":
        raise SystemExit("DDP requires exactly one launcher task per node: --ntasks=N --nodes=N --ntasks-per-node=1.")
    distribution = os.environ.get("SLURM_TASKS_PER_NODE")
    if distribution:
        expanded = []
        for item in distribution.split(","):
            match = re.fullmatch(r"(\d+)(?:\(x(\d+)\))?", item)
            if not match:
                raise SystemExit("Invalid SLURM_TASKS_PER_NODE.")
            expanded += [int(match[1])] * int(match[2] or 1)
        if expanded != [1] * nodes:
            raise SystemExit("DDP requires exactly one launcher task per node.")
procs = 1
if sys.argv[4] == "cuda":
    visible = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if not ddp and visible != 1:
        raise SystemExit("CUDA run requires exactly one visible GPU: request --gres=gpu:1 and a CUDA-enabled PyTorch build.")
    if ddp:
        allocation = os.environ.get("SLURM_GPUS_PER_NODE", os.environ.get("SLURM_GPUS_ON_NODE", ""))
        if not re.fullmatch(r"(?:[A-Za-z0-9_-]+:)?[1-9][0-9]*", allocation):
            raise SystemExit("DDP CUDA requires an explicit uniform GPU allocation: --gpus-per-node=N or --gres=gpu:N.")
        procs = int(allocation.split(":")[-1])
        if visible != procs:
            raise SystemExit("Visible CUDA GPUs differ from the per-node allocation.")
        per_task = os.environ.get("SLURM_GPUS_PER_TASK")
        if per_task and int(per_task.split(":")[-1]) != procs:
            raise SystemExit("GPU binding must expose all locally allocated GPUs to each torchrun agent.")
if ddp and sys.argv[4] == "cpu":
    procs = int(os.environ.get("FLOWYFORGE_NPROC_PER_NODE", "1"))
if procs < 1:
    raise SystemExit("FLOWYFORGE_NPROC_PER_NODE must be positive.")
if threads + workers > int(sys.argv[3]) // procs:
    raise SystemExit("Request --cpus-per-task >= local processes * (training.cpu_threads + num_workers).")
# Job/array identity spreads rendezvous ports across concurrent allocations.
# This is collision-aware, not a reservation: override for site port policies.
tag = "-".join(os.environ.get(k, "0") for k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_RESTART_COUNT"))
port = int(sys.argv[5]) if sys.argv[5] else 15000 + int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % 40000
if not 1024 <= port <= 65535:
    raise SystemExit("Rendezvous port must be in [1024, 65535].")
print(threads, workers, int(ddp), nodes, procs, port, "flowyforge-" + tag)

PY
)
read -r threads workers ddp nodes local_procs rdzv_port rdzv_id <<< "$settings"
# Bound native thread pools; the runner controls Torch threads using the YAML.
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
# Never change CUDA_VISIBLE_DEVICES: Slurm assigns/remaps the allocated GPU.
command=("$python_bin" -u "scripts/run_${runner}.py" --config "$config"
         --stage "$stage" --view "$view" --output-dir "$output" --device "$device"
         ${extra[@]+"${extra[@]}"})  # Empty-array expansion also works with Bash 3 + nounset.

# Explicit resume only; never silently restart or automatically skip a run.
# Keep the SAME OUTPUT_ROOT, --out_run_flag, config, device and resources when resubmitting.
case "${FLOWYFORGE_RESUME:-0}" in
    0) ;;
    1)
        [[ $stage == train ]] || { echo "Resume requires stage train." >&2; exit 2; }
        checkpoint=last_checkpoint.pt
        [[ $runner == pretraining ]] && checkpoint=checkpoint.pt
        [[ -f "$output/$checkpoint" ]] || { echo "Missing resume checkpoint: $output/$checkpoint" >&2; exit 2; }
        command+=(--resume "$output/$checkpoint");;
    *) echo "FLOWYFORGE_RESUME must be 0 or 1." >&2; exit 2;;
esac
{
    printf 'cpus_allocated=%s\ntorch_threads=%s\nloader_workers=%s\n' "$SLURM_CPUS_PER_TASK" "$threads" "$workers"
    printf 'command='; printf '%q ' "${command[@]}"; printf '\n'
    "$python_bin" --version
    git rev-parse HEAD 2>/dev/null || true
} | tee -a "$job_log"

# Fixed-size launch: one Slurm agent task per node; torchrun owns global ranks.
# Array elements remain independent jobs, each with its own view/output/rdzv ID.
if [[ $ddp == 0 ]]; then
    srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores "${command[@]}"
else
    # Expand Slurm's compressed host list instead of guessing hostnames or IPs.
    host_list=$(scontrol show hostnames "${SLURM_JOB_NODELIST:?Missing allocated node list}")
    host_count=$(printf '%s\n' "$host_list" | wc -l)
    (( host_count == nodes )) || { echo "Node list differs from SLURM_JOB_NUM_NODES." >&2; exit 2; }
    master_host=${host_list%%$'\n'*}
    [[ -n $master_host ]] || { echo "Empty rendezvous hostname." >&2; exit 2; }
    # Remove the existing python -u prefix, retaining the SINGLE runner parser.
    command=("$python_bin" -u -m torch.distributed.run --nnodes="$nodes" --nproc-per-node="$local_procs"
             --rdzv-backend=c10d --rdzv-id="$rdzv_id" --rdzv-endpoint="$master_host:$rdzv_port"
             --max-restarts=0 --rdzv-conf=join_timeout=120 "${command[@]:2}")
    printf 'ddp_nodes=%s\nprocesses_per_node=%s\nrdzv_endpoint=%s:%s\nrdzv_id=%s\n' \
        "$nodes" "$local_procs" "$master_host" "$rdzv_port" "$rdzv_id" | tee -a "$job_log"
    { printf 'distributed_command='; printf '%q ' "${command[@]}"; printf '\n'; } | tee -a "$job_log"
    # Preflight runs on EVERY node before exec of its agent, including CUDA and
    # allocation checks. A failure propagates through srun and kills peer tasks.
    # The setup environment is exported by Slurm; shared venv/repo paths must exist.
    agent_code='import os, sys, torch
procs, device = int(sys.argv[1]), sys.argv[2]
if device == "cuda":
    visible = torch.cuda.device_count() if torch.cuda.is_available() else 0
    allocated = os.environ.get("SLURM_GPUS_ON_NODE", str(procs))
    if visible != procs or int(allocated) != procs:
        raise SystemExit("Node GPU allocation/CUDA visibility differs from torchrun processes per node")
print("node_preflight=" + os.uname().nodename + " processes=" + str(procs), flush=True)
os.execv(sys.argv[3], sys.argv[3:])'
    # --gpu-bind=none exposes the entire node allocation to its single agent;
    # workers choose their GPU using LOCAL_RANK, never SLURM_PROCID.
    gpu_options=(); [[ $device != cuda ]] || gpu_options=(--gpu-bind=none)
    srun --nodes="$nodes" --ntasks="$nodes" --ntasks-per-node=1 --kill-on-bad-exit=1 \
         --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores ${gpu_options[@]+"${gpu_options[@]}"} \
         "$python_bin" -c "$agent_code" "$local_procs" "$device" "${command[@]}"
fi
