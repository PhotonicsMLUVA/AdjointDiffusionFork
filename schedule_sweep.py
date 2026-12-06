"""Run the notebook's 1x2 splitter schedule comparison without a notebook.

Planning and result collection need only Python and NumPy. Actual sampling
also needs the repository's Meep/PyTorch environment, CUDA and a checkpoint.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone

import numpy as np

from guided_diffusion.eta_schedules import SCHEDULE_NAMES, build_schedule, guided_step_count


ROOT = Path(__file__).resolve().parent
SIGMA = {0: 2, 1: 5, 2: 8}
METRICS = ("fom", "T1", "T2", "ratio_1", "R", "loss", "larger_output_share")
SOURCE_FILES = (
    "schedule_sweep.py", "image_sampler.py", "image_sample_new.py",
    "guided_diffusion/eta_schedules.py", "guided_diffusion/dist_util.py",
    "guided_diffusion/gaussian_diffusion.py", "guided_diffusion/script_util.py",
    "guided_diffusion/respace.py", "guided_diffusion/unet.py",
    "meep_sims/splitter_1by2.py",
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path):
    try:
        value = json.loads(Path(path).read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def create_argparser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Required for planning or sampling; not needed for --collect-only")
    parser.add_argument("--output-dir", type=Path, default=Path("log_sample/sim-guided/schedule-sweep"))
    parser.add_argument("--sim-config", type=Path, help="Optional trusted Config pickle for the 1x2 splitter")
    parser.add_argument("--schedules", nargs="+", choices=SCHEDULE_NAMES, default=list(SCHEDULE_NAMES))
    parser.add_argument("--class-ids", nargs="+", type=int, choices=SIGMA, default=[0, 1, 2])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--diffusion-steps", type=int, default=1000)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--cut-start", type=float, default=0.25)
    parser.add_argument("--cut-end", type=float, default=0.75)
    parser.add_argument("--alternating-period", type=int, default=1)
    parser.add_argument("--inter-rate", type=int, default=1)
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--ny", type=int, default=64)
    parser.add_argument("--gpus", nargs="+", help="GPU IDs/UUIDs from your allocation; default: inherited mask or 0")
    parser.add_argument("--threads-per-job", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=0, help="Seconds per job; 0 means no time limit")
    parser.add_argument("--resume", action="store_true", help="Skip verified completed jobs; retry failures in new attempt directories")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print a plan without importing Meep/Torch or writing files")
    mode.add_argument("--collect-only", action="store_true", help="Rebuild CSVs from an existing manifest without CUDA or a checkpoint")
    return parser


def build_plan(args):
    if args.model_path is None:
        raise ValueError("--model-path is required unless using --collect-only")
    for name in ("schedules", "class_ids", "seeds"):
        values = getattr(args, name)
        if not values or len(values) != len(set(values)):
            raise ValueError(f"{name} must contain unique values")
    if any(not 0 <= seed < 2 ** 32 for seed in args.seeds):
        raise ValueError("seeds must be in [0, 2**32)")
    if not 2 <= args.steps <= args.diffusion_steps:
        raise ValueError("require 2 <= steps <= diffusion-steps")
    if min(args.nx, args.ny, args.threads_per_job) < 1:
        raise ValueError("image dimensions and threads-per-job must be positive")
    # The U-Net used by these checkpoints downsamples three times.
    if args.nx % 8 or args.ny % 8:
        raise ValueError("nx and ny must be multiples of 8")
    if not math.isfinite(args.timeout) or args.timeout < 0:
        raise ValueError("timeout must be finite and nonnegative")
    model = args.model_path.expanduser().resolve()
    sim_config = args.sim_config.expanduser().resolve() if args.sim_config else None
    schedules = {
        name: build_schedule(name, args.steps, args.eta, args.cut_start,
                             args.cut_end, args.alternating_period)
        for name in args.schedules
    }
    jobs = []
    for name, schedule in schedules.items():
        updates = guided_step_count(schedule, args.inter_rate)
        for class_id in args.class_ids:
            for seed in args.seeds:
                jobs.append({"id": f"{name}_class{class_id}_seed{seed}",
                             "schedule": name, "class_id": class_id,
                             "sigma": SIGMA[class_id], "seed": seed,
                             "guided_steps": updates})
    config = {
        "model_path": str(model), "model_sha256": file_hash(model) if model.is_file() else None,
        "sim_config": str(sim_config) if sim_config else "",
        "sim_config_sha256": file_hash(sim_config) if sim_config and sim_config.is_file() else None,
        "steps": args.steps, "diffusion_steps": args.diffusion_steps,
        "eta": args.eta, "inter_rate": args.inter_rate, "nx": args.nx, "ny": args.ny,
        "eta_schedules": {name: values.tolist() for name, values in schedules.items()},
        "source_sha256": {name: file_hash(ROOT / name) for name in SOURCE_FILES},
    }
    return {"schema_version": 1, "config": config, "jobs": jobs,
            "output_dir": str(args.output_dir.expanduser().resolve())}


def select_gpus(requested):
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES")
    allocated = [part.strip() for part in inherited.split(",")] if inherited is not None else None
    devices = requested if requested is not None else (allocated if allocated is not None else ["0"])
    if not devices or any(not device or device == "-1" or "," in device for device in devices):
        raise ValueError("no usable CUDA devices selected")
    if len(set(devices)) != len(devices):
        raise ValueError("GPU IDs must be unique")
    if allocated is not None and any(device not in allocated for device in devices):
        raise ValueError("--gpus must select IDs from the inherited CUDA_VISIBLE_DEVICES allocation")
    return devices


def job_environment(gpu, threads):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
               WANDB_MODE="offline", MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH", ""))))
    return env


def sampling_command(plan, job, attempt, worker_script=None):
    config = plan["config"]
    flags = {
        "dropout": 0.1, "class_cond": True, "gray_imgs": True, "learn_sigma": True,
        "diffusion_steps": config["diffusion_steps"], "noise_schedule": "cosine",
        "model_path": config["model_path"], "gpu_id": 0,
        "save_img": True, "batch_size": 1, "num_samples": 1, "sim_guided": True,
        "num_classes": 3, "use_normed_grad": True, "use_adjgrad_norm": False,
        "save_inter": False, "interval": config["steps"], "guidance_type": "dps",
        "use_ddim": False, "timestep_respacing": config["steps"], "tsr": config["steps"],
        "nx": config["nx"], "ny": config["ny"], "eta": config["eta"],
        "inter_rate": config["inter_rate"], "manual_class_id": job["class_id"],
        "seed": job["seed"], "sim_module": "meep_sims.splitter_1by2",
        "sim_cfg_file": config["sim_config"], "log_dir": str(attempt),
        "eta_file": str(Path(plan["output_dir"]) / "schedules" / (job["schedule"] + ".npy")),
    }
    command = [sys.executable, str(worker_script or ROOT / "image_sampler.py")]
    for key, value in flags.items():
        command.extend(["--" + key, str(value)])
    return command


def preflight(plan, gpus, threads):
    config = plan["config"]
    model = Path(config["model_path"])
    if not model.is_file() or model.stat().st_size == 0:
        raise ValueError(f"checkpoint is missing or empty: {model}")
    if config["sim_config"] and not Path(config["sim_config"]).is_file():
        raise ValueError(f"simulation config is missing: {config['sim_config']}")
    # Check each requested GPU before launching any expensive work. Imports and
    # legacy relative-file side effects stay outside the source directory.
    code = ("import image_sampler, torch\nfrom mpi4py import MPI\n"
            "if MPI.COMM_WORLD.Get_size() != 1:\n"
            "    raise RuntimeError('run the launcher without mpirun')\n"
            "if not torch.cuda.is_available():\n"
            "    raise RuntimeError('CUDA is unavailable')\n"
            "torch.zeros(1, device='cuda:0')\n"
            "print(torch.cuda.get_device_name(0))\n")
    with tempfile.TemporaryDirectory(prefix="schedule-preflight-") as directory:
        for gpu in gpus:
            result = subprocess.run([sys.executable, "-c", code], cwd=directory,
                                    env=job_environment(gpu, threads), text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            if result.returncode:
                raise ValueError(f"GPU {gpu} preflight failed:\n{result.stdout[-4000:]}")
            print(f"GPU {gpu}: {result.stdout.strip()}", flush=True)


@contextmanager
def sweep_lock(root):
    # UVA's Linux servers support flock; the OS releases it even after a crash.
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".sweep.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"another sweep is using {root}") from error
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def prepare_run(plan, resume):
    root = Path(plan["output_dir"])
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        existing = read_json(manifest_path)
        if not resume:
            raise ValueError("output already has a manifest; use --resume or a new --output-dir")
        if existing != plan:
            raise ValueError("resume manifest differs (settings, checkpoint, or source); use a new --output-dir")
    else:
        if any(path.name != ".sweep.lock" for path in root.iterdir()):
            raise ValueError("refusing to use a nonempty output directory without a manifest")
        write_json(manifest_path, plan)
    (root / "schedules").mkdir(exist_ok=True)
    for name, values in plan["config"]["eta_schedules"].items():
        np.save(root / "schedules" / (name + ".npy"), np.asarray(values, dtype=float))


def read_metrics(attempt, nx, ny):
    with (attempt / "results" / "eval_results.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError("expected exactly one evaluation row")
    metrics = {key: float(rows[0][key]) for key in METRICS if key != "larger_output_share"}
    if any(not math.isfinite(value) for key, value in metrics.items() if key != "ratio_1"):
        raise ValueError("non-finite evaluation metrics")
    ratio = metrics["ratio_1"]
    if math.isinf(ratio) or (math.isnan(ratio) and metrics["fom"] > 0):
        raise ValueError("invalid output ratio for positive transmission")
    metrics["larger_output_share"] = max(ratio, 1 - ratio) if math.isfinite(ratio) else float("nan")
    design = np.load(attempt / "final.npy", allow_pickle=False)
    if design.size != nx * ny or not np.isfinite(design).all():
        raise ValueError("final.npy has an invalid size or non-finite values")
    return metrics


def completed_metrics(plan, job):
    job_dir = Path(plan["output_dir"]) / "jobs" / job["id"]
    status = read_json(job_dir / "status.json")
    if status.get("state") != "completed" or status.get("returncode") != 0:
        return None
    try:
        attempt = job_dir / "attempts" / f"{int(status['attempt']):04d}"
        return read_metrics(attempt, plan["config"]["nx"], plan["config"]["ny"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def terminate_process(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def execute_job(plan, job, gpu, threads, timeout, stop, worker_script=None):
    job_dir = Path(plan["output_dir"]) / "jobs" / job["id"]
    attempts = job_dir / "attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    number = 1 + max((int(p.name) for p in attempts.iterdir() if p.name.isdigit()), default=0)
    attempt = attempts / f"{number:04d}"
    attempt.mkdir()
    command = sampling_command(plan, job, attempt, worker_script)
    status = {"state": "running", "attempt": number, "gpu": gpu,
              "started_at": utc_now(), "command": command, "threads": threads,
              "python": sys.version, "returncode": None}
    write_json(job_dir / "status.json", status)
    started = time.monotonic()
    process = None
    try:
        with (attempt / "process.log").open("w") as log:
            process = subprocess.Popen(command, cwd=attempt, env=job_environment(gpu, threads),
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while process.poll() is None:
                if stop.is_set():
                    terminate_process(process)
                    raise RuntimeError("interrupted")
                if timeout and time.monotonic() - started >= timeout:
                    terminate_process(process)
                    raise RuntimeError(f"exceeded {timeout:g} seconds")
                try:
                    process.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    pass
        status["returncode"] = process.returncode
        if process.returncode != 0:
            raise RuntimeError(f"sampler exited with code {process.returncode}; see {attempt / 'process.log'}")
        read_metrics(attempt, plan["config"]["nx"], plan["config"]["ny"])
        status["state"] = "completed"
    except Exception as error:
        if process is not None:
            terminate_process(process)
            status["returncode"] = process.returncode
        status.update(state="failed", error=str(error))
    status.update(finished_at=utc_now(), elapsed_seconds=time.monotonic() - started)
    write_json(job_dir / "status.json", status)
    print(f"[{job['id']}] {status['state']} on GPU {gpu}", flush=True)
    return status


def write_csv(path, rows, fields):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def describe(values):
    finite = [value for value in values if math.isfinite(value)]
    count = len(finite)
    deviation = statistics.stdev(finite) if count > 1 else None
    return {"n": count, "mean": statistics.mean(finite) if count else None,
            "sd": deviation, "sem": deviation / math.sqrt(count) if deviation is not None else None}


def collect_results(plan):
    root = Path(plan["output_dir"])
    rows = []
    for job in plan["jobs"]:
        status = read_json(root / "jobs" / job["id"] / "status.json")
        metrics = completed_metrics(plan, job)
        state = status.get("state", "pending")
        if state == "completed" and metrics is None:
            state = "invalid"
        row = dict(job, state=state, attempt=status.get("attempt", ""),
                   gpu=status.get("gpu", ""), elapsed_seconds=status.get("elapsed_seconds", ""),
                   error=status.get("error", ""))
        if metrics is not None:
            row.update(metrics)
        rows.append(row)
    fields = list(plan["jobs"][0]) + ["state", "attempt", "gpu", "elapsed_seconds", "error"] + list(METRICS)
    write_csv(root / "results.csv", rows, fields)
    summaries = []
    for schedule, class_id in dict.fromkeys((r["schedule"], r["class_id"]) for r in rows):
        group = [r for r in rows if r["schedule"] == schedule and r["class_id"] == class_id]
        completed = [r for r in group if r["state"] == "completed"]
        summary = {"schedule": schedule, "class_id": class_id, "sigma": SIGMA[class_id],
                   "n_planned": len(group), "n_completed": len(completed),
                   "n_failed": sum(r["state"] in ("failed", "invalid") for r in group),
                   "n_pending": sum(r["state"] in ("pending", "running") for r in group)}
        for metric in METRICS:
            summary.update({metric + "_" + key: value for key, value in describe([r[metric] for r in completed]).items()})
        summaries.append(summary)
    write_csv(root / "summary.csv", summaries, list(summaries[0]))
    # Comparisons use only seeds present in both schedules, within each class.
    baseline = {(r["class_id"], r["seed"]): r for r in rows
                if r["schedule"] == "constant" and r["state"] == "completed"}
    comparisons = []
    for summary in summaries:
        if summary["schedule"] == "constant":
            continue
        group = [r for r in rows if r["schedule"] == summary["schedule"]
                 and r["class_id"] == summary["class_id"] and r["state"] == "completed"
                 and (r["class_id"], r["seed"]) in baseline]
        for metric in ("fom", "larger_output_share"):
            deltas = [r[metric] - baseline[(r["class_id"], r["seed"])][metric] for r in group]
            comparisons.append({"schedule": summary["schedule"], "baseline": "constant",
                                "class_id": summary["class_id"], "metric": metric,
                                **describe(deltas)})
    write_csv(root / "paired_comparisons.csv", comparisons,
              ["schedule", "baseline", "class_id", "metric", "n", "mean", "sd", "sem"])
    return rows


def run_sweep(plan, gpus, resume=False, threads=1, timeout=0, worker_script=None):
    root = Path(plan["output_dir"])
    with sweep_lock(root):
        prepare_run(plan, resume)
        pending = queue.Queue()
        for job in plan["jobs"]:
            if completed_metrics(plan, job) is None:
                pending.put(job)
        print(f"{pending.qsize()} jobs pending; one process per GPU ({', '.join(gpus)})", flush=True)
        stop = threading.Event()

        def worker(gpu):
            while not stop.is_set():
                try:
                    job = pending.get_nowait()
                except queue.Empty:
                    return
                execute_job(plan, job, gpu, threads, timeout, stop, worker_script)

        interrupted = False
        with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
            futures = [executor.submit(worker, gpu) for gpu in gpus]
            try:
                for future in as_completed(futures):
                    future.result()
            except KeyboardInterrupt:
                interrupted = True
                stop.set()
            except BaseException:
                stop.set()
                raise
        rows = collect_results(plan)
    if interrupted:
        return 130
    return 0 if all(row["state"] == "completed" for row in rows) else 1


def main(argv=None):
    args = create_argparser().parse_args(argv)
    try:
        if args.collect_only:
            root = args.output_dir.expanduser().resolve()
            plan = read_json(root / "manifest.json")
            if not plan or Path(plan["output_dir"]) != root:
                raise ValueError("no matching manifest found in --output-dir")
            with sweep_lock(root):
                rows = collect_results(plan)
            print(f"Collected {sum(r['state'] == 'completed' for r in rows)}/{len(rows)} completed jobs")
            return 0
        plan = build_plan(args)
        if args.dry_run:
            print(json.dumps({**plan, "sample_command": sampling_command(
                plan, plan["jobs"][0], Path(plan["output_dir"]) / "jobs" / plan["jobs"][0]["id"] / "attempts" / "0001")}, indent=2))
            return 0
        gpus = select_gpus(args.gpus)
        preflight(plan, gpus, args.threads_per_job)
        return run_sweep(plan, gpus, args.resume, args.threads_per_job, args.timeout)
    except (ValueError, OSError, KeyError, subprocess.TimeoutExpired) as error:
        print(f"schedule_sweep: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
