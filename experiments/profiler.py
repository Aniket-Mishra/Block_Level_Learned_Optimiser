"""Profiler for wall time, GPU peak memory, and CPU RSS delta.

    with Profiler(label="task_0") as p:
        method.fit(...)
    print(p.result.summary())
"""

import csv
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch

try:
    import psutil

    _PSUTIL_AVAILABLE = True
except ImportError:
    _PSUTIL_AVAILABLE = False


@dataclass
class ProfileResult:
    time_s: float = 0.0
    gpu_peak_allocated_mb: float = 0.0
    gpu_peak_reserved_mb: float = 0.0
    cpu_start_mb: float = 0.0
    cpu_end_mb: float = 0.0
    label: str = ""
    steps: int = 0
    input_examples: int = 0
    step_unit: str = "batch"
    resource_metrics_csv: str = ""

    @property
    def cpu_delta_mb(self):
        return self.cpu_end_mb - self.cpu_start_mb

    def summary(self):
        return {
            "label": self.label,
            "time_s": round(self.time_s, 4),
            "gpu_peak_allocated_mb": round(self.gpu_peak_allocated_mb, 2),
            "gpu_peak_reserved_mb": round(self.gpu_peak_reserved_mb, 2),
            "cpu_start_mb": round(self.cpu_start_mb, 2),
            "cpu_end_mb": round(self.cpu_end_mb, 2),
            "cpu_delta_mb": round(self.cpu_delta_mb, 2),
            "steps": self.steps,
            "input_examples": self.input_examples,
            "step_unit": self.step_unit,
            "resource_metrics_csv": self.resource_metrics_csv,
        }


def get_cpu_memory_mb():
    if not _PSUTIL_AVAILABLE:
        return 0.0
    return psutil.Process(os.getpid()).memory_info().rss / 1024**2


def reset_gpu_stats():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def read_gpu_peak_mb():
    if not torch.cuda.is_available():
        return 0.0, 0.0
    allocated = torch.cuda.max_memory_allocated() / 1024**2
    reserved = torch.cuda.max_memory_reserved() / 1024**2
    return allocated, reserved


class Profiler:
    def __init__(
        self, label="", sync_cuda=True, *, output_path=None, device=None,
        context=None, log_interval=100, reset_peaks=True,
    ):
        if log_interval < 1:
            raise ValueError("log_interval must be positive")
        self.label = label
        self.sync_cuda = sync_cuda
        self.result = None
        self.output_path = Path(output_path) if output_path is not None else None
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.context = context or {}
        self.log_interval = log_interval
        self.reset_peaks = reset_peaks
        self.steps = self.input_examples = 0
        self._last_steps = self._last_examples = 0
        self._gpu_info = {}

    def __enter__(self):
        if self.output_path is not None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.device.type == "cuda":
            if self.reset_peaks:
                torch.cuda.reset_peak_memory_stats(self.device)
            properties = torch.cuda.get_device_properties(self.device)
            self._gpu_info = {
                "gpu_name": properties.name,
                "gpu_uuid": str(getattr(properties, "uuid", "")),
                "gpu_capacity_mib": properties.total_memory / 1024**2,
            }
        self._sync()
        self._cpu_start = get_cpu_memory_mb()
        self._t_start = self._last_time = time.perf_counter()
        self._write_snapshot("start")
        return self

    def _sync(self):
        if self.sync_cuda and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def step(self, input_examples):
        self.steps += 1
        self.input_examples += int(input_examples)
        if self.output_path is not None and self.steps % self.log_interval == 0:
            self._sync()
            self._write_snapshot("interval")

    def _write_snapshot(self, event):
        if self.output_path is None:
            return
        now = time.perf_counter()
        window_s = now - self._last_time
        window_steps = self.steps - self._last_steps
        window_examples = self.input_examples - self._last_examples
        row = {
            "timestamp_unix_s": time.time(),
            "method": "", "dataset": "", "seed": "", "task_id": "",
            "step_unit": "batch", **self.context,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "event": event,
            "step": self.steps,
            "input_examples": self.input_examples,
            "elapsed_s": now - self._t_start,
            "window_s": window_s,
            "window_steps": window_steps,
            "steps_per_second": window_steps / window_s if window_steps and window_s > 0 else None,
            "input_examples_per_second": window_examples / window_s if window_steps and window_s > 0 else None,
            "cpu_rss_mib": get_cpu_memory_mb() if _PSUTIL_AVAILABLE else None,
            "gpu_name": "", "gpu_uuid": "", "gpu_capacity_mib": None,
            "gpu_allocated_mib": None, "gpu_reserved_mib": None,
            "gpu_peak_allocated_mib": None, "gpu_peak_reserved_mib": None,
            "gpu_peak_scope": "task" if self.reset_peaks else "run",
        }
        if self.device.type == "cuda":
            row.update(self._gpu_info)
            row.update(
                gpu_allocated_mib=torch.cuda.memory_allocated(self.device) / 1024**2,
                gpu_reserved_mib=torch.cuda.memory_reserved(self.device) / 1024**2,
                gpu_peak_allocated_mib=torch.cuda.max_memory_allocated(self.device) / 1024**2,
                gpu_peak_reserved_mib=torch.cuda.max_memory_reserved(self.device) / 1024**2,
            )
        with self.output_path.open("a", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(row))
            if output.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        self._last_time, self._last_steps, self._last_examples = now, self.steps, self.input_examples

    def __exit__(self, exception_type, *_):
        self._sync()
        elapsed = time.perf_counter() - self._t_start
        if self.device.type == "cuda":
            gpu_alloc = torch.cuda.max_memory_allocated(self.device) / 1024**2
            gpu_reserved = torch.cuda.max_memory_reserved(self.device) / 1024**2
        else:
            gpu_alloc = gpu_reserved = 0.0
        cpu_end = get_cpu_memory_mb()

        self.result = ProfileResult(
            time_s=elapsed,
            gpu_peak_allocated_mb=gpu_alloc,
            gpu_peak_reserved_mb=gpu_reserved,
            cpu_start_mb=self._cpu_start,
            cpu_end_mb=cpu_end,
            label=self.label,
            steps=self.steps,
            input_examples=self.input_examples,
            step_unit=self.context.get("step_unit", "batch"),
            resource_metrics_csv=str(self.output_path) if self.output_path is not None else "",
        )
        self._write_snapshot("error" if exception_type is not None else "end")


def profile_task(config, task_id, device, save_dir=None, *, reset_peaks=True):
    method = config["method"]
    if save_dir is None:
        layers = config.get("training_layers_name") or config.get("training_layers") or "all"
        if isinstance(layers, (list, tuple)):
            layers = ",".join(layers)
        save_dir = (
            Path(config.get("output_dir") or "outputs") / config["dataset"] / method
            / str(layers) / config.get("optimal_baseline_grid_id", "default")
            / config.get("evaluation_split", "test") / f"seed{config['seed']}"
        )
    return Profiler(
        label=f"task_{task_id}", device=device,
        output_path=Path(save_dir) / "resource_metrics.csv", reset_peaks=reset_peaks,
        context={
            "method": method, "dataset": config["dataset"],
            "seed": config["seed"], "task_id": task_id,
            "step_unit": "outer_update" if method in ("proposed", "l2l", "lamaml") else "batch",
        },
    )


def throughput_summary(task_profiles):
    measured = [profile for profile in task_profiles.values() if "steps" in profile]
    if not measured:
        return {}
    seconds = sum(profile["time_s"] for profile in measured)
    steps = sum(profile["steps"] for profile in measured)
    examples = sum(profile["input_examples"] for profile in measured)
    return {
        "profiled_training_steps": steps,
        "profiled_input_examples": examples,
        "throughput_profiled_tasks": len(measured),
        "training_steps_per_second": steps / seconds if seconds > 0 else None,
        "training_input_examples_per_second": examples / seconds if seconds > 0 else None,
        "training_step_unit": measured[0]["step_unit"],
        "resource_metrics_csv": measured[0].get("resource_metrics_csv", ""),
    }
