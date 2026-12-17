from policy.common.paths import K1, SHOWROOM, RUNTIME_ASSETS
"""Resource governor for this job only. Throttle between simulation and optimizer steps."""

import json
import shutil
import subprocess
import time
from pathlib import Path

import psutil

BASE = RUNTIME_ASSETS / "water_runs/vision_baseline/continual"
BASE.mkdir(parents=True, exist_ok=True)


def atomic_json(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


class Guard:
    def __init__(self, name):
        self.name = name
        self.next = 0.0
        self.pauses = 0
        self.file = BASE / (name + "_resources.jsonl")
        self.parent = psutil.Process()
        psutil.cpu_percent()

    def check(self, force=False):
        if not force and time.monotonic() < self.next:
            return
        while True:
            gpu = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,memory.free,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
            )
            gt, gm, gu = map(int, gpu.splitlines()[0].split(","))
            cpu = psutil.cpu_percent()
            temperatures = psutil.sensors_temperatures()
            cpu_temperatures = [
                t.current
                for name in ('coretemp', 'k10temp', 'zenpower', 'cpu_thermal')
                for t in temperatures.get(name, [])
                if t.current is not None
            ]
            ct = max(cpu_temperatures) if cpu_temperatures else None
            ram = psutil.virtual_memory().available / 2**30
            disk = shutil.disk_usage(BASE).free / 2**30
            rss = (
                sum(
                    p.memory_info().rss
                    for p in [self.parent] + self.parent.children(recursive=True)
                    if p.is_running()
                )
                / 2**30
            )
            hold = (
                cpu >= 92
                or (ct is not None and ct >= 87)
                or gt >= 78
                or gm < 5500
                or ram < 12
                or disk < 35
                or gu >= 96
            )
            row = {
                "time": time.strftime("%FT%T"),
                "cpu": cpu,
                "cpu_c": ct,
                "gpu_c": gt,
                "gpu_free_mib": gm,
                "gpu": gu,
                "available_gib": round(ram, 2),
                "disk_free_gib": round(disk, 2),
                "process_rss_gib": round(rss, 2),
                "paused": hold,
            }
            if self.file.exists() and self.file.stat().st_size > 2_000_000:
                self.file.replace(self.file.with_suffix(".prev"))
            with self.file.open("a") as f:
                f.write(json.dumps(row) + "\n")
            if not hold:
                break
            self.pauses += 1
            time.sleep(5)
        self.next = time.monotonic() + 3
