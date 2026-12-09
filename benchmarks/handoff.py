"""Start four launchers together and measure whether their foreground jobs overlap."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = [sys.executable, str(ROOT / "aftergpu.py")]
WORKERS = 4


def worker():
    started = time.monotonic_ns()
    # Model a foreground job that spends time in setup before creating a CUDA context.
    time.sleep(0.75)
    with contextlib.redirect_stdout(io.StringIO()):
        runpy.run_path(str(ROOT / "examples/cuda_smoke.py"), run_name="__main__")
    print(json.dumps([started, time.monotonic_ns()]))


def evaluate():
    devices = json.loads(subprocess.check_output(LAUNCHER + ["status", "--json"]))
    idle = next((device for device in devices if not device["reasons"]), None)
    if idle is None:
        print("All visible GPUs occupied at the initial sample. Run again when one is free.")
        return 75

    gate = Barrier(WORKERS)
    command = LAUNCHER + ["run", "--gpu", idle["uuid"], "--quiet", "2", "--poll", "1",
                          "--timeout", "60", "--", sys.executable, __file__, "--worker"]

    def launch(_):
        gate.wait()
        result = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True)
        return json.loads(result.stdout)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        intervals = sorted(pool.map(launch, range(WORKERS)))

    overlaps = sum(first[1] > second[0]
                   for index, first in enumerate(intervals) for second in intervals[index + 1:])
    origin = intervals[0][0]
    relative_ms = [[round((value - origin) / 1e6, 1) for value in entry] for entry in intervals]
    print(json.dumps({"workers_completed": len(intervals), "overlapping_pairs": overlaps,
                      "worker_intervals_ms_from_first_start": relative_ms}, indent=2))
    return int(overlaps != 0)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        sys.exit(evaluate())
