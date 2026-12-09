"""Exercise an idle GPU and verify a competing foreground command waits."""
import pathlib
import subprocess
import sys
import tempfile
import time

root = pathlib.Path(__file__).resolve().parents[1]
launcher = [sys.executable, str(root / "aftergpu.py"), "run", "--quiet", "2", "--poll", "0.5"]


def evaluate():
    with tempfile.TemporaryDirectory() as tmp:
        marker = pathlib.Path(tmp, "ready")
        hold = "import pathlib,sys,time; pathlib.Path(sys.argv[1]).touch(); time.sleep(8)"
        with subprocess.Popen(launcher + ["--timeout", "15", "--", sys.executable,
                                          "-c", hold, str(marker)]) as first:
            deadline = time.monotonic() + 18
            while not marker.exists():
                if first.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("first worker could not acquire an idle device")
                time.sleep(0.1)
            # Restrict the contender to the same device when evaluating a multi-GPU host.
            # The caller should pass a single full UUID via CUDA_VISIBLE_DEVICES.
            second = subprocess.run(launcher + ["--quiet", "0", "--timeout", "2", "--", sys.executable,
                                                "-c", "raise SystemExit(77)"])
            if second.returncode != 124:
                raise RuntimeError(f"expected waiting timeout, got {second.returncode}")
            print("Competing worker waited and timed out (124)", flush=True)
            if first.wait() != 0:
                raise RuntimeError("reservation holder failed")
        subprocess.run(launcher + ["--timeout", "15", "--", sys.executable,
                                   str(root / "examples/cuda_smoke.py")], check=True)


if __name__ == "__main__":
    evaluate()
