#!/usr/bin/env python3
"""Wait for a quiet NVIDIA GPU, then run one foreground command on it."""
import argparse
import errno
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from contextlib import closing


def inventory():
    result = subprocess.run(["nvidia-smi", "-q", "-x"], capture_output=True,
                            text=True, timeout=10, check=True)
    return parse_snapshot(result.stdout)


def parse_snapshot(xml):
    devices = []
    root = ET.fromstring(xml)
    for gpu in root.findall("gpu"):
        uuid = gpu.findtext("uuid", "").strip()
        if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", uuid):
            raise ValueError("unrecognized GPU UUID in nvidia-smi output")
        reasons = []
        processes = gpu.find("processes")
        if processes is None or (processes.text or "").strip():
            reasons.append("process telemetry unavailable")
        elif len(processes):
            reasons.append(f"{len(processes)} resident GPU process(es)")
        util = re.fullmatch(r"(\d+)\s*%", gpu.findtext("utilization/gpu_util", "").strip())
        utilization = int(util[1]) if util else None
        if utilization is None:
            reasons.append("utilization unavailable")
        elif utilization > 0:
            reasons.append(f"{utilization}% utilization")
        if gpu.findtext("mig_mode/current_mig") not in ("Disabled", "N/A"):
            reasons.append("MIG enabled or unknown")
        devices.append(dict(uuid=uuid, name=gpu.findtext("product_name"), reasons=reasons,
                            utilization_pct=utilization, framebuffer_free=gpu.findtext("fb_memory_usage/free")))
    if not devices:
        raise ValueError("nvidia-smi returned no GPUs")
    return devices


def reserve(uuid):
    """Bind a Linux abstract socket. The kernel drops it when its last fd closes."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind("\0aftergpu.v1." + uuid)
    except OSError as exc:
        sock.close()
        if exc.errno == errno.EADDRINUSE:
            return None
        raise
    return sock


def selected(devices, requested):
    # Numeric CUDA ordinals can have a different order from nvidia-smi.
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        allowed = set(mask.split(","))
        if not allowed.issubset({gpu["uuid"] for gpu in devices}):
            raise ValueError("inherited CUDA_VISIBLE_DEVICES requires full GPU UUIDs")
        devices = [gpu for gpu in devices if gpu["uuid"] in allowed]
    if requested:
        devices = [gpu for gpu in devices if gpu["uuid"] == requested]
    if not devices:
        raise ValueError("no visible GPU matches the selection")
    return devices


def snapshot(args):
    devices = selected(inventory(), args.gpu)
    for gpu in devices:
        lease = reserve(gpu["uuid"])
        if lease is None:
            gpu["reasons"].append("reserved by aftergpu")
        else:
            lease.close()
    return devices


def describe(gpu):
    state = ", ".join(gpu["reasons"]) or "available at sample"
    return f'{gpu["name"]}  {gpu["uuid"]}  {state}'


def run(args):
    quiet_since = {}
    started = time.monotonic()
    previous = None
    while True:
        devices = snapshot(args)
        now = time.monotonic()
        if args.timeout is not None and now - started >= args.timeout:
            print("aftergpu: wait timed out", file=sys.stderr)
            return 124
        # A device that disappeared between samples loses its quiet history.
        quiet_since = {g["uuid"]: quiet_since.get(g["uuid"], now)
                       for g in devices if not g["reasons"]}
        state = tuple(describe(g) for g in devices)
        if state != previous:
            print("\n".join(state), file=sys.stderr, flush=True)
            previous = state
        for uuid, first in quiet_since.items():
            if now - first < args.quiet:
                continue
            lease = reserve(uuid)
            if lease is None:
                quiet_since.pop(uuid)
                break
            with closing(lease):
                latest = selected(inventory(), args.gpu)
                if not any(g["uuid"] == uuid and not g["reasons"] for g in latest):
                    quiet_since.pop(uuid)
                    break
                if args.timeout is not None and time.monotonic() - started >= args.timeout:
                    return 124
                print(f"aftergpu: starting on {uuid}", file=sys.stderr, flush=True)
                lease.set_inheritable(True)
                os.execvpe(args.command[0], args.command, dict(os.environ, CUDA_VISIBLE_DEVICES=uuid))
        delay = args.poll
        if args.timeout is not None:
            delay = min(delay, max(0, args.timeout - (time.monotonic() - started)))
        time.sleep(delay)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    status = modes.add_parser("status", help="inspect one sample")
    status.add_argument("--json", action="store_true")
    launch = modes.add_parser("run", help="wait, reserve and launch")
    for group in (status, launch):
        group.add_argument("--gpu", metavar="GPU-UUID", help="select a full GPU UUID")
    launch.add_argument("--quiet", type=float, default=10, help="required sampled idle interval, seconds")
    launch.add_argument("--poll", type=float, default=2, help="seconds between samples")
    launch.add_argument("--timeout", type=float, help="maximum seconds to wait (exit 124)")
    launch.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if sys.platform != "linux":
        parser.error("aftergpu requires a Linux host with nvidia-smi")
    try:
        if args.mode == "status":
            devices = snapshot(args)
            print(json.dumps(devices, indent=2) if args.json else "\n".join(map(describe, devices)))
            return 0
        if args.command[:1] == ["--"]:
            args.command = args.command[1:]
        if not args.command:
            parser.error("supply a foreground command after --")
        for field in ("quiet", "poll", "timeout"):
            value = getattr(args, field)
            if value is not None and (not math.isfinite(value) or value < 0 or (field != "quiet" and value == 0)):
                parser.error(f"invalid --{field} value")
        return run(args)
    except (OSError, ValueError, ET.ParseError, subprocess.SubprocessError) as exc:
        print(f"aftergpu: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
