# AfterGPU

[**Check what’s using GPU memory in your browser →**](https://genomics-dot.github.io/aftergpu/)  
Try the built-in examples or paste `nvidia-smi -q -x` output. The page processes it locally. Copy a summary without process names, PIDs, paths, serial numbers or GPU UUIDs.

On Linux, the AfterGPU CLI runs a command after a shared NVIDIA GPU has been quiet for ten seconds.

```sh
aftergpu run -- python3 train.py
```

On one GB10 we tested, utilization was **0%** while a compute process held **44,378 MiB**. The device-wide framebuffer fields read **N/A**. AfterGPU checks for resident processes as well as utilization, and coordinates with other copies of itself during the gap before a job opens CUDA.

![Two sampled GB10 devices at zero utilization, followed by four measured non-overlapping worker intervals.](benchmarks/preview.png)

## Read a GPU memory report

The [snapshot reader](https://genomics-dot.github.io/aftergpu/) compares device usage with individual process sizes. A difference alone cannot identify a memory leak. On hardware that reports device usage as `N/A`, the page shows only the sum of reported process sizes. A snapshot cannot check a live reservation or tell you whether a model will fit.

For offline use, open [docs/index.html](docs/index.html) from this checkout. Keep the original XML private. The page needs no server, sign-in or dependencies.

## Try it

**Which 0% GPU can take the next job?** Follow the [two-device walkthrough](examples/which-gpu.ipynb) on GitHub, or [change the readings in Colab](https://colab.research.google.com/github/genomics-dot/aftergpu/blob/main/examples/which-gpu.ipynb) using a CPU runtime.

On a Linux NVIDIA host with Python 3.8+ and `nvidia-smi`, install the released wheel in your virtual environment and inspect the GPUs. The wheel has no Python package dependencies.

```sh
python3 -m pip install --no-index https://github.com/genomics-dot/aftergpu/releases/download/v0.2.0/aftergpu-0.2.0-py3-none-any.whl
aftergpu status
```

To test the full handoff from a source checkout, run the smoke test below. It copies 1 MiB to the selected GPU and verifies every byte on return using the installed CUDA driver.

```sh
python3 aftergpu.py run --timeout 60 -- python3 examples/cuda_smoke.py
```

You can also copy the single file `aftergpu.py` to another machine and invoke it with `python3 aftergpu.py`.

### Leave a batch running after logout

Put each experiment in a Bash script that runs its workload in the foreground. From this checkout with the `aftergpu` command installed, pass the scripts in the order you want. Each job waits for a fresh GPU reservation. The first failure stops the batch and records the job and its exit code.

```sh
log=$(mktemp ./aftergpu-batch.XXXXXX)
nohup sh examples/run-batch.sh jobs/train.sh jobs/evaluate.sh >"$log" 2>&1 </dev/null &
echo "Batch PID $!; log $log"
```

After reconnecting, use `tail -f` on the printed log path. This runs a fixed list on a host where user processes can continue after logout. A reboot ends the batch. If you try it on your machine, [tell us what you tried and where you got stuck](https://github.com/genomics-dot/aftergpu/issues/new).

## How a job gets a turn

1. Read device UUIDs, utilization and resident processes from one `nvidia-smi -q -x` snapshot. A compute or graphics process counts as occupied, even at 0%. Missing process or utilization telemetry and MIG-enabled devices are ineligible.
2. Sample every two seconds. Each selected device needs ten seconds of consecutive quiet samples. An occupied sample resets its timer.
3. Claim a per-GPU Linux abstract socket and check telemetry again. Start the command with the full device UUID in `CUDA_VISIBLE_DEVICES`. A foreground job sees its selected card as CUDA device 0.
4. The foreground command inherits the reservation descriptor. Linux releases it when the last copy closes. The command receives terminal signals directly and returns its own exit status.

The reservation coordinates AfterGPU users in the same Linux network namespace. Run it on the host where the driver can see everyone's processes. An unrelated launcher can start work between samples. A job that closes inherited descriptors, daemonizes, or launches into another namespace can release its reservation early. For a managed cluster, use the site's scheduler. GPU availability also says nothing about the RAM your job will need.

## Useful invocations

| Task | Command |
| --- | --- |
| Inspect the reasons a device is occupied | `python3 aftergpu.py status --json` |
| Wait up to five minutes for thirty quiet seconds | `python3 aftergpu.py run --quiet 30 --timeout 300 -- python3 eval.py` |
| Select a particular card | `python3 aftergpu.py run --gpu "$GPU_UUID" -- python3 eval.py` |
| Exercise reservation and CUDA handoff on an available card | `python3 benchmarks/check.py` |

Copy a full UUID from `status` when setting `GPU_UUID`. An inherited `CUDA_VISIBLE_DEVICES` may list full UUIDs. Other mask formats cause the launcher to exit so it cannot widen an ambiguous allocation. A wait timeout returns 124. A telemetry or launch error returns 2.

## Use a shared GPU in GitHub Actions

A self-hosted runner can accept a workflow while someone is already using its GPU. Put the GPU work in a Bash script in your checkout and run that script with AfterGPU. Use the runner labels configured on your machine. This example assumes a custom `gpu` label.

```yaml
jobs:
  evaluate:
    runs-on: [self-hosted, linux, gpu]
    steps:
      - uses: actions/checkout@v7
      - uses: genomics-dot/aftergpu@v0.2.0
        with:
          script: scripts/evaluate.sh
          wait-seconds: '600'
```

The runner needs Python 3.8+, Bash and `nvidia-smi`. The action waits up to ten minutes for admission, then runs the script with its selected GPU in `CUDA_VISIBLE_DEVICES`. Keep setup and CUDA work in that foreground script so the reservation covers both. The script’s exit status becomes the step’s exit status.

## Hardware results

| NVIDIA GB10 experiment | Observed result |
| --- | --- |
| Inspect an occupied host | 3 resident processes at 0% utilization; device rejected |
| Start a second job while the first held a reservation without opening CUDA | Second command timed out with exit 124 |
| Release four waiting launchers together on one GB10 | All four CUDA checks completed. Zero of six measured worker pairs overlapped. |
| Launch after the first job exited | 1,048,576 bytes verified through the CUDA driver |
| Run the policy and reservation tests on Linux ARM64 | 10 of 10 passed |

See the [hardware evaluation](benchmarks/GB10.md) for settings and reproduction commands. NVIDIA describes why the framebuffer fields are unavailable on Spark in its [unified memory FAQ](https://nvidia.custhelp.com/app/answers/detail/a_id/5775).

MIT licensed.
