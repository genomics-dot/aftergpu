#!/bin/sh
# Run an ordered list of shell scripts, waiting for a free GPU before each.
set -eu

if [ "$#" -eq 0 ]; then
    echo "usage: sh run-batch.sh JOB.sh [JOB.sh ...]" >&2
    exit 2
fi
for job do
    if [ ! -f "$job" ] || [ ! -r "$job" ]; then
        echo "cannot read job: $job" >&2
        exit 2
    fi
done

for job do
    printf 'Starting %s\n' "$job"
    if aftergpu run -- bash -- "$job"; then
        printf 'Finished %s\n' "$job"
    else
        code=$?
        printf 'Stopped at %s (exit %s)\n' "$job" "$code" >&2
        exit "$code"
    fi
done
