#!/bin/bash
# Sample the GPUs of runs that are already going, from inside their own allocation.
#
# This is deliberately not an sbatch script and must not become one. A batch job is
# given its own node, which is not the node the run being measured is on, so a job
# that asked for GPUs would measure its own idle ones. srun --overlap adds one more
# step to an allocation this user already holds: every nvidia-smi call then runs on
# the node the training is on. The login node holds only the srun client, which
# waits on I/O.
#
#   JOBS="520525 550365" OUT_DIR=<dir> [SAMPLES=36] [INTERVAL=5] \
#     bash workflows/sample-gpu-utilization.sh
#
# The step shares the allocation's CPUs rather than reserving any, and nvidia-smi
# reads the driver rather than the device, so the training is neither stopped nor
# slowed. The step does appear in sacct under the job it attached to.
#
# What the numbers mean, because the first one is read wrongly more often than not:
#
#   utilization.gpu     the share of the sampling window in which at least one kernel
#                       was resident. A kernel using one SM of 148 counts the same as
#                       one using all of them, so 100 % is not "the GPU is full". It
#                       only rules out the GPU standing idle.
#   utilization.memory  the share of the window in which device memory was being read
#                       or written. Against a roofline this is the useful half: a step
#                       that is bandwidth-bound shows this high and arithmetic low.
#   power.draw          against power.limit, the closest single proxy for how much of
#                       the die is switching. A run that holds near the limit is doing
#                       dense arithmetic; one at half the limit is waiting on something.
#   clocks.sm           against clocks.max.sm, whether the card is throttling. A low
#                       utilization figure means something different when it is.
set -euo pipefail

: "${JOBS:?set JOBS to the running job ids to sample, space separated}"
: "${OUT_DIR:?set OUT_DIR to the directory the samples are written into}"
SAMPLES="${SAMPLES:-36}"
INTERVAL="${INTERVAL:-5}"

FIELDS="timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total"
FIELDS="${FIELDS},power.draw,power.limit,clocks.sm,clocks.max.sm,temperature.gpu"

mkdir -p "${OUT_DIR}"
echo "=== sampling ${SAMPLES} times every ${INTERVAL}s on jobs: ${JOBS} ==="

# -c is not used to bound the loop. In nvidia-smi -c is --compute-mode, and a query
# that happened to carry a value it accepts would change the device rather than count
# samples. The loop is written out instead.
for j in ${JOBS}; do
  srun --overlap --jobid="${j}" --ntasks=1 --cpus-per-task=1 \
    bash -c "for _ in \$(seq 1 ${SAMPLES}); do \
               nvidia-smi --query-gpu=${FIELDS} --format=csv,noheader,nounits; \
               sleep ${INTERVAL}; \
             done" \
    > "${OUT_DIR}/gpu-util-${j}.csv" 2> "${OUT_DIR}/gpu-util-${j}.err" &
  echo "  job ${j} -> ${OUT_DIR}/gpu-util-${j}.csv"
done

# Which processes hold the GPUs, taken once. A run that shares its node with anything
# else is not measuring only itself, and the utilization figures would not say so.
for j in ${JOBS}; do
  srun --overlap --jobid="${j}" --ntasks=1 --cpus-per-task=1 \
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader \
    > "${OUT_DIR}/gpu-apps-${j}.csv" 2> "${OUT_DIR}/gpu-apps-${j}.err" || true
done

wait
echo "=== done @ $(date -Is) ==="
for j in ${JOBS}; do
  printf '  %s: %s sample rows, %s processes\n' "${j}" \
    "$(wc -l < "${OUT_DIR}/gpu-util-${j}.csv")" \
    "$(wc -l < "${OUT_DIR}/gpu-apps-${j}.csv")"
done
