#!/bin/bash
# Rung 7 stage 1 SMOKE (run only after the clean boot-time fsck). Plain resume of VelStand headjamB
# model_4250 on Mjlab-VelStand-Rough-MicroDuck with MICRODUCK_RUNG7=1 (+HEADJAM=1 neck clip), 2048 envs,
# 30 iterations. Check: GPU memory (nvidia-smi peak), s/it, no NaN, value loss / std stable,
# Curriculum/terrain_levels moving, expert_bc_offflat_frac ~0.8 (non-flat tiles), no robots below terrain.
cd ~/microduck_rl
( while sleep 5; do nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 0; done ) > logs/evals/rung7_2026-12-01/smoke_mem.log 2>&1 &
MEM=$!
CUDA_VISIBLE_DEVICES=0 MICRODUCK_HEADJAM=1 MICRODUCK_RUNG7=1 env -u PYTHONPATH uv run train Mjlab-VelStand-Rough-MicroDuck \
  --env.scene.num-envs 2048 --agent.max-iterations 30 --agent.logger tensorboard --agent.run-name rung7_smoke \
  --agent.resume True --agent.load-run 2026-11-22_19-47-54_headjamB --agent.load-checkpoint model_4250.pt \
  > logs/training/velstand/rung7_smoke.log 2>&1
echo "smoke exit $? $(date)"
kill $MEM
echo "peak MiB: $(sort -t, -k2 -n logs/evals/rung7_2026-12-01/smoke_mem.log | tail -1)"
