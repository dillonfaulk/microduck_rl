#!/bin/bash
# Rung 7 v3 SMOKE = v2 + mirror-symmetry loss (Dillon 2026-12-04). Was: Rung 7 v2 SMOKE (Dillon 2026-12-04): MICRODUCK_RUNG7=3 = anchor kept off-flat at 0.25x + own terrain
# curriculum (promote > 1.5 m walked, demote on fall/stall). Restart from VelStand headjamB 4250 (NOT v1's
# 5249). 250 iterations @2048 envs on GPU0: mechanics (memory, s/it, curriculum levels, anchor_frac) from
# the first iterations, then the terrain battery on the last checkpoint for heading drift vs 4250 (8.5 deg)
# and v1 at 4750 (25 deg).
cd ~/microduck_rl
( while sleep 5; do nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 0; done ) > logs/evals/rung7_2026-12-01/v3_smoke_mem.log 2>&1 &
MEM=$!
CUDA_VISIBLE_DEVICES=0 MICRODUCK_HEADJAM=1 MICRODUCK_RUNG7=3 env -u PYTHONPATH uv run train Mjlab-VelStand-Rough-MicroDuck \
  --env.scene.num-envs 2048 --agent.max-iterations 250 --agent.save-interval 125 --agent.logger tensorboard --agent.run-name rung7v3_smoke \
  --agent.resume True --agent.load-run 2026-11-22_19-47-54_headjamB --agent.load-checkpoint model_4250.pt \
  > logs/training/velstand/rung7v3_smoke.log 2>&1
echo "v2 smoke exit $? $(date)"
kill $MEM
echo "peak MiB: $(sort -t, -k2 -n logs/evals/rung7_2026-12-01/v3_smoke_mem.log | tail -1)"
R=$(ls -td logs/rsl_rl/velstand/*_rung7v3_smoke | head -1)
for IT in $(ls $R | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n | awk '$1>4250'); do
  onnx=$(MICRODUCK_RUNG7=3 MICRODUCK_HEADJAM=1 EXPORT_TASK=Mjlab-VelStand-Rough-MicroDuck bash logs/tools/export_ckpt.sh $R $IT) || { echo "export $IT failed"; continue; }
  env -u PYTHONPATH uv run python logs/tools/verify_onnx.py $R/model_$IT.pt $onnx 300 | tail -1
  env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python scripts/terrain_battery.py $onnx --episodes 20 \
    --out logs/evals/rung7_2026-12-01/v3_smoke/model_$IT > logs/evals/rung7_2026-12-01/v3_smoke_battery_$IT.log 2>&1
  echo "battery exit $? model_$IT"
done
echo ALL_DONE
