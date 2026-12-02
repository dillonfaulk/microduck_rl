#!/bin/bash
# Rung 7 stage 1 CHUNK 1 (after the fsck AND a clean smoke). Plain resume of VelStand headjamB model_4250,
# +1000 iterations @2048 envs, MICRODUCK_RUNG7=1 terrain (flat / stairs up 5->20 mm / stairs down / grid /
# slopes, curriculum), flat walk anchor off non-flat tiles. Chunk 2 = resume of this run's last ckpt +1000.
cd ~/microduck_rl
CUDA_VISIBLE_DEVICES=0 MICRODUCK_HEADJAM=1 MICRODUCK_RUNG7=1 setsid nohup env -u PYTHONPATH uv run train Mjlab-VelStand-Rough-MicroDuck \
  --env.scene.num-envs 2048 --agent.max-iterations 1000 --agent.logger tensorboard --video True --agent.run-name rung7_s1c1 \
  --agent.resume True --agent.load-run 2026-11-22_19-47-54_headjamB --agent.load-checkpoint model_4250.pt \
  > logs/training/velstand/rung7_s1c1.log 2>&1 &
echo "rung7_s1c1 PID $!"
