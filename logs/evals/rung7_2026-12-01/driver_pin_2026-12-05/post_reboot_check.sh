#!/bin/bash
# Tower NVIDIA driver pin (brief tower-nvidia-driver-pin-brief-2026-12-05.md), post-reboot verification.
# No sudo needed. Run from anywhere AFTER the reboot and the apt-mark hold. Checks:
#   1. kernel module and nvidia-smi both report 595.112.07, no version mismatch
#   2. PyTorch sees GPU0 and computes on it
#   3. MuJoCo Warp builds a small VelStand env on GPU0 and steps it (no training)
#   4. apt-mark showhold lists the 19 installed NVIDIA packages
#   5. checkpoints / logs byte-identical to the pre-reboot snapshot
cd ~/microduck_rl
S=logs/evals/rung7_2026-12-01/driver_pin_2026-12-05
OUT=$S/POST_REBOOT.txt
{
echo "== post-reboot check $(date)  (up since $(uptime -s))"
echo "-- 1. driver"
echo "kernel module: $(head -1 /proc/driver/nvidia/version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)"
nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv,noheader 2>&1
echo "-- 2. pytorch"
CUDA_VISIBLE_DEVICES=0 env -u PYTHONPATH uv run python -c "
import torch
print('cuda available', torch.cuda.is_available(), '| device', torch.cuda.get_device_name(0))
x = torch.randn(1024, 1024, device='cuda'); print('matmul ok', float((x @ x).abs().mean()) > 0)
" 2>&1 | grep -v -i warn
echo "-- 3. mujoco warp env (64 envs, 50 steps, no training)"
CUDA_VISIBLE_DEVICES=0 MICRODUCK_HEADJAM=1 env -u PYTHONPATH uv run python -c "
import torch, mjlab_microduck.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
cfg = load_env_cfg('Mjlab-VelStand-Flat-MicroDuck'); cfg.scene.num_envs = 64
env = ManagerBasedRlEnv(cfg=cfg, device='cuda:0'); env.reset()
for _ in range(50):
    env.step(torch.zeros(64, env.action_manager.total_action_dim, device='cuda:0'))
print('warp env stepped ok, qpos finite:', bool(torch.isfinite(env.sim.data.qpos).all()))
env.close()
" 2>&1 | grep -E "warp env|Error|error" | head -3
echo "-- 4. held packages"
apt-mark showhold
echo "($(apt-mark showhold | wc -l) held)"
echo "-- 5. checkpoints / logs vs pre-reboot snapshot"
sha256sum --quiet -c $S/pre_reboot.sha256 && echo "all $(wc -l < $S/pre_reboot.sha256) files identical" || echo "MISMATCH above"
} 2>&1 | tee $OUT
