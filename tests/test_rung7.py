"""Rung 7 stage 1 (2026-12-01): MICRODUCK_RUNG7 terrain switch, off-flat BC anchor mask."""
import importlib
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.distill import offflat_mask


def _reload(monkeypatch, on):
    import mjlab_microduck.tasks.microduck_velstand_env_cfg as v
    if on:
        monkeypatch.setenv("MICRODUCK_RUNG7", "1")
    else:
        monkeypatch.delenv("MICRODUCK_RUNG7", raising=False)
    return importlib.reload(v)


def _obs_terms(cfg, group):
    return list(cfg.observations[group].terms.keys())


def test_switch_off_is_unchanged(monkeypatch):
    v = _reload(monkeypatch, False)
    assert not v.RUNG7_ENABLED
    assert v.MicroduckVelStandRlCfg.algorithm.bc_cfg.get("anchor_offflat_group") is None
    cfg = v.make_microduck_velstand_env_cfg(rough=True)
    assert "bc_info" not in cfg.observations
    assert not cfg.scene.terrain.terrain_generator.curriculum      # stock rough = random mode


def test_switch_on_terrain_and_inputs(monkeypatch):
    v = _reload(monkeypatch, False)
    base = v.make_microduck_velstand_env_cfg(rough=True)
    try:
        v = _reload(monkeypatch, True)
        assert v.MicroduckVelStandRlCfg.algorithm.bc_cfg["anchor_offflat_group"] == "bc_info"
        cfg = v.make_microduck_velstand_env_cfg(rough=True)
        gen = cfg.scene.terrain.terrain_generator
        assert gen.curriculum and gen.size == (3.0, 3.0) and gen.num_rows == 10
        names = list(gen.sub_terrains)
        assert names[0] == "flat"                                    # terrain_off_flat(flat_col=0)
        assert names == ["flat", "stairs_up", "stairs_down", "random_grid", "pyramid_slope"]
        import mjlab.terrains as tg
        assert isinstance(gen.sub_terrains["stairs_up"], tg.BoxInvertedPyramidStairsTerrainCfg)
        assert type(gen.sub_terrains["stairs_down"]) is tg.BoxPyramidStairsTerrainCfg
        for k in ("stairs_up", "stairs_down"):
            assert gen.sub_terrains[k].step_height_range == (0.005, 0.020)
        assert cfg.scene.terrain.max_init_terrain_level == 3
        pr = cfg.events["reset_base"].params["pose_range"]
        assert pr["x"] == pr["y"] == (-0.3, 0.3)                          # on the 0.8 m centre platform
        assert base.events["reset_base"].params["pose_range"]["x"] == (-0.5, 0.5)   # stock rough untouched
        assert "terrain_levels" in cfg.curriculum
        # one variable: actor/critic inputs identical to the stock rough cfg (4250 resumes as-is)
        for g in ("actor", "critic"):
            assert _obs_terms(cfg, g) == _obs_terms(base, g)
        assert _obs_terms(cfg, "bc_info") == ["off_flat"]
        assert cfg.rewards["foot_swing_height"].params["target_height"] == 0.02
        flat = v.make_microduck_velstand_env_cfg(rough=False)        # flat task untouched, no raise
        assert "bc_info" not in flat.observations and flat.scene.terrain.terrain_generator is None
        # (tasks/__init__ builds the flat VelStand cfgs at import: a raise here took the package down)
        play = v.make_microduck_velstand_env_cfg(play=True, rough=True)
        assert not play.scene.terrain.terrain_generator.curriculum
    finally:
        _reload(monkeypatch, False)


def test_offflat_mask():
    like = torch.zeros(4, dtype=torch.bool)
    td = TensorDict({"actor": torch.zeros(4, 3), "bc_info": torch.tensor([[0.0], [1.0], [1.0], [0.0]])}, batch_size=[4])
    assert offflat_mask(td, "bc_info", like).tolist() == [False, True, True, False]
    td2 = TensorDict({"actor": torch.zeros(4, 3)}, batch_size=[4])
    assert offflat_mask(td2, "bc_info", like).tolist() == [False] * 4


def test_terrain_off_flat():
    terrain = SimpleNamespace(terrain_types=torch.tensor([0, 1, 2, 0, 4]), terrain_origins=torch.zeros(10, 5, 3))
    env = SimpleNamespace(scene=SimpleNamespace(terrain=terrain), num_envs=5, device="cpu")
    assert mdp.terrain_off_flat(env).flatten().tolist() == [0.0, 1.0, 1.0, 0.0, 1.0]
    plane = SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(terrain_types=None, terrain_origins=None)),
                            num_envs=3, device="cpu")
    assert mdp.terrain_off_flat(plane).shape == (3, 1) and mdp.terrain_off_flat(plane).sum() == 0
