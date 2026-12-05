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


def _reload_val(monkeypatch, val):
    import mjlab_microduck.tasks.microduck_velstand_env_cfg as v
    monkeypatch.setenv("MICRODUCK_RUNG7", val)
    return importlib.reload(v)


def test_v2_switch(monkeypatch):
    try:
        v = _reload_val(monkeypatch, "1")                              # v1 reproducible
        assert v.RUNG7_ENABLED and not v.RUNG7_V2
        assert v.MicroduckVelStandRlCfg.algorithm.bc_cfg.get("anchor_offflat_coef") is None
        c1 = v.make_microduck_velstand_env_cfg(rough=True)
        assert c1.curriculum["terrain_levels"].func.__name__ == "terrain_levels_vel"
        v = _reload_val(monkeypatch, "2")
        assert v.RUNG7_ENABLED and v.RUNG7_V2
        bc = v.MicroduckVelStandRlCfg.algorithm.bc_cfg
        assert bc["anchor_offflat_group"] == "bc_info" and bc["anchor_offflat_coef"] == 0.25
        c2 = v.make_microduck_velstand_env_cfg(rough=True)
        cur = c2.curriculum["terrain_levels"]
        assert cur.func is mdp.rung7_terrain_levels and cur.params["promote_dist"] == 1.5
        # everything else identical to v1
        assert list(c2.sub_terrains if hasattr(c2, "sub_terrains") else c2.scene.terrain.terrain_generator.sub_terrains) == \
            list(c1.scene.terrain.terrain_generator.sub_terrains)
        for g in ("actor", "critic", "bc_info"):
            assert _obs_terms(c2, g) == _obs_terms(c1, g)
    finally:
        _reload(monkeypatch, False)


def test_rung7_terrain_levels_rule():
    import math as _m
    n = 6
    # env: 0 walked far upright -> up; 1 walked far but fell -> down; 2 stalled with a command -> down;
    #      3 stood still on a zero command -> stays; 4 short walk, small cmd -> stays; 5 terminated -> down
    root = torch.tensor([[2.0, 0], [2.0, 0], [0.1, 0], [0.0, 0], [0.5, 0], [0.3, 0]])
    tilt = torch.tensor([0, 90, 0, 0, 0, 0], dtype=torch.float)
    pg = torch.stack([torch.zeros(n), torch.sin(torch.deg2rad(tilt)), -torch.cos(torch.deg2rad(tilt))], dim=1)
    cmd = torch.tensor([[0.2, 0, 0], [0.2, 0, 0], [0.2, 0, 0], [0.0, 0, 0], [0.05, 0, 0], [0.2, 0, 0]])
    calls = {}

    class Terrain:
        terrain_levels = torch.full((n,), 3)
        terrain_types = torch.tensor([0, 1, 1, 2, 3, 1])
        cfg = SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains={"flat": 0, "stairs_up": 0, "stairs_down": 0, "random_grid": 0}))

        def update_env_origins(self, ids, up, down):
            calls["up"], calls["down"] = up.tolist(), down.tolist()

    robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=torch.cat([root, torch.zeros(n, 1)], 1), projected_gravity_b=pg))
    scene = {"robot": robot}
    env = SimpleNamespace(
        scene=SimpleNamespace(terrain=Terrain(), env_origins=torch.zeros(n, 3), __getitem__=None),
        command_manager=SimpleNamespace(get_command=lambda name: cmd),
        termination_manager=SimpleNamespace(terminated=torch.tensor([False, False, False, False, False, True])),
    )
    env.scene = type("S", (), {"terrain": Terrain(), "env_origins": torch.zeros(n, 3), "__getitem__": lambda self, k: scene[k]})()
    out = mdp.rung7_terrain_levels(env, torch.arange(n))
    assert calls["up"] == [True, False, False, False, False, False]
    assert calls["down"] == [False, True, True, False, False, True]
    assert "stairs_up" in out and "promoted" in out


def test_v3_symmetry_switch(monkeypatch):
    from mjlab_microduck.tasks.symmetry import SYMMETRY_CFG
    try:
        v = _reload_val(monkeypatch, "2")
        assert v.MicroduckVelStandRlCfg.algorithm.symmetry_cfg is None           # v2 unchanged
        v = _reload_val(monkeypatch, "3")
        assert v.RUNG7_ENABLED and v.RUNG7_V2 and v.RUNG7_SYMMETRY
        alg = v.MicroduckVelStandRlCfg.algorithm
        assert alg.symmetry_cfg == SYMMETRY_CFG and alg.symmetry_cfg["use_mirror_loss"]
        assert alg.bc_cfg["anchor_offflat_coef"] == 0.25                          # v2 settings kept
        c3 = v.make_microduck_velstand_env_cfg(rough=True)
        assert c3.curriculum["terrain_levels"].func is mdp.rung7_terrain_levels
        assert len(_obs_terms(c3, "actor")) == len(_obs_terms(v.make_microduck_velstand_env_cfg(rough=True), "actor"))
    finally:
        _reload(monkeypatch, False)
    v = _reload(monkeypatch, False)
    assert v.MicroduckVelStandRlCfg.algorithm.symmetry_cfg is None               # default VelStand untouched


def test_v4_heading_hold_switch(monkeypatch):
    try:
        v = _reload_val(monkeypatch, "4")
        assert v.RUNG7_V2 and v.RUNG7_HEADING_HOLD and not v.RUNG7_SYMMETRY
        assert v.MicroduckVelStandRlCfg.algorithm.symmetry_cfg is None
        c = v.make_microduck_velstand_env_cfg(rough=True)
        t = c.rewards["heading_hold"]
        assert t.func is mdp.heading_hold_penalty and t.weight == -4.0
        assert c.curriculum["terrain_levels"].func is mdp.rung7_terrain_levels
        v = _reload_val(monkeypatch, "2")
        assert "heading_hold" not in v.make_microduck_velstand_env_cfg(rough=True).rewards   # v2 unchanged
    finally:
        _reload(monkeypatch, False)


def test_heading_hold_charges_dc_turn_not_sway():
    import math as _m
    n = 4
    # env 0: walking straight, steady +0.1 rad/s turn -> charged ~0.1
    # env 1: walking straight, +-0.3 rad/s stride sway (period 0.5 s), zero mean -> ~0
    # env 2: commanded to TURN (wz 0.5) -> never charged
    # env 3: standing (zero command) -> never charged
    cmd = torch.tensor([[0.2, 0, 0], [0.2, 0, 0], [0.2, 0, 0.5], [0.0, 0, 0]])
    data = SimpleNamespace(root_link_ang_vel_b=torch.zeros(n, 3),
                           projected_gravity_b=torch.tensor([[0.0, 0, -1.0]] * n))
    env = SimpleNamespace(step_dt=0.02, episode_length_buf=torch.full((n,), 5),
                          command_manager=SimpleNamespace(get_command=lambda name: cmd))
    env.scene = type("S", (), {"__getitem__": lambda self, k: SimpleNamespace(data=data)})()
    out = None
    for k in range(200):                      # 4 s
        t = k * 0.02
        data.root_link_ang_vel_b[:, 2] = torch.tensor([0.1, 0.3 * _m.sin(2 * _m.pi * t / 0.5), 0.5, 0.1])
        out = mdp.heading_hold_penalty(env)
    assert abs(out[0].item() - 0.1) < 0.01
    assert out[1].item() < 0.03                # sway averaged out
    assert out[2].item() == 0.0 and out[3].item() == 0.0
    env.episode_length_buf[:] = 0              # reset clears the average
    data.root_link_ang_vel_b[:, 2] = 0.0
    assert mdp.heading_hold_penalty(env)[0].item() == 0.0


def test_v5_and_flat_control(monkeypatch):
    try:
        v = _reload_val(monkeypatch, "5")
        assert v.RUNG7_V5 and v.RUNG7_HEADING_HOLD and not v.RUNG7_SYMMETRY and not v.RUNG7_FLAT_CONTROL
        bc = v.MicroduckVelStandRlCfg.algorithm.bc_cfg
        assert bc["anchor_offflat_group"] == "bc_info" and bc["anchor_offflat_coef"] == 1.0
        c = v.make_microduck_velstand_env_cfg(rough=True)
        assert "heading_hold" in c.rewards and c.curriculum["terrain_levels"].func is mdp.rung7_terrain_levels
        assert len(c.scene.terrain.terrain_generator.sub_terrains) == 5
        monkeypatch.setenv("MICRODUCK_RUNG7_FLAT", "1")
        v = _reload_val(monkeypatch, "5")
        c = v.make_microduck_velstand_env_cfg(rough=True)
        assert list(c.scene.terrain.terrain_generator.sub_terrains) == ["flat"]
        assert "heading_hold" in c.rewards and v.MicroduckVelStandRlCfg.algorithm.bc_cfg["anchor_offflat_coef"] == 1.0
        monkeypatch.delenv("MICRODUCK_RUNG7_FLAT")
        v = _reload_val(monkeypatch, "4")
        assert v.MicroduckVelStandRlCfg.algorithm.bc_cfg["anchor_offflat_coef"] == 0.25          # v4 unchanged
    finally:
        monkeypatch.delenv("MICRODUCK_RUNG7_FLAT", raising=False)
        _reload(monkeypatch, False)


def test_rung7_only_terrain_type(monkeypatch):
    try:
        for only, want in (("stairs", ["flat", "stairs_up", "stairs_down"]), ("grid", ["flat", "random_grid"]),
                           ("slope", ["flat", "pyramid_slope"])):
            monkeypatch.setenv("MICRODUCK_RUNG7_ONLY", only)
            v = _reload_val(monkeypatch, "5")
            subs = v.make_microduck_velstand_env_cfg(rough=True).scene.terrain.terrain_generator.sub_terrains
            assert list(subs) == want                                   # flat stays column 0
            assert abs(sum(t.proportion for t in subs.values()) - 1.0) < 1e-9
            assert v.MicroduckVelStandRlCfg.algorithm.bc_cfg["anchor_offflat_coef"] == 1.0   # v5 settings
        monkeypatch.setenv("MICRODUCK_RUNG7_ONLY", "bogus")
        with pytest.raises(ValueError):
            _reload_val(monkeypatch, "5")
    finally:
        monkeypatch.delenv("MICRODUCK_RUNG7_ONLY", raising=False)
        _reload(monkeypatch, False)
