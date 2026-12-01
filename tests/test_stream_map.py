import torch

from rv.splat.raster_torch import render
from rv.splat.stream_map import Gaussians, StreamingGaussianMap

dev = torch.device("cpu")


def _g(xyz, vel=None):
    xyz = torch.tensor(xyz, dtype=torch.float32)
    return Gaussians(xyz, torch.full_like(xyz, 0.5), torch.full((len(xyz),), 0.05), vel)


def test_voxel_dedup_keeps_newest():
    m = StreamingGaussianMap(dev, voxel_m=0.1)
    m.insert_static(_g([[0.01, 0.01, 0.01], [5, 5, 0]]), t=0.0)
    m.insert_static(_g([[0.02, 0.02, 0.02]]), t=1.0)  # same voxel as the first point
    assert len(m.static) == 2
    assert sorted(m.t_seen.tolist()) == [0.0, 1.0]


def test_cull_by_range_and_age():
    m = StreamingGaussianMap(dev, voxel_m=0.1, max_range_m=50, max_age_s=10)
    m.insert_static(_g([[1, 0, 0], [80, 0, 0]]), t=0.0)
    m.cull(torch.zeros(3), t=1.0)
    assert len(m.static) == 1
    m.cull(torch.zeros(3), t=20.0)
    assert len(m.static) == 0


class _Boxes:  # minimal stand-in for rv.splat.oracle.Boxes
    def __init__(self, c, v, t_ref, deformable=False):
        self.uuids = ["a"]
        self.c = torch.tensor([c], dtype=torch.float32)
        self.v = torch.tensor([v], dtype=torch.float32)
        self.R = torch.eye(3)[None]
        self.deformable = torch.tensor([deformable])
        self.t_ref = t_ref

    def __len__(self):
        return 1


def test_object_memory_moves_with_track_and_remembers_unseen_sides():
    m = StreamingGaussianMap(dev)
    obs = lambda x: (torch.tensor([x], dtype=torch.float32), torch.ones(1, 3), torch.ones(1) * 0.05,  # noqa: E731
                     torch.tensor([0]), torch.tensor([1.0]))
    m.update_objects(_Boxes([0, 0, 0], [10, 0, 0], 1.0), obs([1.0, 0, 0]), 1.0)  # front point seen at t=1
    g, _, n_dyn = m.gather(1.5)
    assert n_dyn == 1 and abs(g.xyz[0, 0].item() - 6.0) < 1e-5  # moved 5 m with the track
    # at t=2 only the rear is visible; the front stays in memory
    m.update_objects(_Boxes([10, 0, 0], [10, 0, 0], 2.0), obs([9.0, 0, 0]) [:4] + (torch.tensor([2.0]),), 2.0)
    g, _, n_dyn = m.gather(2.0)
    assert n_dyn == 2 and sorted(g.xyz[:, 0].tolist()) == [9.0, 11.0]


def test_carve_removes():
    m = StreamingGaussianMap(dev)
    m.insert_static(_g([[1, 1, 1], [9, 9, 9]]), t=0.0)
    assert m.carve(lambda xyz: xyz[:, 0] < 5) == 1 and len(m.static) == 1


def test_render_puts_point_at_projected_pixel():
    K = torch.tensor([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
    out = render(_g([[0.0, 0.0, 10.0]]).xyz, torch.tensor([[1.0, 0, 0]]), torch.tensor([0.05]), K, torch.eye(4), 100, 100, fill_holes=0)
    assert out.alpha[50, 50] > 0.5 and out.rgb[50, 50, 0] > 0.9 and abs(out.depth[50, 50].item() - 10.0) < 1e-4
    assert out.alpha[10, 10] == 0


def test_fusion_requires_repeated_agreement():
    m = StreamingGaussianMap(dev, voxel_m=0.1, fuse_min_obs=2)
    m.insert_static(_g([[0.01, 0.01, 0.01], [5, 5, 0]]), t=0.0)
    assert len(m.visible_static()) == 0  # seen once: hidden
    m.insert_static(_g([[0.03, 0.03, 0.03]]), t=1.0)  # same voxel again
    vis = m.visible_static()
    assert len(vis) == 1 and abs(vis.xyz[0, 0].item() - 0.02) < 1e-6  # averaged position


def test_symmetry_completes_unseen_side_only():
    from rv.splat.stream_map import ObjectMemory

    om = ObjectMemory(dev)
    b = _Boxes([0, 0, 0], [0, 0, 0], 0.0)
    left = torch.tensor([[0.5, 0.9, 0.5], [1.5, 0.9, 0.5]])  # only the left side (y > 0) observed
    om.update(b, (left, torch.ones(2, 3), torch.ones(2) * 0.05, torch.tensor([0, 0]), torch.tensor([0.0, 0.0])), 0.0)
    loc, rgb, rad, tid = om.completed()
    assert loc.shape[0] == 4 and (loc[:, 1] < 0).sum() == 2  # mirrored right side added
    right = torch.tensor([[0.5, -0.9, 0.5]])  # now the right side is observed at one spot
    om.update(b, (right, torch.zeros(1, 3), torch.ones(1) * 0.05, torch.tensor([0]), torch.tensor([0.1])), 0.1)
    loc, rgb, rad, tid = om.completed()
    assert loc.shape[0] == 3 + 1  # 3 observed; only (1.5, -0.9) still needs a mirror, the rest is real
