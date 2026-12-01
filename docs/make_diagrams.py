#!/usr/bin/env python
"""Draw the pipeline diagrams used in README.md and docs/ARCHITECTURE.md (needs matplotlib).

  python docs/make_diagrams.py        -> docs/reference/pipeline_overview.png, docs/reference/pipeline_detail.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, LINE = "#1f2933", "#52606d"
FILL = {"in": "#e6f0fa", "geo": "#e8f3ea", "map": "#fdf1dc", "ren": "#f3e9f7", "fin": "#fde8e8", "out": "#eef0f2"}


def box(ax, x, y, w, h, title, body, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=FILL[kind], ec=LINE, lw=1.2))
    if not body:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=10, fontweight="bold", color=INK)
        return (x, y, w, h)
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=10, fontweight="bold", color=INK)
    if body:
        ax.text(x + w / 2, y + h - 0.56, body, ha="center", va="top", fontsize=8.6, color=INK, linespacing=1.35)
    return (x, y, w, h)


def arrow(ax, a, b, label=None, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=13, lw=1.3, color=LINE, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.16, label, ha="center", fontsize=8, color=LINE, style="italic")


def right(b):
    return (b[0] + b[2], b[1] + b[3] / 2)


def left(b):
    return (b[0], b[1] + b[3] / 2)


def top(b):
    return (b[0] + b[2] / 2, b[1] + b[3])


def bottom(b):
    return (b[0] + b[2] / 2, b[1])


def overview(path):
    fig, ax = plt.subplots(figsize=(13, 3.6), dpi=160)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    w, h, y = 1.98, 1.45, 1.75
    items = [("Cameras + LiDAR", "7 cameras\ncausal replay", "in"), ("Depth", "LiDAR where it has\nreturns, depth\nmodel elsewhere", "geo"),
             ("Streaming 3D map", "static world,\nmoving objects,\ncar completion", "map"),
             ("Render", "virtual camera,\nfill, sky, own car", "ren"), ("Repair pass", "one diffusion\nstep", "fin"),
             ("Temporal history", "previous output\nreprojected\nand blended", "fin")]
    bs = [box(ax, 0.15 + i * 2.15, y, w, h, t, b, k) for i, (t, b, k) in enumerate(items)]
    for a, b in zip(bs, bs[1:]):
        arrow(ax, right(a), left(b))
    out = box(ax, 0.15 + 5 * 2.15, 0.15, w, 0.9, "Video frame", "", "out")
    arrow(ax, bottom(bs[5]), top(out))
    world = box(ax, 0.15 + 2 * 2.15, 0.15, w, 0.9, "Saved world", "", "out")
    viewer = box(ax, 0.15 + 3 * 2.15, 0.15, w, 0.9, "Browser viewer", "", "out")
    arrow(ax, bottom(bs[2]), top(world))
    arrow(ax, right(world), left(viewer))
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def detail(path):
    fig, ax = plt.subplots(figsize=(13, 10.6), dpi=150)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 10.6)
    ax.axis("off")

    def band(y, h, label):
        ax.add_patch(FancyBboxPatch((0.1, y), 12.8, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#fafbfc", ec="#cbd2d9", lw=1))
        ax.text(12.7, y + h - 0.1, label, ha="right", va="top", fontsize=10, color=LINE, fontweight="bold")

    w, h = 2.9, 1.25
    xs = [0.45, 3.55, 6.65, 9.75]
    band(9.0, 1.5, "Input, strictly causal")
    hb = box(ax, 3.3, 9.12, 6.4, 1.0, "Replay harness",
             "7 cameras, LiDAR sweep, ego pose, 3D boxes; only frames with timestamp ≤ now", "in")
    band(6.85, 1.95, "1  Geometry per camera")
    g = [box(ax, xs[0], 7.0, w, h, "LiDAR depth", "6 sweeps, motion\ncompensated, densified", "geo"),
         box(ax, xs[1], 7.0, w, h, "Depth model", "fills what the LiDAR\ncannot see", "geo"),
         box(ax, xs[2], 7.0, w, h, "Pixel filters", "sky test, glass planes,\ndepth edges, thin things", "geo"),
         box(ax, xs[3], 7.0, w, h, "Camera matching", "one brightness gain\nper camera", "geo")]
    band(4.7, 1.95, "2  Streaming 3D map on the GPU")
    m = [box(ax, xs[0], 4.85, w, h, "Static world", "2.5 cm voxels, best view kept,\nroad keeps its clean view", "map"),
         box(ax, xs[1], 4.85, w, h, "Clean-up", "free-space carving, sky\nvotes, isolated points", "map"),
         box(ax, xs[2], 4.85, w, h, "Moving objects", "points in each object's\nbox frame, short memory", "map"),
         box(ax, xs[3], 4.85, w, h, "Vehicle completion", "body shape under sparse\npoints, own paint colour", "map")]
    band(2.55, 1.95, "3  Render from the virtual camera")
    r = [box(ax, xs[0], 2.7, w, h, "Point splat rasteriser", "colour, coverage, depth", "ren"),
         box(ax, xs[1], 2.7, w, h, "Fill", "loose dots out, unseen road\ncontinues, sky panorama", "ren"),
         box(ax, xs[2], 2.7, w, h, "Own car", "shaded 3D body lit\nby the real sky", "ren")]
    band(0.4, 1.95, "4  Final picture")
    f = [box(ax, xs[0], 0.55, w, h, "Repair pass", "Difix, one diffusion step", "fin"),
         box(ax, xs[1], 0.55, w, h, "Temporal history", "own previous output, reprojected\nby depth, pose, box motion", "fin"),
         box(ax, xs[2], 0.55, w, h, "Video frame", "composite with the\ncamera strip", "out"),
         box(ax, xs[3], 0.55, w, h, "Browser viewer", "saved world: orbit,\nheight, distance, time", "out")]
    arrow(ax, (hb[0] + 1.2, hb[1]), top(g[0]))
    arrow(ax, bottom(hb), top(g[1]), rad=0.0)
    for a, b in ((g[0], g[1]), (g[1], g[2]), (g[2], g[3])):
        arrow(ax, right(a), left(b))
    arrow(ax, bottom(g[3]), (m[3][0] + m[3][2] / 2, 6.72), style="-")
    ax.plot([m[0][0] + w / 2, m[3][0] + w / 2], [6.72, 6.72], color=LINE, lw=1.3)
    arrow(ax, (m[0][0] + w / 2, 6.72), top(m[0]))
    arrow(ax, (m[2][0] + w / 2, 6.72), top(m[2]))
    arrow(ax, right(m[0]), left(m[1]))
    arrow(ax, right(m[2]), left(m[3]))
    ax.plot([m[1][0] + w / 2, m[1][0] + w / 2], [m[1][1], 4.57], color=LINE, lw=1.3)
    ax.plot([m[3][0] + w / 2, m[3][0] + w / 2], [m[3][1], 4.57], color=LINE, lw=1.3)
    ax.plot([r[0][0] + w / 2, m[3][0] + w / 2], [4.57, 4.57], color=LINE, lw=1.3)
    arrow(ax, (r[0][0] + w / 2, 4.57), top(r[0]))
    arrow(ax, right(r[0]), left(r[1]))
    arrow(ax, right(r[1]), left(r[2]))
    ax.plot([r[2][0] + w / 2, r[2][0] + w / 2], [r[2][1], 2.42], color=LINE, lw=1.3)
    ax.plot([f[0][0] + w / 2, r[2][0] + w / 2], [2.42, 2.42], color=LINE, lw=1.3)
    arrow(ax, (f[0][0] + w / 2, 2.42), top(f[0]))
    arrow(ax, right(f[0]), left(f[1]))
    arrow(ax, right(f[1]), left(f[2]))
    ax.plot([m[3][0] + w + 0.12, m[3][0] + w + 0.12], [5.4, 1.2], color=LINE, lw=1.3, ls="--")
    ax.plot([m[3][0] + w, m[3][0] + w + 0.12], [5.4, 5.4], color=LINE, lw=1.3, ls="--")
    arrow(ax, (m[3][0] + w + 0.12, 1.2), right(f[3]), ls="--")
    ax.text(m[3][0] + w + 0.2, 3.4, "saved\nworld", ha="left", fontsize=8, color=LINE, style="italic")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    overview("docs/reference/pipeline_overview.png")
    detail("docs/reference/pipeline_detail.png")
