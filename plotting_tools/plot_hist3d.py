#!/usr/bin/env python3
"""3D plot of the GCMC histograms at one temperature in (N1, N2) space, with coexistence points.

Usage: python3 plot_hist3d.py [-T 413.15] [-H his*a.dat ...] [-i phase.dat | --no-phase]
                              [-p hist3d.png] [-z log|prob|peak] [--decades 2] [--bin W]
                              [--view ELEV AZIM] [--no-ties] [--no-labels] [--show]

Every histogram whose header temperature matches -T is normalized on its own to a
probability per (N1, N2) state, P(N1, N2), so the relative heights are NOT the
reweighted (combined) distribution.  The vertical axis is
  log   log10 P, cut off --decades below the lowest histogram peak (default)
  prob  P itself; the narrow vapor peaks dwarf the liquid ones
  peak  P / P_max of each histogram, so all have height 1
Liquid and vapor coexistence points from phase.dat (mean N1, N2 of each phase) are
drawn on the floor of the plot, joined by tie lines.  They are skipped if the file
is missing or holds no points at this temperature.  --show opens a rotatable window.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

# Column indices in phase.dat
T, NL1, NL2, NG1, NG2 = 0, 5, 6, 7, 8

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("-T", "--temperature", type=float, default=413.15)
parser.add_argument("--ttol", type=float, default=0.1,
                    help="temperature matching tolerance in K (default: 0.1)")
parser.add_argument("-H", "--histograms", nargs="+",
                    help="histogram files (default: his*a.dat)")
parser.add_argument("-i", "--input", default="phase.dat")
parser.add_argument("--no-phase", action="store_true",
                    help="do not plot coexistence points")
parser.add_argument("-p", "--plot", default="hist3d.png")
parser.add_argument("-z", "--zscale", choices=("log", "prob", "peak"), default="log")
parser.add_argument("--decades", type=float, default=2,
                    help="log scale: decades shown below the lowest peak (default: 2)")
parser.add_argument("--bin", type=int,
                    help="bin width in molecules (default: chosen per histogram, "
                         "about 1/2 of its standard deviation)")
parser.add_argument("--names", nargs=2, default=["ethanol", "hexane"],
                    metavar=("NAME1", "NAME2"))
parser.add_argument("--view", nargs=2, type=float, default=[38, 40],
                    metavar=("ELEV", "AZIM"), help="viewing angles in degrees")
parser.add_argument("--no-ties", action="store_true", help="do not draw tie lines")
parser.add_argument("--no-labels", action="store_true",
                    help="do not label peaks with the histogram number")
parser.add_argument("--show", action="store_true",
                    help="also display the plot in a rotatable window")
args = parser.parse_args()
if args.bin is not None and args.bin < 1:
    parser.error("--bin must be at least 1")

import matplotlib
if not args.show:
    matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d
from matplotlib.colors import LinearSegmentedColormap, Normalize

INK, MUTED = "#191919", "#666666"
LIQ, VAP = "#f47230", "#00b894"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


def hist_key(f):
    m = re.search(r"his(\d+)", os.path.basename(f))
    return int(m.group(1)) if m else 0


def bin_edges(n, width):
    """Integer-aligned edges covering n, with one empty bin on either side."""
    lo = n.min() // width * width - width
    count = (n.max() - lo) // width + 2
    return lo - 0.5 + width * np.arange(count + 1)


def bin_width(n):
    return args.bin or max(1, int(round(n.std() / 2)))


# ---- histograms: header "T ncomp mu1 mu2 Lx Ly Lz", then N1 N2 E per sample
files = args.histograms or sorted(glob.glob("his*a.dat"), key=hist_key)
hist, available, boxes = [], set(), set()
for f in files:
    with open(f) as fh:
        head = fh.readline().split()
    if int(head[1]) != 2:
        sys.exit(f"{f}: expected 2 components, found {head[1]}")
    available.add(float(head[0]))
    if abs(float(head[0]) - args.temperature) > args.ttol:
        continue
    n1, n2 = np.loadtxt(f, skiprows=1, usecols=(0, 1), ndmin=2).T.round().astype(int)
    e1, e2 = bin_edges(n1, bin_width(n1)), bin_edges(n2, bin_width(n2))
    p = np.histogram2d(n1, n2, bins=(e1, e2))[0]
    p /= p.sum() * (e1[1] - e1[0]) * (e2[1] - e2[0])  # per (N1, N2) state
    boxes.add(tuple(float(v) for v in head[4:7]))
    hist.append(dict(id=hist_key(f), c1=(e1[1:] + e1[:-1]) / 2, c2=(e2[1:] + e2[:-1]) / 2,
                     p=p, mean=(n1.mean(), n2.mean()), mu=(float(head[2]), float(head[3]))))
if not hist:
    sys.exit(f"No histograms at T = {args.temperature:g} K; available: "
             + (", ".join(f"{t:g}" for t in sorted(available)) or "none"))
if len(boxes) > 1:
    print(f"Warning: histograms use different box sizes {sorted(boxes)}; "
          "their N1, N2 are not directly comparable")

# ---- coexistence points
phase = None
if not args.no_phase:
    if os.path.isfile(args.input):
        data = np.array([line.split() for line in open(args.input)
                         if line.strip() and not line.startswith("#")], dtype=float)
        if data.size:
            data = data[np.abs(data[:, T] - args.temperature) <= args.ttol]
        if data.size:
            phase = np.unique(data, axis=0)  # drop duplicate rows
            phase = phase[np.argsort(phase[:, NL1] / (phase[:, NL1] + phase[:, NL2]))]
        else:
            print(f"Note: no points at {args.temperature:g} K in {args.input}")
    else:
        print(f"Note: {args.input} not found; plotting histograms only")

# ---- heights
if args.zscale == "log":
    floor = np.log10(min(h["p"].max() for h in hist)) - args.decades
    zlabel = r"$\log_{10}\,P(N_1, N_2)$"
else:
    floor = 0.0
    zlabel = r"$P(N_1, N_2)$" + (r"$\,/\,P_{\max}$" if args.zscale == "peak" else "")
for h in hist:
    if args.zscale == "log":
        with np.errstate(divide="ignore"):
            h["z"] = np.maximum(np.log10(h["p"]), floor)
    else:
        h["z"] = h["p"] / (h["p"].max() if args.zscale == "peak" else 1)
top = max(h["z"].max() for h in hist)
norm = Normalize(floor, top)

# ---- plot
fig = plt.figure(figsize=(9, 7.5))
ax = fig.add_subplot(projection="3d", computed_zorder=False)
ax.view_init(*args.view)

# mplot3d has no real depth buffer: draw the histograms back to front
az = np.radians(args.view[1])
hist.sort(key=lambda h: h["mean"][0] * np.cos(az) + h["mean"][1] * np.sin(az))
for k, h in enumerate(hist):
    x, y = np.meshgrid(h["c1"], h["c2"], indexing="ij")
    z = h["z"]
    corners = np.stack([z[:-1, :-1], z[1:, :-1], z[:-1, 1:], z[1:, 1:]])
    colors = BLUES(norm(corners.mean(axis=0)))
    colors[..., 3] = np.where(corners.max(axis=0) > floor, 0.65, 0)  # hide empty cells
    face = np.zeros(z.shape + (4,))
    face[:-1, :-1] = colors
    ax.plot_surface(x, y, z, facecolors=face, rstride=1, cstride=1, shade=False,
                    linewidth=0, antialiased=False, zorder=2 + k / len(hist))
    i, j = np.unravel_index(z.argmax(), z.shape)
    h["peak"] = (h["c1"][i], h["c2"][j], z[i, j])

if phase is not None:
    base = np.full(len(phase), floor)
    if not args.no_ties:
        for r in phase:
            ax.plot([r[NL1], r[NG1]], [r[NL2], r[NG2]], [floor, floor],
                    color=MUTED, lw=0.6, alpha=0.5, zorder=1)
    for a, b, color, marker, size, label in (
            (NL1, NL2, LIQ, "o", 6, "Coexisting liquid"),
            (NG1, NG2, VAP, "D", 4, "Coexisting vapor")):
        ax.plot(phase[:, a], phase[:, b], base, color=color, lw=1.5, marker=marker,
                ms=size, mec="white", mew=0.4, label=label, zorder=5)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)

ax.set_xlim(left=0)
ax.set_ylim(bottom=0)
ax.set_zlim(floor, top)
ax.set_box_aspect((4, 4, 3), zoom=0.9)

if not args.no_labels:
    # one shared label for peaks that would overlap on the page at this view
    fig.canvas.draw()
    groups = []
    for h in sorted(hist, key=lambda h: -h["peak"][2]):
        px, py, _ = proj3d.proj_transform(*h["peak"], ax.get_proj())
        pos = ax.transData.transform((px, py)) * 72 / fig.dpi  # points
        for g in groups:
            if abs(pos[0] - g["pos"][0]) < 18 and abs(pos[1] - g["pos"][1]) < 60:
                g["ids"].append(h["id"])
                break
        else:
            groups.append(dict(pos=pos, peak=h["peak"], ids=[h["id"]]))
    for g in groups:
        x, y, z = g["peak"]
        ax.text(x, y, z + 0.03 * (top - floor), ", ".join(map(str, sorted(g["ids"]))),
                color=INK, fontsize=9, ha="center", va="bottom", zorder=6)
ax.set_xlabel(rf"$N_1$ ({args.names[0]})", labelpad=8)
ax.set_ylabel(rf"$N_2$ ({args.names[1]})", labelpad=8)
ax.set_zlabel(zlabel, labelpad=6)
ax.set_title(f"{args.names[0]} + {args.names[1]} histograms, T = {args.temperature:.2f} K",
             color=INK)
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.set_facecolor("white")
    axis._axinfo["grid"].update(color="#e4e4e4", linewidth=0.6)
fig.colorbar(plt.cm.ScalarMappable(norm, BLUES), ax=ax, shrink=0.55, pad=0.06, label=zlabel)
fig.savefig(args.plot, dpi=200)

print(f"{'his':>4s}{'mu1':>10s}{'mu2':>10s}{'<N1>':>9s}{'<N2>':>9s}{'P_max':>11s}")
for h in sorted(hist, key=lambda h: h["id"]):
    print(f"{h['id']:4d}{h['mu'][0]:10.1f}{h['mu'][1]:10.1f}"
          f"{h['mean'][0]:9.2f}{h['mean'][1]:9.2f}{h['p'].max():11.3e}")
print(f"Wrote {args.plot} ({len(hist)} histograms, "
      f"{0 if phase is None else len(phase)} coexistence points)")
if args.show:
    plt.show()
