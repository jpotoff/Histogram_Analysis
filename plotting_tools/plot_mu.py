#!/usr/bin/env python3
"""Plot mu1 vs mu2 of the phase-coexistence line (phase.dat) with the histogram state points.

Usage: python3 plot_mu.py [-i phase.dat] [-H his*a.dat ...] [-p mu.png] [--no-labels] [--show]

Histograms whose temperature differs from the phase.dat temperature are drawn as open symbols.
"""
import argparse
import glob
import re

import numpy as np

# Column indices in phase.dat
T, MU1, MU2 = 0, 1, 2

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("-i", "--input", default="phase.dat")
parser.add_argument("-H", "--histograms", nargs="+",
                    help="histogram files (default: his*a.dat)")
parser.add_argument("-p", "--plot", default="mu.png")
parser.add_argument("--no-labels", action="store_true",
                    help="do not annotate points with the histogram number")
parser.add_argument("--show", action="store_true",
                    help="also display the plot in a window")
args = parser.parse_args()

import matplotlib
if not args.show:
    matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt


def hist_key(f):
    m = re.search(r"his(\d+)", f)
    return int(m.group(1)) if m else 0


# phase.dat: one coexistence line, sorted along mu2
data = np.unique(np.loadtxt(args.input, comments="#", ndmin=2), axis=0)
data = data[np.argsort(data[:, MU2])]
T_phase = data[0, T]

# histograms: first line is "T ncomp mu1 mu2 ..."
files = args.histograms or sorted(glob.glob("his*a.dat"), key=hist_key)
hist = []
for f in files:
    with open(f) as fh:
        tok = fh.readline().split()
    hist.append((f, float(tok[0]), float(tok[2]), float(tok[3])))

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(data[:, MU2], data[:, MU1], "-", color="C0", lw=2,
        label=f"phase.dat (T = {T_phase:g} K)")

same = [h for h in hist if abs(h[1] - T_phase) < 0.1]
diff = [h for h in hist if abs(h[1] - T_phase) >= 0.1]
if same:
    ax.plot([h[3] for h in same], [h[2] for h in same], "o", color="C3",
            ls="none", label=f"histograms (T = {T_phase:g} K)")
if diff:
    ax.plot([h[3] for h in diff], [h[2] for h in diff], "o", mfc="none",
            color="C2", ls="none", label="histograms (other T)")

if not args.no_labels:
    labels = {}  # merge labels of histograms at the same (mu1, mu2)
    for f, t, mu1, mu2 in hist:
        lbl = str(hist_key(f))
        if abs(t - T_phase) >= 0.1:
            lbl += f" ({t:g} K)"
        labels.setdefault((mu2, mu1), []).append(lbl)
    for (mu2, mu1), lbls in labels.items():
        ax.annotate(", ".join(lbls), (mu2, mu1), xytext=(4, 4),
                    textcoords="offset points", fontsize=8)

ax.set_xlabel(r"$\mu_2$ (K)")
ax.set_ylabel(r"$\mu_1$ (K)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(args.plot, dpi=200)
print(f"Wrote {args.plot} ({len(data)} phase points, {len(hist)} histograms)")

if args.show:
    plt.show()
