#!/usr/bin/env python3
"""Read phase.dat, compute liquid/vapor mole fractions, write pxy.dat and plot P-x-y.

Usage: python3 plot_pxy.py [-i phase.dat] [-o pxy.dat] [-p pxy.png] [-c 1|2]
                           [-e pxy_expt.dat | --no-expt] [--show]
"""
import argparse
import os

import numpy as np

# Column indices in phase.dat
T, NL1, NL2, NG1, NG2, P = 0, 5, 6, 7, 8, 13

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("-i", "--input", default="phase.dat")
parser.add_argument("-o", "--output", default="pxy.dat")
parser.add_argument("-p", "--plot", default="pxy.png")
parser.add_argument("-c", "--component", type=int, choices=(1, 2), default=1,
                    help="component on the x-axis of the plot (default: 1)")
parser.add_argument("--names", nargs=2, default=["ethanol", "hexane"],
                    metavar=("NAME1", "NAME2"))
parser.add_argument("-e", "--expt", default="pxy_expt.dat",
                    help="experimental data, columns P(bar) x1 y1 (default: pxy_expt.dat; "
                         "skipped if the file is missing)")
parser.add_argument("--no-expt", action="store_true",
                    help="do not plot experimental data")
parser.add_argument("--show", action="store_true",
                    help="also display the plot in a window")
args = parser.parse_args()

import matplotlib
if not args.show:
    matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt

data = np.unique(np.loadtxt(args.input, comments="#", ndmin=2), axis=0)  # drop duplicate rows

x1 = data[:, NL1] / (data[:, NL1] + data[:, NL2])  # liquid
y1 = data[:, NG1] / (data[:, NG1] + data[:, NG2])  # vapor

# Sort by liquid composition, not pressure: with an azeotrope, P is not
# monotonic across the diagram and a P-sort zigzags between the two branches.
order = np.argsort(x1, kind="stable")
data, x1, y1 = data[order], x1[order], y1[order]
pressure = data[:, P]

np.savetxt(
    args.output,
    np.column_stack([pressure, x1, y1, 1 - x1, 1 - y1]),
    fmt="%12.4f" + "%12.6f" * 4,
    header=f"component 1 = {args.names[0]}, component 2 = {args.names[1]}; "
           "x = liquid, y = vapor\n"
           + "".join(f"{h:>12s}" for h in ("P(bar)", "x1", "y1", "x2", "y2"))[2:],
)



def load_expt(path):
    """Read P, x1, y1 columns, skipping comment and non-numeric header lines."""
    rows = []
    with open(path) as f:
        for line in f:
            fields = line.split("#", 1)[0].split()
            try:
                rows.append([float(v) for v in fields[:3]])
            except ValueError:
                continue  # column-name header
    rows = [r for r in rows if len(r) == 3]
    return np.array(rows).reshape(-1, 3)


expt = None
if not args.no_expt:
    if os.path.isfile(args.expt):
        expt = load_expt(args.expt)
    else:
        print(f"Note: {args.expt} not found; plotting simulation only")

x, y = (x1, y1) if args.component == 1 else (1 - x1, 1 - y1)
name = args.names[args.component - 1]

fig, ax = plt.subplots(figsize=(6, 5))
sim_style = dict(color="red", lw=2, marker="D", ms=6, mfc="red", mec="black",
                 mew=1, clip_on=False, zorder=2)
ax.plot(x, pressure, label="Simulation", **sim_style)  # liquid (bubble) branch
ax.plot(y, pressure, **sim_style)                      # vapor (dew) branch
if expt is not None and len(expt):
    ex, ey = expt[:, 1], expt[:, 2]
    if args.component == 2:
        ex, ey = 1 - ex, 1 - ey
    expt_style = dict(ls="none", marker="o", ms=6, color="black",
                      clip_on=False, zorder=3)
    ax.plot(ex, expt[:, 0], label="Experiment", **expt_style)
    ax.plot(ey, expt[:, 0], **expt_style)
ax.set_xlim(0, 1)
ax.set_xlabel(f"Mole fraction {name}")
ax.set_ylabel("Pressure (bar)")
temps = np.unique(data[:, T])
if temps.size == 1:
    ax.set_title(f"{args.names[0]} + {args.names[1]}, T = {temps[0]:.2f} K")
ax.grid(alpha=0.25)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(args.plot, dpi=300)
print(f"Wrote {args.output} and {args.plot} ({len(pressure)} points"
      + (f", {len(expt)} experimental" if expt is not None else "") + ")")
if args.show:
    plt.show()
