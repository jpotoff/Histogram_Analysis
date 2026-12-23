#!/usr/bin/env python3
"""2D color map of the GCMC histograms at one temperature in (N1, N2) space, with coexistence points.

Usage: python3 plot_hist2d.py [-T 413.15] [-H his*a.dat ...] [-i phase.dat | --no-phase]
                              [-p hist2d.png] [-z peak|log] [--bin 2] [--contain 0.9]
                              [--zoom N1MAX N2MAX | --no-zoom] [--ties]
                              [--mu-axes runs|scale|none] [--show]
                              [--predict] [--target N1 N2 ...] [--min-overlap 0.1]

Left panel: all histograms.  Right panel: the low-N (vapor) corner, one-molecule bins.
Color is each histogram's own probability, relative to its maximum (-z peak, default)
or as log10 P(N1, N2) (-z log).  Where histograms overlap the largest value is shown;
this is NOT the reweighted (combined) distribution.  The thin outline of each
histogram encloses a fraction --contain of its samples, so crossing outlines mean
overlapping runs.  Coexistence points are the mean N1, N2 of each phase in phase.dat;
they are skipped if the file is missing or has no points at this temperature.

The top and right axes give the chemical potentials of the histograms: each run outlined
in the panel has a tick at its mean N1 (top) labeled with its mu1, and at its mean N2
(right) labeled with its mu2.  Interpolating between ticks estimates mu for a new run
that lies along the same band of runs; --target N1 N2 calculates it by reweighting.
--mu-axes scale instead labels round mu values along the coexistence line of phase.dat
(liquid left, vapor right), to be read from points on that line.
--mu-axes none (or --no-mu) leaves these axes out.

--predict suggests chemical potentials for new runs and draws them (A, B, ...):
  1. Runs of the same phase are ordered by composition.  Neighbors sharing less than
     --min-overlap of their samples are a gap, to be filled at the composition midway
     between them.
  2. The existing histograms, combined with the weights phase.cpp solved
     (input_fsp2.dat), are reweighted to find the mu1, mu2 that give this composition
     with the other phase holding a probability of exactly --pother.  That is the
     smallest safe offset from coexistence, so the run samples the coexistence line
     as centrally as possible.
  3. mu is rounded to --round K, never letting the other phase exceed --pother, and
     the outline predicted there is drawn dashed.
--target N1 N2 (repeatable) instead finds the mu whose mean is exactly N1, N2; that
fixes the offset too, and a warning is printed if it is smaller than the safe one.
The suggestions strengthen overlap; whether runs are NEEDED for the coexistence line
is what predict_next.py decides.  Needs predict_next.py and phinput.idat as well.

The code runs from top to bottom: options, then 1. read the data, 2. choose the panel
ranges, 3. suggest runs, 4. drawing functions, 5. build the figure, 6. place the labels,
7. write the files.  mu is in K (mu / k_B) throughout; component 1 and 2 are --names.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter

FIGURE_SCALE = 0.9  # overall size of the plot; text keeps its size

# Column numbers in phase.dat (counted from 0); N is the mean number of molecules
TEMPERATURE, MU1, MU2 = 0, 1, 2
N1_LIQUID, N2_LIQUID, N1_VAPOR, N2_VAPOR = 5, 6, 7, 8

# ---- command line options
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
parser.add_argument("-p", "--plot",
                    help="default: hist2d.png, or hist2d_next.png with --predict")
parser.add_argument("-z", "--zscale", choices=("peak", "log"), default="peak")
parser.add_argument("--bin", type=int, default=2,
                    help="bin width in molecules, left panel (default: 2)")
parser.add_argument("--contain", type=float, default=0.9,
                    help="fraction of samples inside each outline (default: 0.9)")
parser.add_argument("--zoom", nargs=2, type=float, metavar=("N1MAX", "N2MAX"),
                    help="range of the right panel (default: fits the vapor)")
parser.add_argument("--no-zoom", action="store_true", help="left panel only")
parser.add_argument("--ties", action="store_true", help="draw tie lines")
parser.add_argument("--mu-axes", choices=("runs", "scale", "none"), default="runs",
                    help="top and right axes: mu of the histograms (default), "
                         "round mu values along coexistence, or none")
parser.add_argument("--no-mu", action="store_const", const="none", dest="mu_axes",
                    help="same as --mu-axes none")
parser.add_argument("--names", nargs=2, default=["ethanol", "hexane"],
                    metavar=("NAME1", "NAME2"))
parser.add_argument("--predict", action="store_true",
                    help="suggest mu1, mu2 for runs that fill gaps between histograms")
parser.add_argument("--target", nargs=2, type=float, action="append",
                    metavar=("N1", "N2"),
                    help="suggest mu1, mu2 for a run centered here (implies --predict)")
parser.add_argument("--min-overlap", type=float, default=0.1,
                    help="neighbors sharing less than this fraction are a gap (default: 0.1)")
parser.add_argument("--pother", type=float, default=1e-5,
                    help="largest probability of the other phase at a suggested run; "
                         "sets the offset from coexistence (default: 1e-5)")
parser.add_argument("--round", type=float, default=5,
                    help="round suggested mu to this many K (default: 5)")
parser.add_argument("-o", "--output", default="suggested_runs.dat",
                    help="table of suggested runs (default: suggested_runs.dat)")
parser.add_argument("--show", action="store_true",
                    help="also display the plot in a window")
args = parser.parse_args()

# defaults that depend on other options, and checks
args.predict = args.predict or bool(args.target)
args.plot = args.plot or ("hist2d_next.png" if args.predict else "hist2d.png")
if not 0 < args.pother < 0.5:
    parser.error("--pother must be between 0 and 0.5")
if args.round <= 0:
    parser.error("--round must be positive")
if args.bin < 1:
    parser.error("--bin must be at least 1")
if not 0 < args.contain < 1:
    parser.error("--contain must be between 0 and 1")

# matplotlib is imported only now, because --show decides whether it needs a display
import matplotlib
if not args.show:
    matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from matplotlib.patheffects import withStroke

INK, MUTED = "#191919", "#666666"  # text and emphasis; outlines and secondary marks
LIQUID_COLOR, VAPOR_COLOR = "#f47230", "#00b894"
RUN_COLOR = "#257de0"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
MINUS = "\u2212"  # typographic minus sign, as matplotlib uses on its own axes
POINTS_PER_INCH = 72  # label offsets are in points, matplotlib positions in pixels


# ======================================================================
# 1. Read the histograms and the coexistence points
# ======================================================================
# Each run is a dictionary.  Existing runs have
#   id          number in the file name (his12a.dat -> 12)
#   n1, n2      molecule numbers of every sample (integer arrays)
#   mu1, mu2    chemical potentials the run was done at, in K
# suggest_runs() adds "mean" and "liquid" to these, and returns suggested runs, which
# have a "name" (A, B, ...) instead of an id, and a "weights" array for their samples.

def histogram_number(path):
    """Run number in a histogram file name, e.g. 12 for his12a.dat."""
    match = re.search(r"his(\d+)", os.path.basename(path))
    return int(match.group(1)) if match else 0


# File format: header "T ncomp mu1 mu2 Lx Ly Lz", then one line "N1 N2 E" per sample
histogram_files = args.histograms or sorted(glob.glob("his*a.dat"), key=histogram_number)
existing_runs, available_temperatures, box_sizes = [], set(), set()
for path in histogram_files:
    with open(path) as file:
        header = file.readline().split()
    if int(header[1]) != 2:
        sys.exit(f"{path}: expected 2 components, found {header[1]}")
    available_temperatures.add(float(header[0]))
    if abs(float(header[0]) - args.temperature) > args.ttol:
        continue  # run at another temperature
    counts = np.loadtxt(path, skiprows=1, usecols=(0, 1), ndmin=2).round().astype(int)
    box_sizes.add(tuple(float(length) for length in header[4:7]))
    existing_runs.append(dict(id=histogram_number(path), n1=counts[:, 0], n2=counts[:, 1],
                              mu1=float(header[2]), mu2=float(header[3])))
if not existing_runs:
    sys.exit(f"No histograms at T = {args.temperature:g} K; available: "
             + (", ".join(f"{t:g}" for t in sorted(available_temperatures)) or "none"))
if len(box_sizes) > 1:
    print(f"Warning: histograms use different box sizes {sorted(box_sizes)}; "
          "their N1, N2 are not directly comparable")

# Coexistence points: rows of phase.dat at this temperature, sorted by the mole fraction
# of component 1 in the liquid.  None if there are none.
coexistence = None
if not args.no_phase:
    if os.path.isfile(args.input):
        with open(args.input) as file:
            rows = np.array([line.split() for line in file
                             if line.strip() and not line.startswith("#")], dtype=float)
        if rows.size:
            rows = rows[np.abs(rows[:, TEMPERATURE] - args.temperature) <= args.ttol]
        if rows.size:
            coexistence = np.unique(rows, axis=0)  # drop duplicate rows
            n1_liquid, n2_liquid = coexistence[:, N1_LIQUID], coexistence[:, N2_LIQUID]
            coexistence = coexistence[np.argsort(n1_liquid / (n1_liquid + n2_liquid))]
        else:
            print(f"Note: no points at {args.temperature:g} K in {args.input}")
    else:
        print(f"Note: {args.input} not found; plotting histograms only")

if args.mu_axes == "scale" and (coexistence is None or len(coexistence) < 3):
    print("Note: no coexistence line for a continuous mu scale; marking the runs' mu instead")
    args.mu_axes = "runs"


# ======================================================================
# 2. Choose the ranges of the two panels
# ======================================================================
# Left panel: everything, with a 4% margin.  [N1 maximum, N2 maximum]
full_limits = [max(run[key].max() for run in existing_runs) * 1.04 for key in ("n1", "n2")]

# Right panel: the runs with a small total N compared with the densest run (the vapor)
mean_totals = [np.mean(run["n1"] + run["n2"]) for run in existing_runs]
low_n_runs = [run for run, total in zip(existing_runs, mean_totals)
              if total < 0.2 * max(mean_totals)]
zoom_limits = args.zoom
if zoom_limits is None and low_n_runs and len(low_n_runs) < len(existing_runs):
    zoom_limits = [max(np.percentile(run[key], 99.5) for run in low_n_runs) + 2
                   for key in ("n1", "n2")]
if args.no_zoom:
    zoom_limits = None  # no right panel


# ======================================================================
# 3. Suggest chemical potentials for new runs (--predict, --target)
# ======================================================================
def overlap(run_a, run_b):
    """Fraction of samples two runs share: sum of min(P_a, P_b) over bins."""
    edges = []
    for key in ("n1", "n2"):
        # bins half a standard deviation wide: fine enough to resolve the peaks,
        # coarse enough that noise does not reduce the overlap
        width = max(1, int(round(min(run_a[key].std(), run_b[key].std()) / 2)))
        edges.append(np.arange(-0.5, max(run_a[key].max(), run_b[key].max()) + width + 1,
                               width))
    prob_a, prob_b = (np.histogram2d(run["n1"], run["n2"], bins=edges)[0] / len(run["n1"])
                      for run in (run_a, run_b))
    return np.minimum(prob_a, prob_b).sum()


def suggest_runs():
    """Runs aimed at --target points, or at gaps between neighboring histograms."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import predict_next  # only needed here; reads the weights solved by phase.cpp
    temperature = args.temperature

    # The line N1 = cut_n1 + cut_slope * N2 separates liquid (above) from vapor (below)
    cut_n1, cut_slope = predict_next.cut_for(predict_next.read_cuts("."), temperature)
    # Samples of ALL histograms (N1, N2, E), at every temperature, with ln of the
    # combined sampling density of each sample (lnden)
    samples = predict_next.Histograms(".")
    sample_is_liquid = samples.N1 >= cut_n1 + cut_slope * samples.N2

    def reweight(mu, liquid):
        """Properties of a run at mu that stays in one phase (liquid: True or False).

        Returns the weight of each sample, the mean [N1, N2], the covariance matrix of
        N1 and N2, ln(probability of this phase / probability of the other phase), and
        the mean [N1, N2] of the other phase.
        """
        # multiple histogram reweighting: weight = exp[(-E + mu1 N1 + mu2 N2)/T] / density
        log_weights = ((-samples.E + mu[0] * samples.N1 + mu[1] * samples.N2) / temperature
                       - samples.lnden)
        in_this_phase = sample_is_liquid == liquid
        weights, log_probability = [], []
        for in_phase in (in_this_phase, ~in_this_phase):
            # subtract the largest exponent first, so that exp() cannot overflow
            largest = log_weights[in_phase].max()
            phase_weights = np.where(in_phase, np.exp(np.minimum(log_weights - largest, 0)), 0)
            log_probability.append(largest + np.log(phase_weights.sum()))
            weights.append(phase_weights / phase_weights.sum())
        mean, other_mean = (np.array([w @ samples.N1, w @ samples.N2]) for w in weights)
        covariance = np.cov(samples.N1, samples.N2, aweights=weights[0])
        log_ratio = log_probability[0] - log_probability[1]
        return weights[0], mean, covariance, log_ratio, other_mean

    def coexistence_offset(mu, liquid):
        """K by which both mu must shift together to reach coexistence (negative if
        the run is on the wrong side of it), and the mean [N1, N2] of this phase there."""
        shift = 0.0
        # Newton iteration for log_ratio = 0:
        # d(log_ratio) / d(shift) = (difference in total N between the phases) / T
        for _ in range(50):
            _, mean, _, log_ratio, other_mean = reweight(mu - shift, liquid)
            step = log_ratio * temperature / (mean - other_mean).sum()
            shift += np.clip(step, -40, 40)
            if abs(step) < 0.01:
                break
        return shift if liquid else -shift, mean

    # ln(probability ratio) at which the other phase has a probability of exactly --pother
    safe_log_ratio = np.log(1 / args.pother - 1)

    # --- Where should the new runs go?
    # Each goal: (target [N1, N2], starting guess (mu1, mu2), liquid?, reason)
    goals = []
    for run in existing_runs:
        run["mean"] = np.array([run["n1"].mean(), run["n2"].mean()])
        run["liquid"] = run["mean"][0] >= cut_n1 + cut_slope * run["mean"][1]
    if args.target:
        for target in args.target:
            liquid = target[0] >= cut_n1 + cut_slope * target[1]
            same_phase = [run for run in existing_runs if run["liquid"] == liquid]
            if not same_phase:
                sys.exit(f"no {'liquid' if liquid else 'vapor'} runs to predict from")
            # start from the mu of the closest existing run
            nearest = min(same_phase, key=lambda run: np.sum((run["mean"] - target) ** 2))
            goals.append((np.array(target), (nearest["mu1"], nearest["mu2"]), liquid,
                          "chosen target"))
    else:
        print("Overlap of neighboring runs:")
        for liquid in (True, False):
            # neighbors are consecutive in mole fraction, within one phase
            by_composition = sorted((run for run in existing_runs if run["liquid"] == liquid),
                                    key=lambda run: run["mean"][0] / run["mean"].sum())
            for run_a, run_b in zip(by_composition, by_composition[1:]):
                shared = overlap(run_a, run_b)
                is_gap = shared < args.min_overlap
                print(f"  {'liquid' if liquid else 'vapor':6s} {run_a['id']:3d} -{run_b['id']:3d}"
                      f"  {100 * shared:5.1f}%" + ("  <-- gap" if is_gap else ""))
                if is_gap:
                    # aim, and start, midway between the two runs
                    goals.append(((run_a["mean"] + run_b["mean"]) / 2,
                                  ((run_a["mu1"] + run_b["mu1"]) / 2,
                                   (run_a["mu2"] + run_b["mu2"]) / 2),
                                  liquid,
                                  f"gap {run_a['id']}-{run_b['id']} "
                                  f"({100 * shared:.0f}% overlap)"))

    # --- Which mu1, mu2 reach each goal?
    suggestions = []
    for target, mu, liquid, reason in goals:
        # Newton iteration for the two unknowns mu1, mu2.  The derivatives follow from
        # the fluctuations: d<N_i> / d(mu_j) = covariance(N_i, N_j) / T
        mu, converged = np.array(mu, float), False
        for _ in range(100):
            _, mean, covariance, log_ratio, other_mean = reweight(mu, liquid)
            if args.target:
                # two conditions: <N1> and <N2> equal the target
                error, jacobian = target - mean, covariance / temperature
            else:
                # two conditions: the target's composition (no component of the mean
                # perpendicular to the target direction), at the safe probability ratio
                perpendicular = np.array([target[1], -target[0]]) / target.sum()
                error = np.array([-perpendicular @ mean, safe_log_ratio - log_ratio])
                jacobian = np.array([perpendicular @ covariance,
                                     mean - other_mean]) / temperature
            try:
                step = np.linalg.solve(jacobian, error)
            except np.linalg.LinAlgError:
                break
            if not np.isfinite(step).all():
                break
            mu += step * min(1, 40 / max(np.abs(step).max(), 1e-12))  # at most 40 K a step
            if np.abs(step).max() < 0.01:
                converged = True
                break
        if not converged:
            print(f"Warning: no mu found for N1, N2 = {target[0]:.1f}, {target[1]:.1f}; "
                  "it is too far from the existing data")
            continue

        # Round mu to multiples of --round
        if args.target:
            mu = np.round(mu / args.round) * args.round
        else:
            # nearest rounded state that still keeps the other phase below --pother
            rounded_down = np.floor(mu / args.round)
            candidates = [(rounded_down + (i, j)) * args.round
                          for i in (-1, 0, 1, 2) for j in (-1, 0, 1, 2)]
            candidates.sort(key=lambda candidate: np.sum((candidate - mu) ** 2))
            mu = next(candidate for candidate in candidates
                      if reweight(candidate, liquid)[3] >= safe_log_ratio)

        # Predict what the run at the rounded mu will look like
        weights, mean, covariance, log_ratio, _ = reweight(mu, liquid)
        offset, coexistence_mean = coexistence_offset(mu, liquid)
        other_probability = 1 / (1 + np.exp(min(log_ratio, 700)))  # 700: avoid overflow
        to_coexistence = coexistence_mean - mean
        used = weights > 0  # samples of this phase
        suggestion = dict(
            name=chr(ord("A") + len(suggestions) % 26), mu1=mu[0], mu2=mu[1],
            reason=reason, phase="liquid" if liquid else "vapor",
            other_probability=other_probability, offset=offset,
            # distance from the coexistence point in standard deviations of the run
            sigmas=np.sqrt(to_coexistence @ np.linalg.solve(covariance, to_coexistence)),
            # number of equally weighted samples that would be as informative
            effective_samples=1 / (weights @ weights),
            mean=mean, weights=weights[used],
            n1=samples.N1[used].round().astype(int), n2=samples.N2[used].round().astype(int))
        suggestions.append(suggestion)
        if suggestion["effective_samples"] < 5000:
            print(f"Warning: {suggestion['name']} rests on only "
                  f"{suggestion['effective_samples']:.0f} effective "
                  "samples; treat its mu as a rough guess")
        if log_ratio < safe_log_ratio:
            print(f"Warning: {suggestion['name']} is too close to, or past, coexistence "
                  f"(other phase holds {other_probability:.1e} of the probability; "
                  f"limit {args.pother:g})")
    return suggestions


suggested_runs = suggest_runs() if args.predict else []


# ======================================================================
# 4. Drawing functions
# ======================================================================
# Labels can only be kept from overlapping once the final layout is known, so these
# functions store them in the lists below; section 6 puts them in place.
run_labels = []       # (ax, [(x, y, text), ...]): run numbers at the outlines
mu_panel_labels = []  # (ax, [(x, y, text), ...]): run numbers in the mu1-mu2 panel
mu_axis_labels = []   # (ax, axis_index, [(position, label), ...]): --mu-axes runs
mu_scale_axes = []    # arguments for set_scale_ticks(): --mu-axes scale
# Throughout, axis_index is 0 for N1 / mu1 (top axis) and 1 for N2 / mu2 (right axis).

WHITE_HALO = [withStroke(linewidth=2.5, foreground="white")]  # keeps text readable on color


def draw_histograms(ax, bin_width, limits, outlined_runs):
    """Color map of all existing runs; outlines and numbers for outlined_runs only."""
    # --- color map: largest value of any run in each bin
    edges = [np.arange(-0.5, maximum + bin_width + 1, bin_width) for maximum in full_limits]
    largest = np.zeros([len(axis_edges) - 1 for axis_edges in edges])
    for run in existing_runs:
        counts = np.histogram2d(run["n1"], run["n2"], bins=edges)[0]
        probability = counts / (len(run["n1"]) * bin_width**2)  # per (N1, N2) state
        largest = np.maximum(largest, probability / probability.max()
                             if args.zscale == "peak" else probability)
    colors = np.ma.masked_equal(largest, 0)  # empty bins stay white
    if args.zscale == "log":
        colors, color_range = np.ma.log10(colors), dict(vmin=-5, vmax=-1)
    else:
        color_range = dict(vmin=0, vmax=1)
    color_mesh = ax.pcolormesh(*edges, colors.T, cmap=BLUES, rasterized=True, **color_range)

    # --- outlines.  Suggested vapor runs go in the zoomed panel, liquid ones in the main one
    is_zoom_panel = outlined_runs is zoom_runs
    suggested_here = [run for run in suggested_runs
                      if (run["phase"] == "vapor") == is_zoom_panel or not zoom_limits]
    labels = []
    for run in [*outlined_runs, *suggested_here]:
        is_suggested = "weights" in run
        n_samples = len(run["n1"])
        weights = run["weights"] if is_suggested else np.full(n_samples, 1 / n_samples)
        # probability of every (N1, N2), lightly smoothed so that the outline is not ragged
        unit_edges = [np.arange(-0.5, maximum + 2) for maximum in full_limits]
        density = np.histogram2d(run["n1"], run["n2"], bins=unit_edges, weights=weights)[0]
        smoothing = [0.35 * np.sqrt(np.cov(run[key], aweights=weights)) for key in ("n1", "n2")]
        density = gaussian_filter(density, smoothing, mode="reflect")
        # Contour level that encloses a fraction --contain of the samples: sort them by
        # density and find where the least dense (1 - contain) of them end
        sample_density = density[run["n1"], run["n2"]]
        order = np.argsort(sample_density)
        level = sample_density[order][np.searchsorted(np.cumsum(weights[order]),
                                                      1 - args.contain)]
        # repeat the N = 0 row and column at -0.5, so that outlines reach the axes
        density = np.pad(density, ((1, 0), (1, 0)), mode="edge")
        grid = [np.r_[-0.5, np.arange(size - 1)] for size in density.shape]
        contour = ax.contour(*grid, density.T, levels=[level],
                             colors=INK if is_suggested else MUTED,
                             linewidths=2 if is_suggested else 0.8,
                             linestyles="--" if is_suggested else "-",
                             zorder=4 if is_suggested else 2)
        # number at the outline's far side from the origin, clear of the coexistence line
        outline = np.concatenate(contour.allsegs[0])
        farthest = np.argmax(outline[:, 0] / limits[0] + outline[:, 1] / limits[1])
        labels.append((outline[farthest, 0], outline[farthest, 1],
                       run["name"] if is_suggested else str(run["id"])))
    run_labels.append((ax, sorted(labels)))

    # --- coexistence points
    if coexistence is not None:
        if args.ties:  # lines joining each liquid to the vapor it coexists with
            ax.plot(coexistence[:, [N1_LIQUID, N1_VAPOR]].T,
                    coexistence[:, [N2_LIQUID, N2_VAPOR]].T,
                    color=MUTED, lw=0.5, alpha=0.5, zorder=3)
        for n1_column, n2_column, color, marker, label in (
                (N1_LIQUID, N2_LIQUID, LIQUID_COLOR, "o", "Coexisting liquid"),
                (N1_VAPOR, N2_VAPOR, VAPOR_COLOR, "D", "Coexisting vapor")):
            ax.plot(coexistence[:, n1_column], coexistence[:, n2_column], color=color, lw=1.5,
                    marker=marker, ms=5, mec="white", mew=0.6, label=label, zorder=5)

    # --- axes
    ax.set_xlim(-0.5, limits[0])
    ax.set_ylim(-0.5, limits[1])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel(rf"$N_1$ ({args.names[0]})")
    ax.set_ylabel(rf"$N_2$ ({args.names[1]})")
    ax.spines[["top", "right"]].set_visible(False)
    if args.mu_axes == "scale":
        add_mu_scales(ax, bool(zoom_limits) and is_zoom_panel, limits)
    elif args.mu_axes == "runs":
        add_mu_axes(ax, [*outlined_runs, *suggested_here], limits)
    return color_mesh


def add_mu_axes(ax, runs, limits):
    """--mu-axes runs.  Top: mu1 of each run at its mean N1.  Right: mu2 at its mean N2."""
    for axis_index, (count_key, mu_key) in enumerate((("n1", "mu1"), ("n2", "mu2"))):
        is_top = axis_index == 0

        def mean_count(run):
            return np.average(run[count_key], weights=run.get("weights"))

        # Collect the ticks in order of position, as [tick positions, mu].  Neighbors
        # with the same mu that are close together share one label.
        ticks = []
        for run in sorted(runs, key=mean_count):
            position, mu = mean_count(run), run[mu_key]
            if position > limits[axis_index]:
                continue
            if (ticks and ticks[-1][1] == mu
                    and position - ticks[-1][0][-1] < 0.04 * limits[axis_index]):
                ticks[-1][0].append(position)
            else:
                ticks.append([[position], mu])

        mu_axis = ax.secondary_xaxis("top") if is_top else ax.secondary_yaxis("right")
        mu_axis.set_ticks([position for positions, _ in ticks for position in positions],
                          labels=[])
        mu_axis.tick_params(length=4, color=MUTED)
        mu_axis.spines[:].set_color(MUTED)
        mu_axis.set_zorder(3)  # above the color map

        # The labels are annotations, not tick labels, so that crowded ones can be moved
        # aside (section 6) while a thin line still connects them to their tick.
        labels = []
        for positions, mu in ticks:
            position = np.mean(positions)
            label = ax.annotate(
                f"{mu:g}".replace("-", MINUS),
                (position, 1) if is_top else (1, position),
                xytext=(0, 15) if is_top else (15, 0), textcoords="offset points",
                xycoords=ax.get_xaxis_transform() if is_top else ax.get_yaxis_transform(),
                fontsize=9, color=INK, annotation_clip=False,
                rotation=90 if is_top else 0, rotation_mode="anchor", ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=4,
                                relpos=(0.5, 0) if is_top else (0, 0.5)))
            labels.append((position, label))
        # keep the axis title clear of the longest label (about 5 points per character)
        longest = max((len(label.get_text()) for _, label in labels), default=0)
        set_title = mu_axis.set_xlabel if is_top else mu_axis.set_ylabel
        set_title(rf"$\mu_{axis_index + 1}$ (K)", labelpad=16 + 5 * longest)
        mu_axis_labels.append((ax, axis_index, labels))


def add_mu_scales(ax, is_vapor, limits):
    """--mu-axes scale: round values of mu1 (top) and mu2 (right) along the coexistence
    line of one phase."""
    phase_name = "vapor" if is_vapor else "liquid"
    count_columns = (N1_VAPOR, N2_VAPOR) if is_vapor else (N1_LIQUID, N2_LIQUID)
    for axis_index, (mu_column, count_column) in enumerate(zip((MU1, MU2), count_columns)):
        component = axis_index + 1
        line = coexistence[np.argsort(coexistence[:, mu_column])]
        mu, count = line[:, mu_column], line[:, count_column]
        # A position N can only be turned into one mu while N rises with mu, so use the
        # points up to the first one where it does not
        rising = np.r_[True, (np.diff(mu) > 0) & (np.diff(count) > 0)] & (count > 0)
        n_usable = len(rising) if rising.all() else int(np.argmin(rising))
        if n_usable < 3:
            print(f"Warning: no mu{component} scale for the {phase_name}: "
                  f"N{component} does not rise with mu{component}")
            continue
        if n_usable < len(rising):
            print(f"Note: {phase_name} N{component} stops rising at mu{component} = "
                  f"{mu[n_usable - 1]:g} K; the mu{component} scale ends there")
        # interpolate ln N, which is nearly linear in mu for a dilute component
        log_count = PchipInterpolator(mu[:n_usable], np.log(count[:n_usable]))
        mu_axis = (ax.secondary_xaxis("top") if axis_index == 0
                   else ax.secondary_yaxis("right"))
        mu_axis.spines[:].set_color(MUTED)
        mu_axis.set_zorder(3)  # above the color map
        set_title = mu_axis.set_xlabel if axis_index == 0 else mu_axis.set_ylabel
        set_title(rf"$\mu_{component}$ (K)", labelpad=6)
        # log_count=log_count: keep this loop pass's function, not the last one's
        scale = (ax, axis_index, mu_axis,
                 lambda mu, log_count=log_count: np.exp(log_count(mu)),
                 mu[0], mu[n_usable - 1], limits[axis_index])
        mu_scale_axes.append(scale)
        set_scale_ticks(*scale)  # reserves the space; repeated once the size is known


def set_scale_ticks(ax, axis_index, mu_axis, count_at, mu_min, mu_max, limit):
    """A few evenly spaced ticks, each at the roundest mu near its ideal position.

    count_at(mu) gives the position (N) of a mu on the axis.
    """
    box = ax.get_window_extent()
    length = (box.width, box.height)[axis_index] * POINTS_PER_INCH / fig.dpi  # points
    # 62 (top) or 42 (right) points between ticks, converted to molecules
    spacing = (62, 42)[axis_index] * (limit + 0.5) / length
    mu_grid = np.linspace(mu_min, mu_max, 20001)
    count_grid = count_at(mu_grid)
    ticks = []
    for ideal in np.arange(spacing / 2, min(count_grid[-1], limit) + spacing / 4, spacing):
        # the tick may move a quarter of the spacing either way to land on a round mu
        lowest, highest = np.interp([ideal - spacing / 4, ideal + spacing / 4],
                                    count_grid, mu_grid)
        for multiple in (1000, 500, 200, 100, 50, 20, 10, 5, 2, 1):
            mu = np.round((lowest + highest) / 2 / multiple) * multiple
            if lowest <= mu <= highest:
                ticks.append(mu)
                break
    mu_axis.set_ticks([float(count_at(mu)) for mu in ticks],
                      labels=[f"{mu:g}".replace("-", MINUS) for mu in ticks])


def draw_mu_panel(ax):
    """mu1 against mu2: existing runs, the coexistence line and the suggestions."""
    if coexistence is not None:
        line = coexistence[np.argsort(coexistence[:, MU2])]
        ax.plot(line[:, MU2], line[:, MU1], color=LIQUID_COLOR, lw=1.5, label="Coexistence")
    ax.plot([run["mu2"] for run in existing_runs], [run["mu1"] for run in existing_runs],
            ls="none", marker="o", ms=6, color=RUN_COLOR, mec="white", mew=0.6,
            label="Existing run")
    if suggested_runs:
        ax.plot([run["mu2"] for run in suggested_runs], [run["mu1"] for run in suggested_runs],
                ls="none", marker="*", ms=14, color=INK, mec="white", mew=0.8,
                label="Suggested run", zorder=5)
    # fit the range to the runs; the coexistence line may extend far beyond them
    for set_limits, mu_key in ((ax.set_ylim, "mu1"), (ax.set_xlim, "mu2")):
        values = [run[mu_key] for run in [*existing_runs, *suggested_runs]]
        margin = 0.09 * (max(values) - min(values)) + 10
        set_limits(min(values) - margin, max(values) + margin)
    ax.set_xlabel(r"$\mu_2$ (K)")
    ax.set_ylabel(r"$\mu_1$ (K)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    # suggested runs first: they get the best label positions
    mu_panel_labels.append((ax, [(run["mu2"], run["mu1"], run.get("name") or str(run["id"]))
                                 for run in [*suggested_runs, *existing_runs]]))


def spread(positions, gap):
    """Move sorted positions as little as possible so that they are at least gap apart."""
    # Subtracting i * gap from position i turns "at least gap apart" into "not
    # decreasing".  Neighbors that violate this are pooled at their average position.
    groups = []  # [average, size]
    for i, position in enumerate(positions):
        groups.append([position - i * gap, 1])
        while len(groups) > 1 and groups[-2][0] > groups[-1][0]:
            (left_mean, left_size), (right_mean, right_size) = groups[-2:]
            size = left_size + right_size
            groups[-2:] = [[(left_mean * left_size + right_mean * right_size) / size, size]]
    averages, sizes = [group[0] for group in groups], [group[1] for group in groups]
    return np.repeat(averages, sizes) + gap * np.arange(len(positions))


# ======================================================================
# 5. Build the figure
# ======================================================================
has_mu_axes = args.mu_axes != "none"
if args.predict:
    # main panel on the left; zoomed panel above the mu1-mu2 panel on the right
    fig = plt.figure(figsize=(16, 11) if has_mu_axes else (14, 9), layout="constrained")
    layout = fig.add_gridspec(2, 2, width_ratios=[1.6, 1])
    ax_main = fig.add_subplot(layout[:, 0])
    if zoom_limits:
        ax_zoom, ax_mu = fig.add_subplot(layout[0, 1]), fig.add_subplot(layout[1, 1])
    else:
        ax_zoom, ax_mu = None, fig.add_subplot(layout[:, 1])
else:
    # main panel, and the zoomed panel to its right
    fig, axes = plt.subplots(1, 2 if zoom_limits else 1, squeeze=False, layout="constrained",
                             figsize=((13 if zoom_limits else 8) + (2 if has_mu_axes else 0),
                                      6.6 if has_mu_axes else 5.6),
                             width_ratios=[1.35, 1] if zoom_limits else None)
    ax_main, ax_zoom = axes[0, 0], axes[0, 1] if zoom_limits else None

# Runs outlined in the zoomed panel are not outlined again in the main one
zoom_runs = low_n_runs if zoom_limits else []
main_runs = [run for run in existing_runs if not any(run is other for other in zoom_runs)]
color_mesh = draw_histograms(ax_main, args.bin, full_limits, main_runs)
ax_main.set_title("All histograms", loc="left", fontsize=11)
if coexistence is not None:
    ax_main.legend(frameon=False, loc="upper right")

if args.predict:
    descriptions = [f"{run['name']}:  $\\mu_1$ = {run['mu1']:g} K,  $\\mu_2$ = {run['mu2']:g} K\n"
                    f"     {run['phase']}, {run['reason']}\n"
                    f"     {run['offset']:.0f} K from coexistence" for run in suggested_runs]
    summary = ("Suggested runs (dashed = predicted)\n\n" + "\n".join(descriptions)
               if suggested_runs else "No gaps found: no runs suggested")
    ax_main.text(0.98, 0.86, summary, transform=ax_main.transAxes, ha="right", va="top",
                 multialignment="left", fontsize=11, color=INK, linespacing=1.4)
    draw_mu_panel(ax_mu)
    ax_mu.set_title("Chemical potentials", loc="left", fontsize=11)

if zoom_limits:
    # dotted box in the main panel showing what the zoomed panel covers
    ax_main.add_patch(plt.Rectangle((-0.5, -0.5), zoom_limits[0] + 0.5, zoom_limits[1] + 0.5,
                                    fill=False, ec=INK, lw=0.9, ls=":", zorder=7))
    ax_main.annotate("enlarged at right", (zoom_limits[0], zoom_limits[1]), xytext=(4, 4),
                     textcoords="offset points", fontsize=9, color=MUTED)
    draw_histograms(ax_zoom, 1, zoom_limits, zoom_runs)
    ax_zoom.set_title("Low-N (vapor) corner", loc="left", fontsize=11)

fig.colorbar(color_mesh, ax=[ax_main, ax_zoom] if zoom_limits and not args.predict else ax_main,
             shrink=0.8, pad=0.02,
             location="bottom" if args.predict else "right",
             label=r"$P(N_1,N_2)\,/\,P_{\max}$ of each histogram" if args.zscale == "peak"
             else r"$\log_{10}\,P(N_1,N_2)$")
fig.suptitle(f"{args.names[0]} + {args.names[1]}, T = {args.temperature:.2f} K", color=INK)
fig.set_size_inches(FIGURE_SCALE * fig.get_size_inches())


# ======================================================================
# 6. Place the labels, now that the layout is known
# ======================================================================
def position_in_points(ax, x, y):
    """Position of the data point (x, y) on the page, in points."""
    return ax.transData.transform((x, y)) * POINTS_PER_INCH / fig.dpi


fig.canvas.draw()  # computes the layout
for scale in mu_scale_axes:
    set_scale_ticks(*scale)
if mu_scale_axes:
    fig.canvas.draw()  # the new ticks may have changed the layout

# mu of the runs, on the top and right axes: at least 11 points apart
for ax, axis_index, labels in mu_axis_labels:
    if not labels:
        continue
    tick_points = np.array([position_in_points(ax, position, position)[axis_index]
                            for position, _ in labels])
    for (_, label), shift in zip(labels, spread(tick_points, 11) - tick_points):
        label.set_position((shift, 15) if axis_index == 0 else (15, shift))

# Run numbers at the outlines, from left to right: slide right past any they would cover
for ax, labels in run_labels:
    placed = []  # positions of the numbers so far, in points
    for x, y, text in labels:
        x_points, y_points = position_in_points(ax, x, y)
        shift = 3
        for placed_x, placed_y in sorted(placed):
            if abs(x_points + shift - placed_x) < 17 and abs(y_points - placed_y) < 12:
                shift = placed_x + 17 - x_points
        placed.append((x_points + shift, y_points))
        ax.annotate(text, (x, y), xytext=(shift, 3), textcoords="offset points",
                    fontsize=10, color=INK, path_effects=WHITE_HALO, zorder=6)


def is_clear(position, others, min_dx, min_dy):
    """True if position is at least min_dx or min_dy away from every one of the others."""
    return all(abs(position[0] - other[0]) > min_dx or abs(position[1] - other[1]) > min_dy
               for other in others)


# Run numbers in the mu1-mu2 panel: each must sit by its marker, so take the first
# free spot around it (or the first spot of all, if none is free)
LABEL_SPOTS = [(10, 9), (13, 0), (0, 13), (10, -10), (0, -13), (-13, 0), (-10, 9)]  # points
for ax, labels in mu_panel_labels:
    markers = [position_in_points(ax, x, y) for x, y, _ in labels]
    placed = []
    for (x, y, text), marker in zip(labels, markers):
        spot = next((spot for spot in LABEL_SPOTS
                     if is_clear(marker + spot, markers, 11, 9)
                     and is_clear(marker + spot, placed, 14, 11)), LABEL_SPOTS[0])
        placed.append(marker + spot)
        ax.annotate(text, (x, y), xytext=spot, textcoords="offset points", fontsize=10,
                    ha="center", va="center", color=INK, zorder=6,
                    weight="bold" if text.isalpha() else "normal", path_effects=WHITE_HALO)


# ======================================================================
# 7. Write the plot and the table of suggested runs
# ======================================================================
fig.savefig(args.plot, dpi=200)
print(f"Wrote {args.plot} ({len(existing_runs)} histograms, "
      f"{0 if coexistence is None else len(coexistence)} coexistence points)")
if suggested_runs:
    table = [f"#{'run':>4s}{'phase':>8s}{'T':>9s}{'mu1':>10s}{'mu2':>10s}{'<N1>':>8s}"
             f"{'<N2>':>8s}{'Neff':>8s}{'other':>10s}{'offset':>8s}"
             f"{'sigma':>7s}  reason"]
    for run in suggested_runs:
        table.append(f"{run['name']:>5s}{run['phase']:>8s}{args.temperature:9.2f}"
                     f"{run['mu1']:10.1f}{run['mu2']:10.1f}"
                     f"{run['mean'][0]:8.1f}{run['mean'][1]:8.1f}"
                     f"{run['effective_samples']:8.0f}{run['other_probability']:10.1e}"
                     f"{run['offset']:8.1f}{run['sigmas']:7.2f}  {run['reason']}")
    print("\nSuggested runs (<N1>, <N2> are predictions; other = probability of the "
          "other phase;\noffset = K from coexistence; sigma = distance of the coexistence "
          "point from the run's mean):\n" + "\n".join(table))
    with open(args.output, "w") as file:
        file.write("\n".join(table) + "\n")
    print(f"Wrote {args.output}")
if args.show:
    plt.show()
