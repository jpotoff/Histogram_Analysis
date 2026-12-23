#!/usr/bin/env python3
"""Recommend the next single-phase GCMC runs for a binary vapor-liquid
coexistence curve, from the output of phase.cpp.

Run in the directory where phase.cpp was run, after it finishes.  Reads
  phase.dat        coexistence points (T, mu1, mu2, liquid and vapor N)
  phase_diag.dat   reliability flags for each point (LOW_NEFF_GAS,
                   LOW_NEFF_LIQ, NEAR_CUT), written by phase.cpp
  input_fsp2.dat   histogram list and the weights phase.cpp solved
  phinput.idat     nmid and slope of the gas/liquid dividing line
  his*<suffix>.dat histograms, to check each recommended run state

Method, for each temperature:
 1. Order the coexistence points by liquid mole fraction of component 1,
    x = N1_liq / (N1_liq + N2_liq), and group consecutive unreliable
    points: those flagged LOW_NEFF_* by phase.cpp, or with fewer than
    --neff-good (default 5000) effective samples in either phase.  The
    stricter threshold matters: in a hold-out test, points with 2000-5000
    effective samples whose liquid came almost entirely from one run at a
    different composition were biased (e.g. x1 = 0.46 instead of 0.33), and
    extrapolating from them misplaced the next run.
 2. A flagged group inside the line gets a run at its least sampled point,
    whose coexistence state phase.cpp computed by interpolation.
 3. A flagged group at an end of the line is extended from the frontier,
    the last unflagged point, by a step dx in x (half the remaining distance
    when the pure component is closer than dx).  The coexistence state there
    is extrapolated from the unflagged points nearest the frontier using
    functions that stay smooth in x, including the dilute limits:
        A_i = mu_i - T ln N_i,liq          (excess chemical potential)
        Ntot = N1_liq + N2_liq
        G_i = T ln N_i,gas - mu_i          (vapor, near ideal)
    fitted as polynomials in x.  When the frontier is within dx of a pure
    end and the histograms contain no pure-component data, a pure run is
    also recommended at the extrapolated saturation chemical potential.
 4. Runs are offset from coexistence: liquid +offset and vapor -offset in
    both chemical potentials (only the one present for a pure run).  Each
    mixture run state is checked by reweighting the existing histograms:
    if more than pother of the probability lies in the other phase, the
    offset is increased.  A run's own free energy is only estimated
    correctly by the reweighting when it samples a single phase, which is
    why runs exactly at coexistence are avoided.

Chemical potentials and temperatures are in K (mu/k_B), as in phase.cpp.

Usage: python3 predict_next.py [-d DIR] [--offset 45] [--dx 0.1]
                               [--pother 1e-4] [--neff-good 5000]
                               [-o next_runs.dat]
"""

import argparse
import os
import sys

import numpy as np

# ---------------------------------------------------------------- input


def read_columns(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            rows.append(line.split())
    return rows


def read_phase(d):
    """Coexistence points and their flags, deduplicated on (T, mu2)."""
    pts = []
    rows = read_columns(os.path.join(d, "phase.dat"))
    diag_path = os.path.join(d, "phase_diag.dat")
    if not os.path.exists(diag_path):
        sys.exit("phase_diag.dat not found: run the version of phase.cpp "
                 "that writes reliability diagnostics first")
    diag = read_columns(diag_path)
    if len(rows) != len(diag):
        sys.exit(f"phase.dat has {len(rows)} points but phase_diag.dat has "
                 f"{len(diag)}: both must come from the same phase.cpp run")
    seen = set()
    for r, g in zip(rows, diag):
        if len(r) < 14:
            sys.exit("phase.dat does not look like binary-mixture output "
                     "(expected 14 columns)")
        T, mu1, mu2 = map(float, r[:3])
        if abs(float(g[0]) - T) > 1e-3 or abs(float(g[2]) - mu2) > 1e-3:
            sys.exit("phase.dat and phase_diag.dat points do not match")
        key = (round(T, 3), round(mu2, 4))
        if key in seen:
            continue
        seen.add(key)
        n1l, n2l, n1g, n2g = map(float, r[5:9])
        flags = set(g[8:]) - {"ok"}
        pts.append(dict(T=T, mu1=mu1, mu2=mu2, n1l=n1l, n2l=n2l, n1g=n1g,
                        n2g=n2g, x=n1l / (n1l + n2l),
                        neff_gas=float(g[3]), neff_liq=float(g[4]),
                        pcut=float(g[5]), flags=flags))
    return pts


def read_cuts(d):
    """(T, nmid, slope) rows of phinput.idat."""
    cuts = []
    with open(os.path.join(d, "phinput.idat")) as f:
        lines = f.read().splitlines()
    for line in lines[2:]:
        tok = line.split()
        if len(tok) < 6:
            continue
        try:
            v = [float(t) for t in tok[:6]]
        except ValueError:
            continue
        cuts.append((v[0], v[4], v[5]))
    return cuts


def cut_for(cuts, T):
    for t, nmid, slope in cuts:
        if abs(t - T) < 1e-2:
            return nmid, slope
    sys.exit(f"no nmid/slope for T = {T} in phinput.idat")


class Histograms:
    """All histogram samples and the weights solved by phase.cpp."""

    def __init__(self, d):
        with open(os.path.join(d, "input_fsp2.dat")) as f:
            ncomp = int(f.readline())
            nfiles = int(f.readline())
            suffix = f.readline().strip()
            if ncomp != 2:
                sys.exit("predict_next.py handles binary mixtures only")
            names, lnw, T, mu = [], [], [], []
            for _ in range(nfiles):
                tok = f.readline().split()
                names.append(tok[0])
                lnw.append(np.log(float(tok[2])))
                T.append(float(tok[3]))
                mu.append([float(tok[4]), float(tok[5])])
        self.names = names
        self.beta = 1.0 / np.array(T)
        self.mu = np.array(mu)
        data, n = [], []
        for name in names:
            a = np.loadtxt(os.path.join(d, f"his{name}{suffix}.dat"),
                           skiprows=1, ndmin=2)
            data.append(a[:, :3])
            n.append(len(a))
        X = np.concatenate(data)
        self.N1, self.N2, self.E = X[:, 0], X[:, 1], X[:, 2]
        self.nfile = np.array(n, float)
        # ln of the denominator of the multi-histogram estimator, shared by
        # every target state: ln sum_j n_j exp(u_j) / w_j
        U = (-self.beta[:, None] * self.E[None, :]
             + (self.beta * self.mu[:, 0])[:, None] * self.N1[None, :]
             + (self.beta * self.mu[:, 1])[:, None] * self.N2[None, :]
             + (np.log(self.nfile) - np.array(lnw))[:, None])
        m = U.max(axis=0)
        self.lnden = m + np.log(np.exp(U - m).sum(axis=0))
        # pure-component data: a histogram in which one species never appears
        self.pure = set()
        start = 0
        for k, nk in enumerate(n):
            sl = slice(start, start + nk)
            if self.N2[sl].max() == 0:
                self.pure.add(1)
            if self.N1[sl].max() == 0:
                self.pure.add(2)
            start += nk

    def at(self, T, mu1, mu2, nmid, slope):
        """Reweighted averages at a state: fraction of probability on the
        gas side of the dividing line, <N1>, <N2> and effective samples."""
        b = 1.0 / T
        lw = b * (-self.E + mu1 * self.N1 + mu2 * self.N2) - self.lnden
        w = np.exp(lw - lw.max())
        z = w.sum()
        gas = self.N1 < nmid + slope * self.N2
        return dict(fgas=w[gas].sum() / z,
                    n1=(w * self.N1).sum() / z,
                    n2=(w * self.N2).sum() / z,
                    neff=z * z / (w * w).sum())


# ------------------------------------------------------- extrapolation


def fit_line(pts, side, nfit=4):
    """Polynomial fits of the smooth functions of x through the nfit
    unflagged points nearest the frontier on one side."""
    use = pts[-nfit:] if side == "low" else pts[:nfit]
    T = use[0]["T"]
    x = np.array([p["x"] for p in use])
    f = {
        "A1": [p["mu1"] - T * np.log(p["n1l"]) for p in use],
        "A2": [p["mu2"] - T * np.log(p["n2l"]) for p in use],
        "Nt": [p["n1l"] + p["n2l"] for p in use],
        "G1": [T * np.log(p["n1g"]) - p["mu1"] for p in use],
        "G2": [T * np.log(p["n2g"]) - p["mu2"] for p in use],
    }
    deg = min(2, len(use) - 1)
    fits = {}
    for d in sorted({deg, max(deg - 1, 0)}):
        fits[d] = {k: np.polyfit(x, v, d) for k, v in f.items()}
    return fits, deg, T


def predict(fits, deg, T, x):
    """Coexistence state at liquid composition x from one set of fits."""
    c = fits[deg]
    Nt = np.polyval(c["Nt"], x)
    out = {"x": x, "n1l": x * Nt, "n2l": (1 - x) * Nt}
    out["mu1"] = (np.polyval(c["A1"], x) + T * np.log(out["n1l"])
                  if x > 0 else -np.inf)
    out["mu2"] = (np.polyval(c["A2"], x) + T * np.log(out["n2l"])
                  if x < 1 else -np.inf)
    out["n1g"] = (np.exp((np.polyval(c["G1"], x) + out["mu1"]) / T)
                  if x > 0 else 0.0)
    out["n2g"] = (np.exp((np.polyval(c["G2"], x) + out["mu2"]) / T)
                  if x < 1 else 0.0)
    return out


def interp_flagged(seg, x):
    """phase.cpp's own (flagged) estimate of mu1, mu2 at x, if x lies
    within the flagged points."""
    xs = np.array([p["x"] for p in seg])
    if len(seg) < 2 or not (xs.min() <= x <= xs.max()):
        return None
    o = np.argsort(xs)
    return (np.interp(x, xs[o], [seg[i]["mu1"] for i in o]),
            np.interp(x, xs[o], [seg[i]["mu2"] for i in o]))


# ------------------------------------------------------- run placement


def place(h, T, co, phase, nmid, slope, off0, pother, step=15.0,
          offmax=150.0):
    """Offset a mixture run from coexistence until the other phase holds
    at most pother of the probability, according to the reweighting."""
    sign = 1.0 if phase == "liquid" else -1.0
    off = off0
    while True:
        mu1 = co["mu1"] + sign * off
        mu2 = co["mu2"] + sign * off
        r = h.at(T, mu1, mu2, nmid, slope)
        other = r["fgas"] if phase == "liquid" else 1.0 - r["fgas"]
        if other <= pother or off >= offmax:
            return dict(mu1=mu1, mu2=mu2, offset=off, other=other, **r)
        off += step


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-d", "--dir", default=".")
    ap.add_argument("--offset", type=float, default=45.0,
                    help="starting offset from coexistence, K (default 45)")
    ap.add_argument("--dx", type=float, default=0.1,
                    help="composition step past the frontier (default 0.1)")
    ap.add_argument("--pother", type=float, default=1e-4,
                    help="largest allowed probability of the other phase "
                    "at a run state (default 1e-4)")
    ap.add_argument("--neff-good", type=float, default=5000.0,
                    help="treat points with fewer effective samples than "
                    "this in either phase as unreliable, in addition to "
                    "phase.cpp's flags (default 5000)")
    ap.add_argument("-o", "--output", default="next_runs.dat")
    a = ap.parse_args()

    pts_all = read_phase(a.dir)
    cuts = read_cuts(a.dir)
    h = Histograms(a.dir)
    runs = []

    for T in sorted({p["T"] for p in pts_all}):
        pts = sorted((p for p in pts_all if p["T"] == T),
                     key=lambda p: p["x"])
        nmid, slope = cut_for(cuts, T)
        print(f"\nT = {T}: {len(pts)} coexistence points, liquid x1 from "
              f"{pts[0]['x']:.3f} to {pts[-1]['x']:.3f}; dividing line "
              f"N1 = {nmid:g} + ({slope:g})*N2")
        for p in pts:
            if "NEAR_CUT" in p["flags"]:
                print(f"  NEAR_CUT at mu2 = {p['mu2']:.2f} (x1 = {p['x']:.3f},"
                      f" P_cut = {p['pcut']:.1e}): adjust nmid/slope in "
                      "phinput.idat before trusting this point")

        for p in pts:
            if p["neff_liq"] < a.neff_good:
                p["flags"].add("LOW_NEFF_LIQ")
            if p["neff_gas"] < a.neff_good:
                p["flags"].add("LOW_NEFF_GAS")
        bad = [bool(p["flags"] & {"LOW_NEFF_GAS", "LOW_NEFF_LIQ"})
               for p in pts]
        good = [p for p, b in zip(pts, bad) if not b]
        if not good:
            print("  every point is flagged: no unflagged points to "
                  "extrapolate from")
            continue
        # consecutive flagged groups
        segs, i = [], 0
        while i < len(pts):
            if bad[i]:
                j = i
                while j + 1 < len(pts) and bad[j + 1]:
                    j += 1
                segs.append((i, j))
                i = j + 1
            else:
                i += 1

        for i, j in segs:
            seg = pts[i:j + 1]
            need = []
            if any("LOW_NEFF_LIQ" in p["flags"] for p in seg):
                need.append("liquid")
            if any("LOW_NEFF_GAS" in p["flags"] for p in seg):
                need.append("vapor")
            where = ("low" if i == 0 else "high" if j == len(pts) - 1
                     else "inside")
            print(f"  flagged: {len(seg)} point(s), x1 {seg[0]['x']:.3f} to "
                  f"{seg[-1]['x']:.3f} ({', '.join(need)} short)")

            if where == "inside":
                p = min(seg, key=lambda p: min(p["neff_gas"], p["neff_liq"]))
                co = dict(mu1=p["mu1"], mu2=p["mu2"], x=p["x"], n1l=p["n1l"],
                          n2l=p["n2l"], n1g=p["n1g"], n2g=p["n2g"])
                note = f"gap inside the line at x1 = {p['x']:.3f}"
                unc = None
                pure = None
            else:
                side_pts = [p for p in good
                            if (p["x"] < seg[0]["x"]) == (where == "high")]
                # frontier and the unflagged points next to it
                fr = side_pts[-1] if where == "high" else side_pts[0]
                end = 1.0 if where == "high" else 0.0
                dist = abs(end - fr["x"])
                step = a.dx if dist > a.dx else 0.5 * dist
                xt = fr["x"] + (step if where == "high" else -step)
                fits, deg, _ = fit_line(side_pts,
                                        "low" if where == "high" else "high")
                co = predict(fits, deg, T, xt)
                alt = predict(fits, max(deg - 1, 0), T, xt) if deg > 0 else co
                unc = abs(co["mu1"] - alt["mu1"]) + abs(co["mu2"] - alt["mu2"])
                rw = interp_flagged(seg, xt)
                note = (f"frontier x1 = {fr['x']:.3f} (mu2 = {fr['mu2']:.2f});"
                        f" extrapolated to x1 = {xt:.3f}")
                print(f"    {note}: mu1 = {co['mu1']:.1f}, mu2 = "
                      f"{co['mu2']:.1f}  (fit spread ~{unc:.0f} K"
                      + (f"; phase.cpp's flagged estimate mu1 = {rw[0]:.1f},"
                         f" mu2 = {rw[1]:.1f}" if rw else "") + ")")
                pure = None
                comp = 1 if where == "high" else 2
                if dist <= a.dx and comp not in h.pure:
                    xe = end
                    pe = predict(fits, deg, T, xe)
                    pure = (comp, pe)

            for ph in need:
                r = place(h, T, co, ph, nmid, slope, a.offset, a.pother)
                nco = (co["n1l"], co["n2l"]) if ph == "liquid" else \
                    (co["n1g"], co["n2g"])
                runs.append(dict(T=T, phase=ph, mu1=r["mu1"], mu2=r["mu2"],
                                 offset=r["offset"], other=r["other"],
                                 n1=r["n1"], n2=r["n2"], neff=r["neff"],
                                 coex=co, nco=nco, note=note))
            if pure:
                comp, pe = pure
                key = "mu1" if comp == 1 else "mu2"
                nl = pe["n1l"] + pe["n2l"]
                ng = pe["n1g"] + pe["n2g"]
                for ph, sgn, nn in (("liquid", 1, nl), ("vapor", -1, ng)):
                    mu = [np.nan, np.nan]
                    mu[comp - 1] = pe[key] + sgn * a.offset
                    runs.append(dict(T=T, phase=f"pure{comp}-{ph}", mu1=mu[0],
                                     mu2=mu[1], offset=a.offset,
                                     other=np.nan, n1=nn if comp == 1 else 0,
                                     n2=nn if comp == 2 else 0, neff=np.nan,
                                     coex=pe, nco=(np.nan, np.nan),
                                     note=f"pure component {comp} end, "
                                     f"saturation mu{comp} ~ {pe[key]:.1f} "
                                     "(extrapolated)"))

    if not runs:
        print("\nNo flagged points: no new runs needed for this line.")
        return
    hdr = (f"#{'T':>9} {'phase':>13} {'mu1':>10} {'mu2':>10} {'offset':>7}"
           f" {'other':>9} {'<N1>':>7} {'<N2>':>7} {'Neff':>8}"
           f" {'coex_mu1':>10} {'coex_mu2':>10} {'x1_liq':>7}  note")
    lines = [hdr]
    for r in runs:
        def f(v, w, p):
            return f"{'-':>{w}}" if not np.isfinite(v) else f"{v:{w}.{p}f}"
        lines.append(
            f" {r['T']:9.2f} {r['phase']:>13} {f(r['mu1'], 10, 1)}"
            f" {f(r['mu2'], 10, 1)} {r['offset']:7.0f}"
            + (f" {r['other']:9.1e}" if np.isfinite(r["other"])
               else f" {'-':>9}")
            + f" {r['n1']:7.1f} {r['n2']:7.1f} {f(r['neff'], 8, 0)}"
            f" {f(r['coex']['mu1'], 10, 1)} {f(r['coex']['mu2'], 10, 1)}"
            f" {r['coex']['x']:7.3f}  {r['note']}")
    print("\nRecommended runs (written to " + a.output + "):")
    print("\n".join(lines))
    print("\n<N1>, <N2>: reweighted averages at the run state; reliable only"
          " when Neff is large.\nother: probability of the other phase at"
          " the run state (offset raised until <= pother).")
    with open(os.path.join(a.dir, a.output), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
