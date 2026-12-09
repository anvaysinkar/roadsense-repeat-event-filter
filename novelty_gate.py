#!/usr/bin/env python3
"""
novelty_gate.py -- does RoadSense run its event classifier on events it has
effectively already seen?

Inspired by the content-agnostic novelty detection engine of Viveka et al.
(VLSI Symposium 2023), which sits between saliency detection and the DNN and
lets the DNN run only on frames with novel content. Here the "saliency" stage is
RoadSense's loose trigger (K_LOCAL = 2), the "DNN" is its event-filter forest,
and the question is whether a cheap novelty gate in between can cut classifier
runs without losing tagged anomalies.

Three parts
  A. Front/rear double impacts: are they a source of repeated classifier runs?
  B. Temporal novelty gate: merge candidates that start within H ms of the
     previous candidate into one burst; run the forest once per burst.
  C. Spatial novelty gate across a fleet: a small on-device map of anomaly
     centres (mean-centre tracking, radius R). Candidates inside a known centre
     skip the forest and inherit the centre's label.

Everything is leave-one-vehicle-out (the forest for each drive is trained only on
the other two), scored with the RoadSense paper's tag-matching protocol, and
averaged over the same 5 forest seeds as RoadSense's ml_experiment.py.

Run:  ./setup_data.sh && python3 novelty_gate.py
"""
import bisect, itertools, json, math, os, pickle, sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RS = os.path.join(HERE, "roadsense", "edge_ml")
if not os.path.isdir(RS):
    sys.exit("RoadSense not found. Run ./setup_data.sh first.")
sys.path.insert(0, RS)
os.chdir(RS)                      # RoadSense scripts use paths relative to edge_ml/
import roadsense_analyze as ra   # noqa: E402
import eval_3vehicles as ev3     # noqa: E402
import ml_experiment as mx       # noqa: E402

OUT = os.path.join(HERE, "results")
CACHE = os.path.join(HERE, ".cache")
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
VEH = mx.VEH
SEEDS = [0, 1, 2, 3, 4]
THR = mx.THR                      # keep if P(NONE) < 0.5, as in RoadSense
HOLDOFFS = [0, 1500, 2000, 2500, 3000, 4000, 6000]
RADII = [10, 20, 30]


# ---------------------------------------------------------------- data
def load():
    path = os.path.join(CACHE, "data.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    data = mx.load()
    probs = [mx.lovo(data, "norm", "forest", s)[1] for s in SEEDS]
    for v in VEH:
        data[v]["speed"] = speed_track(data[v]["seg"])
        data[v].pop("seg")            # large; not needed after this point
    pickle.dump((data, probs), open(path, "wb"))
    return data, probs


def speed_track(seg):
    """GPS speed (m/s) at 1 Hz from distinct consecutive fixes."""
    fixes, last = [], None
    for r in seg["summary"]:
        if r["lat"] and (r["lat"], r["lon"]) != last:
            fixes.append((r["t"], r["lat"], r["lon"])); last = (r["lat"], r["lon"])
    out = []
    for a, b in zip(fixes, fixes[1:]):
        dt = (b[0] - a[0]) / 1000
        if 0.5 < dt < 2.5:
            out.append(((a[0] + b[0]) / 2, ev3.hav(a[1:], b[1:]) / dt))
    return out


def speed_at(track, t):
    ts = [s[0] for s in track]
    i = bisect.bisect_left(ts, t)
    c = [j for j in (i - 1, i) if 0 <= j < len(track)]
    if not c:
        return None
    j = min(c, key=lambda j: abs(ts[j] - t))
    return track[j][1] if abs(ts[j] - t) < 3000 else None


# ---------------------------------------------------------------- scoring
def labels_from_probs(pr, cl, thr=None):
    thr = THR if thr is None else thr
    iN, iB, iS = cl.index("NONE"), cl.index("BREAKER"), cl.index("SURFACE")
    return ["NONE" if p[iN] >= thr else ("BREAKER" if p[iB] >= p[iS] else "SURFACE") for p in pr]


def score(d, lab):
    evs = mx.relabel(d["cand"], lab)
    return mx.with_predB(mx.metrics(d["gt"], evs), evs)


def pooled(rows):
    return mx.pooled(rows)


def mean_rows(dicts):
    keys = [k for k in dicts[0] if not k.startswith("_")]
    return {k: float(np.mean([d[k] for d in dicts])) for k in keys}


# ---------------------------------------------------------------- part A
def part_a(data):
    res = {}
    for v in VEH:
        d = data[v]
        wb, spans = [], []
        for e in d["cand"]:
            if e["nHits"] == 2:
                s = speed_at(d["speed"], e["t"])
                if s and s > 2:
                    wb.append(e["hitSpanMs"] / 1000 * s); spans.append(e["hitSpanMs"])
        sp = sorted(x[1] for x in d["speed"])
        res[v] = dict(n_two_hit=len(wb), wheelbase_median=float(np.median(wb)),
                      wheelbase_iqr=[float(np.percentile(wb, 25)), float(np.percentile(wb, 75))],
                      span_ms_median=float(np.median(spans)), span_ms_max=float(max(spans)),
                      speed_median=float(np.median(sp)), speed_p90=float(np.percentile(sp, 90)),
                      wb_all=wb)
    return res


# ---------------------------------------------------------------- part B
def bursts(cand, H, rep="first"):
    """Group candidates whose start is within H ms of the previous candidate's
    start. Returns list of (representative index, member indices)."""
    groups = []
    for i, e in enumerate(cand):
        if groups and H > 0 and e["t"] - cand[groups[-1][-1]]["t"] <= H:
            groups[-1].append(i)
        else:
            groups.append([i])
    out = []
    for g in groups:
        r = g[0] if rep == "first" else max(g, key=lambda i: cand[i]["jerkZ"])
        out.append((r, g))
    return out


def gated_labels(d, pr, cl, H, rep):
    full = labels_from_probs(pr, cl)
    lab = ["NONE"] * len(d["cand"])
    runs = 0
    for r, members in bursts(d["cand"], H, rep):
        runs += 1
        lab[r] = full[r]               # forest runs once, on the representative
    return lab, runs


def part_b(data, probs):
    out = {}
    for rep in ("first", "strongest"):
        for H in HOLDOFFS:
            per_seed = []; runs_tot = 0
            for sp in probs:
                rows = []; runs_tot = 0
                for v in VEH:
                    pr, cl = sp[v]
                    lab, runs = gated_labels(data[v], pr, cl, H, rep)
                    runs_tot += runs
                    rows.append(score(data[v], lab))
                per_seed.append(pooled(rows))
            m = mean_rows(per_seed); m["forest_runs"] = runs_tot
            out[(rep, H)] = m
    return out


# ---------------------------------------------------------------- part C
class CentreMap:
    """On-device map of anomaly centres with mean-centre tracking."""
    def __init__(self, R):
        self.R = R; self.c = []      # each: [lat, lon, n, {label: count}]

    def find(self, lat, lon):
        best = None
        for k, c in enumerate(self.c):
            dd = ev3.hav((lat, lon), (c[0], c[1]))
            if dd <= self.R and (best is None or dd < best[0]):
                best = (dd, k)
        return None if best is None else best[1]

    def add(self, lat, lon, label):
        k = self.find(lat, lon)
        if k is None:
            self.c.append([lat, lon, 1, {label: 1}]); return
        c = self.c[k]; n = c[2] + 1
        c[0] += (lat - c[0]) / n; c[1] += (lon - c[1]) / n; c[2] = n
        c[3][label] = c[3].get(label, 0) + 1

    def label(self, k):
        return max(self.c[k][3].items(), key=lambda kv: kv[1])[0]


def run_fleet(data, sp, order, R, H, use_map=True):
    """Drives in `order` share one map. Returns per-vehicle (metrics, runs, skipped)."""
    m = CentreMap(R); res = {}
    for v in order:
        d = data[v]; pr, cl = sp[v]
        full = labels_from_probs(pr, cl)
        lab = ["NONE"] * len(d["cand"]); runs = skipped = 0
        for r, _ in bursts(d["cand"], H, "first"):
            e = d["cand"][r]
            k = m.find(e["lat"], e["lon"]) if (use_map and e["lat"]) else None
            if k is not None:
                lab[r] = m.label(k); skipped += 1      # known location: no forest run
            else:
                lab[r] = full[r]; runs += 1
        for r, _ in bursts(d["cand"], H, "first"):
            e = d["cand"][r]
            if lab[r] != "NONE" and e["lat"]:
                m.add(e["lat"], e["lon"], lab[r])
        res[v] = (score(d, lab), runs, skipped)
    return res


def part_c(data, probs, H):
    out = {}
    for R in RADII:
        agg = defaultdict(list)
        for order in itertools.permutations(VEH):
            for sp in probs:
                base = run_fleet(data, sp, order, R, H, use_map=False)
                gate = run_fleet(data, sp, order, R, H, use_map=True)
                for pos, v in enumerate(order):
                    agg[(pos, "base")].append(base[v])
                    agg[(pos, "gate")].append(gate[v])
        for pos in range(3):
            for kind in ("base", "gate"):
                rows = agg[(pos, kind)]
                out[(R, pos, kind)] = dict(
                    runs=float(np.mean([r[1] for r in rows])),
                    skipped=float(np.mean([r[2] for r in rows])),
                    det_recall=float(np.mean([r[0]["det_recall"] for r in rows])),
                    class_acc=float(np.mean([r[0]["class_acc"] for r in rows])),
                    untagged=float(np.mean([r[0]["untagged"] for r in rows])))
    return out


CUTOFFS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def forest_curve(data, probs):
    """Forest alone, no gate: sweep the P(NONE) keep cut-off. Mean over drives and
    seeds of per-drive metrics (the same averaging as part C)."""
    out = []
    for thr in CUTOFFS:
        rows = [score(data[v], labels_from_probs(*sp[v], thr=thr)) for sp in probs for v in VEH]
        out.append(dict(cutoff=thr, det_recall=float(np.mean([r["det_recall"] for r in rows])),
                        untagged=float(np.mean([r["untagged"] for r in rows])),
                        class_acc=float(np.mean([r["class_acc"] for r in rows]))))
    return out


# ---------------------------------------------------------------- report
def main():
    data, probs = load()
    lines = []
    def pr(s=""):
        print(s); lines.append(s)

    n_cand = sum(len(data[v]["cand"]) for v in VEH)
    pr("RoadSense novelty gate study")
    pr(f"candidates from the loose trigger (K_LOCAL=2): {n_cand} over 3 drives; "
       f"forest = RoadSense event filter, norm features, LOVO, mean of seeds {SEEDS}, keep if P(NONE) < {THR}")
    pr("")

    A = part_a(data)
    pr("A. Front/rear double impacts (candidates with exactly 2 jerk hits)")
    pr(f"{'vehicle':<10}{'n':>4}{'speed med':>10}{'hit gap med':>12}{'hit gap max':>12}{'implied wheelbase m (median, IQR)':>36}")
    for v in VEH:
        a = A[v]
        pr(f"{v:<10}{a['n_two_hit']:>4}{a['speed_median']:>8.1f} m/s{a['span_ms_median']:>9.0f} ms{a['span_ms_max']:>9.0f} ms"
           f"{a['wheelbase_median']:>18.2f} ({a['wheelbase_iqr'][0]:.2f}-{a['wheelbase_iqr'][1]:.2f})")
    pr("  median hit gap x GPS speed lands at car wheelbases (spread is wide: 1 Hz GPS, 10 ms hit timing),")
    pr("  so most two-hit events are the front and then the rear axle crossing the same feature.")
    pr("  Every such pair already falls inside ONE event window (PRE 0.2 s + POST 1.2 s), so the")
    pr("  forest runs once per crossing already. Axle repeats are not where the waste is.")
    pr("")

    B = part_b(data, probs)
    pr("B. Temporal novelty gate: one forest run per burst of candidates (pooled over held-out drives)")
    pr(f"{'rep':<10}{'hold-off':>9}{'runs':>6}{'saved':>7}{'det.rec':>8}{'B.rec':>7}{'S.rec':>7}{'cls.acc':>8}{'untagged':>9}")
    for (rep, H), m in B.items():
        saved = 1 - m["forest_runs"] / n_cand
        pr(f"{rep:<10}{H:>7}ms{m['forest_runs']:>6}{saved:>7.0%}{m['det_recall']:>8.2f}{m['B_rec']:>7.2f}"
           f"{m['S_rec']:>7.2f}{m['class_acc']:>8.2f}{m['untagged']:>9.1f}")
    pr("")

    H_C = 0
    C = part_c(data, probs, H_C)
    pr("C. Spatial novelty gate across a fleet (map of anomaly centres, no temporal gate)")
    pr("   averaged over all 6 vehicle orders x 5 seeds; position = 1st, 2nd or 3rd car on the route")
    pr(f"{'radius':>7}{'car':>5}{'runs no map':>13}{'runs w/ map':>13}{'skipped':>9}{'det.rec no/with':>18}{'cls.acc no/with':>18}{'untagged no/with':>19}")
    for R in RADII:
        for pos in range(3):
            b, g = C[(R, pos, "base")], C[(R, pos, "gate")]
            pr(f"{R:>5} m{pos+1:>5}{b['runs']:>13.1f}{g['runs']:>13.1f}{g['skipped']:>9.1f}"
               f"{b['det_recall']:>10.2f} / {g['det_recall']:.2f}{b['class_acc']:>10.2f} / {g['class_acc']:.2f}"
               f"{b['untagged']:>11.1f} / {g['untagged']:.1f}")
    curve = forest_curve(data, probs)
    pr("")
    pr("   For comparison, the forest alone with a looser keep cut-off (no gate, per drive):")
    pr(f"{'cut-off':>12}{'det.rec':>9}{'untagged':>10}{'cls.acc':>9}")
    for c in curve:
        pr(f"{c['cutoff']:>12.2f}{c['det_recall']:>9.2f}{c['untagged']:>10.1f}{c['class_acc']:>9.2f}")
    open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(dict(A={v: {k: x for k, x in A[v].items() if k != "wb_all"} for v in VEH},
                   B={f"{r}_{h}": m for (r, h), m in B.items()},
                   C={f"R{R}_car{p+1}_{k}": m for (R, p, k), m in C.items()},
                   forest_curve=curve, n_candidates=n_cand),
              open(os.path.join(OUT, "results.json"), "w"), indent=1)
    make_figure(A, B, C, n_cand, curve)
    print(f"\nwrote {OUT}/summary.txt, results.json, novelty_gate.png")


def make_figure(A, B, C, n_cand, curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    cols = {"hatchback": "#4C72B0", "sedan": "#DD8452", "suv": "#55A868"}
    # A
    bins = np.linspace(0, 6, 25)
    for v in VEH:
        ax[0].hist(A[v]["wb_all"], bins=bins, histtype="step", lw=2, color=cols[v],
                   label=f"{v} (median {A[v]['wheelbase_median']:.2f} m)")
    ax[0].axvspan(2.3, 2.9, color="grey", alpha=0.15, label="typical car wheelbase")
    ax[0].set_xlabel("hit gap x GPS speed (m)"); ax[0].set_ylabel("two-hit events")
    ax[0].set_title("A. Two-hit gap x speed matches wheelbase"); ax[0].legend(fontsize=8)
    # B
    for rep, mk in (("first", "o-"), ("strongest", "s--")):
        xs = [1 - B[(rep, H)]["forest_runs"] / n_cand for H in HOLDOFFS]
        ys = [B[(rep, H)]["det_recall"] for H in HOLDOFFS]
        ax[1].plot([x * 100 for x in xs], ys, mk, label=f"representative = {rep}")
        for H, x, y in zip(HOLDOFFS, xs, ys):
            if rep == "first":
                ax[1].annotate(f"{H/1000:g}s", (x * 100, y), textcoords="offset points", xytext=(4, -10), fontsize=7)
    ax[1].set_xlabel("forest runs saved (%)"); ax[1].set_ylabel("tag detection recall (pooled LOVO)")
    ax[1].set_title("B. Temporal novelty gate (hold-off)"); ax[1].legend(fontsize=8)
    # C: the gate against the forest's own recall / false-alarm curve
    ax[2].plot([c["untagged"] for c in curve], [c["det_recall"] for c in curve], "k.-",
               label="forest alone, cut-off 0.5 to 0.95")
    b = C[(20, 0, "base")]
    ax[2].plot(b["untagged"], b["det_recall"], "ko", ms=8)
    for R, mk in ((10, "v"), (20, "o"), (30, "s")):
        for pos, colr in ((1, "#DD8452"), (2, "#C44E52")):
            g = C[(R, pos, "gate")]
            saved = 1 - g["runs"] / C[(R, pos, "base")]["runs"]
            ax[2].plot(g["untagged"], g["det_recall"], mk, color=colr, ms=8,
                       label=f"map R={R} m, car {pos+1}" if True else None)
            ax[2].annotate(f"-{saved:.0%} runs", (g["untagged"], g["det_recall"]), textcoords="offset points",
                           xytext=(5, -9), fontsize=7)
    ax[2].set_xlabel("untagged events per drive"); ax[2].set_ylabel("tag detection recall")
    ax[2].set_title("C. Fleet centre map vs loosening the forest"); ax[2].legend(fontsize=6.5, ncol=2, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "novelty_gate.png"), dpi=150)


if __name__ == "__main__":
    main()
