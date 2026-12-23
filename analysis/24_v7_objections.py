"""v7: three analyses added after the manuscript was otherwise complete (2026-12-23), addressing likely objections.

total : how much of the 27-item FMA-UE total is explained by movement detection alone (no information on 1 vs 2).
leak  : leave-one-out binary models that exclude look-alike assessments (possible second visit of the same patient) from
        training. Similarity never uses the item being tested, because its own score would leak the label. Control:
        removal of the same number of random training cases with the same labels.
rater : can disagreement between therapists alone produce the boundary gap? Latent-severity model, two raters, released
        label = ceiling of the mean, and an ideal sensor that knows the latent severity. Agreement per item from
        Wiesner et al. 2024 (Front Neurol 15:1335375, Table 4).
Usage: python -I 24_v7_objections.py <results dir> <total|leak|rater>
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
res, part = Path(sys.argv[1]), sys.argv[2]
M_WORST = 112; out = []
def say(s): print(s, flush=True); out.append(s)
def ci(b): return f"[{np.nanpercentile(b, 2.5):.3f}, {np.nanpercentile(b, 97.5):.3f}]"
def r2(a, b): return np.corrcoef(a, b)[0, 1] ** 2

feat = pd.read_csv(res / "features_v1.csv")
flat = feat[["S1_flat", "S2_flat", "g_flat"]].fillna(False).astype(bool).any(axis=1)
F = feat[~flat & ~feat.short.astype(bool)].copy()
S = feat.pivot(index="assess", columns="move", values="score").sort_index()

def total():
    rng = np.random.default_rng(20261223)
    assert S.notna().all().all()
    T, MV = S.sum(axis=1), (S > 0).sum(axis=1); N2 = T - MV
    P = pd.read_csv(res / "v5_B_oof.csv")
    P["e"] = P.p1 + 2 * P.p2; P["mv"] = 1 - P.p0
    def tot(col):                                # constant signals -> 0 (placeholder); short signals -> item mean
        W = P.pivot(index="assess", columns="move", values=col).reindex(index=S.index, columns=S.columns)
        fl = feat.assign(fl=flat).pivot(index="assess", columns="move", values="fl").reindex(S.index).astype(bool)
        return W.mask(fl, 0.0).fillna(W.mean()).sum(axis=1)
    E, SM = tot("e"), tot("mv"); full = MV == 27
    D = pd.DataFrame(dict(total=T, moved=MV, model_total=E, model_moved=SM)); D.to_csv(res / "v7_total_by_assessment.csv")
    ix = [rng.integers(0, len(T), M_WORST) for _ in range(5000)]
    def line(lbl, x, y): say(f"[total] {lbl}: R2 = {r2(x, y):.3f} {ci([r2(x.values[i], y.values[i]) for i in ix])}")
    line("observed count of items with any movement vs true total", MV, T)
    line("sensor-derived movement only (sum of 1-p0) vs true total", SM, T)
    line("full ordinal model (expected score) vs true total", E, T)
    line("count of moved items vs count of items scored 2 (no part-whole overlap)", MV, N2)
    b = np.polyfit(MV, T, 1); e = T - np.polyval(b, MV)
    say(f"[total] linear rule total = {b[1]:.2f} + {b[0]:.2f} x count; RMSE {np.sqrt((e**2).mean()):.2f} points, largest error {e.abs().max():.1f}")
    x, y = E[full], T[full]; bf = []
    k = max(2, int(round(full.sum() * M_WORST / 222)))
    for _ in range(5000):
        i = rng.integers(0, len(x), k); bf.append(r2(x.values[i], y.values[i]))
    say(f"[total] movement in all 27 items: n = {full.sum()}, total median {y.median():.0f}, range {y.min():.0f}-{y.max():.0f} "
        f"(IQR {y.quantile(.25):.0f}-{y.quantile(.75):.0f}); movement count explains 0; model total vs true total R2 = {r2(x, y):.3f} {ci(bf)} (resample {k})")

IMU = ["S1_pitch_rom", "S1_yaw_rom", "S1_roll_rom", "S2_pitch_rom", "S2_yaw_rom", "S2_roll_rom", "elbow_rom", "S1_w_peak", "S2_w_peak", "S1_sparc", "dur_s"]
GLV = ["g_col0_rom", "g_col1_rom", "g_w_peak", "g_sparc", "f1_rom", "f12_rom", "fall_rom", "fall_max", "dur_s"]
def prep(df, cols):
    X = df[cols].astype(float).copy()
    for c in cols:
        if c.endswith(("_rom", "_peak", "_max")) or c == "dur_s": X[c] = np.log1p(X[c].clip(lower=0))
    return X
cols_of = lambda m: IMU if (m <= 14 or m == 26) else GLV
mk = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))

def leak():
    ids = S.index.values; KS = (5, 10, 20)
    blocks = {}
    for m in range(27):
        d = F[F.move == m]; b = prep(d, cols_of(m)).set_index(d.assess).reindex(ids)
        blocks[m] = ((b - b.mean()) / b.std()).fillna(0).values
    def rank(A):
        D = ((A[:, None] - A[None]) ** 2).sum(-1); np.fill_diagonal(D, np.inf); return np.argsort(D, 1)
    def one(m):
        rs, rk = rank(S.drop(columns=m).values.astype(float)), rank(np.hstack([blocks[j] for j in range(27) if j != m]))
        pos = {a: i for i, a in enumerate(ids)}; rg = np.random.default_rng(1000 + m); rows = []; size = {k: [] for k in KS}
        d = F[F.move == m]; X = prep(d, cols_of(m)).values; y = d.score.values.astype(int); a = d.assess.values
        for nm, (lo, hi) in {"0v1": (0, 1), "1v2": (1, 2)}.items():
            q = (y == lo) | (y == hi); Xk, yk, ak = X[q], (y[q] == hi).astype(int), a[q]; idx = np.arange(len(yk))
            for i in idx:
                def fit(drop):
                    tr = np.setdiff1d(idx, np.append(drop, i))
                    return mk().fit(Xk[tr], yk[tr]).decision_function(Xk[i:i + 1])[0] if len(np.unique(yk[tr])) == 2 else np.nan
                r = dict(move=m, boundary=nm, assess=ak[i], y=yk[i], loo=fit(np.array([], int)))
                for k in KS:
                    p = pos[ak[i]]; ex = set(ids[rs[p, :k]]) | set(ids[rk[p, :k]]); size[k].append(len(ex))
                    drop = idx[np.isin(ak, list(ex))]; r[f"like{k}"] = fit(drop)
                    others = np.setdiff1d(idx, [i]); ctl = []
                    for _ in range(3):
                        rnd = np.concatenate([rg.choice(others[yk[others] == c], (yk[drop] == c).sum(), replace=False) for c in (0, 1)])
                        ctl.append(fit(rnd.astype(int)))
                    r[f"rand{k}"] = np.nanmean(ctl)
                rows.append(r)
        return pd.DataFrame(rows), {k: np.mean(v) for k, v in size.items()}
    got = Parallel(n_jobs=-1)(delayed(one)(m) for m in range(27))
    O = pd.concat([g[0] for g in got], ignore_index=True); O.to_csv(res / "v7_leak_oof.csv", index=False)
    sz = pd.DataFrame([g[1] for g in got]).mean()
    say("[leak] mean number of look-alikes removed per test assessment: " + ", ".join(f"k={k}: {sz[k]:.1f}" for k in KS))
    modes = ["loo"] + [f"{t}{k}" for k in KS for t in ("like", "rand")]
    def aucs(O, w=None):
        A = {}
        for (m, b), g in O.groupby(["move", "boundary"]):
            ww = None if w is None else w.reindex(g.assess).fillna(0).values
            for c in modes:
                ok = g[c].notna().values & (True if ww is None else ww > 0)
                yy = g.y.values[ok]
                A[(m, b, c)] = roc_auc_score(yy, g[c].values[ok], sample_weight=None if ww is None else ww[ok]) if 0 < yy.sum() < len(yy) else np.nan
        s = pd.Series(A); s.index.names = ["move", "boundary", "mode"]; return s.unstack("boundary").reset_index()
    A = aucs(O); A["gap"] = A["0v1"] - A["1v2"]; A.to_csv(res / "v7_leak_item_auc.csv", index=False)
    def bs(seed):
        r = np.random.default_rng(seed); w = pd.Series(r.choice(ids, M_WORST)).value_counts(); b = aucs(O, w)
        return (b["0v1"] - b["1v2"]).groupby(b["mode"]).median()
    BS = pd.concat(Parallel(n_jobs=-1)(delayed(bs)(s) for s in range(1000)), axis=1).T
    for c in modes:
        g = A[A["mode"] == c]
        say(f"[leak] {c:7s}: median AUC 0v1 {g['0v1'].median():.3f}, 1v2 {g['1v2'].median():.3f}; median gap {g.gap.median():.3f} {ci(BS[c])}; 1v2 lower in {(g.gap > 0).sum()}/27")

AG = [68, 64, 66, 44, 78, 66, 90, 80, 74, 88, 56, 74, 80, 76, 64, 78, 74, 76, 80, 82, 88, 74, 80, 74, 78, 76]
KP = [.67, .61, .59, .51, .73, .65, .91, .81, .79, .87, .59, .80, .86, .72, .69, .78, .77, .71, .84, .73, .87, .77, .71, .63, .73, .82]

def rater():
    I = pd.read_csv(res / "v5_B_item_auc_ci.csv").set_index("item").loc[range(26)]
    n = F[F.move < 26].groupby(["move", "score"]).size().unstack(fill_value=0); n = n.div(n.sum(axis=1), axis=0)
    for nm, v in {"agreement": AG, "weighted kappa": KP}.items():
        say(f"[rater] {nm} vs observed 1v2 AUC across 26 items: Spearman rho = %.2f, p = %.2f" % spearmanr(v, I.cv_1v2))
    rng = np.random.default_rng(3); N = 60000; U = (rng.permutation(N) + .5) / N; e1, e2 = rng.normal(size=(2, N)), rng.normal(size=(2, N))
    LAT = {"normal": norm.ppf(U), "uniform": (U - .5) * np.sqrt(12), "U-shaped": -np.sqrt(2) * np.cos(np.pi * U)}   # all unit variance
    def sim(L, s1, s2, p):
        """noise s1 at the 0/1 threshold, s2 at the 1/2 threshold; thresholds solved so that released labels have prevalence p"""
        A1, A2 = L + s1 * e1, L + s2 * (e1 if s1 == s2 else e2)
        t1 = np.quantile(A1.max(0), p[0]); m1 = A1 > t1
        def rate(t2):
            r = m1.astype(int) + (m1 & (A2 > t2)); return r, np.ceil(r.mean(0)).astype(int)
        lo, hi = -12., 12.
        for _ in range(26):
            t = (lo + hi) / 2; _, lab = rate(t); lo, hi = (t, hi) if (lab == 2).mean() > p[2] else (lo, t)
        return rate(t)
    agree = lambda r: (r[0] == r[1]).mean()
    def kappa(r):
        w = np.abs(np.subtract.outer(range(3), range(3))) / 2; c = np.histogram2d(r[0], r[1], bins=[-.5, .5, 1.5, 2.5])[0] / r.shape[1]
        return 1 - (w * c).sum() / (w * np.outer(c.sum(1), c.sum(0))).sum()
    auc = lambda lab, L, b: roc_auc_score(lab[lab >= 1] == 2, L[lab >= 1]) if b == 12 else roc_auc_score(lab[lab <= 1] == 1, L[lab <= 1])
    def solve(f, target, hi=6.):                 # f decreases with noise
        lo = 0.
        if f(hi) > target: return hi
        for _ in range(18):
            t = (lo + hi) / 2; lo, hi = (t, hi) if f(t) > target else (lo, t)
        return t
    def item(m, lat):
        L, p = LAT[lat], n.loc[m].values; r = dict(item=m, latent=lat, target_agree=AG[m] / 100)
        for nm, ratio, stat, tg in [("equal", 1, agree, AG[m] / 100), ("double", 2, agree, AG[m] / 100), ("only12", None, agree, AG[m] / 100), ("equal_kappa", 1, kappa, KP[m])]:
            g = (lambda s: (0., s)) if ratio is None else (lambda s: (s, ratio * s))
            s = solve(lambda s: stat(sim(L, *g(s), p)[0]), tg); rr, lab = sim(L, *g(s), p)
            r |= {f"{nm}_got": stat(rr), f"{nm}_target": tg, f"{nm}_01": auc(lab, L, 1), f"{nm}_12": auc(lab, L, 12)}
        # agreement needed for an ideal sensor to have only the OBSERVED 1v2 AUC, with no disagreement at 0/1
        s = solve(lambda s: auc(sim(L, 0., s, p)[1], L, 12), I.cv_1v2[m], hi=12.); rr, lab = sim(L, 0., s, p); k = lab >= 1
        r |= dict(need_12=auc(lab, L, 12), need_agree=agree(rr), need_agree_moved=(rr[0][k] == rr[1][k]).mean(), need_sd=s)
        return r
    R = pd.DataFrame(Parallel(n_jobs=-1)(delayed(item)(m, l) for l in LAT for m in range(26)))
    R = R.join(I[["cv_0v1", "cv_1v2", "cv_1v2_hi"]], on="item"); R.to_csv(res / "v7_rater_ceiling.csv", index=False)
    say(f"[rater] observed (26 items): median 0v1 {I.cv_0v1.median():.3f}, 1v2 {I.cv_1v2.median():.3f}, median gap {(I.cv_0v1 - I.cv_1v2).median():.3f}; median published agreement {np.median(AG):.0f}%")
    for l, g in R.groupby("latent", sort=False):
        for nm, lab in [("equal", "equal noise at both boundaries"), ("double", "noise twice as large at 1/2"), ("only12", "ALL disagreement at 1/2"), ("equal_kappa", "equal noise, matched to weighted kappa")]:
            c1, c2 = g[nm + "_01"], g[nm + "_12"]
            say(f"[rater] {l:8s} | {lab}: ideal-sensor AUC 0v1 {c1.median():.3f}, 1v2 {c2.median():.3f}, gap {(c1 - c2).median():+.3f}; observed 1v2 below ideal in "
                f"{(g.cv_1v2 < c2).sum()}/26, whole worst-case CI below in {(g.cv_1v2_hi < c2).sum()}/26; median shortfall {(c2 - g.cv_1v2).median():.3f}; "
                f"max fit error {(g[nm + '_got'] - g[nm + '_target']).abs().max():.3f}, items off by >0.02: {list(g.item[(g[nm + '_got'] - g[nm + '_target']).abs() > .02])}")
        hit = (g.need_12 - g.cv_1v2).abs() < .01
        say(f"[rater] {l:8s} | agreement needed to explain the observed 1v2 AUC by disagreement alone: reachable in {hit.sum()}/26; overall median {g.need_agree.median():.0%} "
            f"(published {np.median(AG):.0f}%), among items labelled 1 or 2 median {g.need_agree_moved.median():.0%}; needed agreement below published in {(g.need_agree < g.target_agree).sum()}/26")

dict(total=total, leak=leak, rater=rater)[part]()
(res / f"v7_{part}_summary.txt").write_text("\n".join(out), encoding="utf-8")
