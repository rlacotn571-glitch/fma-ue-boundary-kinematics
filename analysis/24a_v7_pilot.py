"""Feasibility pilots for likely reviewer objections (not manuscript results).
Usage: python -I pilot_weaknesses.py <results dir> <part: total|leak|rater>"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, norm
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
res = Path(sys.argv[1]); part = sys.argv[2]
feat = pd.read_csv(res / "features_v1.csv")

if part == "total":
    S = feat.pivot(index="assess", columns="move", values="score"); T = S.sum(axis=1); M = (S > 0).sum(axis=1)
    print("complete score rows:", S.notna().all(axis=1).sum(), "of", len(S))
    r2 = np.corrcoef(T, M)[0, 1] ** 2
    q = np.polyval(np.polyfit(M, T, 2), M); r2q = 1 - ((T - q) ** 2).sum() / ((T - T.mean()) ** 2).sum()
    rng = np.random.default_rng(1); b = [np.corrcoef(T.values[i], M.values[i])[0, 1] ** 2 for i in (rng.integers(0, len(T), 112) for _ in range(2000))]
    print(f"[total] true 27-item total vs COUNT of items with any movement (no 1/2 information): R2 = {r2:.3f} "
          f"(worst-case 95% CI {np.percentile(b,2.5):.3f}-{np.percentile(b,97.5):.3f}); quadratic R2 = {r2q:.3f}")
    print(f"        spread left: same movement count, SD of total = {(T - T.groupby(M).transform('mean')).std():.2f} points; "
          f"among full-movement (27/27) assessments n={(M==27).sum()}, total range {T[M==27].min():.0f}-{T[M==27].max():.0f}")
    sys.exit()

if part == "leak":
    flat = feat[["S1_flat", "S2_flat", "g_flat"]].fillna(False).astype(bool).any(axis=1)
    F = feat[~flat & ~feat.short.astype(bool)].copy()
    IMU = ["S1_pitch_rom", "S1_yaw_rom", "S1_roll_rom", "S2_pitch_rom", "S2_yaw_rom", "S2_roll_rom", "elbow_rom", "S1_w_peak", "S2_w_peak", "S1_sparc", "dur_s"]
    GLV = ["g_col0_rom", "g_col1_rom", "g_w_peak", "g_sparc", "f1_rom", "f12_rom", "fall_rom", "fall_max", "dur_s"]
    def prep(df, cols):
        X = df[cols].astype(float).copy()
        for c in cols:
            if c.endswith(("_rom", "_peak", "_max")) or c == "dur_s": X[c] = np.log1p(X[c].clip(lower=0))
        return X
    S = feat.pivot(index="assess", columns="move", values="score")
    kin = pd.concat([prep(F[F.move == m], IMU if (m <= 14 or m == 26) else GLV).set_index(F[F.move == m].assess).add_prefix(f"{m}_") for m in range(27)], axis=1).reindex(S.index)
    kin = ((kin - kin.mean()) / kin.std()).fillna(0)
    def nn(A, k=10):
        A = np.asarray(A, float); D = ((A[:, None] - A[None]) ** 2).sum(-1); np.fill_diagonal(D, np.inf); return np.argsort(D, 1)[:, :k]
    ids = S.index.values; n1, n2 = nn(S), nn(kin)
    excl = {a: set(ids[n1[i]]) | set(ids[n2[i]]) for i, a in enumerate(ids)}
    print("[leak] look-alikes excluded per test assessment: mean", np.mean([len(v) for v in excl.values()]))
    mk = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
    out = []
    for m in range(27):
        d = F[F.move == m]; X = prep(d, IMU if (m <= 14 or m == 26) else GLV).values; y = d.score.values.astype(int); a = d.assess.values; r = {}
        for nm, (lo, hi) in {"0v1": (0, 1), "1v2": (1, 2)}.items():
            k = (y == lo) | (y == hi); Xk, yk, ak = X[k], (y[k] == hi).astype(int), a[k]
            for mode in ("loo", "excl"):
                s = np.full(len(yk), np.nan)
                for i in range(len(yk)):
                    tr = np.arange(len(yk)) != i
                    if mode == "excl": tr &= ~np.isin(ak, list(excl[ak[i]]))
                    if len(np.unique(yk[tr])) == 2: s[i] = mk().fit(Xk[tr], yk[tr]).decision_function(Xk[i:i + 1])[0]
                ok = ~np.isnan(s); r[f"{nm}_{mode}"] = roc_auc_score(yk[ok], s[ok])
        out.append(r)
    R = pd.DataFrame(out)
    for mode in ("loo", "excl"):
        g = R[f"0v1_{mode}"] - R[f"1v2_{mode}"]
        print(f"   {mode:5s}: median 0v1 {R[f'0v1_{mode}'].median():.3f}, 1v2 {R[f'1v2_{mode}'].median():.3f}, median gap {g.median():.3f}, lower in {(g>0).sum()}/27")
    sys.exit()

# rater: published % agreement and weighted kappa per item (Wiesner et al. 2024, Table 4), items 0-25 in REHAB order
AG = [68, 64, 66, 44, 78, 66, 90, 80, 74, 88, 56, 74, 80, 76, 64, 78, 74, 76, 80, 82, 88, 74, 80, 74, 78, 76]
KP = [.67, .61, .59, .51, .73, .65, .91, .81, .79, .87, .59, .80, .86, .72, .69, .78, .77, .71, .84, .73, .87, .77, .71, .63, .73, .82]
I = pd.read_csv(res / "v5_B_item_auc_ci.csv").set_index("item").loc[range(26)]
print("[rater] Spearman across 26 items (026 has no single counterpart):")
for nm, v in {"agreement": AG, "weighted kappa": KP}.items():
    print("   ", nm, "| vs AUC 1v2: rho=%.2f p=%.2f" % spearmanr(v, I.cv_1v2), "| vs AUC 0v1: rho=%.2f p=%.2f" % spearmanr(v, I.cv_0v1))
# noise ceiling: latent severity L~N(0,1), two raters see L+noise, label = ceil(mean); a PERFECT sensor knows L
rng = np.random.default_rng(2); N = 40000; L = rng.normal(size=N); e = rng.normal(size=(2, N))
sc = feat.groupby("move").score.value_counts(normalize=True).unstack().fillna(0)
rows = []
for m in range(26):
    p0, p1, p2 = sc.loc[m, [0, 1, 2]]
    def sim(sd, t1, t2):
        r = np.stack([(L + sd * e[j] > t1).astype(int) + (L + sd * e[j] > t2) for j in (0, 1)]); return r, np.ceil(r.mean(0)).astype(int)
    best = None
    for sd in np.linspace(.02, 1.2, 40):
        s = np.sqrt(1 + sd ** 2); t = np.array([norm.ppf(np.clip(p0, .01, .99)), norm.ppf(np.clip(p0 + p1, .01, .99))]) * s
        for _ in range(12):   # match label prevalence
            r, lab = sim(sd, *t); t[0] += 0.8 * s * (p0 - (lab == 0).mean()) / .3; t[1] += 0.8 * s * ((p0 + p1) - (lab <= 1).mean()) / .3; t[1] = max(t[1], t[0] + 1e-3)
        r, lab = sim(sd, *t); err = abs((r[0] == r[1]).mean() - AG[m] / 100)
        if best is None or err < best[0]: best = (err, sd, lab, (r[0] == r[1]).mean())
    err, sd, lab, ag = best
    a01 = roc_auc_score(lab[lab <= 1], L[lab <= 1]); a12 = roc_auc_score(lab[lab >= 1] == 2, L[lab >= 1])
    rows.append(dict(item=m, target=AG[m] / 100, got=ag, sd=sd, ceil01=a01, ceil12=a12, obs01=I.cv_0v1[m], obs12=I.cv_1v2[m], hi12=I.cv_1v2_hi[m]))
R = pd.DataFrame(rows)
print("    fit error in agreement, max:", (R.got - R.target).abs().max().round(3))
print(f"    PERFECT-sensor ceiling given published rater noise: median 0v1 {R.ceil01.median():.3f}, 1v2 {R.ceil12.median():.3f}; ceiling gap {(R.ceil01-R.ceil12).median():+.3f}")
print(f"    observed: median 0v1 {R.obs01.median():.3f}, 1v2 {R.obs12.median():.3f}; gap {(R.obs01-R.obs12).median():+.3f}")
print(f"    observed 1v2 below ceiling in {(R.obs12<R.ceil12).sum()}/26; whole worst-case CI below ceiling in {(R.hi12<R.ceil12).sum()}/26; median shortfall {(R.ceil12-R.obs12).median():.3f}")
print(f"    observed 0v1 ABOVE its ceiling in {(R.obs01>R.ceil01).sum()}/26 (would mean REHAB raters agreed better than ESTREL's)")
print(R.round(3).to_string(index=False))
