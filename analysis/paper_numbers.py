"""Recompute the numbers of the paper from the stored predictions and annotations.

Input   outputs/  (predictions, annotations, corpora and tables written by final_notebook.ipynb)
Output  outputs/paper/paper_numbers.json   every recomputed value
        outputs/paper/target_response.csv  target movement and leakage per variant and seed
        outputs/paper/baseline_cda.csv     direction accuracy of the single-score baselines

The script also repeats the paired tests of the notebook with the same random seed and stops with
an error if a value differs from outputs/statistics/significance_tests.csv or the stored tables.
Zero-shot correlations are read from the stored table, because the item-level predictions on
Simplicity-DA are not part of this repository.

Usage, from the repository root:  python analysis/paper_numbers.py     (about 15 seconds, no GPU)
Needs numpy and pandas.
"""
import json
import re
import string
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DEST = OUT / "paper"
SIG = "0df97dd90d865a37"                    # training signature of the reported runs
SEEDS = (42, 1337, 2024)
AXES = ("meaning", "simplicity", "fluency")
VARIANTS = {"base": "V0 Base (single head)", "multihead": "V1 Multi-head (human only)",
            "directional": "V2 + Directional CF", "triguard": "V3 TriGuard (full)"}
SHORT = {"base": "V0", "multihead": "V1", "directional": "V2", "triguard": "V3"}
BASELINES = {"length_ratio": "Length ratio", "token_f1_source": "Token-F1 vs source",
             "fkgl": "FKGL (negated)", "delta_fkgl": "Delta-FKGL", "sari": "SARI",
             "bertscore_src": "BERTScore-F1 (vs source)", "bertscore_ref": "BERTScore-F1 (vs references)",
             "sle": "SLE", "sle_delta": "Delta-SLE"}
BOOT_SEED, N_BOOT = 20260916, 2000          # as in outputs/configs/experiment_config.json

checks = []


def check(name, value, stored, tol):
    """Compare a recomputed value with the one stored by the notebook."""
    checks.append((name, float(value), float(stored), abs(float(value) - float(stored)) <= tol))


# ------------------------------------------------------------------ bootstrap over source sentences
def cluster_weights(groups):
    """Row weights of the observed sample (first row) and of N_BOOT cluster resamples."""
    _, g = np.unique(np.asarray(groups), return_inverse=True)
    rng, n = np.random.default_rng(BOOT_SEED), g.max() + 1
    w = [np.ones(len(g))]
    w += [np.bincount(rng.integers(0, n, size=n), minlength=n)[g] for _ in range(N_BOOT)]
    return np.asarray(w, float)


def wmean(x, w):
    return w @ np.asarray(x, float) / w.sum(1)


def wcorr(x, y, w):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = wmean(x, w), wmean(y, w)
    cov = wmean(x * y, w) - mx * my
    return cov / np.sqrt((wmean(x * x, w) - mx ** 2) * (wmean(y * y, w) - my ** 2))


def interval(z):
    lo, hi = np.percentile(z[1:], [2.5, 97.5])
    return {"est": float(z[0]), "lo": float(lo), "hi": float(hi)}


def spearman(x, y):
    return float(np.corrcoef(pd.Series(np.asarray(x)).rank(), pd.Series(np.asarray(y)).rank())[0, 1])


# ------------------------------------------------------------------ stored predictions
def read_cf(variant, seed):
    d = pd.read_csv(OUT / f"predictions/{variant}/cf_pooled_seed{seed}_{SIG}.csv")
    return d.sort_values("cf_id").reset_index(drop=True)


def read_oof(variant, seed):
    d = pd.read_csv(OUT / f"predictions/{variant}/oof_pooled_seed{seed}_{SIG}.csv")
    return d.sort_values("example_id").reset_index(drop=True)


def responses(d):
    """Signed change on the target axis and mean absolute change on the other two axes."""
    delta = np.stack([(d[f"cf_{a}"] - d[f"orig_{a}"]).to_numpy() for a in AXES], 1)
    k = d.target_axis.map(AXES.index).to_numpy()
    target = delta[np.arange(len(d)), k]
    return target, (np.abs(delta).sum(1) - np.abs(target)) / 2, delta


cf = {v: [read_cf(v, s) for s in SEEDS] for v in VARIANTS}
oof = {v: [read_oof(v, s) for s in SEEDS] for v in VARIANTS}
meta = cf["triguard"][0]
unseen = (meta.family_role == "unseen_test").to_numpy()
item = meta[unseen].reset_index(drop=True)
axis, family = item.target_axis.to_numpy(), item.perturbation_family.to_numpy()
no_reversal = family != "relation_reversal"
W = cluster_weights(item.group_id)
R = {"alignment": {}, "cda": {}, "leakage": {}, "response": {}, "paired": {}, "purity": {},
     "corpus": {}, "shortcut": {}, "baseline_cda": {}, "cost": {}}


def macro(x, rows=None, w=W):
    """Unweighted mean of the three per-axis means, for the sample and every resample."""
    rows = np.ones(len(axis), bool) if rows is None else rows
    return np.mean([wmean(np.asarray(x)[rows & (axis == a)], w[:, rows & (axis == a)]) for a in AXES], 0)


# ------------------------------------------------------------------ direction accuracy, leakage, response
stored_cda = pd.read_csv(OUT / "metrics/cda_by_family.csv").set_index(["metric", "seed", "perturbation_family"])
stored_t4 = pd.read_csv(OUT / "tables/table4_counterfactual_robustness.csv").set_index("Metric")
pair, seed_rows = {}, []
for v, label in VARIANTS.items():
    t, n = zip(*[responses(d[unseen])[:2] for d in cf[v]])
    t, n = np.array(t), np.array(n)
    pair[v] = {"correct": (t < 0).mean(0), "leak": n.mean(0), "move": np.abs(t).mean(0), "drop": -t.mean(0)}
    per_seed = {"cda": [], "leak": [], "move": []}
    for s, ts, ns in zip(SEEDS, t, n):
        row = {"variant": SHORT[v], "seed": s}
        for a in AXES:
            m = axis == a
            row |= {f"cda_{a}": (ts[m] < 0).mean(), f"leak_{a}": ns[m].mean(), f"move_{a}": np.abs(ts[m]).mean()}
        for q in per_seed:
            row[f"{q}_macro"] = np.mean([row[f"{q}_{a}"] for a in AXES])
        row["leak_per_move"] = row["leak_macro"] / row["move_macro"]
        seed_rows.append(row)
        for f in np.unique(family):
            check(f"CDA {SHORT[v]} seed {s} {f}", (ts[family == f] < 0).mean(), stored_cda.loc[(label, s, f), "cda"], 1e-9)
    mine = pd.DataFrame([r for r in seed_rows if r["variant"] == SHORT[v]])
    for q, key in (("cda", "cda"), ("leak", "leakage")):
        R[key][SHORT[v]] = {c: {"mean": mine[f"{q}_{c}"].mean(), "sd": mine[f"{q}_{c}"].std()} for c in (*AXES, "macro")}
    R["cda"][SHORT[v]]["by_family"] = {f: float((t[:, family == f] < 0).mean()) for f in np.unique(family)}
    # Ties: target score unchanged at the half precision of the stored outputs (macro over axes).
    R["cda"][SHORT[v]]["ties"] = float(np.mean([(t[:, axis == a] == 0).mean() for a in AXES]))
    moved = {a: t[:, axis == a][t[:, axis == a] != 0] for a in AXES}
    R["cda"][SHORT[v]]["without_ties"] = {a: float((x < 0).mean()) for a, x in moved.items()}
    R["cda"][SHORT[v]]["macro_without_ties"] = float(np.mean([(x < 0).mean() for x in moved.values()]))
    R["cda"][SHORT[v]]["technical_term_rises"] = float((t[:, family == "technical_term_substitution"] > 0).mean())
    R["leakage"][SHORT[v]]["by_family"] = {f: float(n[:, family == f].mean()) for f in np.unique(family)}
    R["leakage"][SHORT[v]]["macro_without_reversal"] = float(macro(pair[v]["leak"], no_reversal)[0])
    # How often the damaged axis is the one that falls most
    first = []
    for d in cf[v]:
        dl = responses(d[unseen])[2]
        k = item.target_axis.map(AXES.index).to_numpy()
        rest = np.where(np.arange(3) == k[:, None], np.inf, dl).min(1)
        first.append(dl[np.arange(len(k)), k] < rest)
    R["response"][f"{SHORT[v]}_target_falls_most"] = float(macro(np.mean(first, 0))[0])
    mv, lk, dr = macro(pair[v]["move"]), macro(pair[v]["leak"]), macro(pair[v]["drop"])
    R["response"][SHORT[v]] = {"target_movement": interval(mv), "target_drop": interval(dr),
                               "leakage_per_target_movement": interval(lk / mv)}
    for a in AXES:
        check(f"CDA {SHORT[v]} {a}", R["cda"][SHORT[v]][a]["mean"], stored_t4.loc[label, f"CDA_{a}"], 6e-5)
        check(f"leakage {SHORT[v]} {a}", R["leakage"][SHORT[v]][a]["mean"], stored_t4.loc[label, f"Leak_{a}"], 6e-5)
    check(f"CDA {SHORT[v]} macro", R["cda"][SHORT[v]]["macro"]["mean"], stored_t4.loc[label, "CDA_macro_unseen"], 6e-5)
    check(f"leakage {SHORT[v]} macro", R["leakage"][SHORT[v]]["macro"]["mean"], stored_t4.loc[label, "Leak_macro"], 6e-5)
seed_rows = pd.DataFrame(seed_rows)

# What the invariance term changes: V3 relative to V2 (macro values, bootstrap over sources)
for tag, rows in (("all_families", None), ("without_reversal", no_reversal)):
    m = {(v, q): macro(pair[v][q], rows) for v in ("directional", "triguard") for q in ("leak", "move", "drop")}
    d = {q: interval(m["triguard", q] / m["directional", q] - 1) for q in ("leak", "move", "drop")}
    d["leak_per_move_difference"] = interval(m["triguard", "leak"] / m["triguard", "move"]
                                             - m["directional", "leak"] / m["directional", "move"])
    R["response"][f"V3_vs_V2_{tag}"] = d

# ------------------------------------------------------------------ paired tests of the notebook
stored = pd.read_csv(OUT / "statistics/significance_tests.csv").set_index(["family", "comparison", "axis"])


def paired(test, other, ax, z):
    s, r = stored.loc[(test, f"{VARIANTS['triguard']} vs {other}", ax)], interval(z)
    for q, c in (("est", "diff"), ("lo", "ci_lo"), ("hi", "ci_hi")):
        check(f"{test} | {other} | {ax} | {c}", r[q], s[c], 2e-5)
    R["paired"][f"{test} | V3 vs {other} | {ax}"] = r | {"p_adj": float(s.p_adj_bh)}


def seed_mean(v):
    return {a: np.mean([d[f"pred_{a}"] for d in oof[v]], 0) for a in AXES}


gold = oof["triguard"][0]
Wo = cluster_weights(gold.group_id)
ref = seed_mean("triguard")
base = pd.read_csv(OUT / "baselines/predictions/baselines_primary.csv").set_index("example_id").loc[gold.example_id]
others = {VARIANTS[v]: seed_mean(v) for v in ("base", "multihead", "directional")}
others |= {name: {a: base[c].to_numpy() for a in AXES} for c, name in BASELINES.items()}
for name, pred in others.items():
    for a in AXES:
        paired("PRIMARY-1 in-domain human r", name, a, wcorr(ref[a], gold[a], Wo) - wcorr(pred[a], gold[a], Wo))
for v in ("base", "multihead", "directional"):
    for q, test in (("correct", "SECONDARY-3 CDA (unseen)"), ("leak", "SECONDARY-4 leakage (unseen, lower better)")):
        d = pair["triguard"][q] - pair[v][q]
        for a in (*AXES, "macro"):              # "macro" here pools all 882 pairs, as in the notebook
            m = np.ones(len(d), bool) if a == "macro" else axis == a
            paired(test, VARIANTS[v], a, wmean(d[m], cluster_weights(item.group_id[m])))
d = pair["triguard"]["leak"] - pair["directional"]["leak"]
for tag, m in (("pooled", no_reversal), ("meaning", no_reversal & (axis == "meaning"))):
    R["paired"][f"leakage without relation reversal | V3 vs V2 | {tag}"] = interval(
        wmean(d[m], cluster_weights(item.group_id[m]))) | {"pairs": int(m.sum())}

# ------------------------------------------------------------------ alignment with human ratings
for v, label in VARIANTS.items():
    r = {a: np.array([np.corrcoef(x[f"pred_{a}"], x[a])[0, 1] for x in oof[v]]) for a in AXES}
    r["mean"] = np.mean([r[a] for a in AXES], 0)
    rho = np.mean([[spearman(x[f"pred_{a}"], x[a]) for a in AXES] for x in oof[v]])
    R["alignment"][SHORT[v]] = {a: {"mean": x.mean(), "sd": x.std(ddof=1), "min": x.min(), "max": x.max()}
                                for a, x in r.items()} | {"spearman_mean": rho}
    s = pd.read_csv(OUT / "tables/table2_human_alignment.csv").set_index("Metric").loc[label]
    for a in AXES:
        check(f"r {SHORT[v]} {a}", r[a].mean(), s[f"r_{a}"], 6e-4)
R["alignment"]["seed_averaged_simplicity"] = {
    SHORT[v]: float(np.corrcoef(seed_mean(v)["simplicity"], gold.simplicity)[0, 1]) for v in VARIANTS}
ext = pd.read_csv(OUT / "tables/table3_cross_dataset.csv").set_index("Metric")
R["alignment"]["zero_shot"] = {m: {a: float(x[f"r_{a}"]) for a in AXES} for m, x in ext.iterrows()}


# ------------------------------------------------------------------ corpus properties
def axis_correlations(d):
    c = d[list(AXES)].corr().to_numpy()
    return sorted(float(x) for x in c[np.triu_indices(3, 1)])


prim = pd.read_csv(OUT / "data/processed/pairs_primary.csv")
exte = pd.read_csv(OUT / "data/processed/pairs_external.csv")
cfs = pd.read_csv(OUT / "data/counterfactuals/cf_primary_342280c7034d.csv").sort_values("cf_id").reset_index(drop=True)
assert (cfs.cf_id == meta.cf_id).all()
sizes = cfs.perturbation_family.value_counts()
R["corpus"] = {
    "items": len(prim), "sources": prim.group_id.nunique(), "zero_shot_items": len(exte),
    "zero_shot_sources": exte.group_id.nunique(), "counterfactuals": len(cfs),
    "smallest_family": int(sizes.min()), "largest_family": int(sizes.max()),
    "unseen_pairs": len(item), "unseen_sources": item.group_id.nunique(),
    "axis_correlations_simpda": axis_correlations(prim), "axis_correlations_simplicity_da": axis_correlations(exte)}
raw = pd.read_csv(OUT / "data/raw/simpeval/simpDA_2022.csv")
for a, col in zip(AXES, ("Answer.adequacy", "Answer.simplicity", "Answer.fluency")):
    g = raw.groupby(["Input.original", "Input.system"])[col]
    between, within = 3 * g.mean().var(), g.var().mean()        # one-way ANOVA, three raters per output
    R["corpus"][a] = {"mean": float(prim[a].mean()), "share_at_least_0.9": float((prim[a] >= 0.9).mean()),
                      "reliability_of_mean": float((between - within) / between),
                      "raters_per_item": sorted(g.size().unique().tolist())}


# ------------------------------------------------------------------ source-overlap shortcut of V1
def tokens(text):
    """Tokens as in the notebook: lower case, punctuation split off."""
    return re.sub(r"\s+", " ", re.sub(rf"([{re.escape(string.punctuation)}])", r" \1 ", str(text).lower())).split()


def token_f1(a, b):
    a, b = Counter(tokens(a)), Counter(tokens(b))
    overlap = sum((a & b).values())
    return 0.0 if overlap == 0 else 2 * overlap / (sum(a.values()) + sum(b.values()))


change = np.array([token_f1(s, c) - token_f1(s, o) for s, c, o in
                   zip(cfs.source, cfs.cf_candidate, cfs.original_candidate)])
R["shortcut"]["overlap_vs_human_simplicity"] = float(np.corrcoef(base.token_f1_source, gold.simplicity)[0, 1])
tech = (meta.perturbation_family == "technical_term_substitution").to_numpy()
for v in ("multihead", "triguard"):
    ds = np.mean([responses(x)[2][:, 1] for x in cf[v]], 0)
    R["shortcut"][SHORT[v]] = {"all_counterfactuals": float(np.corrcoef(change, ds)[0, 1]),
                               "unseen_families": float(np.corrcoef(change[unseen], ds[unseen])[0, 1]),
                               "technical_term": float(np.corrcoef(change[tech], ds[tech])[0, 1])}

# ------------------------------------------------------------------ direction accuracy of the baselines
b = pd.read_csv(OUT / "baselines/predictions/baselines_cf_unseen_342280c7034d.csv").set_index("cf_id").loc[item.cf_id]
rows = []
for c in ("token_f1_source", "fkgl", "delta_fkgl", "bertscore_src", "sle", "sle_delta"):
    fell = (b[f"cf_{c}"] < b[f"orig_{c}"]).to_numpy()
    rows.append({"metric": BASELINES[c]} | {a: fell[axis == a].mean() for a in AXES})
R["baseline_cda"] = {r["metric"]: {a: float(r[a]) for a in AXES} for r in rows}
check("CDA BERTScore meaning", R["baseline_cda"]["BERTScore-F1 (vs source)"]["meaning"],
      stored_t4.loc["BERTScore-F1 (vs source)", "CDA_meaning"], 6e-5)
check("CDA SLE simplicity", R["baseline_cda"]["SLE"]["simplicity"], stored_t4.loc["SLE", "CDA_simplicity"], 6e-5)

# ------------------------------------------------------------------ human axis-purity gate
hv = OUT / "data/human_validation"
tag = "67f77b3f0156_fb68bbb70d64"
ann = pd.read_csv(hv / f"axis_purity_annotations_{tag}.csv", encoding="utf-8-sig").merge(
    pd.read_csv(hv / f"axis_purity_answer_key_{tag}.csv"), on="pair_id")
gate = pd.read_csv(hv / "axis_purity_results.csv").set_index("perturbation_family")


def gwet_ac2(x):
    """Gwet's AC2 with linear ordinal weights on the scale -2..+2; x has one row per item."""
    scale = np.arange(-2, 3)
    w = 1 - np.abs(scale[:, None] - scale) / 4
    n = (x[:, :, None] == scale).sum(1)
    r = n.sum(1, keepdims=True)
    agree = ((n * (n @ w - 1)).sum(1) / (r[:, 0] * (r[:, 0] - 1))).mean()
    pi = (n / r).mean(0)
    chance = w.sum() * (pi * (1 - pi)).sum() / 20
    return (agree - chance) / (1 - chance)


for f, g in ann.groupby("perturbation_family"):
    k = g.hidden_target_axis.iloc[0]
    x = {a: g[[f"annotator_{i}_{a}_delta" for i in (1, 2, 3)]].to_numpy() for a in AXES}
    effect = -x[k].mean()
    ratio = np.mean([abs(x[a].mean()) for a in AXES if a != k]) / effect
    weight = float(np.clip(1 - ratio / 0.40, 0, 1))
    R["purity"][f] = {"E_k": effect, "rho": ratio, "AC2": gwet_ac2(x[k]), "w": weight, "pairs": len(g),
                      "mean_change": {a: x[a].mean() for a in AXES}}
    for mine_, col in ((effect, "target_effect"), (ratio, "leakage_ratio"), (gwet_ac2(x[k]), "ac2_target"),
                       (weight, "PURITY_WEIGHT")):
        check(f"gate {f} {col}", mine_, gate.loc[f, col], 6e-5)

# ------------------------------------------------------------------ cost
runs = pd.read_csv(OUT / "metrics/run_index.csv")
main = runs[(runs.training_signature == SIG) & runs.variant.isin(VARIANTS)]
R["cost"] = {"runs": len(main), "gpu_hours": main.train_seconds.sum() / 3600,
             "train_items_per_fold": sorted(int(x) for x in main.n_train.unique())}
for v in VARIANTS:
    m = main[main.variant == v]
    R["cost"][SHORT[v]] = {"train_seconds": m.train_seconds.mean(), "infer_ms": m.infer_ms_per_example.mean(),
                           "peak_gib": m.peak_gpu_gib.max()}

# ------------------------------------------------------------------ write and report
DEST.mkdir(parents=True, exist_ok=True)
(DEST / "paper_numbers.json").write_text(
    json.dumps(R, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")
seed_rows.round(6).to_csv(DEST / "target_response.csv", index=False)
pd.DataFrame(rows).round(4).to_csv(DEST / "baseline_cda.csv", index=False)
failed = [c for c in checks if not c[3]]
print(f"{len(checks) - len(failed)} of {len(checks)} recomputed values match the stored notebook results")
for name, value, old, _ in failed:
    print(f"  MISMATCH {name}: recomputed {value:.6f}, stored {old:.6f}")
if failed:
    raise SystemExit(1)
