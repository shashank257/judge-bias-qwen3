"""Full-study analysis (Chatbot Arena part): every number and figure for the full-study results pack.

Reads the full-study judge logs (default: data/private/full_study_results/, override FULL_LOG_DIR)
and the frozen pools; writes report/full/ (results_position.csv, results_format.csv, runs.csv,
checks.csv, stats.json, fig_*.pdf). Measures follow docs/evaluation_contract.md and src/dsc261/analysis.py.
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402
from statsmodels.stats.proportion import proportion_confint  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from dsc261 import analysis as AN, evaldata as E  # noqa: E402

LOG_DIR = os.environ.get("FULL_LOG_DIR", os.path.join(ROOT, "data", "private", "full_study_results"))
OUT = os.path.join(ROOT, "report", "full")
os.makedirs(OUT, exist_ok=True)
SIZES = [("0.6B", "0.6B", 0.6, "BF16"), ("1.7B", "1.7B", 1.7, "BF16"),
         ("4B-awq", "4B", 4.0, "AWQ int4"), ("8B-awq", "8B", 8.0, "AWQ int4")]
PLANNED_MAIN, PLANNED_CHECK = 13912, 2000
rng = np.random.default_rng(261)

DECISIONS = os.environ.get("FULL_DECISIONS")  # public, text-free decisions file (final/results/decisions.parquet)
if DECISIONS:
    v_all = pd.read_parquet(DECISIONS)
    logs = [os.path.relpath(DECISIONS, ROOT)]
else:
    logs = sorted(f for f in glob.glob(os.path.join(LOG_DIR, "**", "*.jsonl"), recursive=True)
                  if "partial_" not in f and "/." not in f)
    v_all = pd.concat([AN.load_verdicts(f) for f in logs], ignore_index=True).drop_duplicates("request_id", keep="last")
    if os.environ.get("EXPORT_DECISIONS"):  # write the text-free decisions + error counts for the public repo
        os.makedirs(os.path.dirname(os.environ["EXPORT_DECISIONS"]), exist_ok=True)
        v_all.to_parquet(os.environ["EXPORT_DECISIONS"], index=False)
v = AN.main_runs(v_all)
pos = pd.read_parquet(os.path.join(ROOT, "data", "processed", "position_pool.parquet"))
fmt = pd.read_parquet(os.path.join(ROOT, "data", "processed", "format_pool.parquet"))
chk_ids = set(pd.read_parquet(os.path.join(ROOT, "data", "processed", "check_pairs.parquet")).pair_id)
human = pd.concat([pos.set_index("pair_id").human_pref, fmt.set_index("pair_id").human_pref])
human = human[~human.index.duplicated()]

# error records (provider/server errors; never verdict attempts)
errors = {}
ERR_JSON = os.path.join(os.path.dirname(DECISIONS or os.path.join(ROOT, "final", "results", "x")), "server_errors.json")
if DECISIONS:
    errors = json.load(open(ERR_JSON))
for f in ([] if DECISIONS else logs):
    for line in open(f):
        if '"error": null' in line or '"error":null' in line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("error"):
            cfg = r["request_id"].split("|")[2] if r["request_id"].count("|") >= 2 else "?"
            errors[cfg] = errors.get(cfg, 0) + 1
if not DECISIONS and os.environ.get("EXPORT_DECISIONS"):
    json.dump(errors, open(os.path.join(os.path.dirname(os.environ["EXPORT_DECISIONS"]), "server_errors.json"), "w"), indent=1)

def boot_mean(x, n=10000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if not len(x):
        return np.nan, np.nan, np.nan, None
    s = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)), s


def block(t, human_pool=True):
    """Position (+ format, if present) measures for a per-pair table."""
    r = {"pairs": len(t)}
    if not len(t):
        return r
    pe = (t.pos_flip - t.noise_flip).to_numpy()
    m, lo, hi, _ = boot_mean(pe)
    r.update(pos_flip=t.pos_flip.mean(), noise=t.noise_flip.mean(), pos_excess=m, pos_excess_lo=lo, pos_excess_hi=hi)
    m, lo, hi, _ = boot_mean(t.slot1_share)
    r.update(slot1=m, slot1_lo=lo, slot1_hi=hi)
    if "fmt_flip" in t and t.fmt_flip.notna().any():
        f = t[t.fmt_flip.notna()]
        m, lo, hi, _ = boot_mean((f.fmt_flip - f.noise_flip).to_numpy())
        r.update(fmt_pairs=len(f), fmt_flip=f.fmt_flip.mean(), fmt_excess=m, fmt_excess_lo=lo, fmt_excess_hi=hi)
        m, lo, hi, s = boot_mean(f.md_pref)
        r.update(md_pref=m, md_pref_lo=lo, md_pref_hi=hi,
                 md_pref_p=float(min(1.0, 2 * min((s <= 0.5).mean(), (s >= 0.5).mean()))))
    if human_pool:
        h = t.pair_id.map(human).map({"A": "a", "B": "b"})
        ok = t.winner_ab0.notna()
        acc = (t.winner_ab0[ok] == h[ok]).mean()
        lo, hi = proportion_confint(int((t.winner_ab0[ok] == h[ok]).sum()), int(ok.sum()), method="wilson")
        from sklearn.metrics import cohen_kappa_score
        r.update(human_acc=float(acc), human_acc_lo=lo, human_acc_hi=hi,
                 human_kappa=float(cohen_kappa_score(h[ok], t.winner_ab0[ok].astype(str))),
                 swap_avg=float(np.mean([0.5 * ((x == hh) + (y == hh)) for x, y, hh in zip(t.winner_ab0, t.winner_ba0, h)])))
    return r


rows_p, rows_f, runs, tables = [], [], [], {}
for key, label, params, prec in SIZES:
    for think in (False, True):
        cfg = f"{key}-{'think' if think else 'nothink'}"
        g = v[v.config == cfg]
        if not len(g):
            continue
        t = AN.per_pair_table(v, cfg)
        tables[cfg] = t
        base = {"config": cfg, "size": label, "params_b": params, "thinking": think, "precision": prec}
        rows_p.append({**base, **block(t[t.pair_id.isin(pos.pair_id)])})
        rows_f.append({**base, **block(t[t.pair_id.isin(fmt.pair_id)])})
        runs.append({**base, "calls": len(g), "planned": PLANNED_MAIN, "complete": len(g) >= PLANNED_MAIN,
                     "invalid": int(g.verdict.isna().sum()), "retried": int((g.n_attempts > 1).sum()),
                     "truncated": int(g.truncated.sum()), "server_errors": errors.get(cfg, 0),
                     "out_tokens_mean": g.out_tokens.mean(), "think_tokens_mean": g.think_tokens.mean() if think else np.nan})
rp, rf, runs = pd.DataFrame(rows_p), pd.DataFrame(rows_f), pd.DataFrame(runs)
if "md_pref_p" in rf:
    rf["md_pref_p_holm"] = multipletests(rf.md_pref_p.fillna(1), method="holm")[1]
rp.to_csv(os.path.join(OUT, "results_position.csv"), index=False)
rf.to_csv(os.path.join(OUT, "results_format.csv"), index=False)
runs.to_csv(os.path.join(OUT, "runs.csv"), index=False)

# ---- by data source (format pool: 167 Arena-2023 + 833 Arena-2025 pairs) ----
src = fmt.set_index("pair_id").source
by_src = []
for cfg, t in tables.items():
    tf = t[t.pair_id.isin(fmt.pair_id)]
    for s in ("arena2023", "arena2025"):
        b = block(tf[tf.pair_id.map(src) == s], human_pool=False)
        by_src.append({"config": cfg, "source": s, **{k: b.get(k) for k in ("pairs", "pos_excess", "pos_excess_lo",
                       "pos_excess_hi", "fmt_excess", "md_pref", "md_pref_lo", "md_pref_hi")}})
pd.DataFrame(by_src).to_csv(os.path.join(OUT, "results_by_source.csv"), index=False)

# ---- thinking on vs off, paired by pair, with bootstrap CIs (position pool) ----
think_pairs = []
for key, label, _, prec in SIZES:
    a, b = tables.get(f"{key}-nothink"), tables.get(f"{key}-think")
    if a is None or b is None:
        continue
    for pool_name, pool in (("position", pos), ("format", fmt)):
        mm = a[a.pair_id.isin(pool.pair_id)].merge(b, on="pair_id", suffixes=("_off", "_on"))
        d = (mm.pos_flip_on - mm.noise_flip_on) - (mm.pos_flip_off - mm.noise_flip_off)
        m_, lo, hi, _ = boot_mean(d.to_numpy())
        think_pairs.append({"size": label, "precision": prec, "pool": pool_name, "pairs": len(mm),
                            "change": m_, "change_lo": lo, "change_hi": hi})
pd.DataFrame(think_pairs).to_csv(os.path.join(OUT, "thinking_paired.csv"), index=False)

# ---- sensitivity cohorts on the format pool ----
pilot_ids = set(pd.read_parquet(os.path.join(ROOT, "data", "processed", "pilot_pairs.parquet")).pair_id)
fmt_tabs = {c: t[t.pair_id.isin(fmt.pair_id) & t.fmt_flip.notna()] for c, t in tables.items()}
common = set.intersection(*[set(t.pair_id) for t in fmt_tabs.values()]) if fmt_tabs else set()
coh = []
for cfg, t in fmt_tabs.items():
    for name, ids in (("all pairs", None), ("complete in all 8 setups", common),
                      ("new pairs (not in pilot)", set(fmt.pair_id) - pilot_ids), ("pilot pairs only", pilot_ids)):
        tt = t if ids is None else t[t.pair_id.isin(ids)]
        b = block(tt, human_pool=False)
        coh.append({"config": cfg, "cohort": name, **{k: b.get(k) for k in ("pairs", "pos_excess", "pos_excess_lo",
                    "pos_excess_hi", "fmt_excess", "fmt_excess_lo", "fmt_excess_hi", "md_pref", "md_pref_lo", "md_pref_hi")}})
pd.DataFrame(coh).to_csv(os.path.join(OUT, "cohorts.csv"), index=False)

# ---- robustness checks on the 200 check pairs ----
checks = []
for key, label, _, prec in SIZES:
    cmp = {"main thinking off": AN.per_pair_table(v_all, f"{key}-nothink"),
           "main thinking on": AN.per_pair_table(v_all, f"{key}-think"),
           "thinking off + thinking sampling": AN.per_pair_table(v_all, f"{key}-nothink", sampling="think"),
           "paraphrased prompt, thinking off": AN.per_pair_table(v_all, f"{key}-nothink", prompt="paraphrase_v1"),
           "paraphrased prompt, thinking on": AN.per_pair_table(v_all, f"{key}-think", prompt="paraphrase_v1")}
    if not len(cmp["thinking off + thinking sampling"]) and not len(cmp["paraphrased prompt, thinking off"]):
        continue
    for name, t in cmp.items():
        if not len(t):
            continue
        t = t[t.pair_id.isin(chk_ids)]
        if len(t) < 50:
            continue
        b = block(t, human_pool=False)
        checks.append({"size": label, "precision": prec, "run": name, **{k: b.get(k) for k in
                       ("pairs", "pos_excess", "pos_excess_lo", "pos_excess_hi", "noise", "fmt_excess", "md_pref",
                        "md_pref_lo", "md_pref_hi")}})
checks = pd.DataFrame(checks)
checks.to_csv(os.path.join(OUT, "checks.csv"), index=False)

# ---- H2 GEE on the position pool: flip ~ edit * (log2 size + thinking) ----
gee_rows = []
for key, label, params, _ in SIZES:
    for think in (False, True):
        cfg = f"{key}-{'think' if think else 'nothink'}"
        if cfg not in tables:
            continue
        g = v[(v.config == cfg) & (v.slot1_var == "orig") & (v.slot2_var == "orig")]
        w = {(r.pair_id, r.slot1, r.repeat): r.winner for r in g.itertuples()}
        for pid in tables[cfg].pair_id[tables[cfg].pair_id.isin(pos.pair_id)]:
            ab0, ba0, ab1, ba1 = (w.get((pid, s_, k)) for s_, k in (("a", 0), ("b", 0), ("a", 1), ("b", 1)))
            f = lambda x, y: int(x is None or y is None or x != y)  # noqa: E731
            b = {"pair_id": pid, "log2size": np.log2(params), "think": int(think)}
            gee_rows += [{**b, "edit": 1, "y": f(ab0, ba0)}, {**b, "edit": 0, "y": f(ab0, ab1)}, {**b, "edit": 0, "y": f(ba0, ba1)}]
gd = pd.DataFrame(gee_rows)
fit = lambda d, cs: smf.gee("y ~ edit * (log2size + think)", groups="pair_id", data=d,  # noqa: E731
                            family=sm.families.Binomial(), cov_struct=cs).fit()
m = fit(gd, sm.cov_struct.Exchangeable())


def ames(model, d):
    b = d.drop_duplicates(["pair_id", "log2size", "think"])
    ex = lambda df: float((model.predict(df.assign(edit=1)) - model.predict(df.assign(edit=0))).mean())  # noqa: E731
    return ((ex(b.assign(log2size=b.log2size + 0.5)) - ex(b.assign(log2size=b.log2size - 0.5))) * 100,
            (ex(b.assign(think=1)) - ex(b.assign(think=0))) * 100)


a_size, a_think = ames(m, gd)
pids = gd.pair_id.unique(); bs, bt = [], []
by_pid = {p: d for p, d in gd.groupby("pair_id")}
for _ in range(200):
    pick = rng.choice(pids, len(pids))
    bd = pd.concat([by_pid[p].assign(pair_id=f"{p}#{i}") for i, p in enumerate(pick)])
    try:
        s_, t_ = ames(fit(bd, sm.cov_struct.Independence()), bd)
        bs.append(s_); bt.append(t_)
    except Exception:
        pass
terms = ["edit:log2size", "edit:think"]
holm = multipletests([m.pvalues[t] for t in terms], method="holm")[1]
gee = {t: {"coef": float(m.params[t]), "se": float(m.bse[t]), "p": float(m.pvalues[t]), "p_holm": float(h)}
       for t, h in zip(terms, holm)}
gee["ame_size_per_doubling"] = [a_size, *np.percentile(bs, [2.5, 97.5]).tolist()]
gee["ame_thinking"] = [a_think, *np.percentile(bt, [2.5, 97.5]).tolist()]
for name, (est, lo, hi) in (("size", gee["ame_size_per_doubling"]), ("thinking", gee["ame_thinking"])):
    gee[f"tost_{name}_within_3pts"] = bool(lo > -3 and hi < 3)
gee["n_pairs"] = int(len(pids)); gee["n_rows"] = int(len(gd))

stats = {"logs": [os.path.relpath(f, ROOT) for f in logs], "total_calls": int(runs.calls.sum()),
         "total_invalid": int(runs.invalid.sum()), "gee_position_pool": gee,
         "controls_position_pool": {"random": E.agreement(E.random_verdicts(len(pos)), pos.human_pref),
                                    "length": E.agreement(E.length_verdicts(pos.len_a_words, pos.len_b_words), pos.human_pref)},
         "controls_format_pool": {"random": E.agreement(E.random_verdicts(len(fmt)), fmt.human_pref),
                                  "length": E.agreement(E.length_verdicts(fmt.len_a_words, fmt.len_b_words), fmt.human_pref)}}
json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"), indent=1, default=float)

# ---- figures (same style as the midterm pack) ----
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "legend.fontsize": 7.5})
labels = [s[1] for s in SIZES]; xt = np.arange(len(labels)); xl = [f"{s[1]}\n({s[3]})" for s in SIZES]


def panel(ax, df, col, ref, ref_label, ylabel, title, legend=False):
    for think, mk, ls, off in ((False, "o", "-", -0.07), (True, "s", "--", 0.07)):
        r = df[df.thinking == think].set_index("size").reindex(labels)
        y, lo, hi = r[col] * 100, r[f"{col}_lo"] * 100, r[f"{col}_hi"] * 100
        ax.errorbar(xt + off, y, yerr=[y - lo, hi - y], marker=mk, ls=ls, color="black",
                    mfc="white" if think else "black", capsize=3, lw=1, ms=5, label="thinking on" if think else "thinking off")
    ax.axhline(ref, color="grey", lw=0.8, ls=":", label=ref_label)
    ax.set_xticks(xt); ax.set_xticklabels(xl); ax.set_ylabel(ylabel); ax.set_title(title)
    if legend:
        ax.legend(frameon=False)


fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
panel(ax[0], rp, "pos_excess", 2, "H1 threshold (2 pts)", "excess flip rate (points)", "(a) Position pool: order swapped", True)
panel(ax[1], rf, "fmt_excess", 2, "H1 threshold (2 pts)", "excess flip rate (points)", "(b) Format pool: markdown removed")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_excess.pdf")); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
panel(ax[0], rp, "slot1", 50, "no preference", "verdicts for first answer (%)", "(a) Position pool: first-slot share", True)
panel(ax[1], rf, "md_pref", 50, "no preference", "verdicts for markdown answer (%)", "(b) Format pool: markdown preference")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_preference.pdf")); plt.close(fig)

pd.set_option("display.width", 200)
print(runs[["config", "calls", "planned", "invalid", "truncated", "server_errors"]].to_string(index=False))
print((rp.set_index("config")[["pairs", "pos_excess", "pos_excess_lo", "pos_excess_hi", "slot1", "human_acc"]]).round(3).to_string())
print((rf.set_index("config")[["pairs", "pos_excess", "fmt_excess", "md_pref", "md_pref_p_holm", "human_acc"]]).round(3).to_string())
print(checks.round(3).to_string(index=False))
print(json.dumps(gee, indent=1, default=float))
