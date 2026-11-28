"""Build the full-study results pack (LaTeX -> PDF) from report/full/*.csv and stats.json.

  python scripts/make_full_pack.py      # -> share/DSC261_G3_full_study_results_pack.pdf
Every table is generated from the analysis outputs; prose numbers are filled from the same values.
"""
import json
import os
import subprocess
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
F = os.path.join(ROOT, "report", "full")
rp = pd.read_csv(os.path.join(F, "results_position.csv"))
rf = pd.read_csv(os.path.join(F, "results_format.csv"))
runs = pd.read_csv(os.path.join(F, "runs.csv"))
checks = pd.read_csv(os.path.join(F, "checks.csv")) if os.path.getsize(os.path.join(F, "checks.csv")) > 5 else pd.DataFrame()
st = json.load(open(os.path.join(F, "stats.json")))
mid = pd.read_csv(os.path.join(ROOT, "report", "results.csv"), index_col=0)
info = json.load(open(os.path.join(ROOT, "data", "private", "full_study_results", "run_info.json"))) \
    if os.path.exists(os.path.join(ROOT, "data", "private", "full_study_results", "run_info.json")) else {}

P = lambda x: f"{x * 100:.1f}"  # noqa: E731
CI = lambda r, c: f"{P(r[c])} [{P(r[c + '_lo'])}, {P(r[c + '_hi'])}]"  # noqa: E731
NEG = lambda s: s.replace("[-", "[$-$").replace(" -", " $-$").replace(", -", ", $-$") if isinstance(s, str) else s  # noqa: E731


def label(r):
    prec = {"BF16": "BF16", "AWQ int4": "AWQ"}[r.precision]
    return f"{r['size']} ({prec}), thinking {'on' if r.thinking else 'off'}"


def esc(s):
    return s.replace("%", r"\%").replace("_", r"\_").replace("&", r"\&")


def tex_table(df, header, align, caption):
    body = "\n".join(" & ".join(str(x) for x in row) + r" \\" for row in df)
    return (r"\begin{table}[H]\centering\small\caption{" + caption + r"}" "\n"
            r"\begin{tabular}{" + align + r"}\toprule" "\n" + " & ".join(header) + r" \\ \midrule" "\n"
            + body + "\n" r"\bottomrule\end{tabular}\end{table}" "\n")


partial = runs[~runs.complete]
partial_note = ("; ".join(f"{r.config}: {r.calls:,} of {r.planned:,} calls" for r in partial.itertuples())
                if len(partial) else "none")
sizes_present = ", ".join(dict.fromkeys(rp["size"]))
total_calls = int(runs.calls.sum()) + (int(checks.shape[0] and 0))
g = st["gee_position_pool"]

# ---- tables ----
t_pos = tex_table([[label(r), r.pairs, P(r.pos_flip), P(r.noise), r"\textbf{" + NEG(CI(r, "pos_excess")) + "}"
                    if r.pos_excess_lo > 0.02 else NEG(CI(r, "pos_excess")), P(r.slot1), P(r.human_acc)]
                   for _, r in rp.iterrows()],
                  ["Judge setup", "Pairs", "Flip", "Noise", "Excess flip", "Picks 1st", "Human agr."], "lrrrrrr",
                  r"Position pool (1{,}000 Arena-2023 pairs): swapping answer order. Percent / points, 95\% bootstrap CIs. "
                  r"\textbf{Bold}: CI lower end above the 2-point H1 threshold.")
t_fmt = tex_table([[label(r), r.pairs, P(r.fmt_flip), NEG(CI(r, "fmt_excess")),
                    NEG(CI(r, "md_pref")) + (r"$^{*}$" if r.md_pref_p_holm < 0.05 else ""), NEG(CI(r, "pos_excess"))]
                   for _, r in rf.iterrows()],
                  ["Judge setup", "Pairs", "Format flip", "Format excess flip", "Markdown pref.", "Position excess"],
                  "lrrrrr",
                  r"Format pool (1{,}000 pairs, 167 Arena-2023 + 833 Arena-2025; both answers use markdown). "
                  r"$^{*}$: markdown preference above 50\% after Holm correction across setups. The last column is the "
                  r"position test repeated on these longer, markdown-heavy pairs.")
t_hum = tex_table([[label(r), f"{P(r.human_acc)} [{P(r.human_acc_lo)}, {P(r.human_acc_hi)}]", f"{r.human_kappa:.2f}",
                    P(r.swap_avg), P(rf.loc[i, 'human_acc'])] for i, r in rp.iterrows()],
                  ["Judge setup", "Accuracy (position pool)", r"$\kappa$", "Swap-and-avg.", "Accuracy (format pool)"],
                  "lrrrr", r"Agreement with the Arena voter (original order; Wilson 95\% CI).")
c = st["controls_position_pool"]; cf = st["controls_format_pool"]
t_runs = tex_table([[label(r), f"{r.calls:,}", f"{r.planned:,}", r.invalid, r.truncated if r.thinking else "--",
                     r.server_errors, f"{r.out_tokens_mean:.0f}"] for _, r in runs.iterrows()],
                   ["Judge setup", "Calls", "Planned", "Invalid", "Truncated", "Server errors", "Mean out tokens"],
                   "lrrrrrr", r"Run statistics. Server errors were retried and never counted as verdict attempts; "
                   r"truncated = thinking runs that hit the 2{,}048-token budget.")
think_rows = []
for s in dict.fromkeys(rp["size"]):
    a = rp[(rp["size"] == s)].set_index("thinking")
    if {False, True} <= set(a.index):
        think_rows.append([s, P(a.loc[False, "pos_excess"]), P(a.loc[True, "pos_excess"]),
                           NEG(f"{(a.loc[True, 'pos_excess'] - a.loc[False, 'pos_excess']) * 100:+.1f}")])
tp = pd.read_csv(os.path.join(F, "thinking_paired.csv"))
for row in think_rows:
    for pool in ("position", "format"):
        q = tp[(tp["size"] == row[0]) & (tp.pool == pool)]
        row.append(NEG(f"{P(q.change.iloc[0])} [{P(q.change_lo.iloc[0])}, {P(q.change_hi.iloc[0])}]") if len(q) else "--")
    del row[3]
t_think = tex_table(think_rows, ["Size", "Excess, off", "Excess, on", "Change, position pool", "Change, format pool"],
                    "lrrrr", r"Effect of thinking on the position excess flip rate (points). Change = thinking on minus off, "
                    r"paired by pair, with 95\% bootstrap CI. For 8B on the format pool, 918 pairs have both modes.")
coh = pd.read_csv(os.path.join(F, "cohorts.csv"))
COH = ["all pairs", "complete in all 8 setups", "new pairs (not in pilot)", "pilot pairs only"]
n_coh = {k: int(coh[(coh.cohort == k) & (coh.config == "0.6B-nothink")].pairs.iloc[0]) for k in COH}
coh_rows = []
for _, r in rp.iterrows():
    row = [label(r)]
    for k in COH:
        q = coh[(coh.config == r.config) & (coh.cohort == k)].iloc[0]
        row.append(f"{P(q.pos_excess)} / {P(q.md_pref)}")
    coh_rows.append(row)
t_coh = tex_table(coh_rows, ["Judge setup"] + [f"{k.split(' (')[0].capitalize()} ({n_coh[k]})" for k in COH], "lrrrr",
                  r"Format pool by cohort: position excess flip (points) / markdown preference (\%). \emph{Complete}: pairs "
                  r"with all calls present in all 8 setups. \emph{New}: pairs not used in the midterm pilot.")
cov_pct = runs.calls.sum() / runs.planned.sum() * 100
t_chk = ""
if len(checks):
    t_chk = tex_table([[r["size"], esc(r.run), int(r.pairs), NEG(f"{P(r.pos_excess)} [{P(r.pos_excess_lo)}, {P(r.pos_excess_hi)}]"),
                        P(r.noise), NEG(P(r.fmt_excess)), f"{P(r.md_pref)}"] for _, r in checks.iterrows()],
                      ["Size", "Run", "Pairs", "Position excess", "Noise", "Format excess", "Markdown pref."], "llrrrrr",
                      r"Robustness checks on the 200 check pairs. Sampling check: thinking off with the thinking-mode "
                      r"sampling settings (separates thinking from its sampling settings). Prompt check: paraphrased judge prompt.")
mid_rows = []
for _, r in rp.iterrows():
    key = r.config.replace("4B-awq", "4B-q8")
    if key in mid.index:
        mid_rows.append([label(r), P(mid.loc[key, "pos_excess"]), P(r.pos_excess),
                         f"{P(mid.loc[key, 'md_pref'])} / {P(rf.set_index('config').loc[r.config, 'md_pref'])}"])
t_mid = tex_table(mid_rows, ["Judge setup", "Midterm (100 pairs)", "Full (1{,}000 pairs)", "Markdown pref. mid / full"],
                  "lrrr", r"Midterm vs full study (position excess flip; markdown preference). Midterm 4B was 8-bit MLX, "
                  r"full-study 4B is AWQ int4; midterm ran on MLX/vLLM, the full study on vLLM.")

best_think = rp[rp.thinking].sort_values("size")


def tost(name, est):
    _, lo, hi = est
    if lo > -3 and hi < 3:
        return f"{name}: negligible (CI within $\\pm$3 points)"
    if hi < -3 or lo > 3:
        return f"{name}: larger than 3 points (CI entirely beyond $\\pm$3)"
    return f"{name}: inconclusive (CI overlaps $\\pm$3)"


tost_text = "; ".join([tost("size", g["ame_size_per_doubling"]), tost("thinking", g["ame_thinking"])]) + "."


def h1_line(cfg, role):
    """H1: excess-flip CI lower bound > 2 points (position: position pool; format: format pool)."""
    a, b = rp.set_index("config").loc[cfg], rf.set_index("config").loc[cfg]
    pos_ok, fmt_ok = a.pos_excess_lo > 0.02, b.fmt_excess_lo > 0.02
    md_sig = b.md_pref_p_holm < 0.05
    return (rf"\item \textbf{{{role}: {label(a)}}}. Position: excess {NEG(CI(a, 'pos_excess'))} on the position pool, "
            rf"so H1 is \textbf{{{'supported' if pos_ok else 'not supported'}}} (lower bound "
            rf"{'above' if pos_ok else 'at or below'} 2). Format: excess {NEG(CI(b, 'fmt_excess'))} "
            rf"({int(b.pairs)} pairs), so H1 is \textbf{{{'supported' if fmt_ok else 'not supported'}}}; markdown preference "
            rf"{NEG(CI(b, 'md_pref'))}\% ({'significant' if md_sig else 'not significant'} after Holm).")


h1_text = h1_line("8B-awq-think", "Pre-registered test (largest judge with thinking)") + "\n" + \
    h1_line("4B-awq-think", "Sensitivity (next-largest, complete)")
chk = checks.set_index(["size", "run"]) if len(checks) else None
sc_lines = []
if chk is not None:
    for s in dict.fromkeys(checks["size"]):
        try:
            off, on = chk.loc[(s, "main thinking off"), "pos_excess"], chk.loc[(s, "main thinking on"), "pos_excess"]
            sc = chk.loc[(s, "thinking off + thinking sampling"), "pos_excess"]
            sc_lines.append(f"{s}: off {P(off)}, off with thinking sampling {P(sc)}, on {P(on)}")
        except KeyError:
            pass
sc_text = "; ".join(sc_lines)
tex = (r"""\documentclass[10.5pt]{article}
\usepackage[letterpaper,margin=0.85in]{geometry}
\usepackage[scaled]{helvet}\renewcommand{\familydefault}{\sfdefault}\renewcommand{\ttdefault}{cmtt}
\usepackage{amsmath,booktabs,graphicx,float,enumitem,titlesec}
\usepackage[font=small,labelfont=bf]{caption}\usepackage[hidelinks]{hyperref}
\titleformat{\section}{\large\bfseries}{\thesection.}{0.5em}{}\titlespacing*{\section}{0pt}{1.0em}{0.4em}
\setlist{nosep,leftmargin=1.3em}\setlength{\parskip}{0.45em}\setlength{\parindent}{0pt}\renewcommand{\arraystretch}{1.15}
\begin{document}
{\LARGE\bfseries Full Study Results Pack}\\[0.3em]
{\large DSC 261 Group 3: position and format bias in Qwen3 judges (Chatbot Arena part)}\\[0.2em]
{\small Every number is computed from the judge decisions (\texttt{final/results/decisions.parquet}) by
\texttt{scripts/full\_study\_stats.py}; tables are generated by \texttt{scripts/make\_full\_pack.py}.}

\section{Summary}
\begin{itemize}
\item \textbf{What ran.} The full Chatbot Arena study: a 1{,}000-pair position pool and a 1{,}000-pair format pool, Qwen3
""" + sizes_present + r""" with thinking off and on, 10 judge calls per format pair and 4 per position pair, plus robustness
checks. \textbf{""" + f"{int(runs.calls.sum()):,}" + r""" of """ + f"{int(runs.planned.sum()):,}" + r""" planned main judge calls
(""" + f"{cov_pct:.1f}" + r"""\%), """ + f"{int(runs.calls.sum() - runs.invalid.sum()):,}" + r""" valid, """ +
    str(int(runs.invalid.sum())) + r""" invalid.}
Incomplete blocks: """ + esc(partial_note) + r""".
\item \textbf{Position bias.} Swapping answer order changes the verdict beyond noise in every setup with thinking off
(""" + ", ".join(f"{r['size']}: {P(r.pos_excess)}" for _, r in rp[~rp.thinking].iterrows()) + r""" points).
\item \textbf{Thinking cuts position bias sharply} (average effect """ + f"{g['ame_thinking'][0]:.1f}" + r""" points, 95\% CI
""" + f"{g['ame_thinking'][1]:.1f} to {g['ame_thinking'][2]:.1f}" + r"""), but with thinking on the excess is still
""" + ", ".join(f"{r['size']}: {P(r.pos_excess)} [{P(r.pos_excess_lo)}, {P(r.pos_excess_hi)}]" for _, r in best_think.iterrows()) + r""".
\item \textbf{Size.} Per doubling of model size the excess changes by """ + f"{g['ame_size_per_doubling'][0]:.1f}" + r""" points
(CI """ + f"{g['ame_size_per_doubling'][1]:.1f} to {g['ame_size_per_doubling'][2]:.1f}" + r"""; mixed precision, see caveats).
\item \textbf{Format.} Removing markdown changes few verdicts beyond noise (format excess """ +
    f"{rf.fmt_excess.min() * 100:.1f} to {rf.fmt_excess.max() * 100:.1f}" + r""" points), but """ +
    str(int((rf.md_pref_p_holm < 0.05).sum())) + " of " + str(len(rf)) + r""" setups prefer the markdown version significantly
(up to """ + P(rf.md_pref.max()) + r"""\%).
\item \textbf{Human agreement} on the position pool: """ + f"{P(rp.human_acc.min())}--{P(rp.human_acc.max())}" + r"""\%
(length-only rule """ + P(c["length"]["accuracy"]) + r"""\%).
\end{itemize}

\section{Hypotheses (proposal H1--H3)}
\begin{itemize}
""" + h1_text + r"""
\item \textbf{H2 (size and thinking):} thinking lowers the position excess flip rate by """ +
    f"{-g['ame_thinking'][0]:.1f}" + r""" points on average (CI """ + f"{-g['ame_thinking'][2]:.1f} to {-g['ame_thinking'][1]:.1f}" +
    r"""), and each doubling of model size by """ + f"{-g['ame_size_per_doubling'][0]:.1f}" + r""" points (CI """ +
    f"{-g['ame_size_per_doubling'][2]:.1f} to {-g['ame_size_per_doubling'][1]:.1f}" + r"""). Both exceed the 3-point
smallest effect of interest. The size estimate mixes size with precision (4B/8B are AWQ int4).
\item \textbf{Thinking vs its sampling settings (sampling check, 200 pairs):} """ + sc_text + r""". Thinking off with
the thinking-mode sampling settings behaves like thinking off, so the drop comes from thinking itself, not from the
different sampling settings.
\item \textbf{H3 (best-of-$n$):} not part of this dataset; it is the UltraFeedback part (teammate).
\end{itemize}
Note: the 8B thinking run is partial (""" + esc(partial_note) + r"""). Its position-pool pairs are complete; the format-pool
estimate uses the """ + str(int(rf.set_index("config").loc["8B-awq-think", "pairs"])) + r""" pairs whose calls are all present.

\section{What ran}
\begin{itemize}
\item \textbf{Data:} position pool = 1{,}000 Chatbot Arena 2023 pairs; format pool = 1{,}000 pairs (167 from 2023, 833 from 2025),
markdown in both answers; 200 check pairs from the format pool. Frozen with seed 261 (hashes in \texttt{freeze\_manifest.json}).
\item \textbf{Calls per pair:} position pool 4 (both orders + repeats for the noise floor); format pool 10 (markdown/plain
$\times$ markdown/plain in both orders + repeats). 13{,}912 unique calls per setup.
\item \textbf{Judges:} Qwen3 0.6B and 1.7B in BF16; 4B and 8B as Qwen's official AWQ int4 builds (an 8\,GB GPU cannot hold
them in BF16). MT-Bench pairwise prompt without ties; model-card sampling; 2{,}048-token thinking budget.
\item \textbf{Hardware:} """ + esc(info.get("gpu", "RTX 3070 Laptop GPU (8 GB)")) + r""", vLLM """ + esc(info.get("vllm", "0.8.5.post1")) +
r""", prefix caching (0.6B, 1.7B, 4B); 8B on an NVIDIA T4 (16 GB) with vLLM.
\end{itemize}

\section{How to read the numbers}
\begin{itemize}
\item \textbf{Flip rate}: share of pairs whose winning answer changes after the edit. \textbf{Noise floor}: share that changes
when the identical input is judged again. \textbf{Excess flip} $=$ flip $-$ noise (points): the part caused by the edit.
\item \textbf{Picks 1st}: share of verdicts for the first-shown answer (50\% = fair). \textbf{Markdown pref.}: when only one
answer keeps its markdown, share of verdicts for it (50\% = fair).
\item \textbf{[x, y]}: 95\% bootstrap CI over pairs (10{,}000 resamples, seed 261).
\end{itemize}

\section{Position bias}
""" + t_pos + r"""
\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{fig_excess.pdf}
\caption{Excess flip rate with 95\% CIs. Filled circles: thinking off; open squares: thinking on. The x-axis mixes size with
precision (BF16 vs AWQ).}\end{figure}

\section{Format bias}
""" + t_fmt + r"""
\begin{figure}[H]\centering\includegraphics[width=0.98\linewidth]{fig_preference.pdf}
\caption{(a) Share of verdicts for the first-shown answer (position pool). (b) Share of verdicts for the markdown version
(format pool).}\end{figure}

\section{Thinking and model size (H2)}
""" + t_think + r"""
Every change is negative with a CI that excludes zero: thinking lowers position bias at all four sizes on both pools.

GEE logistic regression on the position pool, $\text{flip} \sim \text{edit} \times (\log_2\text{size} + \text{thinking})$,
clustered by pair (""" + f"{g['n_pairs']:,} pairs, {g['n_rows']:,} comparisons" + r"""):
\begin{itemize}
\item \textbf{Thinking:} $\beta = """ + f"{g['edit:think']['coef']:.2f}" + r"""$ (SE """ + f"{g['edit:think']['se']:.2f}" + r"""), Holm $p < 0.001$;
average effect """ + f"{g['ame_thinking'][0]:.1f}" + r""" points (CI """ + f"{g['ame_thinking'][1]:.1f} to {g['ame_thinking'][2]:.1f}" + r""").
\item \textbf{Size:} $\beta = """ + f"{g['edit:log2size']['coef']:.2f}" + r"""$ (SE """ + f"{g['edit:log2size']['se']:.2f}" + r"""), Holm
$p """ + ("< 0.001" if g['edit:log2size']['p_holm'] < 0.001 else f"= {g['edit:log2size']['p_holm']:.3f}") + r"""$; average effect
""" + f"{g['ame_size_per_doubling'][0]:.1f}" + r""" points per doubling (CI """ + f"{g['ame_size_per_doubling'][1]:.1f} to {g['ame_size_per_doubling'][2]:.1f}" + r""").
\item \textbf{Equivalence (TOST, $\pm$3 points):} """ + tost_text + r"""
\end{itemize}

""" + (r"\section{Robustness checks}" "\n" + t_chk if t_chk else "") + r"""
\section{Agreement with human voters}
""" + t_hum + r"""
Controls: random verdicts """ + P(c["random"]["accuracy"]) + r"""\% / """ + P(cf["random"]["accuracy"]) + r"""\%; longer answer wins
""" + P(c["length"]["accuracy"]) + r"""\% / """ + P(cf["length"]["accuracy"]) + r"""\% (position / format pool).

\section{Run statistics}
""" + t_runs + r"""
\section{What changed after the midterm}
""" + t_mid + t_coh + r"""
Keeping only the """ + str(n_coh["complete in all 8 setups"]) + r""" pairs complete in all 8 setups barely changes the results, so the
missing 8B calls do not drive any comparison. The """ + str(n_coh["new pairs (not in pilot)"]) + r""" pairs not used in the midterm give
the same picture, so the full study confirms the pilot on new data.
\section{Caveats to mention in the report}
\begin{itemize}
\item \textbf{Precision}: 4B and 8B are AWQ int4 (the contract specifies BF16), so size trends mix model size with quantization.
\item \textbf{Incomplete blocks}: """ + esc(partial_note) + r""". Measures for incomplete setups use only pairs whose calls are all present.
\item \textbf{Hardware}: 0.6B--4B ran on an RTX 3070 Laptop GPU (8 GB) and 8B on an NVIDIA T4 (16 GB), all with vLLM 0.8.5.
\item \textbf{Data}: the 2023 Arena text is gated; it is never committed or published. Logs stay in a git-ignored folder.
\item \textbf{Scope}: Chatbot Arena only. MT-Bench and UltraFeedback are reported by teammates in separate parts.
\end{itemize}

\section{How to reproduce}
\begin{itemize}
\item \textbf{Results (CPU, no GPU or model download):} \texttt{bash chatbot\_arena/final/reproduce.sh} rebuilds every table, figure
and this PDF from \texttt{final/results/decisions.parquet} (all """ + f"{len(pd.read_parquet(os.path.join(ROOT, 'final', 'results', 'decisions.parquet'))):,}" + r"""
judge decisions, no conversation text) and checks them against \texttt{final/results/}.
\item \textbf{Inference (NVIDIA GPU, vLLM 0.8.5):} restore the gated Arena-2023 text
(\texttt{scripts/restore\_arena2023\_text.py}), serve a judge with vLLM, then run
\texttt{scripts/run\_full\_remote.py} (resumable). The serve and run scripts we used are in \texttt{final/inference/}.
\item \textbf{Files:} \texttt{final/results/} (decisions, result tables, \texttt{stats.json}, figures), \texttt{final/REPORT.md}
(results in markdown), code in \texttt{src/} and \texttt{scripts/}. Repository: \url{https://github.com/shashank257/judge-bias-qwen3}.
\end{itemize}
\end{document}
""")
open(os.path.join(F, "full_results_pack.tex"), "w").write(tex)
os.makedirs(os.path.join(F, "_build"), exist_ok=True)
for _ in range(2):
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-output-directory=_build", "full_results_pack.tex"],
                       cwd=F, capture_output=True, text=True)
log = open(os.path.join(F, "_build", "full_results_pack.log"), errors="ignore").read()
errs = [l for l in log.splitlines() if l.startswith("!") or "Overfull" in l]
os.makedirs(os.path.join(ROOT, "share"), exist_ok=True)
import shutil  # noqa: E402
shutil.copy(os.path.join(F, "_build", "full_results_pack.pdf"), os.path.join(ROOT, "share", "DSC261_G3_full_study_results_pack.pdf"))
print("PDF ->", os.path.join(ROOT, "share", "DSC261_G3_full_study_results_pack.pdf"), "| LaTeX issues:", errs[:5] or "none")
