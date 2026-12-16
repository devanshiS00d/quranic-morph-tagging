#!/usr/bin/env python3
"""
Appendix tables and figures for the final report, recomputed from prediction files.

Run with the project env (needs sklearn-crfsuite for the CRF checkpoint):
  /opt/homebrew/Caskroom/miniconda/base/envs/quran-nlp/bin/python scripts/appendix_tables.py

Inputs (read only)
  data/processed/{train,test}.jsonl              gold data
  ~/bert-runs/test_predictions.json               BERT seed 0 (bert_strip, bert_chars)
  ~/bert-runs/seeds/<model>_lr*_seed<k>.json      other BERT seeds
  ~/bilstm-runs/seeds/<model>_seed<k>.json        BiLSTM seeds (bilstm_crf_seed0.json was produced
                                                  from data/checkpoints/bilstm_crf.pt, inference only)
  checkpoints/crf.pkl                             CRF (src.crf.CRFTagger), re-run on test
  results/tables/phase3_crf_errors.csv            CRF error list, must match the re-run exactly
  results/tables/phase4_bilstm_seeds.csv          seed-0 numbers of the two BiLSTM ablations (A.2 only)
  results/tables/phase4_bilstm_history.csv        BiLSTM learning curve (seed 0)
  results/tables/phase5_bert_tuning.csv           BERT tuning runs (seed 0)
Lookup and HMM are re-run from src/baseline.py (deterministic).

Outputs
  results/tables/appendix/*.csv, results/tables/appendix/appendix.tex
  results/figures/appendix_{learning_curves,freq_buckets,tag_distribution}.png

Seed-0 predictions of the BiLSTM ablations (no CNN, no CRF) were never saved, so those two
models appear only in the per-seed table (A.2), with seed 0 taken from phase4_bilstm_seeds.csv.
The script refuses to write anything if a sanity check fails.
"""
import json
import os
import pickle
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)                      # src/evaluate.py reads data/processed relative to cwd
sys.path.insert(0, str(ROOT))
from src.evaluate import FEATURES, evaluate, load_split, tag_to_features  # noqa: E402
from src.baseline import HMMTagger, LookupTagger  # noqa: E402

BERT_DIR = Path.home() / "bert-runs"
BILSTM_DIR = Path.home() / "bilstm-runs" / "seeds"
TAB = ROOT / "results" / "tables"
OUT = TAB / "appendix"
FIG = ROOT / "results" / "figures"
SEEDS = (0, 1, 2)

MODELS = [  # key, display name, kind
    ("lookup", "Lookup", "det"),
    ("hmm", "HMM", "det"),
    ("crf", "CRF", "crf"),
    ("bilstm_crf_no_chars", "BiLSTM-CRF (no CNN)", "bilstm"),
    ("bilstm_crf", "BiLSTM-CRF + CNN", "bilstm"),
    ("bilstm_no_crf", "BiLSTM + CNN (no CRF)", "bilstm"),
    ("bert_strip", "BERT", "bert"),
    ("bert_chars_novowels", "BERT + CNN (no vowels)", "bert"),
    ("bert_chars", "BERT + CNN", "bert"),
]
NAME = {k: n for k, n, _ in MODELS}
KIND = {k: t for k, _, t in MODELS}
NEURAL = [k for k, _, t in MODELS if t in ("bilstm", "bert")]
# no per-segment seed-0 predictions: only in A.2, seed 0 from the saved per-seed results
ABLATIONS = ("bilstm_crf_no_chars", "bilstm_no_crf")
TABLE_MODELS = [m for m in MODELS if m[0] not in ABLATIONS]

FEAT_HEAD = ["POS", "Person", "Gender", "Number", "Case", "Aspect", "Mood", "Voice", "State"]
BUCKETS = ["0", "1", "2-5", "6-20", ">20"]
BUCKET_TEX = ["0 (unseen)", "1", "2--5", "6--20", "$>$20"]
BUCKET_PLOT = ["0 (unseen)", "1", "2–5", "6–20", ">20"]

# expected test numbers from the paper: full-tag, unseen, error count, error count is approximate
EXPECTED = {
    "lookup": (85.00, 28.31, 3226, False),
    "hmm": (85.86, 20.87, 3040, False),
    "crf": (92.41, 59.92, 1633, False),
    "bilstm_crf_no_chars": (88.34, 30.62, None, False),
    "bilstm_crf": (93.00, 67.52, 1505, True),
    "bilstm_no_crf": (93.01, 68.48, None, False),
    "bert_strip": (93.54, 71.76, 1388, True),
    "bert_chars_novowels": (93.69, 72.45, None, False),
    "bert_chars": (94.91, 78.17, 1094, True),
}
EXPECTED_FEAT = {("crf", "case"): 95.47, ("bert_strip", "case"): 93.65, ("bert_chars", "case"): 95.97,
                 ("bert_strip", "voice"): 84.95, ("bert_chars", "voice"): 89.48}
ACC_TOL, APPROX_COUNT_TOL = 0.01, 5


@lru_cache(maxsize=None)
def feats(tag):
    return tag_to_features(tag)


# ---------------------------------------------------------------- loading
train, test = load_split("train"), load_split("test")
train_forms = {s["form"] for v in train for s in v}
train_form_count = Counter(s["form"] for v in train for s in v)
gold_flat = [s["full_tag"] for v in test for s in v]
forms_flat = [s["form"] for v in test for s in v]
N_TEST = len(gold_flat)
gold_counts = Counter(gold_flat)


def bucket_of(form):
    c = train_form_count.get(form, 0)
    return "0" if c == 0 else "1" if c == 1 else "2-5" if c <= 5 else "6-20" if c <= 20 else ">20"


bucket_flat = np.array([bucket_of(f) for f in forms_flat])


def as_verses(pred, where):
    """Accept per-verse lists or a flat list of tag strings; return per-verse lists."""
    if len(pred) == len(test) and all(isinstance(v, list) for v in pred):
        if [len(p) for p in pred] != [len(v) for v in test]:
            raise ValueError(f"{where}: verse lengths do not match test")
        return pred
    if len(pred) == N_TEST and all(isinstance(t, str) for t in pred):
        out, i = [], 0
        for v in test:
            out.append(pred[i:i + len(v)])
            i += len(v)
        return out
    raise ValueError(f"{where}: unrecognised prediction structure")


def find_pred_file(key, seed):
    """Return (path, json key or None), or None if this seed is not on disk."""
    if KIND[key] == "bert":
        if seed == 0 and key in ("bert_strip", "bert_chars"):
            return BERT_DIR / "test_predictions.json", key
        hits = sorted((BERT_DIR / "seeds").glob(f"{key}_lr*_seed{seed}.json"))
        if len(hits) > 1:
            raise RuntimeError(f"several prediction files for {key} seed {seed}: {hits}")
        return (hits[0], None) if hits else None
    p = BILSTM_DIR / f"{key}_seed{seed}.json"
    return (p, None) if p.exists() else None


class Run:
    """One model/seed: flat per-segment predictions, their errors and src.evaluate metrics."""

    def __init__(self, preds, source=""):
        self.preds = preds
        self.source = source
        self.errors = Counter((g, p) for g, p in zip(gold_flat, preds) if g != p)
        self.correct = np.array([g == p for g, p in zip(gold_flat, preds)])
        self.metrics = evaluate(test, as_verses(preds, source), train_forms)

    @property
    def n_errors(self):
        return sum(self.errors.values())


def flat(nested):
    return [t for v in nested for t in v]


runs = {}       # key -> {seed: Run}
missing = []    # (key, seed)
print("Loading predictions ...")
lookup_pred = LookupTagger().fit(train).predict(test)
runs["lookup"] = {0: Run(flat(lookup_pred), source="src/baseline.py LookupTagger()")}
hmm_pred = HMMTagger(k_trans=0.1, k_emit=0.001).fit(train).predict(test)   # final setting, 02_baselines
runs["hmm"] = {0: Run(flat(hmm_pred), source="src/baseline.py HMMTagger(k_trans=0.1, k_emit=0.001)")}

crf_df = pd.read_csv(TAB / "phase3_crf_errors.csv")
crf_err_saved = Counter({(g, p): int(n) for g, p, n in crf_df[["gold", "predicted", "count"]].itertuples(index=False)})
with open(ROOT / "checkpoints" / "crf.pkl", "rb") as fh:   # CRFTagger from notebooks/03_crf.ipynb (src/crf.py features)
    crf_tagger = pickle.load(fh)
crf_pred = as_verses(crf_tagger.predict(test), "crf.pkl")
runs["crf"] = {0: Run(flat(crf_pred), source="checkpoints/crf.pkl (src.crf.CRFTagger.predict)")}
crf_matches_error_list = runs["crf"][0].errors == crf_err_saved

for key in NEURAL:
    runs[key] = {}
    for seed in SEEDS:
        found = find_pred_file(key, seed)
        if found is None:
            missing.append((key, seed))
            continue
        path, jkey = found
        data = json.loads(path.read_text())
        pred = as_verses(data[jkey] if jkey else data, f"{path.name}[{jkey}]" if jkey else path.name)
        runs[key][seed] = Run(flat(pred), source=str(path).replace(str(Path.home()), "~") + (f" [{jkey}]" if jkey else ""))

complete = {k: (len(runs[k]) == 3 if k in NEURAL else True) for k, _, _ in MODELS}

# BiLSTM per-seed results saved by notebooks/04_bilstm_crf.ipynb; recomputed seeds must agree with them
bilstm_csv = pd.read_csv(TAB / "phase4_bilstm_seeds.csv").set_index(["model", "seed"])
csv_mismatch = []
for key in ("bilstm_crf_no_chars", "bilstm_crf", "bilstm_no_crf"):
    for seed, r in runs[key].items():
        for m in ("full_tag_acc", "oov_full_tag_acc"):
            if abs(r.metrics[m] - bilstm_csv.loc[(key, seed), m]) > 1e-9:
                csv_mismatch.append((key, seed, m, r.metrics[m], bilstm_csv.loc[(key, seed), m]))
SEED0_FROM_CSV = {k: {m: float(bilstm_csv.loc[(k, 0), m]) for m in ("full_tag_acc", "oov_full_tag_acc")}
                  for k in ABLATIONS if 0 not in runs[k]}


def seed_metric(key, seed, metric):
    """A per-seed metric from predictions, or (ablation seed 0 only) from phase4_bilstm_seeds.csv."""
    if seed in runs[key]:
        return runs[key][seed].metrics[metric]
    return SEED0_FROM_CSV.get(key, {}).get(metric)


def mean_std(key, metric):
    vals = [seed_metric(key, s, metric) for s in (SEEDS if key in NEURAL else (0,))]
    if any(v is None for v in vals):
        return None, None
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else None)


def seed_values(key, metric):
    return [runs[key][s].metrics[metric] for s in sorted(runs[key])]


def agg(key, fn):
    """Mean and sample std (ddof=1, as in the notebooks) of fn(run) over seeds; None if incomplete."""
    if not complete[key]:
        return None, None
    vals = [fn(r) for r in runs[key].values()]
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else None)


# ---------------------------------------------------------------- sanity checks
sanity_rows, failures = [], []


def check(model, quantity, expected, got, tol, note=""):
    if got is None:
        status = "MISSING"
    elif expected is None:
        status = "n/a"
    else:
        status = "ok" if abs(got - expected) <= tol + 1e-9 else "FAIL"
        if status == "FAIL":
            failures.append((model, quantity))
    sanity_rows.append({"model": NAME[model], "quantity": quantity, "expected": expected,
                        "got": None if got is None else round(got, 2), "status": status, "note": note})


for key, _, _ in MODELS:
    full, oov, nerr, approx = EXPECTED[key]
    note = "" if complete[key] else "seed(s) missing: " + ",".join(str(s) for k, s in missing if k == key)
    if key in SEED0_FROM_CSV:
        note = "seed 0 from phase4_bilstm_seeds.csv"
    check(key, "full-tag", full, mean_std(key, "full_tag_acc")[0], ACC_TOL, note)
    check(key, "unseen", oov, mean_std(key, "oov_full_tag_acc")[0], ACC_TOL, note)
    if nerr is not None:
        check(key, "errors" + (" (~)" if approx else ""), nerr, agg(key, lambda r: r.n_errors)[0],
              APPROX_COUNT_TOL if approx else 0, note)
for (key, f), exp in EXPECTED_FEAT.items():
    check(key, f"{f} applicable", exp, agg(key, lambda r: r.metrics[f"{f}_applicable_acc"])[0], ACC_TOL)
sanity_rows.append({"model": "CRF", "quantity": "errors == phase3_crf_errors.csv", "expected": "identical",
                    "got": "identical" if crf_matches_error_list else "DIFFERENT",
                    "status": "ok" if crf_matches_error_list else "FAIL", "note": ""})
if not crf_matches_error_list:
    failures.append(("crf", "error list"))
sanity_rows.append({"model": "BiLSTM (all)", "quantity": "seeds == phase4_bilstm_seeds.csv", "expected": "identical",
                    "got": "identical" if not csv_mismatch else f"{len(csv_mismatch)} differ",
                    "status": "ok" if not csv_mismatch else "FAIL", "note": ""})
if csv_mismatch:
    failures.append(("bilstm", "per-seed csv"))
    print("BiLSTM per-seed mismatches:", csv_mismatch)

sanity = pd.DataFrame(sanity_rows)
print("\nSanity checks (expected vs. got; neural = mean of seeds 0-2):")
print(sanity.to_string(index=False))
if failures:
    print(f"\nSTOP: {len(failures)} sanity check(s) off by more than the tolerance: {failures}")
    print("Nothing was written.")
    sys.exit(1)
unexpected = [(k, s) for k, s in missing if k not in SEED0_FROM_CSV or s != 0]
if unexpected:
    print("\nSTOP: missing prediction files:", unexpected, "\nNothing was written.")
    sys.exit(1)

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
sanity.to_csv(OUT / "sanity_checks.csv", index=False)


# ---------------------------------------------------------------- LaTeX helpers
DASH = "--"


def f2(x):
    return DASH if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def f1(x):
    return DASH if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1f}"


def count(x, decimals=0):
    return DASH if x is None else f"{x:,.{decimals}f}"


def tt(tag):
    return "\\texttt{" + tag.replace("_", "\\_").replace("|", "\\textbar{}") + "}"


def row(cells):
    return " & ".join(cells) + " \\\\"


def table(env, size, colspec, head, body, caption, label, pre=""):
    lines = [f"\\begin{{{env}}}[t]", "\\centering", size]
    if pre:
        lines.append(pre)
    lines += [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", *head, "\\midrule", *body,
              "\\bottomrule", "\\end{tabular}", f"\\caption{{\\textit{{{caption}}}}}",
              f"\\label{{{label}}}", f"\\end{{{env}}}"]
    return "\n".join(lines)


def figure(env, width, path, caption, label):
    return "\n".join([f"\\begin{{{env}}}[t]", "\\centering",
                      f"\\includegraphics[width={width}]{{{path}}}",
                      f"\\caption{{\\textit{{{caption}}}}}", f"\\label{{{label}}}", f"\\end{{{env}}}"])


tex_blocks, skipped = [], []
NOTE_ABL = (" The BiLSTM ablations (no CNN, no CRF) appear only in Table~\\ref{tab:app-seeds} because their "
            "per-segment seed-0 predictions were not saved.")

# ---------------------------------------------------------------- A.1 per-feature accuracy
# std subscripts make this table ~457pt wide (> 455pt \textwidth), so the caption gives the max std instead
rows_csv, body = [], []
max_std = (0.0, None, None)
for key, name, _ in TABLE_MODELS:
    cells, rec = [name], {"model": name}
    for f in FEATURES:
        m, s = agg(key, lambda r: r.metrics.get(f"{f}_applicable_acc", float("nan")))
        cells.append(f2(m))
        rec[f"{f}_mean"], rec[f"{f}_std"] = m, s
        if s is not None and s > max_std[0]:
            max_std = (s, name, FEAT_HEAD[FEATURES.index(f)].lower())
    body.append(row(cells))
    rows_csv.append(rec)
pd.DataFrame(rows_csv).to_csv(OUT / "A1_per_feature_accuracy.csv", index=False)
tex_blocks.append(table(
    "table*", "\\footnotesize", "l" + "c" * 9, [row(["Model"] + FEAT_HEAD)], body,
    "Test accuracy per morphological feature (\\%), counted only over segments whose gold tag carries "
    f"the feature. Neural models: mean over seeds 0--2; the largest standard deviation across seeds is "
    f"{max_std[0]:.1f} ({max_std[1]}, {max_std[2]})." + NOTE_ABL,
    "tab:app-perfeat", pre="\\setlength{\\tabcolsep}{3pt}"))

# ---------------------------------------------------------------- A.2 per-seed results
rows_csv, body = [], []
for i, key in enumerate(NEURAL):
    if i:
        body.append("\\midrule")
    body.append(f"\\multicolumn{{3}}{{l}}{{\\textit{{{NAME[key]}}}}} \\\\")
    for seed in SEEDS:
        r = runs[key].get(seed)
        full, oov = seed_metric(key, seed, "full_tag_acc"), seed_metric(key, seed, "oov_full_tag_acc")
        mark = "$^\\dagger$" if r is None and full is not None else ""
        body.append(row([f"\\quad {seed}{mark}", f2(full), f2(oov)]))
        rows_csv.append({"model": NAME[key], "seed": seed, "full_tag_acc": full, "unseen_acc": oov,
                         "source": r.source if r else ("results/tables/phase4_bilstm_seeds.csv" if mark else None)})
    mf, sf = mean_std(key, "full_tag_acc")
    mo, so = mean_std(key, "oov_full_tag_acc")
    pm = lambda m, s: DASH if m is None else f"{m:.2f} $\\pm$ {s:.1f}"  # noqa: E731
    body.append(row(["\\quad Mean $\\pm$ std", pm(mf, sf), pm(mo, so)]))
    rows_csv.append({"model": NAME[key], "seed": "mean", "full_tag_acc": mf, "unseen_acc": mo})
    rows_csv.append({"model": NAME[key], "seed": "std", "full_tag_acc": sf, "unseen_acc": so})
pd.DataFrame(rows_csv).to_csv(OUT / "A2_per_seed.csv", index=False)
tex_blocks.append(table(
    "table", "\\small", "lcc", [row(["Model / seed", "Full tag", "Unseen"])], body,
    "Test full-tag and unseen-form accuracy (\\%) for each seed of the neural models. "
    "Std is the sample standard deviation over the three seeds. $^\\dagger$Taken from the per-seed results "
    "logged during training; the per-segment predictions of these runs were not saved.", "tab:app-seeds",
    pre="\\setlength{\\tabcolsep}{4pt}"))


# ---------------------------------------------------------------- A.3 error share per feature
def err_share(run, f):
    tot = run.n_errors
    bad = sum(n for (g, p), n in run.errors.items() if feats(g).get(f) != feats(p).get(f))
    return 100 * bad / tot


rows_csv, body = [], []
for key, name, _ in TABLE_MODELS:
    ne, _ = agg(key, lambda r: r.n_errors)
    is_neural = key in NEURAL
    cells, rec = [name, count(ne, 0) if not is_neural or ne is None else count(round(ne), 0)], {"model": name, "errors": ne}
    for f in FEATURES:
        m, _ = agg(key, lambda r: err_share(r, f))
        cells.append(f1(m))
        rec[f"{f}_pct"] = m
    body.append(row(cells))
    rows_csv.append(rec)
pd.DataFrame(rows_csv).to_csv(OUT / "A3_error_share.csv", index=False)
tex_blocks.append(table(
    "table*", "\\footnotesize", "lr" + "c" * 9, [row(["Model", "Errors"] + FEAT_HEAD)], body,
    "Full-tag test errors and the percentage of them in which gold and predicted tags disagree on each "
    "feature (a feature present in one tag and absent in the other counts as a disagreement; POS is the "
    "first tag field). One error can involve several features, so rows do not sum to 100. Neural models: "
    "averaged over seeds 0--2." + NOTE_ABL, "tab:app-errshare",
    pre="\\setlength{\\tabcolsep}{4pt}"))

# ---------------------------------------------------------------- A.4 top-5 confusions
CONF_MODELS = ["lookup", "hmm", "crf", "bilstm_crf", "bert_strip", "bert_chars"]
conf = {}
rows_csv = []
for key in CONF_MODELS:
    if not complete[key]:
        conf[key] = None
        skipped.append(f"A.4 {NAME[key]}: seed predictions missing")
        continue
    total = Counter()
    for r in runs[key].values():
        total.update(r.errors)
    n = len(runs[key])
    top = sorted(total.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    conf[key] = [(g, p, c / n) for (g, p), c in top]
    for rank, (g, p, c) in enumerate(conf[key], 1):
        rows_csv.append({"model": NAME[key], "rank": rank, "gold": g, "predicted": p, "count": c})
pd.DataFrame(rows_csv).to_csv(OUT / "A4_top_confusions.csv", index=False)


def conf_block(key):
    head = [f"\\multicolumn{{3}}{{l}}{{\\textbf{{{NAME[key]}}}}}"]
    if conf[key] is None:
        return head + [f"\\multicolumn{{3}}{{l}}{{\\quad (predictions missing)}}"] + [""] * 4
    dec = 1 if key in NEURAL else 0
    return head + [f"{tt(g)} & {tt(p)} & {count(c, dec)}" for g, p, c in conf[key]]


body = []
left, right = CONF_MODELS[:3], CONF_MODELS[3:]
for i, (lk, rk) in enumerate(zip(left, right)):
    if i:
        body.append("\\midrule")
    for lcell, rcell in zip(conf_block(lk), conf_block(rk)):
        lcell = lcell or " & & "
        rcell = rcell or " & & "
        body.append(lcell + " & & " + rcell + " \\\\")
tex_blocks.append(table(
    "table*", "\\footnotesize", "llr@{\\hspace{1.2em}}c@{\\hspace{1.2em}}llr",
    [row(["Gold", "Predicted", "$n$", "", "Gold", "Predicted", "$n$"])], body,
    "Five most frequent full-tag confusions (gold $\\rightarrow$ predicted) on test. For neural models "
    "$n$ is the mean count per seed over seeds 0--2.", "tab:app-confusions",
    pre="\\setlength{\\tabcolsep}{4pt}"))

# ---------------------------------------------------------------- A.5 BERT tuning
tune = pd.read_csv(TAB / "phase5_bert_tuning.csv")
tune0 = tune[tune["seed"] == 0]
best = tune0.loc[tune0.groupby(["variant", "lr"])["dev_full_tag_acc"].idxmax()]
best[["variant", "lr", "epoch", "dev_full_tag_acc"]].to_csv(OUT / "A5_bert_tuning.csv", index=False)
body = []
for lr in sorted(best["lr"].unique()):
    cells = [f"${lr * 1e5:g}\\times10^{{-5}}$"]
    for variant in ("strip", "chars"):
        b = best[(best["variant"] == variant) & (best["lr"] == lr)].iloc[0]
        cells.append(f"{b['dev_full_tag_acc']:.2f} ({int(b['epoch'])})")
    body.append(row(cells))
tex_blocks.append(table(
    "table", "\\small", "lcc", [row(["Learning rate", "BERT", "BERT + CNN"])], body,
    "BERT tuning: dev full-tag accuracy (\\%) at the best of 5 epochs for each learning rate "
    "(best epoch in parentheses), seed 0.", "tab:app-tuning"))

# ---------------------------------------------------------------- A.6 learning curves (figure)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})
GREY, BLUE, ORANGE = "#9AA5B1", "#2F6DB5", "#E07B39"      # same as notebooks/06_figures.ipynb


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


hist = pd.read_csv(TAB / "phase4_bilstm_history.csv")
curve_notes = ["BiLSTM-CRF + CNN: seed-0 BiLSTM-CRF + CNN main run (notebooks/04_bilstm_crf.ipynb, "
               f"results/tables/phase4_bilstm_history.csv, {len(hist)} epochs)"]
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(hist["epoch"], hist["dev_full_tag_acc"], marker="o", color=BLUE, label="BiLSTM-CRF + CNN")
for variant, color, label in [("strip", GREY, "BERT"), ("chars", ORANGE, "BERT + CNN")]:
    t = tune0[tune0["variant"] == variant]
    best_lr = t.groupby("lr")["dev_full_tag_acc"].max().idxmax()
    t = t[t["lr"] == best_lr]
    ax.plot(t["epoch"], t["dev_full_tag_acc"], marker="s", color=color, label=label)
    curve_notes.append(f"{label}: bert_{variant} seed 0, lr {best_lr:g} (phase5_bert_tuning.csv; "
                       f"~/bert-runs/bert_{variant}_lr{best_lr:g}_head0.001_ep5_bs16_seed0.json)")
ax.set_ylim(70, 96)
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.set_xlabel("Epoch")
ax.set_ylabel("Dev full-tag accuracy (%)")
ax.legend(frameon=False)
save(fig, "appendix_learning_curves")
tex_blocks.append(figure(
    "figure*", "0.85\\textwidth", "figures/appendix_learning_curves.png",
    "Dev full-tag accuracy by training epoch (seed 0). Both BERT curves use the selected learning rate "
    "of $5\\times10^{-5}$.", "fig:app-curves"))

# ---------------------------------------------------------------- A.7 accuracy by training frequency
bucket_n = {b: int((bucket_flat == b).sum()) for b in BUCKETS}


def bucket_acc(run, b):
    mask = bucket_flat == b
    return 100 * run.correct[mask].mean()


freq = {}
rows_csv, body = [], []
for key, name, _ in TABLE_MODELS:
    freq[key] = [agg(key, lambda r: bucket_acc(r, b))[0] for b in BUCKETS]
    vals = freq[key] or [None] * len(BUCKETS)
    body.append(row([name] + [f2(v) for v in vals]))
    rows_csv.append({"model": name, **{b: v for b, v in zip(BUCKETS, vals)}})
rows_csv.append({"model": "Segments", **bucket_n})
body += ["\\midrule", row(["Test segments"] + [f"{bucket_n[b]:,}" for b in BUCKETS])]
pd.DataFrame(rows_csv).to_csv(OUT / "A7_freq_buckets.csv", index=False)
tex_blocks.append(table(
    "table*", "\\footnotesize", "l" + "c" * len(BUCKETS),
    [f"& \\multicolumn{{{len(BUCKETS)}}}{{c}}{{Training count of the segment form}} \\\\",
     f"\\cmidrule(lr){{2-{len(BUCKETS) + 1}}}", row(["Model"] + BUCKET_TEX)], body,
    "Test full-tag accuracy (\\%) by how often the segment's form occurs in the training set. Neural "
    "models: mean over seeds 0--2." + NOTE_ABL, "tab:app-freq"))

# line plot, every model except CRF; fixed categorical order (validated default palette)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
plot_keys = [k for k, _, _ in TABLE_MODELS]   # 7 models; CRF included now that it has per-segment predictions
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(BUCKETS))
for i, key in enumerate(plot_keys):          # colour follows the model, also when one is skipped
    if freq[key] is None or any(v is None for v in freq[key]):
        continue
    ax.plot(x, freq[key], marker=MARKERS[i], markersize=6, linewidth=2, color=SERIES[i], label=NAME[key])
ax.set_xticks(x, BUCKET_PLOT)
ax.set_xlabel("Training count of the segment form")
ax.set_ylabel("Test full-tag accuracy (%)")
ax.grid(axis="y", alpha=0.3)
ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5))
save(fig, "appendix_freq_buckets")
tex_blocks.append(figure(
    "figure*", "0.85\\textwidth", "figures/appendix_freq_buckets.png",
    "Test full-tag accuracy by training count of the segment form (data in Table~\\ref{tab:app-freq}). "
    "Neural models: mean over seeds 0--2.", "fig:app-freq"))

# ---------------------------------------------------------------- A.8 tag distribution
tag_counts = Counter(s["full_tag"] for v in train for s in v)
counts_sorted = sorted(tag_counts.values(), reverse=True)
n_rare = sum(c < 10 for c in counts_sorted)
pd.DataFrame(sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0])), columns=["full_tag", "train_count"]) \
    .to_csv(OUT / "A8_tag_distribution.csv", index=False)
fig, ax = plt.subplots(figsize=(5, 3.2))
ranks = np.arange(1, len(counts_sorted) + 1)
ax.bar(ranks, counts_sorted, width=1.0, color=BLUE, linewidth=0)
ax.set_yscale("log")
ax.axhline(10, color="#555555", linestyle="--", linewidth=1)
first_rare = len(counts_sorted) - n_rare + 1
ax.axvspan(first_rare - 0.5, len(counts_sorted) + 0.5, color=GREY, alpha=0.25, linewidth=0)
ax.annotate(f"{n_rare} of {len(counts_sorted)} tags\nhave < 10 examples", xy=(first_rare, 10),
            xytext=(first_rare - 160, 400), fontsize=9,
            arrowprops=dict(arrowstyle="->", color="#555555", linewidth=1))
ax.set_xlim(0, len(counts_sorted) + 1)
ax.set_xlabel("Full tags, sorted by training count")
ax.set_ylabel("Training segments (log)")
save(fig, "appendix_tag_distribution")
tex_blocks.append(figure(
    "figure", "\\columnwidth", "figures/appendix_tag_distribution.png",
    f"Training-set frequency of all {len(counts_sorted)} full tags, sorted in descending order (log scale). "
    f"{n_rare} tags have fewer than 10 training examples (shaded; dashed line at 10).", "fig:app-tags"))

# ---------------------------------------------------------------- A.9 per-POS accuracy
POS_MODELS = ["lookup", "crf", "bilstm_crf", "bert_strip", "bert_chars"]
pos_count = Counter()
for t, n in gold_counts.items():
    pos_count[feats(t)["pos"]] += n
top_pos = [p for p, _ in sorted(pos_count.items(), key=lambda kv: (-kv[1], kv[0]))[:8]]


def pos_acc(run, pos):
    bad = sum(n for (g, _), n in run.errors.items() if feats(g)["pos"] == pos)
    return 100 * (pos_count[pos] - bad) / pos_count[pos]


rows_csv, body = [], []
for pos in top_pos:
    vals = [agg(k, lambda r: pos_acc(r, pos))[0] for k in POS_MODELS]
    body.append(row([tt(pos), f"{pos_count[pos]:,}"] + [f2(v) for v in vals]))
    rows_csv.append({"pos": pos, "test_segments": pos_count[pos], **{NAME[k]: v for k, v in zip(POS_MODELS, vals)}})
pd.DataFrame(rows_csv).to_csv(OUT / "A9_per_pos.csv", index=False)
POS_HEAD = ["Lookup", "CRF", "\\shortstack{BiLSTM\\\\+ CNN}", "BERT", "\\shortstack{BERT\\\\+ CNN}"]
tex_blocks.append(table(
    "table", "\\footnotesize", "lr" + "c" * len(POS_MODELS), [row(["POS", "$n$"] + POS_HEAD)], body,
    "Test full-tag accuracy (\\%) on segments of the eight most frequent gold parts of speech ($n$ = test "
    "segments). BiLSTM + CNN is the BiLSTM-CRF with character CNN. Neural models: mean over seeds 0--2."
    + NOTE_ABL, "tab:app-pos",
    pre="\\setlength{\\tabcolsep}{3pt}"))

# ---------------------------------------------------------------- write appendix.tex
intro = [
    "\\appendix", "\\section{Additional Results}", "\\label{sec:appendix}", "",
    "Table~\\ref{tab:app-perfeat} reports test accuracy on each morphological feature, counted over "
    "segments whose gold tag carries that feature.",
    "Table~\\ref{tab:app-seeds} lists test full-tag and unseen-form accuracy for every seed of each neural model.",
    "Table~\\ref{tab:app-errshare} gives each model's number of full-tag errors and the share of them that "
    "involve each feature.",
    "Table~\\ref{tab:app-confusions} lists the five most frequent gold-to-predicted full-tag confusions for six models.",
    "Table~\\ref{tab:app-tuning} shows BERT dev accuracy for each learning rate tried.",
    "Figure~\\ref{fig:app-curves} plots dev full-tag accuracy after each training epoch.",
    "Table~\\ref{tab:app-freq} and Figure~\\ref{fig:app-freq} break test accuracy down by how often a "
    "segment's form occurs in training.",
    "Figure~\\ref{fig:app-tags} shows how many training segments carry each full tag.",
    "Table~\\ref{tab:app-pos} reports full-tag accuracy on the eight most frequent gold parts of speech.",
    "",
]
(OUT / "appendix.tex").write_text("\n".join(intro) + "\n" + "\n\n".join(tex_blocks) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- report
print("\nPrediction sources:")
for key, _, _ in MODELS:
    for s, r in sorted(runs[key].items()):
        print(f"  {NAME[key]:<24} seed {s}: {r.source}")
print("\nLearning-curve sources (A.6):")
for n in curve_notes:
    print("  " + n)
print(f"\nA.8: {n_rare} of {len(counts_sorted)} train tags have < 10 examples")
print("\nCase applicable accuracy (A.1) for the main table:")
for k in ("lookup", "hmm"):
    print(f"  {NAME[k]:<7} {runs[k][0].metrics['case_applicable_acc']:.2f}")
print("\nNot computed:")
for k in SEED0_FROM_CSV:
    print(f"  {NAME[k]}: no seed-0 predictions -> only in A.2 (seed 0 from phase4_bilstm_seeds.csv)")
for s in skipped:
    print("  " + s)
print("\nWrote:")
print("  " + str(OUT / "appendix.tex"))
for p in sorted(OUT.glob("*.csv")):
    print("  " + str(p))
for n in ("appendix_learning_curves", "appendix_freq_buckets", "appendix_tag_distribution"):
    print("  " + str(FIG / f"{n}.png"))
