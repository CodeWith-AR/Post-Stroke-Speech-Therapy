"""Paired statistical tests on the REAL Colab test-set predictions.

Inputs : paper_predictions_random.csv, paper_predictions_speaker_disjoint.csv
Output : statistical_tests.json  (used verbatim in paper/main.tex)

- 95% percentile bootstrap CI of MAE (10,000 resamples, seed 42)
- Paired bootstrap CI of the MAE difference (proposed - competitor)
- Paired Wilcoxon signed-rank test on per-utterance absolute errors
"""
import json
import math
import numpy as np
import pandas as pd

try:
    from scipy.stats import wilcoxon as _scipy_wilcoxon
except ImportError:  # pure-numpy fallback (normal approximation, tie-corrected)
    _scipy_wilcoxon = None


def _rankdata(a):
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    sa = a[order]
    i = 0
    while i < len(sa):
        j = i
        while j + 1 < len(sa) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks, sa


def wilcoxon(x, y):
    """Two-sided Wilcoxon signed-rank test ('wilcox' zero handling)."""
    if _scipy_wilcoxon is not None:
        r = _scipy_wilcoxon(x, y)
        return float(r.statistic), float(r.pvalue)
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[d != 0]
    n = len(d)
    ranks, sa = _rankdata(np.abs(d))
    w_plus = ranks[d > 0].sum()
    w_minus = ranks[d < 0].sum()
    t = min(w_plus, w_minus)
    mean = n * (n + 1) / 4.0
    _, counts = np.unique(np.abs(d), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24.0 - (counts ** 3 - counts).sum() / 48.0
    z = (t - mean) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return float(t), float(p)

RNG = np.random.default_rng(42)
B = 10_000

rand = pd.read_csv("paper_predictions_random.csv")
spk = pd.read_csv("paper_predictions_speaker_disjoint.csv")
y = rand["y_true_random"].to_numpy()
n = len(y)
idx = RNG.integers(0, n, size=(B, n))

y_mean_train = 16.8795  # train mean (Zero-R prediction), from paper_eval_results.json
abs_err = {
    "mean_baseline": np.abs(y - y_mean_train),
    "unigru64": np.abs(y - rand["pred_unigru64"].to_numpy()),
    "bilstm128": np.abs(y - rand["pred_bilstm128"].to_numpy()),
    "bigru128": np.abs(y - rand["pred_bigru128_keras"].to_numpy()),
    "bigru128_13mfcc_zeropad": np.abs(y - rand["pred_bigru128_13mfcc_zeropad"].to_numpy()),
}

out = {"n_test_random": int(n), "bootstrap_resamples": B, "seed": 42, "mae_ci95": {}, "paired_vs_bigru128": {}}

for k, e in abs_err.items():
    boots = e[idx].mean(axis=1)
    out["mae_ci95"][k] = {
        "mae": round(float(e.mean()), 4),
        "ci_low": round(float(np.percentile(boots, 2.5)), 4),
        "ci_high": round(float(np.percentile(boots, 97.5)), 4),
    }

for k in ["mean_baseline", "unigru64", "bilstm128", "bigru128_13mfcc_zeropad"]:
    d = abs_err["bigru128"] - abs_err[k]  # negative => proposed better
    boots = d[idx].mean(axis=1)
    stat, p = wilcoxon(abs_err["bigru128"], abs_err[k])
    out["paired_vs_bigru128"][k] = {
        "mean_abs_err_diff": round(float(d.mean()), 4),
        "diff_ci_low": round(float(np.percentile(boots, 2.5)), 4),
        "diff_ci_high": round(float(np.percentile(boots, 97.5)), 4),
        "wilcoxon_stat": stat,
        "wilcoxon_p": p,
        "wilcoxon_impl": "scipy" if _scipy_wilcoxon is not None else "numpy_normal_approx",
        "pct_utterances_proposed_better": round(float((d < 0).mean() * 100), 2),
    }

# Speaker-disjoint MAE CI
ys = spk["y_true_speaker_disjoint"].to_numpy()
es = np.abs(ys - spk["pred_bigru128_speaker_disjoint"].to_numpy())
idx_s = RNG.integers(0, len(ys), size=(B, len(ys)))
bs = es[idx_s].mean(axis=1)
out["speaker_disjoint_bigru128_mae_ci95"] = {
    "n_test": int(len(ys)),
    "mae": round(float(es.mean()), 4),
    "ci_low": round(float(np.percentile(bs, 2.5)), 4),
    "ci_high": round(float(np.percentile(bs, 97.5)), 4),
}

# Linear fit of predicted vs actual (Fig. 3b) for reference
slope, intercept = np.polyfit(y, rand["pred_bigru128_tflite"].to_numpy(), 1)
out["bigru128_tflite_fit"] = {"slope": round(float(slope), 4), "intercept": round(float(intercept), 4)}

with open("statistical_tests.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
