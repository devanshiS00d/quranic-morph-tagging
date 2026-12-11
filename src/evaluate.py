"""
loads the processed splits and score predictions.

Every model in this project predicts one full tag per segment, e.g. 'N|M|GEN'.
This file turns those predictions into the numbers for the paper.
"""
import json

from collections import defaultdict
from pathlib import Path
DATA_DIR = Path("data/processed")

# Every feature value maps to exactly one feature, so a full tag like
# 'V|3|M|S|IMPF|JUS' can be split back into named features.
VALUE_TO_FEATURE = {
    "1": "person", "2": "person", "3": "person",

    "M": "gender", "F": "gender",
    "S": "number", "D": "number", "P": "number",

    "NOM": "case", "ACC": "case", "GEN": "case",
    "PERF": "aspect", "IMPF": "aspect", "IMPV": "aspect",
    "IND": "mood", "SUBJ": "mood", "JUS": "mood",
    "PASS": "voice", "ACT": "voice",
    "INDEF": "state",

}
FEATURES = ["pos", "person", "gender", "number", "case", "aspect", "mood", "voice", "state"]


def load_split(name):
    """
    returns: a list of verses; 
    each verse is a list which has segment {form, full_tag}.
    name: 'train', 'dev', or 'test'
    """
    with open(DATA_DIR / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line)["segments"] for line in f]


def tag_to_features(tag):
    """
    'N|M|GEN' -> {'pos': 'N', 'gender': 'M', 'case': 'GEN'}.
    """
    parts = tag.split("|")
    feats = {"pos": parts[0]}
    for value in parts[1:]:
        feats[VALUE_TO_FEATURE.get(value, "other")] = value
    return feats


def evaluate(gold_verses, pred_verses, train_forms):
    """
    gold_verses: list of verses (lists of segment dicts) from load_split
    pred_verses: list of lists of predicted full tags, same shape
    train_forms: set of forms seen in training (to score unseen words separately)
    Returns a dict of accuracies in %.
    """
    total = full_ok = 0
    oov_total = oov_ok = 0
    feat_ok = defaultdict(int)
    app_ok = defaultdict(int) 
    # correct, counted only where the gold tag HAS this feature
    app_total = defaultdict(int)
    for gold_verse, pred_verse in zip(gold_verses, pred_verses):
        assert len(gold_verse) == len(pred_verse), "prediction length mismatch"
        for seg, pred in zip(gold_verse, pred_verse):
            gold = seg["full_tag"]
            total += 1
            full_ok += (pred == gold)

            if seg["form"] not in train_forms:
                oov_total += 1
                oov_ok += (pred == gold)

            g, p = tag_to_features(gold), tag_to_features(pred)
            for f in FEATURES:
                # None == None counts as correct: "this feature doesn't apply here"
                feat_ok[f] += (g.get(f) == p.get(f))
                if f in g:
                    app_total[f] += 1
                    app_ok[f] += (g[f] == p.get(f))

        results = {
        "full_tag_acc": 100 * full_ok / total,
        "oov_full_tag_acc": 100 * oov_ok / oov_total if oov_total else float("nan"),
    }
        for f in FEATURES:
            results[f"{f}_acc"] = 100 * feat_ok[f] / total
        for f in FEATURES:
            if app_total[f]:
                results[f"{f}_applicable_acc"] = 100 * app_ok[f] / app_total[f]
        return {k: round(v, 2) for k, v in results.items()}