"""
Parse the Quranic Arabic Corpus morphology file into verse-level
train/dev/test splits, and compute dataset statistics.

Run from the project root:  python -m src.data
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

RAW_DEFAULT = Path("data/raw/quranic-corpus-morphology-0.4.txt")
OUT_DIR = Path("data/processed")
STATS_PATH = Path("results/tables/data_stats.csv")

LOC_RE = re.compile(r"\((\d+):(\d+):(\d+):(\d+)\)")
PGN_RE = re.compile(r"^([123])?([MF])?([SDP])?$")   # person / gender / number, e.g. 3MS, FP, MD
VFORM_RE = re.compile(r"^\((I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII)\)$")

CASES = {"NOM", "ACC", "GEN"}
ASPECTS = {"PERF", "IMPF", "IMPV"}
KEYED = {"POS", "LEM", "ROOT", "MOOD"}

# Features that make up the full tag (prediction targets), in a fixed order
FEATURE_NAMES = ["person", "gender", "number", "case", "aspect", "mood", "voice", "state"]
# Extra information kept for error analysis only (not predicted)
EXTRA_NAMES = ["vform", "deriv", "sp"]


def set_pgn(feats, code):
    """Unpack a person/gender/number code like '3MP' into feats. Returns False if not a PGN code."""
    m = PGN_RE.match(code)
    if not code or not m:
        return False
    person, gender, number = m.groups()
    if person:
        feats["person"] = person
    if gender:
        feats["gender"] = gender
    if number:
        feats["number"] = number
    return True


def parse_features(feat_str):
    """'STEM|POS:N|LEM:..|ROOT:smw|M|GEN' -> dict of named features."""
    parts = feat_str.split("|")
    feats = {"seg_type": parts[0]}           # PREFIX / STEM / SUFFIX
    unknown = []
    for p in parts[1:]:
        if not p:
            continue
        if p.endswith("+"):                  # prefix markers (Al+, w:CONJ+, bi+ ...): the prefix's POS covers these
            continue
        if ":" in p:
            key, val = p.split(":", 1)
            if key in KEYED:
                feats[key.lower()] = val
            elif key == "PRON":              # pronoun suffix, e.g. PRON:3MP
                if not set_pgn(feats, val):
                    unknown.append(p)
            elif key == "SP":                # special groups, e.g. SP:kaAn, SP:<in~
                feats["sp"] = val
            else:
                unknown.append(p)
        elif p in CASES:
            feats["case"] = p
        elif p in ASPECTS:
            feats["aspect"] = p
        elif p in ("PASS", "ACT"):
            feats["voice"] = p
        elif p == "INDEF":
            feats["state"] = "INDEF"
        elif p in ("PCPL", "VN"):            # participle / verbal noun
            feats["deriv"] = p
        elif VFORM_RE.match(p):              # verb form (I)..(XII)
            feats["vform"] = p.strip("()")
        elif set_pgn(feats, p):
            pass
        else:
            unknown.append(p)
    feats["unknown"] = unknown
    return feats


def full_tag(pos, feats):
    """POS plus every present feature, in a fixed order: 'N|M|GEN'."""
    vals = [feats[f] for f in FEATURE_NAMES if f in feats]
    return "|".join([pos] + vals)


def read_corpus(path):
    """Return {(chapter, verse): [segment dicts]} in corpus order."""
    verses = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#") or line.startswith("LOCATION"):
                continue
            loc, form, pos, feat_str = line.split("\t")
            ch, v, w, s = map(int, LOC_RE.match(loc).groups())
            feats = parse_features(feat_str)
            seg = {
                "chapter": ch, "verse": v, "word": w, "segment": s,
                "form": form,
                "pos": pos,
                **{k: feats[k] for k in FEATURE_NAMES + EXTRA_NAMES if k in feats},
                "seg_type": feats["seg_type"],
                "full_tag": full_tag(pos, feats),
                "unknown": feats["unknown"],
            }
            verses[(ch, v)].append(seg)
    return verses


def split_of(chapter):
    """Chapter-based split: no verse from a test chapter is ever seen in training."""
    if chapter % 5 == 0:
        return "test"      # same test chapters as your preliminary baseline
    if chapter % 10 == 3:
        return "dev"
    return "train"


def write_splits(verses):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = {name: open(OUT_DIR / f"{name}.jsonl", "w", encoding="utf-8")
             for name in ("train", "dev", "test")}
    splits = defaultdict(list)
    for (ch, v), segs in sorted(verses.items()):
        name = split_of(ch)
        record = {"chapter": ch, "verse": v, "segments": segs}
        files[name].write(json.dumps(record, ensure_ascii=False) + "\n")
        splits[name].append(record)
    for f in files.values():
        f.close()
    return splits


def compute_stats(splits):
    def segs(name):
        return [s for rec in splits[name] for s in rec["segments"]]

    train = segs("train")
    form_tags = defaultdict(set)
    for s in train:
        form_tags[s["form"]].add(s["full_tag"])
    train_forms = set(form_tags)
    ambiguous_types = {f for f, tags in form_tags.items() if len(tags) > 1}

    rows = []
    for name in ("train", "dev", "test"):
        ss = segs(name)
        n_words = len({(s["chapter"], s["verse"], s["word"]) for s in ss})
        chapters = sorted({s["chapter"] for s in ss})
        rows.append({
            "split": name,
            "chapters": len(chapters),
            "verses": len(splits[name]),
            "words": n_words,
            "segments": len(ss),
            "unique_full_tags": len({s["full_tag"] for s in ss}),
            "oov_rate_%": (round(100 * sum(s["form"] not in train_forms for s in ss) / len(ss), 2)
                           if name != "train" else 0.0),
            "ambiguous_token_rate_%": round(
                100 * sum(s["form"] in ambiguous_types for s in ss) / len(ss), 2),
        })

    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(STATS_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Dataset statistics ===")
    for r in rows:
        print(r)
    print(f"\nTrain form types: {len(train_forms)}, "
          f"ambiguous types: {len(ambiguous_types)} "
          f"({100 * len(ambiguous_types) / len(train_forms):.1f}%)")

    unknown = Counter(u for s in train for u in s["unknown"])
    print("\nMost common unparsed feature codes (check these!):")
    for code, n in unknown.most_common(25):
        print(f"  {code:15s} {n}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=RAW_DEFAULT)
    args = parser.parse_args()

    verses = read_corpus(args.raw)
    total = sum(len(s) for s in verses.values())
    print(f"Read {len(verses)} verses, {total} segments, "
          f"{len({k[0] for k in verses})} chapters")
    splits = write_splits(verses)
    compute_stats(splits)


if __name__ == "__main__":
    main()