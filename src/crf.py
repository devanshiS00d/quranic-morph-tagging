"""
Phase 3: a linear-chain CRF tagger (sklearn-crfsuite).

Unlike the HMM, a CRF can use any features of the input we like:
the form itself, its beginning and ending letters, and the neighboring forms,
plus learned weights for tag -> tag transitions.
"""
import sklearn_crfsuite

TANWEEN = set("FNK")   # Buckwalter: F = -an, N = -un, K = -in (the indefinite endings)


def segment_features(verse, i, window=2):
    """Features for segment i of a verse (a list of segment dicts)."""
    seg = verse[i]
    form = seg["form"]
    f = {
        "bias": 1.0,
        "form": form or "<EMPTY>",
        "is_empty": form == "",
        "len": min(len(form), 8),
        "last_char": form[-1:] or "<EMPTY>",
        "ends_tanween": form[-1:] in TANWEEN,
        # position inside the word, from the gold segmentation
        "first_in_word": i == 0 or verse[i - 1]["word"] != seg["word"],
        "last_in_word": i == len(verse) - 1 or verse[i + 1]["word"] != seg["word"],
    }
    for k in range(1, 5):                       # word endings: -i, -hi, -thi ...
        f[f"suf{k}"] = form[-k:]
    for k in range(1, 4):                       # word beginnings
        f[f"pre{k}"] = form[:k]

    for d in range(1, window + 1):              # neighbours on both sides
        for sign, name in ((-1, "prev"), (1, "next")):
            j = i + sign * d
            if 0 <= j < len(verse):
                nform = verse[j]["form"]
                f[f"{name}{d}_form"] = nform or "<EMPTY>"
                f[f"{name}{d}_suf2"] = nform[-2:]
            else:
                f[f"{name}{d}_form"] = "<BOS>" if sign < 0 else "<EOS>"
    return f


def verse_features(verse, window=2):
    return [segment_features(verse, i, window) for i in range(len(verse))]


def verse_labels(verse):
    return [seg["full_tag"] for seg in verse]


class CRFTagger:
    def __init__(self, c1=0.05, c2=0.05, max_iterations=100, window=2, verbose=False):
        self.window = window
        self.crf = sklearn_crfsuite.CRF(
            algorithm="lbfgs",
            c1=c1,                     # L1 penalty: pushes useless feature weights to exactly 0
            c2=c2,                     # L2 penalty: keeps all weights small
            max_iterations=max_iterations,
            all_possible_transitions=False,
            verbose=verbose,
        )

    def fit(self, verses):
        X = [verse_features(v, self.window) for v in verses]
        y = [verse_labels(v) for v in verses]
        self.crf.fit(X, y)
        return self

    def predict(self, verses):
        X = [verse_features(v, self.window) for v in verses]
        return self.crf.predict(X)