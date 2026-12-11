"""
Phase 2 
where we decide and ake the baselines; for this we choose the following two :
  1. LookupTagger: most frequent tag per word form (no context)
  2. HMMTagger:    bigram HMM decoded with Viterbi (uses context)
"""
from collections import Counter, defaultdict

import numpy as np

UNK = "<UNK>"


class LookupTagger:
    """
    this predicts the most common tags
    """

    def __init__(self, max_suffix=3):
        self.max_suffix = max_suffix

    def fit(self, verses):
        form_counts = defaultdict(Counter)
        # form   -> Counter(tag)
        suffix_counts = defaultdict(Counter)
        # suffix -> Counter(tag)
        all_tags = Counter()


        for verse in verses:
            for seg in verse:
                form, tag = seg["form"], seg["full_tag"]
                form_counts[form][tag] += 1
                all_tags[tag] += 1
                for k in range(1, self.max_suffix + 1):
                    suffix_counts[form[-k:]][tag] += 1

        self.form_best = {f: c.most_common(1)[0][0] for f, c in form_counts.items()}
        self.suffix_best = {s: c.most_common(1)[0][0] for s, c in suffix_counts.items()}
        self.default = all_tags.most_common(1)[0][0]
        return self

    def predict_one(self, form):
        # seen form wich is most common and used 
        # main puspose here is to predict the most common tag for a given form, if it has been seen in training. If not, it will try to find the longest known suffix that matches the form and use its most common tag. If no suffix matches, it will return the most common tag overall.
        if form in self.form_best:
            # 1. seen form: its most common tag
            return self.form_best[form]
        for k in range(self.max_suffix, 0, -1):
            
            # 2. unseen: longest known ending
            if form[-k:] in self.suffix_best:
                return self.suffix_best[form[-k:]]
        return self.default 
        # edge case 3 where nothing matches: most common tag

    def predict(self, verses):
        """
        verses: list of verses which are lists of segment dicts
        returns: list of lists of predicted full tags, same shape
        """
        return [[self.predict_one(seg["form"]) for seg in verse] for verse in verses]


class HMMTagger:
    """
    Bigram HMM:  P(tags, forms) = prod_t  P(tag_t | tag_{t-1}) * P(form_t | tag_t)
    Trained by counting (with add-k smoothing), decoded with Viterbi in log space.
    """

    def __init__(self, k_trans=0.1, k_emit=0.01, unk_threshold=1):
        self.k_trans = k_trans
        # smoothing 
        self.k_emit = k_emit 
        # smoothing for emissions


        self.unk_threshold = unk_threshold
        # forms seen <= this many times become <UNK>

    def fit(self, verses):
        # --- vocabulary: rare forms are replaced by <UNK> so the model learns
        #     what kinds of tags unseen words tend to have
        form_freq = Counter(seg["form"] for verse in verses for seg in verse)
        self.vocab = {f for f, n in form_freq.items() if n > self.unk_threshold} | {UNK}

        tags = sorted({seg["full_tag"] for verse in verses for seg in verse})
        self.tags = tags
        self.tag_id = {t: i for i, t in enumerate(tags)}
        self.word_id = {w: i for i, w in enumerate(sorted(self.vocab))}
        T, V = len(tags), len(self.word_id)

        # count start, transition and emission events
        start = np.zeros(T)
        trans = np.zeros((T, T)) 
        # trans[i, j] = count(tag i followed by tag j)
        emit = np.zeros((T, V)) 
        # emit[i, w]  = count(tag i emitted word w)
        for verse in verses:
            prev = None
            for seg in verse:
                t = self.tag_id[seg["full_tag"]]


                w = self.word_id[self._map(seg["form"])]
                emit[t, w] += 1
                if prev is None:
                    start[t] += 1
                else:

                    trans[prev, t] += 1
                prev = t


        # turn counts into smoothed log-probabilities (each row sums to 1)
        self.log_start = np.log((start + self.k_trans) / (start.sum() + self.k_trans * T))
        self.log_trans = np.log((trans + self.k_trans) /
                                (trans.sum(axis=1, keepdims=True) + self.k_trans * T))
        
        
        self.log_emit = np.log((emit + self.k_emit) /
                               (emit.sum(axis=1, keepdims=True) + self.k_emit * V))
        return self

    def _map(self, form):
        return form if form in self.vocab else UNK

    def viterbi(self, forms):
        """Most likely tag sequence for one verse."""
        n, T = len(forms), len(self.tags)
        w = [self.word_id[self._map(f)] for f in forms]

        score = np.zeros((n, T))
        
         # score[t, j] = best log-prob of a path ending in tag j at t
        back = np.zeros((n, T), dtype=int)
        # back[t, j]= the previous tag on that best path

        score[0] = self.log_start + self.log_emit[:, w[0]]
        for t in range(1, n):
            # cand[i, j] = best path to tag i at t-1, then move i -> j
            cand = score[t - 1][:, None] + self.log_trans
            back[t] = cand.argmax(axis=0)
            score[t] = cand.max(axis=0) + self.log_emit[:, w[t]]

        # follow the back-pointers from the best final tag
        best = [int(score[-1].argmax())]
        for t in range(n - 1, 0, -1):
            best.append(int(back[t, best[-1]]))
        return [self.tags[i] for i in reversed(best)]

    def predict(self, verses):
        return [self.viterbi([seg["form"] for seg in verse]) for verse in verses]