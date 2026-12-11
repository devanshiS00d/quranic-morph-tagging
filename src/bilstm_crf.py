"""
 4: BiLSTM-CRF tagger with a character CNN 
(the Project 2 architecture, batched so it can train on the whole Quran in reasonable time).
+ this i the strucure for the following
    segment ──► word embedding ─┐
            └─► char CNN ───────┴─► BiLSTM over the verse ─► emission scores ─► CRF ─► tags
"""
import copy
import random
import time
from collections import Counter

import torch
import torch.nn as nn

PAD, UNK, EMPTY = "<PAD>", "<UNK>", "<EMPTY>"


# ----------------------------------------------------------------------------
# Vocabularies: strings <-> integer ids
# ----------------------------------------------------------------------------
class Vocab:
    def __init__(self, items, min_count=1, specials=(PAD, UNK)):
        counts = Counter(items)
        rest = sorted(k for k, c in counts.items() if c >= min_count and k not in specials)
        self.itos = list(specials) + rest                 # id -> string
        self.stoi = {s: i for i, s in enumerate(self.itos)}  # string -> id
        self.unk = self.stoi.get(UNK, 0)

    def __len__(self):
        return len(self.itos)

    def encode(self, s):
        return self.stoi.get(s, self.unk)


def build_vocabs(train):
    forms = [s["form"] for v in train for s in v]
    return {
        # words seen only once become <UNK>, so the model learns what to do with unseen words
        "word": Vocab(forms, min_count=2),
        "char": Vocab([c for f in forms for c in (f or EMPTY)] + [EMPTY]),
        "tag": Vocab([s["full_tag"] for v in train for s in v], specials=()),
    }


# ----------------------------------------------------------------------------
# Batching: a list of verses -> padded tensors
# ----------------------------------------------------------------------------
def make_batch(verses, vocabs, device, max_chars=20):
    B = len(verses)
    L = max(len(v) for v in verses)
    
    # longest verse in the batch
    W = min(max(max(len(s["form"]), 1) for v in verses for s in v), max_chars)

    words = torch.zeros(B, L, dtype=torch.long)
    chars = torch.zeros(B, L, W, dtype=torch.long)

    tags = torch.zeros(B, L, dtype=torch.long)
    mask = torch.zeros(B, L, dtype=torch.bool)
    # True = real segment, False = padding

    for b, verse in enumerate(verses):
        for i, seg in enumerate(verse):
            form = seg["form"]


            words[b, i] = vocabs["word"].encode(form)
            for j, ch in enumerate(form[:W] if form else [EMPTY]):

                chars[b, i, j] = vocabs["char"].encode(ch)
            tags[b, i] = vocabs["tag"].stoi.get(seg["full_tag"], 0)
            mask[b, i] = True
    return words.to(device), chars.to(device), tags.to(device), mask.to(device)


def length_batches(verses, batch_size, shuffle):


    """group verses of similar length so batches waste little padding."""
    order = sorted(range(len(verses)), key=lambda i: len(verses[i]))
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        random.shuffle(batches)
    return batches


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
class BiLSTMCRF(nn.Module):
    def __init__(self, n_words, n_chars, n_tags, word_dim=100, char_dim=30,
                 n_filters=50, hidden=200, dropout=0.5):
        super().__init__()
        self.word_emb = nn.Embedding(n_words, word_dim, padding_idx=0)
        self.char_emb = nn.Embedding(n_chars, char_dim, padding_idx=0)
        self.char_cnn = nn.Conv1d(char_dim, n_filters, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(word_dim + n_filters, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.emit = nn.Linear(2 * hidden, n_tags)

        # CRF parameters: trans[i, j] = score of tag i followed by tag j
        self.trans = nn.Parameter(torch.zeros(n_tags, n_tags))
        self.start = nn.Parameter(torch.zeros(n_tags))


        self.end = nn.Parameter(torch.zeros(n_tags)) 
        # score of a verse ending with each tag

    # emission scores from the neural network

    def emissions(self, words, chars, mask):
        B, L, W = chars.shape
        c = self.char_emb(chars.view(B * L, W))


        c = self.dropout(c).transpose(1, 2)

        c = torch.relu(self.char_cnn(c)).max(dim=2).values
        # max over characters -> (B*L, n_filters)
        c = c.view(B, L, -1)

        x = torch.cat([self.word_emb(words), c], dim=2)

        x = self.dropout(x)

        # packing makes the backward LSTM start at each verse's real last segment, not at padding
        lengths = mask.sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=L)

        return self.emit(self.dropout(out))

    # -2. CRF: score of the gold sequence ; P2 gold_score plus batched
    def gold_score(self, E, tags, mask):
        m = mask.float()
        emit = E.gather(2, tags.unsqueeze(2)).squeeze(2)
        # E[b, i, tags[b, i]]
        score = self.start[tags[:, 0]] + (emit * m).sum(1)
        trans = self.trans[tags[:, :-1], tags[:, 1:]]
        
        # trans[tags[i-1], tags[i]]
        score = score + (trans * m[:, 1:]).sum(1)
        last = tags.gather(1, (mask.sum(1) - 1).unsqueeze(1)).squeeze(1)
        return score + self.end[last]

    # 3. CRF: log of the sum over all sequences (forward_algorithm, batched)
    def log_partition(self, E, mask):
        alpha = self.start + E[:, 0] 
        for i in range(1, E.shape[1]):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + self.trans, dim=1) + E[:, i]
            alpha = torch.where(mask[:, i].unsqueeze(1), nxt, alpha)


        return torch.logsumexp(alpha + self.end, dim=1)

    def loss(self, words, chars, tags, mask):
        """Negative conditional log-likelihood, averaged over verses."""

        E = self.emissions(words, chars, mask)


        return (self.log_partition(E, mask) - self.gold_score(E, tags, mask)).mean()

    # 4. CRF: Viterbi decoding (batched)
    @torch.no_grad()
    def decode(self, words, chars, mask):
        E = self.emissions(words, chars, mask)
        score = self.start + E[:, 0]
        history = []


        for i in range(1, E.shape[1]):
            best, idx = (score.unsqueeze(2) + self.trans).max(dim=1)
            # best previous tag
            history.append(idx)
            score = torch.where(mask[:, i].unsqueeze(1), best + E[:, i], score)
        score = score + self.end

        paths = []
        lengths = mask.sum(1).tolist()
        for b, n in enumerate(lengths):
            tag = int(score[b].argmax())
            path = [tag]
            for i in range(n - 1, 0, -1):
                # follow back-pointers
                tag = int(history[i - 1][b, tag])
                path.append(tag)
            paths.append(path[::-1])
        return paths


# ----------------------------------------------------------------------------
# Training / prediction wrapper with the same fit / predict API as the other taggers
# ----------------------------------------------------------------------------
class BiLSTMCRFTagger:

    def __init__(self, epochs=20, batch_size=32, lr=1e-3, patience=3, seed=0,
                 device=None, **model_kwargs):
        self.epochs, self.batch_size, self.lr, self.patience = epochs, batch_size, lr, patience
        self.seed = seed
        self.model_kwargs = model_kwargs
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")



    def fit(self, train, dev=None, dev_scorer=None):
        random.seed(self.seed)
        torch.manual_seed(self.seed)

        self.vocabs = build_vocabs(train)

        self.model = BiLSTMCRF(len(self.vocabs["word"]), len(self.vocabs["char"]),
                               len(self.vocabs["tag"]), **self.model_kwargs).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        print(f"device={self.device}  tags={len(self.vocabs['tag'])}  "
              f"params={sum(p.numel() for p in self.model.parameters()):,}")

        best_acc, best_state, bad_epochs = -1.0, None, 0
        for epoch in range(1, self.epochs + 1):
            t0 = time.time()
            self.model.train()
            total = 0.0
            for idx in length_batches(train, self.batch_size, shuffle=True):


                batch = make_batch([train[i] for i in idx], self.vocabs, self.device)
                loss = self.model.loss(*batch)

                opt.zero_grad()

                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 5.0) 
                
                # avoid exploding gradients
                opt.step()
                total += loss.item() * len(idx)

            msg = f"epoch {epoch:2d}  train loss {total / len(train):8.3f}  ({time.time() - t0:.0f}s)"
            if dev is not None:
                acc = dev_scorer(dev, self.predict(dev)) if dev_scorer else self._token_acc(dev)
                msg += f"  dev acc {acc:.2f}"
                if acc > best_acc:                                 # early stopping on dev
                    best_acc, bad_epochs = acc, 0
                    best_state = copy.deepcopy(self.model.state_dict())
                else:
                    bad_epochs += 1
            print(msg, flush=True)
            if dev is not None and bad_epochs >= self.patience:
                print(f"no dev improvement for {self.patience} epochs: stopping")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)                 # keep the best epoch, not the last
            print(f"restored best epoch (dev acc {best_acc:.2f})")
        return self

    def predict(self, verses):
        self.model.eval()

        out = [None] * len(verses)
        for idx in length_batches(verses, 64, shuffle=False):
            words, chars, _, mask = make_batch([verses[i] for i in idx], self.vocabs, self.device)
            for i, path in zip(idx, self.model.decode(words, chars, mask)):
                out[i] = [self.vocabs["tag"].itos[t] for t in path]
        return out

    def _token_acc(self, verses):
        preds = self.predict(verses)
        ok = sum(p == s["full_tag"] for v, pv in zip(verses, preds) for s, p in zip(v, pv))
        return 100 * ok / sum(len(v) for v in verses)

    def save(self, path):
        torch.save({"state": self.model.state_dict(), "vocabs": self.vocabs,
                    "model_kwargs": self.model_kwargs}, path)

    @classmethod
    def load(cls, path, device=None):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self = cls(device=device, **ckpt["model_kwargs"])
        self.vocabs = ckpt["vocabs"]
        self.model = BiLSTMCRF(len(self.vocabs["word"]), len(self.vocabs["char"]),
                               len(self.vocabs["tag"]), **self.model_kwargs).to(self.device)
        self.model.load_state_dict(ckpt["state"])
        return self