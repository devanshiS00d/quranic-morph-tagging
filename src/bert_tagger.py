"""
Phase 5: CAMeLBERT (Classical Arabic) fine-tuned as a segment-level tagger.

Two variants and a control:
  bert_strip: BERT reads the text without vowel marks, as in its pretraining.
  bert_chars: the same, plus a character CNN over the original, fully voweled form.
  bert_chars_novowels: the CNN without vowel marks (`cnn_vowels=False`). It separates what the
              vowels add from what reading letter by letter adds.
BERT's vocabulary has no vowel marks (a voweled word becomes [UNK]), so the CNN is
how the case endings written in those marks reach the classifier.

    segment --> unvoweled Arabic --> BERT (first subword) --+--> linear --> tag
            --> voweled Buckwalter --> char CNN ------------+
"""
import random
import re
import time

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from src.evaluate import evaluate

MODEL_NAME = "CAMeL-Lab/bert-base-arabic-camelbert-ca"
IGNORE = -100                      # label id skipped by the loss (padding, unseen tags)

# ----------------------------------------------------------------------------
# 1. Buckwalter -> the unvoweled spelling BERT was trained on
# ----------------------------------------------------------------------------
LETTERS = dict(zip("'|>&<}AbptvjHxd*rzs$SDTZEgfqklmnhwYy{",
                   "ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىيا"))   # { (alef wasla) -> plain alef
LETTERS[" "] = " "                            # one form has two words: <ilo yaAsiyna
MARKS = set("FNKaui:@\"[;,.!-+%]")            # vowels and recitation marks: dropped

# ` is a long "a" the Quran writes as a small mark; modern Arabic writes a full alef:
# kita`b -> كتاب. The exceptions are a few common words still written without it:
# this/these, that, but, god, the Merciful, those
NO_ALEF = re.compile(r"^(ha(?=`(?:\*|&u))|\*a(?=`li)|la(?=`kin)|<ila(?=`h)|raHma(?=`n)|>uw@?la(?=`}))`")


def hamza_carrier(m):
    """
    # is a hamza written without a carrier letter. Modern spelling picks the carrier
    from the vowels around it: i beats u beats a.
    """
    before, after, rest = m.group(1), m.group(2), m.group(3)
    final = not re.search("[A-Za-z`{}<>&']", re.sub("[aiuFNK]", "", after + rest))
    near = before if final and before else before + after     # at the end only `before` counts
    if re.search("[iyK]", near):
        hamza = "}"
    elif "u" in near and before:
        hamza = "&"
    elif final and before in ("A", "`", "w", ","):
        hamza = "'"
    else:
        hamza = ">"
    return before + hamza + after + rest


def to_unvoweled(form):
    """Buckwalter form -> modern unvoweled Arabic spelling."""
    # The Quran leaves the dots off a final y, making it look like the long-a letter Y.
    # It is a real y on its own ("my"), after i, or with a vowel or sukun: fiY -> في, but EalaY` -> على
    form = re.sub(r"Yi\.\^?$", "yy", form)     # yuHoYi. -> يحيي
    form = re.sub("^Y|(?<=i)Y|Y(?=~?[aiuo])", "y", form)
    form = form.replace(".~", "y")            # wali.~i -> ولي
    form = re.sub("[~o^_]", "", form)         # shadda, sukun, madda, tatweel
    form = re.sub("(.?)#(.?)(.*)", hamza_carrier, form)
    form = NO_ALEF.sub(r"\1", form)           # ha`*aA -> هذا
    form = form.replace("w`", "A")            # Salaw`p -> صلاة
    form = re.sub("Y`$", "Y", form).replace("Y`", "A")     # muwsaY` -> موسى, tawraY`p -> توراة
    form = form.replace("`", "A")
    form = re.sub(r"\.(?=[aiuFNK]*[^aiuFNK])", "y", form)  # small yeh / waw inside a word
    form = re.sub(r",(?=[aiuFNK]*[^aiuFNK])", "w", form)
    unknown = set(form) - set(LETTERS) - MARKS
    if unknown:
        raise ValueError(f"unmapped characters {unknown} in form {form!r}")
    text = "".join(LETTERS[ch] for ch in form if ch in LETTERS)
    return re.sub("[ءأ]ا(?=.)", "آ", text)     # hamza + alef -> آ, except at the end


class SegmentEncoder:
    """Segment form -> subwords of its unvoweled spelling (cached, since forms repeat a lot)."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.cache = {}

    def pieces(self, form):
        if form not in self.cache:
            # An empty form (or one with only marks) would vanish: [MASK] keeps its place
            self.cache[form] = self.tok.tokenize(to_unvoweled(form)) or [self.tok.mask_token]
        return self.cache[form]

    def ids(self, form):
        return self.tok.convert_tokens_to_ids(self.pieces(form))


# ----------------------------------------------------------------------------
# 2. Verses -> batches
# ----------------------------------------------------------------------------
def chunk_verse(verse, encoder, max_len=512):
    """Split a verse at segment boundaries so every chunk fits in BERT (with [CLS], [SEP])."""
    chunks, cur, n = [], [], 0
    for seg in verse:
        k = len(encoder.ids(seg["form"]))
        if cur and n + k > max_len - 2:
            chunks.append(cur)
            cur, n = [], 0
        cur.append(seg)
        n += k
    return chunks + [cur] if cur else chunks


# Short vowels, tanween, shadda, sukun, and two recitation marks that often follow tanween,
# so they would hint at it
VOWEL_MARKS = re.compile(r"[aiuFNK~o\[\]]")


def build_char_vocab(train):
    chars = sorted({c for v in train for s in v for c in s["form"]})
    # ^^ and $$ mark the start and end of a segment, so the CNN can tell a final vowel
    # (often the case ending) from the same vowel in the middle
    return {c: i for i, c in enumerate(["<PAD>", "<UNK>", "^^", "$$"] + chars)}


def make_batch(chunks, encoder, char_vocab, tag_id, device="cpu", cnn_vowels=True):
    """Pad a list of chunks. `first` holds the position of each segment's first subword."""
    tok = encoder.tok
    ids, first, chars, labels = [], [], [], []
    for chunk in chunks:
        row, pos = [tok.cls_token_id], []
        for seg in chunk:
            pos.append(len(row))
            row += encoder.ids(seg["form"])
        forms = [s["form"] if cnn_vowels else VOWEL_MARKS.sub("", s["form"]) for s in chunk]
        ids.append(row + [tok.sep_token_id])
        first.append(pos)
        chars.append([[char_vocab["^^"]] + [char_vocab.get(c, char_vocab["<UNK>"]) for c in form]
                      + [char_vocab["$$"]] for form in forms])
        labels.append([tag_id.get(s["full_tag"], IGNORE) for s in chunk])

    B, L, S = len(chunks), max(map(len, ids)), max(map(len, first))
    W = max(len(c) for row in chars for c in row)
    batch = {
        "input_ids": torch.full((B, L), tok.pad_token_id),
        "attention_mask": torch.zeros(B, L, dtype=torch.long),
        "first": torch.zeros(B, S, dtype=torch.long),
        "chars": torch.zeros(B, S, W, dtype=torch.long),
        "labels": torch.full((B, S), IGNORE),
    }
    for b in range(B):
        batch["input_ids"][b, :len(ids[b])] = torch.tensor(ids[b])
        batch["attention_mask"][b, :len(ids[b])] = 1
        batch["first"][b, :len(first[b])] = torch.tensor(first[b])
        batch["labels"][b, :len(labels[b])] = torch.tensor(labels[b])
        for s, c in enumerate(chars[b]):
            batch["chars"][b, s, :len(c)] = torch.tensor(c)
    return {k: v.to(device) for k, v in batch.items()}


# ----------------------------------------------------------------------------
# 3. Model
# ----------------------------------------------------------------------------
class BertSegmentModel(nn.Module):
    def __init__(self, bert, n_tags, n_chars, use_chars, char_dim=30, n_filters=50, dropout=0.1):
        super().__init__()
        self.bert, self.use_chars = bert, use_chars
        self.dropout = nn.Dropout(dropout)
        if use_chars:                         # same char CNN design as the BiLSTM-CRF (phase 4)
            self.char_emb = nn.Embedding(n_chars, char_dim, padding_idx=0)
            self.char_cnn = nn.Conv1d(char_dim, n_filters, kernel_size=3, padding=1)
        self.out = nn.Linear(bert.config.hidden_size + (n_filters if use_chars else 0), n_tags)

    def forward(self, input_ids, attention_mask, first, chars, labels=None):
        """Returns (logits of shape batch x segments x tags, loss or None)."""
        h = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = h.gather(1, first.unsqueeze(2).expand(-1, -1, h.size(2)))   # one vector per segment
        if self.use_chars:
            B, S, W = chars.shape
            c = self.char_emb(chars.view(B * S, W)).transpose(1, 2)
            c = torch.relu(self.char_cnn(c))
            # zero out padding, or a word's score would depend on the longest word in its batch
            c = c.masked_fill(chars.view(B * S, 1, W) == 0, 0.0).max(dim=2).values.view(B, S, -1)
            h = torch.cat([h, c], dim=2)
        logits = self.out(self.dropout(h))
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(),
                                               ignore_index=IGNORE)
        return logits, loss


def load_bert(name=MODEL_NAME):
    return AutoModel.from_pretrained(name, add_pooling_layer=False)


# ----------------------------------------------------------------------------
# 4. Training / prediction wrapper with the same fit / predict API as the other taggers
# ----------------------------------------------------------------------------
def length_batches(chunks, batch_size, shuffle):
    """Batches of chunk indices. Similar lengths go together so little padding is wasted."""
    noise = (lambda: random.uniform(0.9, 1.1)) if shuffle else (lambda: 1)   # vary them per epoch
    keys = [len(c) * noise() for c in chunks]
    order = sorted(range(len(chunks)), key=keys.__getitem__)
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        random.shuffle(batches)
    return batches


class BertTagger:
    def __init__(self, use_chars=True, epochs=5, batch_size=16, lr=3e-5, head_lr=1e-3,
                 patience=2, seed=0, device=None, cnn_vowels=True):
        self.cnn_vowels = cnn_vowels           # False: hide the vowel marks from the CNN (control)
        self.use_chars, self.epochs, self.batch_size = use_chars, epochs, batch_size
        self.lr, self.head_lr = lr, head_lr    # BERT is pretrained: small steps. New layers: big ones
        self.patience, self.seed = patience, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if torch.backends.mps.is_available() else "cpu")
        self.encoder = SegmentEncoder(AutoTokenizer.from_pretrained(MODEL_NAME))

    def fit(self, train, dev):
        random.seed(self.seed)
        torch.manual_seed(self.seed)

        self.tags = sorted({s["full_tag"] for v in train for s in v})     # train only
        self.tag_id = {t: i for i, t in enumerate(self.tags)}
        self.char_vocab = build_char_vocab(train)
        train_forms = {s["form"] for v in train for s in v}
        self.model = BertSegmentModel(load_bert(), len(self.tags), len(self.char_vocab),
                                      self.use_chars).to(self.device)

        chunks = [c for v in train for c in chunk_verse(v, self.encoder)]
        new = [p for n, p in self.model.named_parameters() if not n.startswith("bert.")]
        opt = torch.optim.AdamW([{"params": self.model.bert.parameters(), "lr": self.lr},
                                 {"params": new, "lr": self.head_lr}], weight_decay=0.01)
        steps = self.epochs * len(length_batches(chunks, self.batch_size, False))
        # learning rates climb for the first 10% of steps, then fall to 0
        schedule = get_linear_schedule_with_warmup(opt, steps // 10, steps)
        fp16 = self.device == "cuda"           # half precision: faster on GPU; the scaler keeps it stable
        scaler = torch.amp.GradScaler("cuda", enabled=fp16)
        print(f"device={self.device}  tags={len(self.tags)}  chunks={len(chunks)}  steps={steps}")

        self.history, best_acc, best_state, bad_epochs = [], -1.0, None, 0
        for epoch in range(1, self.epochs + 1):
            t0, total, n_seg = time.time(), 0.0, 0
            self.model.train()
            for idx in length_batches(chunks, self.batch_size, shuffle=True):
                batch = make_batch([chunks[i] for i in idx], self.encoder, self.char_vocab,
                                   self.tag_id, self.device, self.cnn_vowels)
                with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                    _, loss = self.model(**batch)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                schedule.step()
                n = sum(len(chunks[i]) for i in idx)
                total, n_seg = total + loss.item() * n, n_seg + n

            acc = evaluate(dev, self.predict(dev), train_forms)["full_tag_acc"]
            self.history.append({"epoch": epoch, "train_loss": round(total / n_seg, 4),
                                 "dev_full_tag_acc": acc, "seconds": round(time.time() - t0)})
            print(self.history[-1], flush=True)
            if acc > best_acc:
                best_acc, bad_epochs = acc, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    print(f"no dev improvement for {self.patience} epochs: stopping")
                    break

        self.model.load_state_dict(best_state)                 # keep the best epoch, not the last
        self.best_dev_acc = best_acc
        return self

    @torch.no_grad()
    def predict(self, verses):
        """List of verses -> list of lists of full tags, same shape."""
        self.model.eval()
        pieces = [(i, c) for i, v in enumerate(verses) for c in chunk_verse(v, self.encoder)]
        done = [None] * len(pieces)
        for idx in length_batches([c for _, c in pieces], 64, shuffle=False):
            batch = make_batch([pieces[j][1] for j in idx], self.encoder, self.char_vocab,
                               self.tag_id, self.device, self.cnn_vowels)
            batch.pop("labels")
            best = self.model(**batch)[0].argmax(-1).tolist()
            for j, row in zip(idx, best):
                done[j] = [self.tags[t] for t in row[:len(pieces[j][1])]]     # cut the padding
        out = [[] for _ in verses]
        for (i, _), tags in zip(pieces, done):                 # stitch chunks back into verses
            out[i] += tags
        assert [len(p) for p in out] == [len(v) for v in verses], "prediction length mismatch"
        return out

    def save(self, path):
        torch.save({"state": self.model.state_dict(), "tags": self.tags,
                    "char_vocab": self.char_vocab, "use_chars": self.use_chars,
                    "cnn_vowels": self.cnn_vowels}, path)

    @classmethod
    def load(cls, path, device=None):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self = cls(use_chars=ckpt["use_chars"], device=device,
                   cnn_vowels=ckpt.get("cnn_vowels", True))     # older checkpoints predate the control
        self.tags, self.char_vocab = ckpt["tags"], ckpt["char_vocab"]
        self.tag_id = {t: i for i, t in enumerate(self.tags)}
        # only the architecture is needed here: the fine-tuned weights come from the checkpoint
        bert = AutoModel.from_config(AutoConfig.from_pretrained(MODEL_NAME), add_pooling_layer=False)
        self.model = BertSegmentModel(bert, len(self.tags), len(self.char_vocab), self.use_chars)
        self.model.load_state_dict(ckpt["state"])
        self.model.to(self.device)
        return self
