"""
Phase 4: BiLSTM-CRF with character-level CNN embeddings
for full morphological tagging of Quranic Arabic.
"""

import random
import time
from collections import Counter

import torch
import torch.nn as nn
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence
)

from src.evaluate import evaluate

PAD = "<PAD>"
UNK = "<UNK>"


def build_vocab(train, min_freq=2):
    form_counts = Counter(
        s["form"] for v in train for s in v
    )

    forms = sorted(
        f for f, count in form_counts.items()
        if count >= min_freq
    )

    word_vocab = {
        w: i for i, w in enumerate([PAD, UNK] + forms)
    }

    chars = sorted({
        c for v in train
        for s in v
        for c in s["form"]
    })

    char_vocab = {
        c: i for i, c in enumerate(
            [PAD, UNK, "^^", "$$"] + chars
        )
    }

    tags = sorted({
        s["full_tag"] for v in train for s in v
    })

    tag_id = {
        tag: i for i, tag in enumerate(tags)
    }

    return word_vocab, char_vocab, tags, tag_id



################
################
################



def make_batch(verses, word_vocab, char_vocab,
               tag_id, device="cpu"):

    batch_size = len(verses)
    max_len = max(len(v) for v in verses)

    max_chars = max(
        len(s["form"]) + 2
        for v in verses for s in v
    )

    words = torch.zeros(
        batch_size, max_len, dtype=torch.long
    )

    chars = torch.zeros(
        batch_size, max_len, max_chars,
        dtype=torch.long
    )

    labels = torch.zeros(
        batch_size, max_len, dtype=torch.long
    )

    mask = torch.zeros(
        batch_size, max_len, dtype=torch.bool
    )

    for i, verse in enumerate(verses):
        for j, seg in enumerate(verse):

            form = seg["form"]

            words[i, j] = word_vocab.get(
                form, word_vocab[UNK]
            )

            char_ids = (
                [char_vocab["^^"]]
                + [
                    char_vocab.get(c, char_vocab[UNK])
                    for c in form
                ]
                + [char_vocab["$$"]]
            )

            chars[i, j, :len(char_ids)] = torch.tensor(
                char_ids
            )

            labels[i, j] = tag_id.get(
                seg["full_tag"], 0
            )

            mask[i, j] = True

    return (
        words.to(device),
        chars.to(device),
        labels.to(device),
        mask.to(device)
    )






################
################
################




class CRF(nn.Module):

    def __init__(self, num_tags):
        super().__init__()

        self.num_tags = num_tags

        self.transitions = nn.Parameter(
            torch.empty(num_tags, num_tags)
        )

        self.start_transitions = nn.Parameter(
            torch.empty(num_tags)
        )

        self.end_transitions = nn.Parameter(
            torch.empty(num_tags)
        )

        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)

    def gold_score(self, emissions, tags, mask):

        batch_size, seq_len, _ = emissions.shape

        batch_idx = torch.arange(
            batch_size, device=emissions.device
        )

        score = (
            self.start_transitions[tags[:, 0]]
            + emissions[batch_idx, 0, tags[:, 0]]
        )

        for t in range(1, seq_len):

            transition = self.transitions[
                tags[:, t - 1], tags[:, t]
            ]

            emission = emissions[
                batch_idx, t, tags[:, t]
            ]

            score = score + (
                transition + emission
            ) * mask[:, t]

        lengths = mask.long().sum(dim=1) - 1

        last_tags = tags[batch_idx, lengths]

        score = score + self.end_transitions[last_tags]

        return score

    def log_partition(self, emissions, mask):

        score = (
            self.start_transitions + emissions[:, 0]
        )

        for t in range(1, emissions.size(1)):

            next_score = (
                score.unsqueeze(2)
                + self.transitions.unsqueeze(0)
                + emissions[:, t].unsqueeze(1)
            )

            next_score = torch.logsumexp(
                next_score, dim=1
            )

            score = torch.where(
                mask[:, t].unsqueeze(1),
                next_score,
                score
            )

        score = score + self.end_transitions

        return torch.logsumexp(score, dim=1)

    def forward(self, emissions, tags, mask):

        gold = self.gold_score(
            emissions, tags, mask
        )

        partition = self.log_partition(
            emissions, mask
        )

        return (partition - gold).sum() / mask.sum()

    @torch.no_grad()
    def decode(self, emissions, mask):

        score = (
            self.start_transitions + emissions[:, 0]
        )

        history = []

        for t in range(1, emissions.size(1)):

            next_score = (
                score.unsqueeze(2)
                + self.transitions.unsqueeze(0)
            )

            best_score, best_tag = next_score.max(dim=1)

            best_score = best_score + emissions[:, t]

            score = torch.where(
                mask[:, t].unsqueeze(1),
                best_score,
                score
            )

            history.append(best_tag)

        score = score + self.end_transitions

        best_last = score.argmax(dim=1).cpu().tolist()
        lengths = mask.long().sum(dim=1).cpu().tolist()
        history = [h.cpu() for h in history]

        paths = []

        for i, length in enumerate(lengths):

            tag = best_last[i]
            path = [tag]

            for t in range(length - 2, -1, -1):
                tag = history[t][i, tag].item()
                path.append(tag)

            paths.append(path[::-1])

        return paths





################
################
################






class BiLSTMCRF(nn.Module):

    def __init__(
        self,
        vocab_size,
        char_vocab_size,
        num_tags,
        embedding_dim=100,
        char_dim=30,
        num_filters=50,
        hidden_dim=128,
        dropout=0.3,
        use_chars=True,
        use_crf=True
    ):

        super().__init__()
        self.use_chars = use_chars
        self.use_crf = use_crf

        self.word_embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        if self.use_chars:
            self.char_embedding = nn.Embedding(
                char_vocab_size,
                char_dim,
                padding_idx=0
            )

            self.char_cnn = nn.Conv1d(
                in_channels=char_dim,
                out_channels=num_filters,
                kernel_size=3,
                padding=1
            )

        self.dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            # input_size=embedding_dim + num_filters,
            input_size=embedding_dim + (num_filters if self.use_chars else 0),
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.classifier = nn.Linear(
            hidden_dim * 2,
            num_tags
        )

        # self.crf = CRF(num_tags)
        self.crf = CRF(num_tags) if self.use_crf else None

    # def forward(self, words, chars, mask):

        # B, L, C = chars.shape

        # # Segment embeddings
        # word_emb = self.word_embedding(words)

        # # Character embeddings
        # flat_chars = chars.reshape(B * L, C)

        # char_emb = self.char_embedding(flat_chars)

        # char_emb = char_emb.transpose(1, 2)

        # # Character CNN
        # char_features = torch.relu(
        #     self.char_cnn(char_emb)
        # )

        # # Ignore character padding
        # char_features = char_features.masked_fill(
        #     flat_chars.unsqueeze(1) == 0,
        #     0.0
        # )

        # # Max pooling across characters
        # char_features = char_features.max(dim=2).values

        # char_features = char_features.reshape(B, L, -1)

        # # Combine segment and character representations
        # embeddings = torch.cat(
        #     [word_emb, char_features],
        #     dim=-1
        # )

        # embeddings = self.dropout(embeddings)

        # # Prevent padding from affecting the BiLSTM
        # lengths = mask.long().sum(dim=1).cpu()

        # packed = pack_padded_sequence(
        #     embeddings,
        #     lengths,
        #     batch_first=True,
        #     enforce_sorted=False
        # )

        # packed_output, _ = self.lstm(packed)

        # lstm_output, _ = pad_packed_sequence(
        #     packed_output,
        #     batch_first=True,
        #     total_length=L
        # )

        # lstm_output = self.dropout(lstm_output)

        # emissions = self.classifier(lstm_output)

        # return emissions

    def forward(self, words, chars, mask):

        B, L, C = chars.shape

        word_emb = self.word_embedding(words)

        if self.use_chars:

            flat_chars = chars.reshape(B * L, C)

            char_emb = self.char_embedding(
                flat_chars
            ).transpose(1, 2)

            char_features = torch.relu(
                self.char_cnn(char_emb)
            )

            char_features = char_features.masked_fill(
                flat_chars.unsqueeze(1) == 0,
                0.0
            )

            char_features = char_features.max(
                dim=2
            ).values

            char_features = char_features.reshape(
                B, L, -1
            )

            embeddings = torch.cat(
                [word_emb, char_features],
                dim=-1
            )


        else:
            embeddings = word_emb

        embeddings = self.dropout(embeddings)

        lengths = mask.long().sum(dim=1).cpu()

        packed = pack_padded_sequence(
            embeddings,
            lengths,
            batch_first=True,
            enforce_sorted=False
        )

        packed_output, _ = self.lstm(packed)

        lstm_output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=L
        )

        lstm_output = self.dropout(lstm_output)

        return self.classifier(lstm_output)



    # def loss(self, words, chars, tags, mask):

    #     emissions = self.forward(words, chars, mask)

    #     return self.crf(emissions, tags, mask)

    # def predict(self, words, chars, mask):

    #     emissions = self.forward(words, chars, mask)

    #     return self.crf.decode(emissions, mask)

    def loss(self, words, chars, tags, mask):

        emissions = self.forward(words, chars, mask)

        if self.use_crf:
            return self.crf(emissions, tags, mask)

        return nn.functional.cross_entropy(
            emissions[mask],
            tags[mask]
        )


    def predict(self, words, chars, mask):

        emissions = self.forward(words, chars, mask)

        if self.use_crf:
            return self.crf.decode(emissions, mask)

        predictions = emissions.argmax(dim=-1)

        lengths = mask.sum(dim=1).cpu().tolist()

        return [
            row[:length].cpu().tolist()
            for row, length in zip(predictions, lengths)
        ]





################
################
################






def length_batches(verses, batch_size, shuffle=False):

    order = sorted(
        range(len(verses)),
        key=lambda i: len(verses[i])
    )

    batches = [
        order[i:i + batch_size]
        for i in range(0, len(order), batch_size)
    ]

    if shuffle:
        random.shuffle(batches)

    return batches


class BiLSTMCRFTagger:

    def __init__(
        self,
        epochs=20,
        batch_size=16,
        lr=0.001,
        patience=3,
        seed=0,
        device=None,
        use_chars=True,
        use_crf=True
    ):

        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.seed = seed
        self.use_chars = use_chars
        self.use_crf = use_crf

        self.device = device or (
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

    def fit(self, train, dev):

        random.seed(self.seed)
        torch.manual_seed(self.seed)

        (
            self.word_vocab,
            self.char_vocab,
            self.tags,
            self.tag_id
        ) = build_vocab(train)

        train_forms = {
            s["form"] for v in train for s in v
        }

        # self.model = BiLSTMCRF(
        #     vocab_size=len(self.word_vocab),
        #     char_vocab_size=len(self.char_vocab),
        #     num_tags=len(self.tags)
        # ).to(self.device)

        self.model = BiLSTMCRF(
            vocab_size=len(self.word_vocab),
            char_vocab_size=len(self.char_vocab),
            num_tags=len(self.tags),
            use_chars=self.use_chars,
            use_crf=self.use_crf
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr
        )

        self.history = []

        best_acc = -1.0
        best_state = None
        bad_epochs = 0

        print("Device:", self.device)
        print("Vocabulary size:", len(self.word_vocab))
        print("Number of tags:", len(self.tags))

        for epoch in range(1, self.epochs + 1):

            start = time.time()

            self.model.train()

            total_loss = 0.0
            total_segments = 0

            batches = length_batches(
                train, self.batch_size, shuffle=True
            )

            for indices in batches:

                verses = [train[i] for i in indices]

                words, chars, labels, mask = make_batch(
                    verses,
                    self.word_vocab,
                    self.char_vocab,
                    self.tag_id,
                    self.device
                )

                optimizer.zero_grad()

                loss = self.model.loss(
                    words, chars, labels, mask
                )

                loss.backward()

                nn.utils.clip_grad_norm_(
                    self.model.parameters(), 1.0
                )

                optimizer.step()

                n = sum(len(v) for v in verses)

                total_loss += loss.item() * n
                total_segments += n

            dev_predictions = self.predict(dev)

            metrics = evaluate(
                dev, dev_predictions, train_forms
            )

            acc = metrics["full_tag_acc"]

            row = {
                "epoch": epoch,
                "train_loss": round(
                    total_loss / total_segments, 4
                ),
                "dev_full_tag_acc": acc,
                "seconds": round(time.time() - start)
            }

            self.history.append(row)

            print(row, flush=True)

            if acc > best_acc:

                best_acc = acc
                bad_epochs = 0

                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in
                    self.model.state_dict().items()
                }

            else:

                bad_epochs += 1

                if bad_epochs >= self.patience:
                    print("Early stopping.")
                    break

        self.model.load_state_dict(best_state)
        self.best_dev_acc = best_acc

        return self

    @torch.no_grad()
    def predict(self, verses):

        self.model.eval()

        predictions = [None] * len(verses)

        batches = length_batches(
            verses,
            self.batch_size,
            shuffle=False
        )

        for indices in batches:

            batch = [verses[i] for i in indices]

            words, chars, _, mask = make_batch(
                batch,
                self.word_vocab,
                self.char_vocab,
                self.tag_id,
                self.device
            )

            paths = self.model.predict(
                words, chars, mask
            )

            for i, path in zip(indices, paths):

                predictions[i] = [
                    self.tags[t] for t in path
                ]

        assert (
            [len(p) for p in predictions]
            == [len(v) for v in verses]
        )

        return predictions




################
################
################




