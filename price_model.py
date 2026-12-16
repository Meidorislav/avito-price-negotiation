"""Extract a buyer's price span, reserving position zero for NONE."""

from collections import Counter
import json
import re

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

TOKEN = re.compile(r"\d+|[^\W\d_]+|[^\s]")


def normalize(token):
    if token.isdecimal():
        return f"<num:{min(len(token), 9)}:{min(len(token) - len(token.rstrip('0')), 4)}>"
    return token.lower()[:5]


def vocabulary(dialogs):
    counts = Counter(normalize(t) for tokens in dialogs for t in tokens)
    words = ["<PAD>", "<UNK>", "<NO_ANSWER>"]
    words.extend(t for t, n in counts.items() if n >= 3 or t.startswith("<num:"))
    return {t: i for i, t in enumerate(words)}


def prepare(payload, vocab):
    ids = [vocab["<NO_ANSWER>"]]
    message_ids = [0]
    offsets = [None]
    texts = []
    for i, message in enumerate(json.loads(payload), 1):
        text = message["text"]
        texts.append(text)
        role = "Продавец" if message["side"] else "Покупатель"
        for token in (role, ":"):
            ids.append(vocab.get(normalize(token), 1))
            offsets.append(None)
            message_ids.append(0)
        for match in TOKEN.finditer(text):
            ids.append(vocab.get(normalize(match.group()), 1))
            offsets.append(match.span())
            message_ids.append(0 if message["side"] else i)
    return dict(ids=ids, messages=message_ids, offsets=offsets, texts=texts)


def collate(rows):
    ids = pad_sequence([torch.tensor(r["ids"]) for r in rows], batch_first=True)
    buyer = pad_sequence([torch.tensor(r["messages"]) for r in rows], batch_first=True) > 0
    inputs = (ids, buyer, torch.tensor([len(r["ids"]) for r in rows]))
    if "labels" in rows[0]:
        return inputs, torch.tensor([r["labels"] for r in rows])
    return inputs


class PriceModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 48, padding_idx=0)
        self.encoder = nn.LSTM(49, 48, bidirectional=True, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(96, 2))

    def forward(self, ids, buyer, lengths):
        x = torch.cat([self.embedding(ids), buyer.unsqueeze(-1).float()], dim=-1)
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        hidden, _ = pad_packed_sequence(encoded, batch_first=True)
        allowed = buyer.clone()
        allowed[:, 0] = True
        return self.head(hidden).masked_fill(~allowed.unsqueeze(-1), -1e9).unbind(-1)


AMOUNT = re.compile(
    r"(\d+(?:[ \xa0]\d{3})*(?:[.,]\d+)?)\s*(тыс\w*|[кk]|млн|миллион\w*|лям\w*)?"
    r"\s*(?:р|руб|рублей|рубля|рубль|₽)?\.?",
    re.IGNORECASE,
)


def amount(text):
    """Compare numeric offers without changing their original spelling."""
    match = AMOUNT.fullmatch(text)
    if not match:
        return None
    scale = 1
    if match[2]:
        scale = 1000 if match[2].lower().startswith(("к", "k", "тыс")) else 1_000_000
    return float("".join(match[1].split()).replace(",", ".")) * scale


def candidates(row, start, end, max_tokens=7):
    """Score spans in one buyer message relative to NONE, suppressing overlaps."""
    messages = row["messages"]
    spans = []
    for a, message in enumerate(messages):
        if not message:
            continue
        for b in range(a, min(a + max_tokens, len(messages))):
            if messages[b] != message:
                break
            score = start[a] + end[b] - start[0] - end[0]
            spans.append((score, a, b))

    offers = []
    taken = set()
    for score, a, b in sorted(spans, reverse=True):
        if offers and score < offers[0][0] - 2:
            break
        if taken.intersection(range(a, b + 1)):
            continue
        taken.update(range(a, b + 1))
        left, right = row["offsets"][a][0], row["offsets"][b][1]
        text = row["texts"][messages[a] - 1][left:right]
        offers.append((score, text, amount(text)))
    return offers


def choose(offers, threshold, prefer_higher):
    if not offers or offers[0][0] < threshold:
        return "NONE"
    _, text, value = offers[0]
    if prefer_higher and value:
        # Only compare similarly priced offers to avoid mixing units.
        comparable = [(n, t) for score, t, n in offers[1:]
                      if score >= threshold and n and value < n <= 2 * value]
        if comparable:
            return max(comparable)[1]
    return text


@torch.inference_mode()
def predict_candidates(model, rows, batch_size=96):
    model.eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
    results = [None] * len(rows)
    for pos in range(0, len(rows), batch_size):
        indices = order[pos:pos + batch_size]
        start, end = model(*collate([rows[i] for i in indices]))
        for i, a, b in zip(indices, start.tolist(), end.tolist()):
            results[i] = candidates(rows[i], a, b)
    return results
