import csv
import json
import re
from pathlib import Path

import pandas as pd
import torch

from price_model import PriceModel, choose, predict_candidates, prepare


NUMBER_WORD = re.compile(
    r"\b(?:од[ин]|дв[аеу]|тр[иеё]|четыр|пят|шест|семь|восем|девя|десят|"
    r"сто\b|сот|сорок|пол|пару|тысяч[ау]|тыщ|миллион|милион|мильон|лям|лимон|единич)",
    re.IGNORECASE,
)


def valid_price(text):
    if not re.search(r"\d", text):
        return bool(NUMBER_WORD.search(text))
    # A span crossing ordinary words between two numbers can join separate offers.
    if re.search(r"\d[^\d]*\b[а-яё]{4,}\b[^\d]*\d", text, re.I):
        return bool(re.search(r"миллион|тысяч", text, re.I))
    return True


def predict(frame, checkpoint):
    vocab = checkpoint["vocab"]
    model = PriceModel(len(vocab))
    model.load_state_dict(checkpoint["model"])
    rows = [prepare(payload, vocab) for payload in frame["payload"]]
    prices = [
        choose(offers, checkpoint["threshold"], checkpoint["prefer_higher"])
        for offers in predict_candidates(model, rows)
    ]
    return [p if valid_price(p) else "NONE" for p in prices]


def main():
    torch.set_num_threads(2)
    test = pd.read_csv("data/test.csv", dtype=str, keep_default_na=False)
    if not test.chat_id.is_unique or (test.chat_id == "").any():
        raise ValueError("Expected unique, non-empty chat IDs")

    checkpoint = torch.load("checkpoints/best.pt", map_location="cpu", weights_only=True)
    prices = predict(test, checkpoint)
    for payload, price in zip(test.payload, prices, strict=True):
        if price == "NONE":
            continue
        if not price.strip() or not any(
            not m["side"] and price in m["text"] for m in json.loads(payload)
        ):
            raise ValueError("Expected an exact fragment of a buyer message")

    output = Path("answer.csv")
    test[["chat_id"]].assign(target_price=prices).to_csv(output, index=False, encoding="utf-8")
    with output.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file, strict=True)
        if next(reader) != ["chat_id", "target_price"] or list(reader) != [
            [chat_id, price] for chat_id, price in zip(test.chat_id, prices, strict=True)
        ]:
            raise ValueError("CSV round-trip failed")
    print(f"{output}: {len(prices)} rows, {prices.count('NONE')} NONE")


if __name__ == "__main__":
    main()
