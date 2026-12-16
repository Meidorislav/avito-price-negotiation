"""Exact price matching for the four Avito verticals."""

import pandas as pd

VERTICALS = ("Goods", "Transport", "Realty", "Services")


def evaluate(reference, predictions):
    """Match predictions by string chat_id and return per-vertical scores and macro-F1."""
    truth = reference.set_index("chat_id", verify_integrity=True)
    prices = predictions.set_index("chat_id", verify_integrity=True)["target_price"]
    if not all(isinstance(key, str) and key for key in [*truth.index, *prices.index]):
        raise ValueError("chat_id must be a non-empty string")
    if not truth.index.symmetric_difference(prices.index).empty:
        raise ValueError("Predictions must cover exactly the reference IDs")
    if not all(isinstance(price, str) and price.strip() for price in prices):
        raise ValueError("Provide a price string or NONE for every chat")
    if set(truth["vertical"]) != set(VERTICALS):
        raise ValueError("Expected all four Avito verticals")

    prices = prices.reindex(truth.index)
    target = truth["target"]
    counts = pd.DataFrame({
        "P": prices != "NONE",
        "T": target != "NONE",
        "C": (prices != "NONE") & (prices == target),
    })
    scores = counts.groupby(truth["vertical"]).sum().loc[list(VERTICALS)]
    denominator = scores["P"] + scores["T"]
    scores["F1"] = 2 * scores["C"] / denominator.clip(lower=1)
    return scores, float(scores["F1"].mean())
