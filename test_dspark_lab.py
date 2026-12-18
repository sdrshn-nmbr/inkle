from itertools import permutations

import numpy as np
import pytest
from tokenizers import Tokenizer, models

from dspark_lab import contrast, corpus, corrections


def test_shuffle_expectations_preserve_token_counts_and_class():
    tokenizer = Tokenizer(models.WordLevel({"a": 0, "b": 1, "[": 2}))
    ids = np.array([0, 1, 0, 2, 1])
    weights = np.eye(3), np.arange(9).reshape(3, 3) ** 2
    stats = corpus(ids, weights, tokenizer)
    scores = [
        corrections(list(order), ids[1:], *weights).mean()
        for order in permutations(ids[:-1])
    ]
    within = [
        corrections([*order, 2], ids[1:], *weights).mean()
        for order in permutations(ids[:3])
    ]
    assert stats["shuffle_mean"] == pytest.approx(np.mean(scores))
    assert stats["matched_shuffle_mean"] == pytest.approx(np.mean(within))
    assert stats["mean_bias"] == scores[0]


def test_swapping_the_previous_embedding_changes_only_its_margin():
    tokenizer = Tokenizer(models.BPE({"a": 0, "b": 1, "c": 2, "ab": 3}, [("a", "b")]))
    weights = np.eye(4), np.eye(4)
    result = contrast(tokenizer, weights, ["b", "c"], ["b", "c"])
    assert result["swap_delta"] == -2
    assert contrast(tokenizer, weights, ["cb", "b"], ["b", "c"])["swap_delta"] == 0
    with pytest.raises(ValueError, match="boundary"):
        contrast(tokenizer, weights, ["a", "b"], ["b", "c"])
