"""Greedy CTC and word error counts for explicitly scoped diagnostics."""
from __future__ import annotations

import re


def words(text):
    return re.sub(r"[^A-Z' ]", " ", text.upper()).split()


def word_errors(reference, hypothesis):
    reference, hypothesis = words(reference), words(hypothesis)
    return token_errors(reference, hypothesis)


def token_errors(reference, hypothesis):
    """Edit counts for already-normalized tokens, including numbers/symbols.

    Existing CTC word_errors deliberately keeps its historical letter-only
    normalization. Other recognizers must supply their own normalized tokens.
    """
    if not reference:
        raise ValueError("WER requires a nonempty reference")
    previous = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, expected in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, actual in enumerate(hypothesis, 1):
            cost, substitutions, deletions, insertions = previous[j - 1]
            diagonal = (cost + (expected != actual), substitutions + (expected != actual), deletions, insertions)
            cost, substitutions, deletions, insertions = previous[j]
            deletion = (cost + 1, substitutions, deletions + 1, insertions)
            cost, substitutions, deletions, insertions = current[j - 1]
            insertion = (cost + 1, substitutions, deletions, insertions + 1)
            current.append(min((diagonal, deletion, insertion), key=lambda item: item[0]))
        previous = current
    errors, substitutions, deletions, insertions = previous[-1]
    return {"reference_words": len(reference), "errors": errors, "substitutions": substitutions,
            "deletions": deletions, "insertions": insertions, "wer": errors / len(reference)}


def greedy_ctc(indices, labels, blank=0):
    output, last = [], None
    for index in indices:
        index = int(index)
        if index != last and index != blank:
            output.append(labels[index])
        last = index
    return " ".join("".join(output).replace("|", " ").split())
