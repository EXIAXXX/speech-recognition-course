import pytest
from vqanon.emotion_metrics import evaluate


def test_uar_uses_macro_recall_with_unequal_class_support():
    rows = [{"utterance_id": str(i), "emotion": e, "prediction": p}
            for i, (e, p) in enumerate([("a", "a"), ("a", "a"), ("b", "a")])]
    assert evaluate(rows, ["a", "b"])["uar"] == .5


def test_uar_rejects_missing_class_and_duplicate_record():
    row = {"utterance_id": "1", "emotion": "a", "prediction": "a"}
    with pytest.raises(ValueError):
        evaluate([row], ["a", "b"])
    with pytest.raises(ValueError):
        evaluate([row, row], ["a"])
