"""Unit tests for eval.py metric functions (in-memory only; no fake dataset)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval as eval_mod  # noqa: E402


def test_cer_wer():
    assert eval_mod.compute_cer("hello world", "hello world") == 0.0
    assert eval_mod.compute_wer("hello world", "hello world") == 0.0
    assert abs(eval_mod.compute_cer("abcd", "abxd") - 0.25) < 1e-9
    assert abs(eval_mod.compute_wer("one two three", "one X three") - (1 / 3)) < 1e-9
    # Currency normalization: Rs. == INR == ₹
    assert eval_mod.compute_cer("MRP Rs. 14.00", "MRP INR 14.00") == 0.0
    assert eval_mod.compute_cer("MRP ₹ 14.00", "MRP INR 14.00") == 0.0
    assert eval_mod.compute_cer("", "abc") is None


def test_field_scoring():
    samples = [
        {
            "gt_entities": {
                "product_name": {"status": "PRESENT", "value": "Maggi Noodles"},
                "mrp": {"status": "PRESENT", "value": "14.00", "currency": "INR"},
                "net_quantity": {"status": "PRESENT", "value": "70", "unit": "g"},
                "best_before": {"status": "MISSING", "value": None},
                "country_of_origin": {"status": "MISSING", "value": None},
            },
            "pred_entities": {
                "product_name": {"status": "PRESENT", "value": "maggi noodles"},     # TP
                "mrp": {"status": "PRESENT", "value": "14", "currency": "Rs."},      # TP (normalized)
                "net_quantity": {"status": "PRESENT", "value": "75", "unit": "gm"},  # FP + FN (wrong value)
                "best_before": {"status": "PRESENT", "value": "9 months"},           # FP (hallucinated)
                "country_of_origin": {"status": "MISSING", "value": None},           # TN
            },
        }
    ]
    res = eval_mod.score_dataset_fields(samples)
    pf = res["per_field"]
    assert pf["product_name"]["tp"] == 1 and pf["product_name"]["f1"] == 1.0
    assert pf["mrp"]["tp"] == 1 and pf["mrp"]["f1"] == 1.0
    assert pf["net_quantity"]["fp"] == 1 and pf["net_quantity"]["fn"] == 1 and pf["net_quantity"]["f1"] == 0.0
    assert pf["best_before"]["fp"] == 1 and pf["best_before"]["f1"] == 0.0
    assert pf["country_of_origin"]["tn"] == 1

    micro = res["micro"]
    # TP=2 (product_name, mrp), FP=2 (net_quantity, best_before), FN=1 (net_quantity)
    assert micro["tp"] == 2
    assert micro["fp"] == 2
    assert micro["fn"] == 1
    assert abs(micro["precision"] - 0.5) < 1e-4
    assert abs(micro["recall"] - (2 / 3)) < 1e-4


def test_latency_summary():
    s = eval_mod.summarize_latency([1.0, 2.0, 3.0, 4.0, 5.0])
    assert s["mean_s"] == 3.0
    assert s["median_s"] == 3.0
    assert s["min_s"] == 1.0
    assert s["max_s"] == 5.0
    assert eval_mod.summarize_latency([]) is None


if __name__ == "__main__":
    test_cer_wer()
    test_field_scoring()
    test_latency_summary()
    print("EVAL_METRICS_TESTS_OK")
