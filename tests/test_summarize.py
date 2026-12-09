from context_swap.summarize import _comparison_pairs


def test_comparison_pairs_include_balanced_vs_cross_hospital() -> None:
    pairs = _comparison_pairs({"baseline", "simclr", "cross-hospital", "cross-hospital-balanced"})

    assert ("baseline", "cross-hospital-balanced") in pairs
    assert ("cross-hospital", "cross-hospital-balanced") in pairs
