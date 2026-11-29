from experiments.book_return_target_report import paired_hurdle


def test_all_three_frozen_conditions_must_hold() -> None:
    reference = [0.10] * 6
    clean_null = [0.04, -0.04] * 3
    candidate = [0.13] * 5 + [0.09]
    assert paired_hurdle(candidate, reference, clean_null)["passed"]
    assert not paired_hurdle([0.11] * 6, reference, clean_null)["passed"]
    assert not paired_hurdle([0.20] * 4 + [0.09] * 2, reference, clean_null)["passed"]
    assert not paired_hurdle(candidate, reference, [0.06, -0.06] * 3)["passed"]
