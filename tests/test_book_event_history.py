import pandas as pd

from experiments.book_event_history import features


def test_print_history_uses_the_current_and_earlier_buckets() -> None:
    frame = pd.DataFrame(
        {
            "bid_size_0": [10] * 24,
            "ask_size_0": [9] * 24,
            "signed_notional": [3] * 24,
            "traded_notional": [6] * 24,
            "trade_count": [1] * 24,
        }
    )
    before = features(frame, "prints_15")
    assert before["signed_share"].iloc[14] == 0.5
    frame.loc[16:, ["signed_notional", "trade_count"]] = [0, 0]
    pd.testing.assert_frame_equal(before.iloc[:16], features(frame, "prints_15").iloc[:16])
    assert features(frame, "prints_15")["signed_share"].iloc[16] < 0.5
