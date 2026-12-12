import pandas as pd

from causalframe.pit import reconstruct_membership


def test_rewind_simple() -> None:
    dates = pd.bdate_range("2020-01-01", "2020-01-31")
    ch = pd.DataFrame(
        {
            "d": pd.to_datetime(["2020-01-20", "2020-01-10"]),
            "added": ["NEW", float("nan")],
            "removed": ["OLD", "GONE"],
        }
    )
    m = reconstruct_membership({"A", "NEW"}, ch, dates)
    assert m.loc["2020-01-02", ["A", "OLD", "GONE", "NEW"]].tolist() == [True, True, True, False]
    assert m.loc["2020-01-14", ["A", "OLD", "GONE", "NEW"]].tolist() == [True, True, False, False]
    assert m.loc["2020-01-21", ["A", "OLD", "GONE", "NEW"]].tolist() == [True, False, False, True]
    assert m.loc["2020-01-20", "NEW"]
