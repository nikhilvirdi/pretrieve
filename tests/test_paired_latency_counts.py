from diagnostics.paired_latency_counts import render_latency_counts


def test_positive_latency_delta_counts_as_slower():
    summary = {
        "paired": {
            "D-A": {"time": {"active_e2e_ms": {"wins": 3, "ties": 1, "losses": 2}}}
        }
    }
    header, row = render_latency_counts(summary).splitlines()
    assert header.split("\t") == ["Contrast", "Left slower", "Tie", "Left faster"]
    assert row.split("\t") == ["D-A", "3", "1", "2"]
