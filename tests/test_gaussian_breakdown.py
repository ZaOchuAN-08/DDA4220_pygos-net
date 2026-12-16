import numpy as np
import pytest

from pygosnet.data.density import make_density_targets
from pygosnet.eval.error_analysis import gaussian_breakdown, summarize_error_sources


def test_gaussian_target_has_zero_error_even_at_edges():
    target, _ = make_density_targets([(0, 0), (14, 17), (447, 447)])
    result = gaussian_breakdown(target, target)
    assert result["gaussian_matched"] == pytest.approx(3)
    for key in ("gaussian_deficit", "gaussian_excess", "gaussian_background"):
        assert result[key] == 0


def test_gaussian_residual_conserves_mass():
    target = np.array([[3, 1], [0, 0]])
    pred = np.array([[1, 2], [0, 4]])
    assert gaussian_breakdown(pred, target) == {
        "gaussian_deficit": 2, "gaussian_excess": 1,
        "gaussian_background": 4, "gaussian_matched": 2,
    }
    assert gaussian_breakdown(pred, target * 0)["gaussian_background"] == 7
    with pytest.raises(ValueError):
        gaussian_breakdown(pred, np.zeros((3, 3)))


def test_tier_summary_preserves_gaussian_and_count_totals():
    record = dict(tier="L1", gt_total=4, pred_total=7, tp_mass=2, bg_fp_mass=4,
                  missed_mass=2, gaussian_deficit=2, raw_gaussian_background=8, count_over=3)
    summary = summarize_error_sources([record, record]).set_index("tier")
    assert summary.loc["ALL", "gaussian_deficit"] == 4
    assert summary.loc["L1", "raw_gaussian_background"] == 16
    assert summary.loc["ALL", "count_over"] == 6
