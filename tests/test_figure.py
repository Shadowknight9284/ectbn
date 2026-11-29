"""
The README figure (scripts/reproduce_figure.py) regenerates from a fixed seed
and matches the stored numbers and image.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STORED = ROOT / "docs" / "figures"


def _load_script():
    spec = importlib.util.spec_from_file_location("reproduce_figure", ROOT / "scripts" / "reproduce_figure.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory):
    script = _load_script()
    out = tmp_path_factory.mktemp("figure")
    res = script.compute()
    script.plot(res, out)
    return res, out


def test_figure_numbers_match_stored_results(regenerated):
    res, _ = regenerated
    stored = json.loads((STORED / "ablation_results.json").read_text())
    assert res["seed"] == stored["seed"] and res["n_reps"] == stored["n_reps"]
    assert res["T_max"] == stored["T_max"] and res["true"] == stored["true"]
    for key in ("sudden", "gradual"):
        np.testing.assert_allclose(res["enriched"][key], stored["enriched"][key], rtol=1e-9)
    np.testing.assert_allclose(res["current_state"], stored["current_state"], rtol=1e-9)


def test_figure_shows_the_claimed_result(regenerated):
    # The README's description of the figure: the enriched fit recovers both
    # true couplings; the current-state fit lies between them, far from both.
    res, _ = regenerated
    for key in ("sudden", "gradual"):
        est, se = res["enriched"][key]
        assert abs(est - res["true"][key]) < 3 * se
    cur, cur_se = res["current_state"]
    assert res["true"]["gradual"] < cur < res["true"]["sudden"]
    assert min(abs(cur - v) for v in res["true"].values()) > 20 * cur_se


def test_figure_image_matches_stored_image(regenerated):
    import matplotlib
    from matplotlib.testing.compare import compare_images
    _, out = regenerated
    drawn_with = json.loads((STORED / "ablation_results.json").read_text()).get("matplotlib")
    if drawn_with != matplotlib.__version__:
        pytest.skip(f"stored image drawn with matplotlib {drawn_with}, running {matplotlib.__version__}; "
                    "layout differs between versions (numbers are still checked)")
    # RMS tolerance (0-255 scale) absorbs anti-aliasing differences between
    # platforms; data changes are caught by the numeric test above.
    assert compare_images(str(STORED / "ablation.png"), str(out / "ablation.png"), tol=2) is None
