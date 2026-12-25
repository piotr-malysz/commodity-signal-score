from pathlib import Path

import pytest

from signalscore import figures, study

RESULTS = Path(__file__).parents[1] / "results"


@pytest.mark.skipif(not (RESULTS / "after" / "rules.csv").exists(), reason="not every sample has been scored")
def test_every_figure_is_drawn_from_the_tables(monkeypatch, tmp_path):
    monkeypatch.setattr(figures, "RESULTS", RESULTS)
    monkeypatch.setattr(study, "RESULTS", RESULTS)
    monkeypatch.setattr(figures, "FIGURES", tmp_path)
    paths = figures.study_figures()
    assert len(paths) == 6
    assert all(p.stat().st_size > 20000 for p in paths)
