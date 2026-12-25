import pytest

from signalscore import cli, guard
from signalscore.config import RESULTS


@pytest.mark.parametrize("sample", ["holdout", "later"])
def test_a_sample_is_scored_once(tmp_path, sample):
    guard.require_unscored(sample, results=tmp_path)
    guard.mark_scored(sample, tmp_path)
    with pytest.raises(guard.AlreadyScored):
        guard.require_unscored(sample, results=tmp_path)
    guard.require_unscored(sample, force=True, results=tmp_path)
    guard.mark_scored(sample, tmp_path, note="rerun")
    assert len(guard.marker(sample, tmp_path).read_text().splitlines()) == 2


def test_the_command_refuses_a_second_run_with_a_message(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("signalscore.prices.by_contract", lambda *a, **k: pytest.fail("read the data"))
    guard.mark_scored("holdout", RESULTS)
    assert cli.main(["run", "--sample", "holdout"]) == 1
    assert "scored already" in capsys.readouterr().err


def test_the_research_sample_can_be_rerun(tmp_path):
    guard.mark_scored("research", tmp_path)
    guard.require_unscored("research", results=tmp_path)
    assert not guard.marker("research", tmp_path).exists()
