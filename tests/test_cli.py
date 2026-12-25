import pandas as pd

from signalscore import cli, data
from signalscore.config import AT_YAHOO, BY_CONTRACT, RESULTS


def test_the_snapshots_are_compared_with_the_hashes_in_the_repository(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    price = {"CL": 100}

    def file(market, folder):
        path = tmp_path / f"{market}.csv"
        path.write_text(f"DATETIME,PRICE\n2020-01-02,{price.get(market, 50)}\n2020-01-03,51\n")
        return path

    monkeypatch.setattr(data, "contract_file", file)
    monkeypatch.setattr(data, "yahoo_file", file)
    assert cli.main(["data"]) == 0
    kept = pd.read_csv(RESULTS / "data.csv")
    assert len(kept) == len(BY_CONTRACT) + len(AT_YAHOO)
    assert (kept["rows"] == 2).all()
    capsys.readouterr()
    price["CL"] = 101
    assert cli.main(["data"]) == 0
    assert capsys.readouterr().out.count("False") == 2          # the contracts and the front contract of crude oil
    assert pd.read_csv(RESULTS / "data.csv").equals(kept)
