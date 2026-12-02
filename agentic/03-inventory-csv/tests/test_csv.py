import csv

from inventory import cli, report
from inventory.store import Store


def read(path):
    with open(path, newline="") as f:
        return list(csv.reader(f))


def test_csv_has_header_and_rows_sorted_by_sku(tmp_path):
    out = tmp_path / "all.csv"
    report.to_csv(Store.load(), out)
    rows = read(out)
    assert rows[0] == ["sku", "name", "quantity", "unit_price", "value", "low_stock"]
    assert [r[0] for r in rows[1:]] == ["A-100", "B-200", "C-300"]


def test_csv_values_and_quoting(tmp_path):
    out = tmp_path / "all.csv"
    report.to_csv(Store.load(), out)
    rows = {r[0]: r for r in read(out)[1:]}
    assert rows["A-100"] == ["A-100", 'Anchor "heavy"', "3", "2.50", "7.50", "true"]
    assert rows["B-200"] == ["B-200", "Bolt, M6", "400", "0.05", "20.00", "false"]
    assert rows["C-300"][5] == "true"


def test_low_stock_only(tmp_path):
    out = tmp_path / "low.csv"
    report.to_csv(Store.load(), out, low_stock_only=True)
    assert [r[0] for r in read(out)[1:]] == ["A-100", "C-300"]


def test_cli_writes_csv(tmp_path, capsys):
    out = tmp_path / "cli.csv"
    assert cli.main(["--csv", str(out), "--low-stock"]) == 0
    assert [r[0] for r in read(out)[1:]] == ["A-100", "C-300"]


def test_cli_still_prints_summary_without_csv(capsys):
    assert cli.main([]) == 0
    assert "SKU" in capsys.readouterr().out
