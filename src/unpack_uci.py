"""Turn the UCI zip into data/raw/uci/uci_asis.csv, unchanged apart from a src_row column (row in the spreadsheet)."""

import csv, io, pathlib, zipfile, openpyxl

U = pathlib.Path(__file__).resolve().parent.parent / "data/raw/uci"
ws = openpyxl.load_workbook(
    io.BytesIO(zipfile.ZipFile(U / "uci.zip").read("PGCB_date_power_demand.xlsx")),
    read_only=True,
    data_only=True,
).worksheets[0]
with open(U / "uci_asis.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    for i, r in enumerate(ws.iter_rows(values_only=True)):
        w.writerow(["src_row", *r] if i == 0 else [i + 1, *r])
