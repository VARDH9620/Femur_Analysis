"""Unit tests for dataset_xray loader and non-diagnostic structural flags."""

import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset_xray import list_xray_dataset_images, load_xray_structural_metadata


def test_list_xray_dataset_images_natural_sort(tmp_path):
    for name in ("10.png", "2.png", "1.png", "151.png.jpg", "notes.txt"):
        (tmp_path / name).write_bytes(b"0")
    listed = list_xray_dataset_images(tmp_path)
    assert [p.name for p in listed] == ["1.png", "2.png", "10.png", "151.png.jpg"]


def test_load_xray_structural_metadata_parses_minimal_xlsx(tmp_path):
    xlsx = tmp_path / "Xray.xlsx"
    shared_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="7" uniqueCount="7">'
        "<si><t>X-ray</t></si>"
        "<si><t>L-BMD</t></si>"
        "<si><t>R-BMD</t></si>"
        "<si><t>1.png</t></si>"
        "<si><t>implant</t></si>"
        "<si><t>9.png</t></si>"
        "<si><t>fracture</t></si>"
        "</sst>"
    )
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>2</v></c></row>'
        '<row r="2"><c r="A2" t="s"><v>3</v></c><c r="B2" t="s"><v>4</v></c><c r="C2"><v>0.905</v></c></row>'
        '<row r="3"><c r="A3" t="s"><v>5</v></c><c r="B3" t="s"><v>6</v></c><c r="C3"><v>0.471</v></c></row>'
        "</sheetData>"
        "</worksheet>"
    )
    with zipfile.ZipFile(xlsx, "w") as zf:
        zf.writestr("xl/sharedStrings.xml", shared_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)

    meta = load_xray_structural_metadata(xlsx)
    assert meta["1.png"]["left_implant"] is True
    assert meta["1.png"]["right_implant"] is False
    assert meta["1.png"]["has_implant"] is True
    assert meta["9.png"]["left_fracture"] is True
    assert meta["9.png"]["has_fracture"] is True
    assert "osteoporosis" not in str(meta).lower()
