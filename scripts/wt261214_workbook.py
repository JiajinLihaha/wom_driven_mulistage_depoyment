"""Render the existing eight-tab threshold report with the current desktop runtime."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import zipfile

from archive_wt261207 import bookdata, copy_checked, read, require, write_json

TOOLS = Path(__file__).resolve().parent
SESSION = (Path.home() / ".codex/visualizations/2026/12/01"
           / "01a23123-ed27-7e42-88fa-1a73d25663ee/wt261214_archive")
SKILL = (Path.home() / ".codex/plugins/cache/openai-primary-runtime/spreadsheets"
         / "26.1210.11222/skills/spreadsheets/container_tools")


def workbook(out, data, validation):
    """Run the shared builder, check its saved artifact, and retain previews in validation."""
    modules = (SESSION / "node_modules").resolve(strict=True)
    dependencies = modules.parent.parent
    node = dependencies / "node/bin/node.exe"
    python = dependencies / "python/python.exe"
    for path in (node, python, modules / "@oai/artifact-tool", SKILL / "check_style.py"):
        require(path.exists(), f"Missing desktop spreadsheet dependency {path}")
    builder = SESSION / "archive_cr261206_workbook.mjs"
    copy_checked(TOOLS / builder.name, builder)
    env = dict(os.environ, AEV_SHEET_TOOLS=str(SKILL), AEV_SHEET_PYTHON=str(python),
               PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    book = Path(validation).resolve() / "book"
    book.mkdir()
    inputs = bookdata(data)
    write_json(book / "workbook_input.json", inputs)
    subprocess.run([node, builder, book], cwd=SESSION, env=env, check=True)
    preview = book / ".preview"
    checks = preview / "workbook_check.json"
    sheets = read(checks)["sheets"]
    require(len(sheets) == len(inputs["sheets"]) == 8, "Expected eight sheets")
    for number, (sheet, spec) in enumerate(zip(sheets, inputs["sheets"], strict=True), 1):
        require(sheet["name"] == spec["name"] and
                sheet["verifiedCells"] == len(spec["rows"]) * len(spec["headers"]) and
                (preview / f"{number:02d}.png").stat().st_size > 0, "Incomplete sheet " + spec["name"])
    with zipfile.ZipFile(book / "paper_tables.xlsx") as z:
        require(z.testzip() is None and "xl/workbook.xml" in z.namelist(), "Workbook ZIP integrity")
    copy_checked(book / "paper_tables.xlsx", out / "paper_tables.xlsx")
    copy_checked(checks, out / "provenance/workbook_check.json")
