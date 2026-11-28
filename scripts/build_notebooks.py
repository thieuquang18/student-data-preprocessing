"""Validate the authoritative Jupyter notebooks without modifying them."""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    ROOT / "book" / "01_EDA_tabular.ipynb",
    ROOT / "book" / "02_preprocessing_tabular.ipynb",
    ROOT / "book" / "03_text_preprocessing.ipynb",
)


def main() -> None:
    for path in NOTEBOOKS:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cell_ids: set[str] = set()
        code_count = 0
        for number, cell in enumerate(notebook.get("cells", []), start=1):
            cell_id = cell.get("id")
            if not cell_id or cell_id in cell_ids:
                raise ValueError(f"{path.name}: missing or duplicate cell id at cell {number}")
            cell_ids.add(cell_id)
            if cell.get("cell_type") == "code":
                code_count += 1
                ast.parse("".join(cell.get("source", [])), filename=f"{path.name}:cell {number}")
        print(f"OK {path.relative_to(ROOT)}: {len(notebook['cells'])} cells, {code_count} code cells")


if __name__ == "__main__":
    main()
