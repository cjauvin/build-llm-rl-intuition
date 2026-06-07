"""Executes the notebook in-place and prints all text outputs for verification."""

import sys

import nbformat
from nbclient import NotebookClient

path = "from_sl_to_rl.ipynb"
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=600)
try:
    client.execute()
finally:
    nbformat.write(nb, path)

for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    print(f"--- cell {i} ---")
    for out in cell.get("outputs", []):
        if out.output_type == "stream":
            sys.stdout.write(out.text)
        elif out.output_type == "error":
            print("ERROR:", out.ename, out.evalue)
