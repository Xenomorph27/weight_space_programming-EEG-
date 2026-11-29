"""Converts a '# %%'-cell Python file into a Jupyter notebook. Usage: python build_notebook.py src.py out.ipynb"""
import json
import re
import sys

src, out = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()
cells = []
for chunk in re.split(r"^# %%", text, flags=re.M):
    if not chunk.strip():
        continue
    if chunk.startswith(" [markdown]"):
        body = chunk.split("\n", 1)[1]
        lines = [re.sub(r"^# ?", "", l) for l in body.strip("\n").split("\n")]
        cells.append({"cell_type": "markdown", "metadata": {}, "source": "\n".join(lines)})
    else:
        body = chunk.split("\n", 1)[1] if "\n" in chunk else ""
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": body.strip("\n")})
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print(f"{len(cells)} cells -> {out}")
