"""Build an unchanged private copy of a public notebook: code cells byte for byte, stored outputs cleared, a credit
cell first.

    python notebooks/make_copy_public.py PULL.json OUT_NAME "Title" "credit markdown"
"""
import json, sys
from pathlib import Path

pull, out_name, title, credit = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
nb = json.loads(json.load(open(pull))["blob"]["source"])
for c in nb["cells"]:
    if c["cell_type"] == "code":
        c["outputs"] = []; c["execution_count"] = None
nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source": f"# {title} (private copy)\n\n{credit}"})
out = Path(__file__).with_name(out_name + ".ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote", out, len(nb["cells"]), "cells")
