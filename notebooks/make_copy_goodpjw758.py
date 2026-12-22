"""Build notebooks/copy-goodpjw-758.ipynb: an unchanged private copy of goodpjw2008's public 0.758 notebook.

Source: goodpjw2008/name-that-llm-fused-kimi-unpacking-lb-0-758 (Apache 2.0; wellkilo 0.757 + evereschen Flash gate +
fused Kimi-K3 unpacking, 525-min wall clock with checkpoints). Code cells are kept byte for byte; only stored outputs
are cleared and a credit cell is put first. See cv/RESULTS.md "Public notebooks 12/22".

    python notebooks/make_copy_goodpjw758.py PULL.json
"""
import json, sys
from pathlib import Path

pull = json.load(open(sys.argv[1]))
nb = json.loads(pull["blob"]["source"])
for c in nb["cells"]:
    if c["cell_type"] == "code":
        c["outputs"] = []; c["execution_count"] = None
nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source":
    "# NTL copy of goodpjw2008 0.758 (private)\n\nUnchanged copy of goodpjw2008's Apache-2.0 notebook "
    "[Name That LLM | Fused Kimi Unpacking | LB 0.758](https://www.kaggle.com/code/goodpjw2008/name-that-llm-fused-kimi-unpacking-lb-0-758) "
    "and its credited sources (wellkilo, evereschen and others listed below). Code cells are byte for byte the source's."})
out = Path(__file__).with_name("copy-goodpjw-758.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote", out, len(nb["cells"]), "cells")
