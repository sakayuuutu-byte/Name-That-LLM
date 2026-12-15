"""Push a reader training notebook to Kaggle (private, 2xT4, internet on). The push starts the training run.
    python reader/push_train.py reader/ntl-reader-stage0.ipynb sakayuya/ntl-reader-stage0 "NTL reader stage0" [OWNER/DATASET,...]
"""
import json, subprocess, sys
from pathlib import Path
nb, slug, title = sys.argv[1:4]
datasets = sys.argv[4].split(",") if len(sys.argv) > 4 else ["crtproduction/name-that-llm-open-pool"]
body = dict(slug=slug, newTitle=title, text=Path(nb).read_text(), language="python", kernelType="notebook", isPrivate=True,
            enableGpu=True, enableTpu=False, enableInternet=True, machineShape="NvidiaTeslaT4",
            datasetDataSources=datasets, competitionDataSources=["name-that-llm"],
            kernelDataSources=[], modelDataSources=["qwen-lm/qwen-3/Transformers/8b-base/1"], categoryIds=[])
r = subprocess.run(["curl", "-sS", "-m", "300", "-X", "POST", "https://www.kaggle.com/api/v1/kernels/push", "-H", "Content-Type: application/json",
                    "--data-binary", "@-"], input=json.dumps(body), capture_output=True, text=True)
print(r.stdout[:800], r.stderr[:300])
