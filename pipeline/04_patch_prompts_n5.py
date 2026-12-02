"""Step 4: adapt the evolved prompts (evolved for 3 predictions) to 5 predictions.

Only the requested count in instruction_full.txt changes; the evolved clinical
guidance is copied verbatim.
"""
import os
import re
import shutil
from pathlib import Path

src = Path(os.environ.get("GEPA_DIR", "work/gepa_prompts_n3"))
dst = Path(os.environ.get("GEPA_N5_DIR", "work/gepa_prompts_n5"))
for cid in range(8):
    s = src / f"emb_{cid}_sequential_trajectory"
    d = dst / f"emb_{cid}_sequential_trajectory"
    d.mkdir(parents=True, exist_ok=True)
    for f in s.iterdir():
        if f.is_file():
            shutil.copy2(f, d / f.name)
    inst = d / "instruction_full.txt"
    if inst.exists():
        text = inst.read_text()
        text = re.sub(r"next 3 ICD-10 diagnoses", "next 5 ICD-10 diagnoses", text)
        text = re.sub(r"next 3 diagnoses", "next 5 diagnoses", text)
        inst.write_text(text)
print(f"Wrote {dst}")
