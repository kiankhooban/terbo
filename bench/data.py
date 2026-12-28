"""Download the WMT references and system outputs used by the benchmarks: python bench/data.py DATA

Writes one JSON file per language pair: {"refs": {name: [line, ...]}, "sys": {name: [line, ...]}}.
sacreBLEU caches the downloads in ~/.sacrebleu."""
import json
import sys
from pathlib import Path

from sacrebleu import DATASETS

SETS = {"wmt22": ["en-de", "en-zh", "cs-en"], "wmt21/systems": ["en-ja", "de-en"]}

if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, pairs in SETS.items():
        dataset = DATASETS[name]
        for pair in pairs:
            data = {"refs": {}, "sys": {}}
            for field, path in zip(dataset.fieldnames(pair), dataset.get_files(pair)):
                if field in ("src", "docid", "origlang", "domain"):
                    continue
                lines = Path(path).read_text(encoding="utf-8").split("\n")[:-1]
                data["refs" if field.startswith("ref") else "sys"][field] = lines
            target = out / f"{name.replace('/', '_')}.{pair}.json"
            target.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            print(target, len(data["refs"]), "references", len(data["sys"]), "systems")
