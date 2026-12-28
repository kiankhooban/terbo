"""Store sacreBLEU statistics for every system in DATA: python bench/expected.py DATA OUT PROCESSES"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sacrebleu.metrics import TER


def run(job):
    path, name, options = job
    data = json.loads(Path(path).read_text())
    metric = TER(**options)
    return path.name, name, options, metric._extract_corpus_statistics(data["sys"][name], list(data["refs"].values()))


if __name__ == "__main__":
    jobs = []
    for path in sorted(Path(sys.argv[1]).glob("wmt*.json")):
        options = [{}, {"normalized": True, "no_punct": True, "asian_support": True}]
        for k, name in enumerate(json.loads(path.read_text())["sys"]):
            jobs.append((path, name, options[k % 2]))
    with ProcessPoolExecutor(int(sys.argv[3])) as pool:
        results = list(pool.map(run, jobs))
    Path(sys.argv[2]).write_text(json.dumps(results))
    print(len(results), "systems", sum(len(r[3]) for r in results), "segments")
