"""Best-of-N timings on WMT data: python bench/bench.py DATA [--sacrebleu]"""
import json
import sys
import time
from pathlib import Path

from sacrebleu.metrics import TER

import terbo


def best(run, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return min(times) * 1e3


if __name__ == "__main__":
    normalized = {"normalized": True, "asian_support": True}
    for name, options in [("wmt22.en-de", {}), ("wmt22.cs-en", {}), ("wmt22.en-zh", normalized),
                          ("wmt21_systems.en-ja", normalized)]:
        data = json.loads((Path(sys.argv[1]) / f"{name}.json").read_text())
        refs, hyps = list(data["refs"].values()), list(data["sys"].values())[0]
        docs = [" ".join(hyps[i:i + 10]) for i in range(0, len(hyps), 10)]
        doc_refs = [[" ".join(r[i:i + 10]) for i in range(0, len(r), 10)] for r in refs]
        for unit, h, r in (("sentences", hyps, refs), ("documents", docs, doc_refs)):
            line = f"{name:20} {unit:10}"
            for threads in (1, 2, 4, None):
                metric = terbo.TER(**options, threads=threads, sacrebleu_compat=True)
                line += f" | t={threads}: {best(lambda: metric.corpus_score(h, r), 10):7.2f} ms"
            if "--sacrebleu" in sys.argv:
                line += f" | sacrebleu: {best(lambda: TER(**options).corpus_score(h, r), 1):9.1f} ms"
            print(line, flush=True)
