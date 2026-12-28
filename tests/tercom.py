"""Compare normalized tokens with the Java code of Tercom.

    git clone https://github.com/jhclark/tercom
    javac -d out tests/java/TercomTokens.java tercom/src/ter/core/Normalizer.java
    python tests/tercom.py write [DATA] > input.txt
    java -cp out TercomTokens < input.txt > tokens.txt
    python tests/tercom.py check tokens.txt

Each line holds no_punct, asian_support, the text and, after Java, the tokens joined by spaces.
Texts and tokens are in base64."""
import base64
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import terbo

ALPHABETS = ["ab1.,-'s \n&;<>", "09.,- -\n", "ab \n--", "".join(map(chr, range(32, 127))),
             "\u3042\u3044\u30a2\u30a4\u31f0\u4e00\u3400\u3201\u33cf\u3002\uff0e\uff0c\u30fb\uff08 a.\n"]
PIECES = ["&quot;", "&amp;", "&lt;", "&gt;", "&amp;lt;", "'s ", "-\n", "\n-", "3.5", "1-2", "..", ",.",
          "<skipped>", "<skip<skipped>ped>", "\u3042\u30a2"]


def write(data):
    rng = random.Random(5)
    texts = []
    for _ in range(200_000):
        alphabet = rng.choice(ALPHABETS)
        texts.append("".join(rng.choice(PIECES if rng.random() < .2 else alphabet) for _ in range(rng.randint(0, 30))))
    for path in sorted(Path(data).glob("wmt*.json")) if data else []:
        streams = json.loads(path.read_text(encoding="utf-8"))
        for lines in list(streams["refs"].values()) + list(streams["sys"].values())[:3]:
            texts.extend(lines)
    for text in texts:
        print(rng.randint(0, 1), rng.randint(0, 1), base64.b64encode(text.encode()).decode())


def check(path):
    groups = defaultdict(list)
    for line in open(path):
        no_punct, asian, text, tokens = line.rstrip("\n").split(" ")
        groups[no_punct == "1", asian == "1"].append((base64.b64decode(text).decode(), base64.b64decode(tokens).split()))
    total = wrong = 0
    for (no_punct, asian), rows in groups.items():
        refs = terbo.References([[text] for text, _ in rows], True, no_punct, asian, True, fixed=True)
        for (text, expected), (actual,) in zip(rows, refs.__reduce__()[1][0], strict=True):
            total += 1
            if actual != expected:
                wrong += 1
                if wrong <= 5:
                    print(no_punct, asian, repr(text), expected, actual)
    print(total, "texts,", wrong, "mismatches")
    sys.exit(wrong > 0)


if __name__ == "__main__":
    if sys.argv[1] == "write":
        write(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        check(sys.argv[2])
