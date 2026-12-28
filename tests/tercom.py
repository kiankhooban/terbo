"""Compare normalized tokens with the Java Tercom tokenizer: python tests/tercom.py FILE

Each line of FILE holds no_punct, asian_support, the text and the Tercom tokens joined by spaces,
the last two in base64."""
import base64
import sys
from collections import defaultdict

import terbo

if __name__ == "__main__":
    groups = defaultdict(list)
    for line in open(sys.argv[1]):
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
