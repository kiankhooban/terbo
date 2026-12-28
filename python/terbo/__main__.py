"""The sacreBLEU command line with the metrics of terbo."""

from sacrebleu.sacrebleu import main as sacrebleu_main

from . import patch_sacrebleu


def main() -> None:
    patch_sacrebleu()
    sacrebleu_main()


if __name__ == "__main__":
    main()
