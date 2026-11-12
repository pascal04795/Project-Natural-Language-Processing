"""Download the Financial PhraseBank (Malo et al. 2014, CC BY-NC-SA 3.0).

Run:  .venv/Scripts/python analysis/00_download_phrasebank.py
Source: the original zip as mirrored on Hugging Face (takala/financial_phrasebank).
Writes the four Sentences_*Agree.txt files to data/raw/phrasebank/FinancialPhraseBank-v1.0/.
"""
from io import BytesIO
from pathlib import PurePosixPath
import zipfile

import requests

from common import PHRASEBANK

URL = ("https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/"
       "data/FinancialPhraseBank-v1.0.zip")


def main() -> None:
    r = requests.get(URL, timeout=120)
    r.raise_for_status()
    PHRASEBANK.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BytesIO(r.content)) as z:
        for info in z.infolist():
            name = PurePosixPath(info.filename).name  # flatten: never write outside the target folder
            if name.startswith("Sentences_") and name.endswith(".txt") and "__MACOSX" not in info.filename:
                (PHRASEBANK / name).write_bytes(z.read(info))
                print("saved", PHRASEBANK / name)


if __name__ == "__main__":
    main()
