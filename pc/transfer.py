"""Move code and data between the notebook and the GPU PC by USB stick.
This folder (pc/) is only for that and is not in git.

On the notebook (project root):  .venv/Scripts/python pc/transfer.py bundle
    -> pc_bundle.zip: one folder "nlp_trading_bot" with the analysis code, the
       data the PC needs and the files of pc/ at its top level.
On the PC (run_on_pc.ps1 does this at the end):  python transfer.py results
    -> results_from_pc.zip: results/ and the new predictions. Unpack it into the
       project folder on the notebook and overwrite.
"""
from pathlib import Path
import sys
import zipfile

HERE = Path(__file__).resolve().parent
# On the notebook this file sits in pc/, in the bundle next to analysis/.
ANALYSIS = next(p for p in [HERE / "analysis", HERE.parent / "analysis"] if (p / "common.py").exists())
sys.path.insert(0, str(ANALYSIS))
from common import INTERIM, RAW, ROOT  # noqa: E402

PC_FILES = ["run_on_pc.ps1", "uninstall_pc.ps1", "start_pc.cmd", "uninstall_pc.cmd",
            "transfer.py", "LIESMICH.txt"]


def bundle() -> None:
    files = {f: "analysis/" + f.name for f in sorted(ANALYSIS.glob("*.py"))}
    files[ANALYSIS / "nasdaq100.csv"] = "analysis/nasdaq100.csv"
    files[ROOT / "requirements.txt"] = "requirements.txt"
    files.update({HERE / n: n for n in PC_FILES})
    data = [RAW / "prices.parquet", INTERIM / "events.parquet",
            *sorted((RAW / "alpaca_news").glob("*.parquet")),
            *sorted((RAW / "phrasebank" / "FinancialPhraseBank-v1.0").glob("*.txt")),
            *sorted((INTERIM / "predictions").glob("*.parquet"))]
    files.update({f: f.relative_to(ROOT).as_posix() for f in data})
    write(ROOT / "pc_bundle.zip", {f: "nlp_trading_bot/" + a for f, a in files.items()})


def results() -> None:
    files = [*sorted((ROOT / "results").glob("*")), *sorted((INTERIM / "predictions").glob("*.parquet")),
             *[INTERIM / f for f in ["equity_curves.parquet", "trades.parquet", "phrasebank_predictions.parquet"]]]
    write(ROOT / "results_from_pc.zip", {f: f.relative_to(ROOT).as_posix() for f in files})


def write(out: Path, files: dict) -> None:
    missing = [str(f) for f in files if not f.is_file()]
    files = {f: a for f, a in files.items() if f.is_file()}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f, arcname in files.items():
            z.write(f, arcname)
    print(f"{len(files)} files, {out.stat().st_size / 1e6:.1f} MB -> {out}")
    if missing:
        print("not found, left out:", *missing, sep="\n  ")


if __name__ == "__main__":
    {"bundle": bundle, "results": results}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(
        "usage: transfer.py bundle|results"))()
