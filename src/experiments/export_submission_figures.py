"""Copies of the main-text figures for separate upload, as the guide for authors asks
("Submit each figure as a separate file"; vector drawings as EPS with embedded fonts).

Writes results/figures/submission/Fig1..Fig5 as .eps (converted from the vector PDFs with
poppler's pdftops, fonts embedded) and .pdf. Run after the figures stage:

    python -m src.experiments.export_submission_figures
"""
import shutil
import subprocess

from src import config as C

# order of the figures in the main text (manuscript/content.tex)
MAIN_FIGURES = ["fig_framework", "fig_factual", "fig_anchored", "fig_crossmodel_multi", "fig_field"]


def run():
    out = C.FIGURES / "submission"
    out.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(MAIN_FIGURES, start=1):
        src = C.FIGURES / f"{name}.pdf"
        shutil.copyfile(src, out / f"Fig{i}.pdf")
        subprocess.run(["pdftops", "-eps", "-level3", str(src), str(out / f"Fig{i}.eps")], check=True)
        print(f"Fig{i}: {name}.pdf -> Fig{i}.eps, Fig{i}.pdf")


if __name__ == "__main__":
    run()
