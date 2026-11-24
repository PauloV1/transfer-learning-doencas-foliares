"""Figura de exemplos das bases (uma imagem por base e classe, sorteada com semente fixa).

Entrada: <raiz>/{pv,pd,pw}/<classe>/<arquivos>, onde <classe> é o nome unificado de
configs/class_mapping.csv (ex.: apple_scab). Cada imagem recebe o mesmo pré-processamento do
experimento: correção de orientação EXIF, RGB e recorte central quadrado (144x144).

Uso:
  python -m src.make_sample_figure --root <raiz> --out paper --classes apple_scab corn_gray_leaf_spot ...
"""
import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

ROWS = [("pv", "PlantVillage\n(laboratório)"), ("pd", "PlantDoc\n(campo)"), ("pw", "PlantWild\n(campo)")]
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def load(path, size=144):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return ImageOps.fit(im, (size, size), method=Image.BILINEAR, centering=(0.5, 0.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="paper")
    ap.add_argument("--classes", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--png", default=None)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42, "text.color": "#1a1a19"})
    n = len(a.classes)
    fig, axes = plt.subplots(len(ROWS), n, figsize=(7.0, 1.28 * len(ROWS) + 0.28))
    for i, (ds, label) in enumerate(ROWS):
        for j, c in enumerate(a.classes):
            ax = axes[i][j]
            files = sorted(p for p in (Path(a.root) / ds / c).glob("*") if p.suffix.lower() in EXTS)
            ax.imshow(load(rng.choice(files)))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.5); sp.set_color("#52514e")
            if i == 0:
                ax.set_title(c.replace("_", " "), fontsize=7, pad=3)
            if j == 0:
                ax.set_ylabel(label, fontsize=6.8, rotation=90, labelpad=4)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.93, bottom=0.01, wspace=0.04, hspace=0.04)
    out = Path(a.out); out.mkdir(exist_ok=True)
    fig.savefig(out / "fig_samples.pdf", dpi=200)
    if a.png:
        Path(a.png).mkdir(parents=True, exist_ok=True); fig.savefig(Path(a.png) / "fig_samples.png", dpi=200)
    print("gerado:", out / "fig_samples.pdf")


if __name__ == "__main__":
    main()
