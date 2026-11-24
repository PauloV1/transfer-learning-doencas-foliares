"""Figuras do artigo (PDF vetorial, 2 colunas da ACM).

  fig_acc.pdf  acurácia x fração de dados nos três conjuntos de teste
  fig_err.pdf  (a) matriz de confusão no campo e (b) recall por classe

Uso:
  python -m src.make_paper_figures --runs <pasta runs> --out paper \
      --lr scratch=0.003 linear_probe=0.01 finetune=0.003 [--png <pasta>]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import csv

from .analyze import load, select_runs, summarize

# Paleta validada (slots 1-3; passa all-pairs em modo claro); marcadores e estilos distintos
STYLE = {
    "scratch": dict(label="Treino do zero", color="#2a78d6", marker="o", ls="-"),
    "linear_probe": dict(label="Backbone congelado", color="#eb6834", marker="s", ls="--"),
    "finetune": dict(label="Ajuste fino completo", color="#1baf7a", marker="^", ls="-"),
}
INK, INK2, GRID = "#1a1a19", "#52514e", "#e6e5e1"
MAPPING = Path(__file__).resolve().parent.parent / "configs" / "class_mapping.csv"


def setup():
    plt.rcParams.update({
        "font.size": 7, "axes.linewidth": 0.6, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 7.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,  # sem fontes Type 3 (exigência da ACM)
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    })


def fig_acc(summ, out, runs=None, lrs=None):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35))
    panels = [("pv_test", "(a) PlantVillage (mesmo domínio)", (60, 100.5)),
              ("pd", "(b) PlantDoc (campo)", (0, 21)),
              ("pw", "(c) PlantWild (campo)", (0, 21))]
    fr = sorted(summ.frac.unique())
    for ax, (s, title, ylim) in zip(axes, panels):
        for strat, st in STYLE.items():
            d = summ[(summ.set == s) & (summ.strategy == strat)].sort_values("frac")
            x, m, sd = d.frac.values * 100, d.acc_mean.values * 100, d.acc_std.fillna(0).values * 100
            ax.plot(x, m, color=st["color"], ls=st["ls"], lw=1.4, marker=st["marker"], ms=3.8,
                    markeredgecolor="white", markeredgewidth=0.6, label=st["label"], zorder=3)
            ax.fill_between(x, m - sd, m + sd, color=st["color"], alpha=0.16, lw=0, zorder=2)
        if s != "pv_test":
            first = s == "pd"
            ax.axhline(100 / 27, color=INK2, lw=0.7, ls=":", zorder=1, label="Acaso uniforme (3,7%)" if first else None)
            t = np.load(Path(runs) / f"resnet18_finetune_f1.0_s0_lr{lrs['finetune']}_preds.npz")[s + "_true"]
            maj = np.bincount(t, minlength=27).max() / len(t) * 100
            ax.axhline(maj, color=INK2, lw=0.7, ls=(0, (4, 2)), zorder=1, label="Classe mais frequente" if first else None)
        ax.set_xscale("log")
        ax.set_xticks([f * 100 for f in fr])
        ax.set_xticklabels([f"{f * 100:g}%" for f in fr])
        ax.minorticks_off()
        ax.set_ylim(*ylim)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Fração dos dados de treino")
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Acurácia (%)")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=2.0,
               fontsize=6.4, columnspacing=1.2)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.80, bottom=0.2, wspace=0.28)
    return save(fig, out, "fig_acc")


def classes():
    with open(MAPPING, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["core"] == "1"]
    return [r["name"] for r in rows]


def fig_err(runs, lrs, out):
    names = classes()
    k = len(names)

    def pooled(strat):
        t, p = [], []
        for s in range(5):
            d = np.load(Path(runs) / f"resnet18_{strat}_f1.0_s{s}_lr{lrs[strat]}_preds.npz")
            for key in ("pd", "pw"):
                t.append(d[key + "_true"]); p.append(d[key + "_pred"])
        return np.concatenate(t), np.concatenate(p)

    rec = {}
    for strat in STYLE:
        t, p = pooled(strat)
        rec[strat] = np.array([(p[t == c] == c).mean() * 100 if (t == c).any() else np.nan for c in range(k)])
    t, p = pooled("finetune")
    cm = np.zeros((k, k))
    np.add.at(cm, (t, p), 1)
    cm = cm / cm.sum(1, keepdims=True)

    fig = plt.figure(figsize=(7.0, 3.55))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.08], wspace=0.55)
    ax = fig.add_subplot(gs[0])
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=0.6, aspect="equal", interpolation="nearest")
    ax.plot([-0.5, k - 0.5], [-0.5, k - 0.5], color=INK2, lw=0.5, ls=(0, (3, 3)), alpha=0.75)  # diagonal = acertos
    ax.set_xticks(range(k)); ax.set_yticks(range(k))
    ax.set_xticklabels(range(k), fontsize=4.6); ax.set_yticklabels(range(k), fontsize=4.6)
    ax.tick_params(length=1.5, pad=1)
    ax.set_xlabel("Classe prevista"); ax.set_ylabel("Classe verdadeira")
    ax.set_title("(a) Matriz de confusão (ajuste fino, 100%)", loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Fração da classe verdadeira", fontsize=6); cb.ax.tick_params(labelsize=5.5, length=2)

    ax2 = fig.add_subplot(gs[1])
    y = np.arange(k)
    for strat, st in STYLE.items():
        ax2.scatter(rec[strat], y, s=11, color=st["color"], marker=st["marker"], label=st["label"],
                    edgecolors="white", linewidths=0.4, zorder=3)
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{i}  {n.replace('_', ' ')}" for i, n in enumerate(names)], fontsize=4.8)
    ax2.invert_yaxis()
    ax2.set_xlim(-1, 65)
    ax2.set_xlabel("Recall (%)")
    ax2.set_title("(b) Recall por classe (100% dos dados)", loc="left")
    ax2.grid(axis="y", color=GRID, lw=0.4, zorder=0); ax2.grid(axis="x", color=GRID, lw=0.4, zorder=0)
    ax2.set_axisbelow(True)
    ax2.tick_params(length=1.5, pad=1)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    ax2.legend(loc="lower right", frameon=False, fontsize=5.8, handletextpad=0.2, borderaxespad=0.2)
    fig.subplots_adjust(left=0.045, right=0.99, top=0.92, bottom=0.11)
    return save(fig, out, "fig_err")


def save(fig, out, name):
    p = Path(out) / f"{name}.pdf"
    fig.savefig(p)
    if save.png:
        Path(save.png).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(save.png) / f"{name}.png", dpi=220)
    plt.close(fig)
    return p


save.png = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="paper")
    ap.add_argument("--lr", nargs="+", required=True, help="estratégia=lr (ex.: scratch=0.003)")
    ap.add_argument("--png", default=None, help="pasta opcional para PNGs de conferência")
    a = ap.parse_args()
    save.png = a.png
    setup()
    Path(a.out).mkdir(exist_ok=True)
    lrs = dict(kv.split("=") for kv in a.lr)
    summ = summarize(select_runs(load(a.runs), a.lr))
    print("gerado:", fig_acc(summ, a.out, a.runs, lrs))
    print("gerado:", fig_err(a.runs, lrs, a.out))



# ---------------------------------------------------------------------------
# Figuras conceituais (Seção 2) e matrizes de confusão de todas as estratégias (Apêndice)
# ---------------------------------------------------------------------------
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

TINT = {"scratch": "#cfe1f6", "linear_probe": "#fbd9cb", "finetune": "#c8ede0"}


def _box(ax, x, y, w, h, text, fc="#eceae6", ec=INK2, fs=5.8, hatch=None, lw=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=ec, lw=lw, hatch=hatch))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.25)


def _arrow(ax, x0, y0, x1, y1, rad=0.0, lw=0.7):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=5, lw=lw, color=INK2,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def fig_arch(out):
    fig, ax = plt.subplots(figsize=(7.0, 1.8))
    ax.set_xlim(0, 7.0); ax.set_ylim(0, 1.8); ax.axis("off")
    names = ["Imagem", "Conv 7×7\n+ pooling", "Estágio 1\n2 blocos", "Estágio 2\n2 blocos",
             "Estágio 3\n2 blocos", "Estágio 4\n2 blocos", "Pooling\nmédio", "Camada\nlinear"]
    dims = ["128×128×3", "32×32×64", "32×32×64", "16×16×128", "8×8×256", "4×4×512", "512", "27 classes"]
    w, g, x0, y0, h = 0.55, 0.07, 0.05, 0.62, 0.6
    xs = [x0 + i * (w + g) for i in range(8)]
    for i, (x, t, d) in enumerate(zip(xs, names, dims)):
        _box(ax, x, y0, w, h, t, fc="#ffffff" if i == 0 else ("#d9d7d1" if i == 7 else "#eceae6"), fs=5.5)
        ax.text(x + w / 2, y0 - 0.1, d, ha="center", va="top", fontsize=5.1, color=INK2)
        if i < 7:
            _arrow(ax, x + w, y0 + h / 2, xs[i + 1], y0 + h / 2)
    for (i0, i1, txt) in [(1, 6, "Extrator de características (backbone)"), (7, 7, "Classificador")]:
        xa, xb = xs[i0], xs[i1] + w
        ax.plot([xa, xb], [y0 + h + 0.1] * 2, color=INK2, lw=0.7)
        ax.text((xa + xb) / 2, y0 + h + 0.16, txt, ha="center", va="bottom", fontsize=6.0 if i1 > i0 else 5.6, color=INK)
    ax.text(x0, 0.16, "(a) ResNet-18: 18 camadas com pesos (1 convolução, 8 blocos de 2 convoluções e 1 camada linear)",
            fontsize=5.9, color=INK2, va="center")
    # (b) bloco residual
    lx, bx, bw = 5.6, 5.78, 1.05              # linha do atalho, caixas, largura
    cx = bx + bw / 2
    ax.text(cx, 1.68, "(b) Bloco residual", ha="center", va="center", fontsize=6.2, color=INK)
    ax.text(cx + 0.07, 1.5, "x", ha="left", va="center", fontsize=6.0, color=INK, style="italic")
    _box(ax, bx, 1.0, bw, 0.34, "Conv 3×3\nBN, ReLU", fs=5.2)
    _box(ax, bx, 0.56, bw, 0.34, "Conv 3×3\nBN", fs=5.2)
    ax.add_patch(plt.Circle((cx, 0.36), 0.085, fc="white", ec=INK2, lw=0.7))
    ax.text(cx, 0.355, "+", ha="center", va="center", fontsize=7, color=INK)
    ax.text(cx, 0.12, "ReLU", ha="center", va="center", fontsize=5.2, color=INK)
    _arrow(ax, cx, 1.58, cx, 1.34)                  # entrada -> conv 1
    _arrow(ax, cx, 1.0, cx, 0.9)                    # conv 1 -> conv 2
    _arrow(ax, cx, 0.56, cx, 0.445)                 # conv 2 -> soma
    _arrow(ax, cx, 0.275, cx, 0.2)                  # soma -> ReLU
    ax.plot([cx, lx, lx], [1.46, 1.46, 0.36], color=INK2, lw=0.7, solid_capstyle="butt")   # atalho
    _arrow(ax, lx, 0.36, cx - 0.085, 0.36)
    ax.plot([cx], [1.46], marker="o", ms=1.6, color=INK2)
    ax.text(lx - 0.05, 0.9, "atalho (identidade)", rotation=90, ha="right", va="center", fontsize=5.0, color=INK2)
    return save(fig, out, "fig_arch")


def fig_strat(out):
    fig, ax = plt.subplots(figsize=(7.0, 1.72))
    ax.set_xlim(0, 7.0); ax.set_ylim(0, 1.72); ax.axis("off")
    rows = [("scratch", "Treino do zero", "pesos aleatórios · treinado", False),
            ("linear_probe", "Backbone congelado", "pesos do ImageNet · congelado", True),
            ("finetune", "Ajuste fino completo", "pesos do ImageNet · treinado", False)]
    ax.text(1.95, 1.62, "Extrator de características (backbone)", fontsize=6.2, color=INK2, ha="left", va="center")
    ax.text(5.0, 1.62, "Camada final", fontsize=6.2, color=INK2, ha="left", va="center")
    for k, (strat, name, bb, frozen) in enumerate(rows):
        y = 1.0 - k * 0.5
        st = STYLE[strat]
        ax.plot([0.14], [y + 0.2], marker=st["marker"], ms=5, color=st["color"], markeredgecolor="white", markeredgewidth=0.5)
        ax.text(0.3, y + 0.2, name, fontsize=6.6, color=INK, va="center")
        if frozen:   # hachura clara + contorno escuro, texto sobre fundo branco
            ax.add_patch(FancyBboxPatch((1.95, y), 2.9, 0.4, boxstyle="round,pad=0,rounding_size=0.04", fc="#f4f3f0", ec="#bdbbb5", lw=0, hatch="////"))
            ax.add_patch(FancyBboxPatch((1.95, y), 2.9, 0.4, boxstyle="round,pad=0,rounding_size=0.04", fc="none", ec=INK2, lw=0.8))
            ax.text(3.4, y + 0.2, bb, ha="center", va="center", fontsize=5.8, color=INK,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))
        else:
            _box(ax, 1.95, y, 2.9, 0.4, bb, fc=TINT[strat], ec=st["color"], lw=0.9, fs=5.8)
        _box(ax, 5.0, y, 1.4, 0.4, "pesos aleatórios\ntreinada", fc=TINT[strat], ec=st["color"], lw=0.9, fs=5.3)
    ax.add_patch(Rectangle((6.55, 1.04), 0.13, 0.11, fc="#e8e7e3", ec=INK2, lw=0.7))
    ax.text(6.74, 1.095, "treinado\n(cor da\nestratégia)", fontsize=5.0, va="center", color=INK, linespacing=1.05)
    ax.add_patch(Rectangle((6.55, 0.7), 0.13, 0.11, fc="#f4f3f0", ec=INK2, lw=0.7, hatch="////"))
    ax.text(6.74, 0.755, "congelado", fontsize=5.0, va="center", color=INK)
    return save(fig, out, "fig_strat")


def fig_cm_all(runs, lrs, out):
    names = classes(); k = len(names)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35))
    im = None
    for ax, (strat, st) in zip(axes, STYLE.items()):
        t, p = [], []
        for s in range(5):
            d = np.load(Path(runs) / f"resnet18_{strat}_f1.0_s{s}_lr{lrs[strat]}_preds.npz")
            for key in ("pd", "pw"):
                t.append(d[key + "_true"]); p.append(d[key + "_pred"])
        t, p = np.concatenate(t), np.concatenate(p)
        cm = np.zeros((k, k)); np.add.at(cm, (t, p), 1); cm = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=0.6, aspect="equal", interpolation="nearest")
        ax.plot([-0.5, k - 0.5], [-0.5, k - 0.5], color=INK2, lw=0.5, ls=(0, (3, 3)), alpha=0.75)  # diagonal = acertos
        ax.set_xticks(range(0, k, 2)); ax.set_yticks(range(0, k, 2))
        ax.tick_params(labelsize=4.6, length=1.5, pad=1)
        ax.set_title(f"({'abc'[list(STYLE).index(strat)]}) {st['label']}", loc="left")
        ax.set_xlabel("Classe prevista", fontsize=6.4)
    axes[0].set_ylabel("Classe verdadeira", fontsize=6.4)
    fig.subplots_adjust(left=0.05, right=0.895, top=0.88, bottom=0.17, wspace=0.12)
    cax = fig.add_axes([0.915, 0.17, 0.011, 0.71])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Fração da classe verdadeira", fontsize=6); cb.ax.tick_params(labelsize=5.5, length=2)
    return save(fig, out, "fig_cm_all")


def main_concept():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="paper")
    ap.add_argument("--lr", nargs="+", required=True)
    ap.add_argument("--png", default=None)
    a = ap.parse_args()
    save.png = a.png
    setup()
    Path(a.out).mkdir(exist_ok=True)
    lrs = dict(kv.split("=") for kv in a.lr)
    for f in (fig_arch(a.out), fig_strat(a.out), fig_cm_all(a.runs, lrs, a.out), fig_curves(a.runs, lrs, a.out), fig_pipeline(a.out)):
        print("gerado:", f)



def fig_curves(runs, lrs, out):
    import json
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.0))
    for ax, (frac, title) in zip(axes, [("0.01", "(a) 1% dos dados de treino"), ("1.0", "(b) 100% dos dados de treino")]):
        for strat, st in STYLE.items():
            C = []
            for sd in range(5):
                j = json.load(open(Path(runs) / f"resnet18_{strat}_f{frac}_s{sd}_lr{lrs[strat]}.json"))
                C.append([pt["val_acc"] * 100 for pt in j["curve"]]); x = [pt["step"] for pt in j["curve"]]
            C = np.array(C); m, sdv = C.mean(0), C.std(0, ddof=1)
            ax.plot(x, m, color=st["color"], ls=st["ls"], lw=1.3, marker=st["marker"], ms=2.8, markeredgecolor="white",
                    markeredgewidth=0.4, label=st["label"], zorder=3)
            ax.fill_between(x, m - sdv, m + sdv, color=st["color"], alpha=0.16, lw=0, zorder=2)
        ax.set_title(title, loc="left"); ax.set_xlabel("Passos de treino")
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Acurácia de validação (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=2.2)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.78, bottom=0.22, wspace=0.18)
    return save(fig, out, "fig_curves")


def fig_pipeline(out):
    fig, ax = plt.subplots(figsize=(7.0, 1.95))
    ax.set_xlim(0, 7.0); ax.set_ylim(0, 1.95); ax.axis("off")
    w, h = 1.52, 0.62
    xs = [0.05 + i * (w + 0.27) for i in range(4)]
    y1, y2 = 1.2, 0.2
    top = ["1  Bases e classes\nPlantVillage, PlantDoc\ne PlantWild v1: 27 classes",
           "2  Pré-processamento\nEXIF, RGB, recorte central\n144×144 e hash perceptual",
           "3a  PlantVillage\ndivisão por grupos de\nquase-duplicatas",
           "3b  PlantDoc e PlantWild\nremoção de duplicatas\n(2.535 e 6.423 imagens)"]
    bot = ["4  Treino\n3 estratégias × 5 frações\n× 5 sementes",
           "5  Seleção do modelo\nmaior acurácia na\nvalidação do PlantVillage",
           "6  Teste\nPlantVillage (mesmo domínio),\nPlantDoc e PlantWild (campo)",
           "7  Análise\nteste t pareado, IC de 95%\ne correção de Holm"]
    fills = ["#eceae6", "#eceae6", "#eceae6", "#fbeede"]
    for x, t, f in zip(xs, top, fills):
        _box(ax, x, y1, w, h, t, fc=f, fs=5.3)
    for x, t in zip(xs, bot):
        _box(ax, x, y2, w, h, t, fc="#eceae6", fs=5.3)
    for i in range(3):
        _arrow(ax, xs[i] + w, y1 + h / 2, xs[i + 1], y1 + h / 2)
    for i in range(3):
        _arrow(ax, xs[i] + w, y2 + h / 2, xs[i + 1], y2 + h / 2)
    # 3a -> 4 (treino e validação) e 3b -> 6 (somente teste), com setas em cotovelo
    def _elbow(pts, dashed=False):
        xs_, ys_ = zip(*pts)
        ax.plot(xs_[:-1], ys_[:-1], color=INK2, lw=0.7, ls=(0, (3, 2)) if dashed else "-", solid_capstyle="butt")
        ax.plot(xs_[-2:], ys_[-2:], color=INK2, lw=0.7, ls=(0, (3, 2)) if dashed else "-")
        _arrow(ax, xs_[-2], ys_[-2], xs_[-1], ys_[-1])
    _elbow([(xs[2] + 0.4, y1), (xs[2] + 0.4, 0.93), (xs[0] + 0.76, 0.93), (xs[0] + 0.76, y2 + h)])
    ax.text(xs[1] + 0.2, 1.03, "treino e validação", fontsize=5.0, color=INK2, ha="center", va="center")
    _elbow([(xs[3] + 0.4, y1), (xs[3] + 0.4, 1.03), (xs[2] + 1.1, 1.03), (xs[2] + 1.1, y2 + h)], dashed=True)
    ax.text(xs[3] + 0.78, 0.93, "somente teste", fontsize=5.0, color=INK2, ha="center", va="center")
    ax.text(0.05, 0.06, "Os conjuntos de campo não entram no treino, na seleção do modelo nem na escolha das taxas de aprendizado.",
            fontsize=5.5, color=INK2, va="center")
    return save(fig, out, "fig_pipeline")


if __name__ == "__main__":
    import sys
    if "--concept" in sys.argv:
        sys.argv.remove("--concept")
        main_concept()
    else:
        main()
