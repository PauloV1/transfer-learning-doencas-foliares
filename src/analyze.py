"""Agrega results/runs/*.json: tabelas, testes pareados e figuras.

Saídas (em results/):
  summary.csv   média, desvio e n de sementes por (conjunto, estratégia, fração)  [visão tabular]
  stats.csv     testes t pareados por semente + IC95% + d de Cohen + p ajustado (Holm)
  fig_<métrica>.png/.pdf   curvas de desempenho x fração de dados de treino

Observação metodológica: com 5 sementes o teste de Wilcoxon pareado exato não alcança
p < 0,05 (p mínimo bilateral = 0,0625); por isso usa-se teste t pareado + IC95%, e o
tamanho de efeito é reportado junto. Pareamento: mesma semente => mesmo subconjunto de treino.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SETS = {"pv_test": "PlantVillage (teste, mesmo domínio)", "pd": "PlantDoc (campo)", "pw": "PlantWild v1 (campo)"}
# Paleta validada (slots 1-3 da paleta de referência; passa all-pairs em modo claro).
# Contraste do verde-água < 3:1 -> marcadores/estilos de linha distintos + tabela (summary.csv).
STYLE = {
    "scratch": dict(label="Do zero", color="#2a78d6", marker="o", ls="-"),
    "linear_probe": dict(label="Pré-treinado, backbone congelado", color="#eb6834", marker="s", ls="--"),
    "finetune": dict(label="Pré-treinado + fine-tuning", color="#1baf7a", marker="^", ls="-"),
}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"


def load(runs_dir):
    rows = []
    for p in sorted(Path(runs_dir).glob("*.json")):
        r = json.load(open(p))
        for s, m in r["results"].items():
            rows.append(dict(strategy=r["cfg"]["strategy"], frac=r["cfg"]["frac"], seed=r["cfg"]["seed"],
                             lr=r["cfg"]["lr"], arch=r["cfg"]["arch"],
                             set=s, acc=m["acc"], f1_macro=m["f1_macro"], n_test=m["n"],
                             n_train=r["n_train"], val_acc=r["best_val_acc"], time_s=r["train_time_s"]))
    if not rows:
        raise SystemExit(f"nenhum resultado em {runs_dir}")
    return pd.DataFrame(rows)


def select_runs(df, lr_args):
    """Garante uma execução por (conjunto, estratégia, fração, semente).

    Se a pasta tiver execuções com lr/arquitetura diferentes, exige que se escolha com --lr.
    """
    for kv in lr_args:
        s, v = kv.split("=")
        df = df[(df.strategy != s) | np.isclose(df.lr, float(v))]
    dup = df.groupby(["set", "strategy", "frac", "seed"]).size()
    if (dup > 1).any():
        info = df.groupby("strategy").agg(lrs=("lr", lambda x: sorted(set(x))), archs=("arch", lambda x: sorted(set(x))))
        raise SystemExit(
            "Há mais de uma execução para a mesma (estratégia, fração, semente), com lr/arquitetura diferentes:\n"
            f"{info.to_string()}\n"
            "Escolha o lr de cada estratégia, por exemplo:  --lr scratch=0.001 linear_probe=0.001 finetune=0.0003\n"
            "(ou mova as execuções que não deseja para outra pasta)."
        )
    return df


def summarize(df):
    g = df.groupby(["set", "strategy", "frac"])
    out = g.agg(n_seeds=("seed", "nunique"), n_train=("n_train", "first"), n_test=("n_test", "first"),
                acc_mean=("acc", "mean"), acc_std=("acc", "std"),
                f1_mean=("f1_macro", "mean"), f1_std=("f1_macro", "std"),
                time_mean_s=("time_s", "mean")).reset_index()
    return out


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired_tests(df, metric="acc"):
    comps = [("finetune", "scratch"), ("linear_probe", "scratch"), ("finetune", "linear_probe")]
    rows = []
    for s in SETS:
        for frac in sorted(df.frac.unique()):
            sub = df[(df.set == s) & (df.frac == frac)].pivot(index="seed", columns="strategy", values=metric)
            for a, b in comps:
                if a not in sub or b not in sub:
                    continue
                d = (sub[a] - sub[b]).dropna()
                n = len(d)
                if n < 3:
                    continue
                sd = d.std(ddof=1)
                t, p = stats.ttest_rel(sub.loc[d.index, a], sub.loc[d.index, b])
                half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
                rows.append(dict(set=s, frac=frac, a=a, b=b, n_seeds=n, mean_diff=d.mean(),
                                 ci95_lo=d.mean() - half, ci95_hi=d.mean() + half, t=t, p=p,
                                 cohen_dz=(d.mean() / sd) if sd > 0 else np.nan))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = out.groupby("set")["p"].transform(lambda x: holm(x.fillna(1.0)))
    return out


def plot(summary, metric, ylabel, out_base):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), facecolor=SURFACE, constrained_layout=True)
    for ax, (s, title) in zip(axes, SETS.items()):
        ax.set_facecolor(SURFACE)
        for strat, st in STYLE.items():
            d = summary[(summary.set == s) & (summary.strategy == strat)].sort_values("frac")
            if d.empty:
                continue
            x, m, sd = d.frac.values * 100, d[f"{metric}_mean"].values, d[f"{metric}_std"].fillna(0).values
            ax.plot(x, m, color=st["color"], ls=st["ls"], lw=2, marker=st["marker"], ms=7,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=st["label"])
            ax.fill_between(x, m - sd, m + sd, color=st["color"], alpha=0.15, lw=0)
        ax.set_xscale("log")
        fr = sorted(summary.frac.unique())
        ax.set_xticks([f * 100 for f in fr])
        ax.set_xticklabels([f"{f * 100:g}%" for f in fr])
        ax.minorticks_off()
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("Fração dos dados de treino")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel(ylabel)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False, labelcolor=INK2)
    fig.savefig(f"{out_base}.png", dpi=300, facecolor=SURFACE)
    fig.savefig(f"{out_base}.pdf", facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--lr", nargs="*", default=[], help="estratégia=lr a usar (ex.: scratch=0.001)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    df = select_runs(load(a.runs), a.lr)
    summ = summarize(df)
    summ.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    st = pd.concat([paired_tests(df, "acc").assign(metric="acc"),
                    paired_tests(df, "f1_macro").assign(metric="f1_macro")], ignore_index=True)
    st.to_csv(out / "stats.csv", index=False, float_format="%.5g")
    plot(summ, "acc", "Acurácia (média ± dp das sementes)", str(out / "fig_acc"))
    plot(summ, "f1", "F1 macro (média ± dp das sementes)", str(out / "fig_f1"))
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nsalvos: summary.csv, stats.csv, fig_acc.*, fig_f1.* em {out}/")


if __name__ == "__main__":
    main()
