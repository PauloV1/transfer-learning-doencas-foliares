"""Varredura experimental. Retomável: execuções já salvas são puladas.

  # 1) ajuste de taxa de aprendizado (mesma grade e orçamento p/ todas as estratégias)
  python -m src.sweep --tune
  # 2) experimento principal
  python -m src.sweep --lr scratch=1e-3 finetune=3e-4 linear_probe=1e-3
"""
import argparse
import json
from pathlib import Path

import torch

from .train import Data, default_cfg, run

# Grade estendida (v2): na v1 (até 3e-3) o melhor lr das 3 estratégias ficou na borda superior.
TUNE_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
TUNE_FRAC, TUNE_SEED = 0.1, 100  # semente de ajuste disjunta das sementes do experimento
STRATEGIES = ["scratch", "linear_probe", "finetune"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--tune_out", default="results/tune", help="pasta dos resultados do ajuste de lr")
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.01, 0.05, 0.1, 0.25, 1.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES)
    ap.add_argument("--lr", nargs="*", default=[], help="strategy=lr (ex.: scratch=1e-3)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--min_steps", type=int, default=1500)
    ap.add_argument("--img", type=int, default=128)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Data(a.data, dev)
    print("tamanhos:", data.sizes(), "| dispositivo:", dev)
    base = dict(arch=a.arch, epochs=a.epochs, min_steps=a.min_steps, img=a.img)

    if a.tune:
        out = Path(a.tune_out)
        for s in a.strategies:
            for lr in TUNE_GRID:
                run(default_cfg(strategy=s, frac=TUNE_FRAC, seed=TUNE_SEED, lr=lr, **base), data, out, show_test=False)
        print("\nAcurácia de VALIDAÇÃO por lr (escolher o melhor de cada estratégia):")
        for s in a.strategies:
            runs = [json.load(open(p)) for p in sorted(out.glob(f"{a.arch}_{s}_f{TUNE_FRAC}_s{TUNE_SEED}_lr*.json"))]
            for r in runs:
                print(f"  {s:13s} lr={r['cfg']['lr']:<8g} val_acc={r['best_val_acc']:.4f}")
            if runs:
                best = max(runs, key=lambda r: r["best_val_acc"])
                print(f"  -> {s}: lr={best['cfg']['lr']:g}")
        return

    lrs = dict(kv.split("=") for kv in a.lr)
    for frac in a.fracs:
        for seed in a.seeds:
            for s in a.strategies:
                lr = float(lrs.get(s, 1e-3 if s != "finetune" else 3e-4))
                run(default_cfg(strategy=s, frac=frac, seed=seed, lr=lr, **base), data, a.out)


if __name__ == "__main__":
    main()
