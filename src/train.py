"""Treino e avaliação de uma configuração (estratégia, fração de dados, semente).

Estratégias (mesma arquitetura, mesmo pré-processamento, mesmo orçamento de passos):
  scratch       pesos aleatórios, treina tudo
  linear_probe  pesos ImageNet, backbone congelado, treina só a camada final
  finetune      pesos ImageNet, treina tudo

Treino: subconjunto estratificado (fração) do treino do PlantVillage (classes core).
Seleção de modelo: melhor acurácia na validação do PlantVillage.
Avaliação: teste PlantVillage (in-domain), PlantDoc e PlantWild (fora do domínio).
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import f1_score

N_CLASSES = 27
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Data:
    """Carrega os .npz uma vez e mantém os tensores no dispositivo (uint8, NHWC)."""

    def __init__(self, root, device):
        root = Path(root)
        sp = np.load(root / "splits.npz")
        pv = np.load(root / "plantvillage.npz")
        core = pv["uid"] < N_CLASSES
        imgs, uid, split = pv["images"][core], pv["uid"][core].astype(np.int64), sp["pv_split"][core]
        self.device = device
        self.sets = {}
        for k, name in enumerate(["train", "val", "test"]):
            m = split == k
            self.sets[f"pv_{name}"] = (imgs[m], uid[m])
        for name, short in (("plantdoc", "pd"), ("plantwild", "pw")):
            ds = np.load(root / f"{name}.npz")
            m = sp[f"{name}_keep"]
            self.sets[short] = (ds["images"][m], ds["uid"][m].astype(np.int64))
        self.t = {k: (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)) for k, (x, y) in self.sets.items()}
        self.size_stored = imgs.shape[1]

    def sizes(self):
        return {k: int(len(v[1])) for k, v in self.sets.items()}


def prep(x_uint8, img, train, gen=None):
    """uint8 NHWC -> float NCHW normalizado. Treino: crop/escala/flip aleatórios (GPU)."""
    x = x_uint8.permute(0, 3, 1, 2).float().div_(255)
    n, _, h, _ = x.shape
    if train:
        s = torch.empty(n, device=x.device).uniform_(0.65, 1.0, generator=gen)  # fração do lado
        tx = (torch.rand(n, device=x.device, generator=gen) * 2 - 1) * (1 - s)
        ty = (torch.rand(n, device=x.device, generator=gen) * 2 - 1) * (1 - s)
        flip = (torch.rand(n, device=x.device, generator=gen) < 0.5).float() * 2 - 1
        theta = torch.zeros(n, 2, 3, device=x.device)
        theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = s * flip, tx, s, ty
        grid = F.affine_grid(theta, (n, 3, img, img), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    else:  # recorte central na proporção img/h
        c = int(round(h * 0.89)) if img < h else h  # ~128/144
        o = (h - c) // 2
        x = F.interpolate(x[:, :, o:o + c, o:o + c], size=(img, img), mode="bilinear", align_corners=False, antialias=True)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def build_model(arch, strategy):
    pretrained = strategy in ("linear_probe", "finetune")
    weights = "IMAGENET1K_V1" if pretrained else None
    m = getattr(torchvision.models, arch)(weights=weights)
    if hasattr(m, "fc"):
        m.fc = nn.Linear(m.fc.in_features, N_CLASSES)
        head = m.fc
    else:
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, N_CLASSES)
        head = m.classifier[-1]
    if strategy == "linear_probe":
        for p in m.parameters():
            p.requires_grad = False
        for p in head.parameters():
            p.requires_grad = True
    return m, head


def set_train_mode(model, head, strategy):
    model.train()
    if strategy == "linear_probe":  # backbone congelado também no BatchNorm (estatísticas fixas)
        for mod in model.modules():
            if mod is not head:
                mod.eval()


@torch.no_grad()
def predict(model, x_u8, img, bs=256):
    model.eval()
    out = []
    for i in range(0, len(x_u8), bs):
        with torch.autocast(device_type=x_u8.device.type, enabled=x_u8.device.type == "cuda"):
            out.append(model(prep(x_u8[i:i + bs], img, False)).argmax(1))
    return torch.cat(out)


def metrics(y_true, y_pred):
    yt, yp = y_true.cpu().numpy(), y_pred.cpu().numpy()
    labels = sorted(set(yt.tolist()))
    return {
        "acc": float((yt == yp).mean()),
        "f1_macro": float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)),
        "n": int(len(yt)),
    }


def subsample(y, frac, seed):
    """Fração estratificada do treino (>=1 imagem por classe)."""
    rng = np.random.default_rng(seed)
    y = y.cpu().numpy()
    idx = []
    for c in range(N_CLASSES):
        ci = np.where(y == c)[0]
        k = max(1, int(round(len(ci) * frac)))
        idx.append(rng.choice(ci, size=min(k, len(ci)), replace=False))
    return np.sort(np.concatenate(idx))


def run(cfg, data, out_dir, show_test=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{cfg['arch']}_{cfg['strategy']}_f{cfg['frac']}_s{cfg['seed']}_lr{cfg['lr']:g}"
    if (out_dir / f"{name}.json").exists():
        print(f"[pula] {name} já existe")
        return
    dev = data.device
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"])

    xtr, ytr = data.t["pv_train"]
    sel = torch.from_numpy(subsample(ytr, cfg["frac"], cfg["seed"])).to(dev)
    xtr, ytr = xtr[sel], ytr[sel]
    n = len(ytr)
    bs = min(cfg["batch"], n)
    spe = max(1, n // bs)
    total = max(cfg["epochs"] * spe, cfg["min_steps"])
    eval_every = max(50, total // 20)

    model, head = build_model(cfg["arch"], cfg["strategy"])
    model.to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=total, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    best, best_state, curve, t0 = -1.0, None, [], time.time()
    perm, pos = torch.randperm(n, device=dev, generator=gen), 0
    for step in range(1, total + 1):
        set_train_mode(model, head, cfg["strategy"])
        if pos + bs > n:
            perm, pos = torch.randperm(n, device=dev, generator=gen), 0
        b = perm[pos:pos + bs]
        pos += bs
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            loss = F.cross_entropy(model(prep(xtr[b], cfg["img"], True, gen)), ytr[b], label_smoothing=0.0)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % eval_every == 0 or step == total:
            va = float((predict(model, *data.t["pv_val"][:1], cfg["img"]) == data.t["pv_val"][1]).float().mean())
            curve.append({"step": step, "loss": float(loss.detach()), "val_acc": va})
            if va > best:
                best, best_state = va, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    res, preds = {}, {}
    for key in ("pv_test", "pd", "pw"):
        x, y = data.t[key]
        p = predict(model, x, cfg["img"])
        res[key] = metrics(y, p)
        preds[f"{key}_true"], preds[f"{key}_pred"] = y.cpu().numpy(), p.cpu().numpy()
    out = {"name": name, "cfg": cfg, "n_train": int(n), "total_steps": int(total), "best_val_acc": best,
           "train_time_s": train_time, "results": res, "curve": curve, "sizes": data.sizes()}
    np.savez_compressed(out_dir / f"{name}_preds.npz", **preds)
    with open(out_dir / f"{name}.json", "w") as f:
        json.dump(out, f, indent=1)
    test_txt = " ".join(f"{k}={v['acc']:.3f}" for k, v in res.items()) if show_test else "(teste oculto no ajuste)"
    print(f"{name}: n={n} steps={total} val={best:.3f} {test_txt} ({train_time:.0f}s)")


def default_cfg(**kw):
    cfg = dict(arch="resnet18", strategy="finetune", frac=1.0, seed=0, lr=1e-3, wd=1e-2,
               epochs=15, min_steps=1500, batch=128, img=128)
    cfg.update(kw)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    for k, v in default_cfg().items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results/runs")
    a = vars(ap.parse_args())
    data_dir, out_dir = a.pop("data"), a.pop("out")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run(a, Data(data_dir, dev), out_dir)


if __name__ == "__main__":
    main()
