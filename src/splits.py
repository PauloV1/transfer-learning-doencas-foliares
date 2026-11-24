"""Deduplicação por pHash e splits sem vazamento.

1. PlantVillage (classes core): agrupa quase-duplicatas (distância de Hamming <= T entre
   pHashes, dentro da mesma classe) e faz split estratificado POR GRUPO em
   treino/validação/teste (70/15/15). Mitiga, mas não elimina, o vazamento por mesma folha
   fotografada em ângulos diferentes (o PlantVillage não traz ID de folha).
2. PlantDoc e PlantWild (classes core): descarta (a) quase-duplicatas de qualquer imagem do
   PlantVillage da mesma classe e (b) duplicatas internas (mantém a primeira de cada grupo).

Saída: data/processed/splits.npz e results/dedup_report.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

N_CORE = 27
_LUT = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)


def hamming(a, b):
    """Distâncias de Hamming entre vetores uint64 a (n,) e b (m,) -> (n, m)."""
    x = a[:, None] ^ b[None, :]
    return sum(_LUT[(x >> np.uint64(16 * k)) & np.uint64(0xFFFF)] for k in range(4)).astype(np.int16)


def components(n, pairs):
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    return np.array([find(i) for i in range(n)])


def group_labels(phash, uid, thr):
    """Rótulo de grupo por quase-duplicata, comparando só dentro da mesma classe."""
    groups = np.arange(len(phash))
    for u in np.unique(uid):
        idx = np.where(uid == u)[0]
        pairs = []
        for s in range(0, len(idx), 1000):  # em blocos para limitar memória
            blk = idx[s:s + 1000]
            d = hamming(phash[blk], phash[idx])
            bi, bj = np.where(d <= thr)
            pairs += [(blk[i], idx[j]) for i, j in zip(bi, bj) if blk[i] < idx[j]]
        if pairs:
            lab = components(len(phash), pairs)
            for i in idx:
                groups[i] = lab[i]
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--thr", type=int, default=6, help="limiar de Hamming (de 64 bits) p/ quase-duplicata")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = Path(a.data)

    pv = np.load(d / "plantvillage.npz")
    core = pv["uid"] < N_CORE
    pv_h, pv_u = pv["phash"][core], pv["uid"][core]
    rep = {"hamming_threshold": a.thr, "seed": a.seed}

    # --- PlantVillage: grupos + split estratificado por grupo -------------------------
    g = group_labels(pv_h, pv_u, a.thr)
    _, g = np.unique(g, return_inverse=True)
    rep["pv_images_core"] = int(core.sum())
    rep["pv_groups"] = int(g.max() + 1)
    folds = 20  # 14 treino (70%), 3 val (15%), 3 teste (15%)
    fold_id = np.zeros(len(g), dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=a.seed)
    for k, (_, te) in enumerate(sgkf.split(np.zeros(len(g)), pv_u, g)):
        fold_id[te] = k
    split_core = np.where(fold_id < 14, 0, np.where(fold_id < 17, 1, 2))  # 0 treino, 1 val, 2 teste
    pv_split = np.full(len(core), -1, dtype=np.int8)
    pv_split[core] = split_core
    rep["pv_split_counts"] = {n: int((split_core == i).sum()) for i, n in enumerate(["train", "val", "test"])}
    # checagem: nenhum grupo atravessa splits
    assert all(len(set(split_core[g == k])) == 1 for k in np.unique(g)), "grupo atravessa splits"

    # --- OOD: PlantDoc e PlantWild ------------------------------------------------------
    out = {"pv_split": pv_split}
    for name in ("plantdoc", "plantwild"):
        ds = np.load(d / f"{name}.npz")
        c = ds["uid"] < N_CORE
        h, u = ds["phash"], ds["uid"]
        keep = c.copy()
        rep[name] = {"core_images": int(c.sum())}
        # (a) quase-duplicata de imagem do PlantVillage da mesma classe
        leak = np.zeros(len(h), dtype=bool)
        for k in np.unique(u[c]):
            oi = np.where(c & (u == k))[0]
            pi = np.where(pv_u == k)[0]
            if len(pi):
                leak[oi] = (hamming(h[oi], pv_h[pi]) <= a.thr).any(axis=1)
        keep &= ~leak
        rep[name]["removed_dup_of_plantvillage"] = int(leak.sum())
        # (b) duplicatas internas: mantém a primeira de cada grupo
        idx = np.where(keep)[0]
        gi = group_labels(h[idx], u[idx], a.thr)
        _, first = np.unique(gi, return_index=True)
        k2 = np.zeros(len(h), dtype=bool)
        k2[idx[first]] = True
        rep[name]["removed_internal_dups"] = int(keep.sum() - k2.sum())
        keep = k2
        rep[name]["final_images"] = int(keep.sum())
        rep[name]["per_class"] = {int(k): int((keep & (u == k)).sum()) for k in range(N_CORE)}
        out[f"{name}_keep"] = keep

    np.savez(d / "splits.npz", **out)
    Path("results").mkdir(exist_ok=True)
    with open("results/dedup_report.json", "w") as f:
        json.dump(rep, f, indent=2)
    brief = {k: ({kk: vv for kk, vv in v.items() if kk != "per_class"} if isinstance(v, dict) else v)
             for k, v in rep.items()}
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()
