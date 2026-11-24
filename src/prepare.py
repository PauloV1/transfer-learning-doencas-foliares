"""Pré-processa um dataset (PlantVillage, PlantDoc ou PlantWild v1) para um .npz.

Para cada imagem das classes presentes em configs/class_mapping.csv:
  - corrige orientação EXIF, converte para RGB;
  - redimensiona o lado menor para `--size` e recorta o centro (size x size);
  - calcula o pHash (64 bits) a partir da imagem ORIGINAL (para dedup).

Saída: <out>/<dataset>.npz com images (N,S,S,3 uint8), uid (N,), phash (N, uint64),
split (N,) ('' ou 'train'/'test' no PlantDoc) e relpath (N,).

Uso:
  python -m src.prepare --dataset plantvillage --root data/raw/plantvillage/color
  python -m src.prepare --dataset plantdoc     --root data/raw/PlantDoc-Dataset
  python -m src.prepare --dataset plantwild    --root data/raw/plantwild/images
"""
import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import imagehash
from PIL import Image, ImageOps

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAPPING = Path(__file__).resolve().parent.parent / "configs" / "class_mapping.csv"


def load_mapping(dataset):
    """folder_name(lower) -> uid, para o dataset indicado."""
    col = {"plantvillage": "plantvillage", "plantdoc": "plantdoc", "plantwild": "plantwild"}[dataset]
    m = {}
    with open(MAPPING, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row[col]:
                m[row[col].strip().lower()] = int(row["uid"])
    return m


def list_items(dataset, root, mapping):
    """Retorna lista de (path, uid, split) e avisa sobre pastas não mapeadas."""
    root = Path(root)
    if not root.is_dir():
        sys.exit(f"Raiz não encontrada: {root}")
    items, seen = [], set()
    # PlantDoc tem train/ e test/ com as pastas de classe dentro
    groups = [(root / s, s) for s in ("train", "test")] if dataset == "plantdoc" else [(root, "")]
    for base, split in groups:
        if not base.is_dir():
            sys.exit(f"Pasta esperada não encontrada: {base}")
        for cdir in sorted(p for p in base.iterdir() if p.is_dir()):
            key = cdir.name.strip().lower()
            if key not in mapping:
                print(f"  [ignorada] pasta sem mapeamento: {cdir.name}")
                continue
            seen.add(key)
            for p in sorted(cdir.rglob("*")):
                if p.suffix.lower() in EXTS:
                    items.append((p, mapping[key], split))
    missing = set(mapping) - seen
    for k in sorted(missing):
        print(f"  [aviso] classe mapeada sem pasta em {dataset}: {k}")
    return items


def process(args):
    path, size = args
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            ph = int(str(imagehash.phash(im)), 16)
            im = ImageOps.fit(im, (size, size), method=Image.BILINEAR, centering=(0.5, 0.5))
            return np.asarray(im, dtype=np.uint8), ph
    except Exception as e:  # imagem corrompida
        print(f"  [erro] {path}: {e}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["plantvillage", "plantdoc", "plantwild"])
    ap.add_argument("--root", required=True, help="pasta com as subpastas de classe")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--size", type=int, default=144)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    mapping = load_mapping(a.dataset)
    items = list_items(a.dataset, a.root, mapping)
    print(f"{a.dataset}: {len(items)} imagens em {len(set(u for _, u, _ in items))} classes mapeadas")

    with Pool(a.workers) as pool:
        res = pool.map(process, [(p, a.size) for p, _, _ in items], chunksize=64)

    keep = [i for i, r in enumerate(res) if r is not None]
    if len(keep) < len(items):
        print(f"  {len(items) - len(keep)} imagens descartadas por erro de leitura")
    root = Path(a.root)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / f"{a.dataset}.npz",
        images=np.stack([res[i][0] for i in keep]),
        phash=np.array([res[i][1] for i in keep], dtype=np.uint64),
        uid=np.array([items[i][1] for i in keep], dtype=np.int16),
        split=np.array([items[i][2] for i in keep]),
        relpath=np.array([str(items[i][0].relative_to(root)) for i in keep]),
    )
    print(f"salvo em {out / (a.dataset + '.npz')}")


if __name__ == "__main__":
    main()
