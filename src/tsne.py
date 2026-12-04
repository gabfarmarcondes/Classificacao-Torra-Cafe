"""Etapa 8a - t-SNE: como as imagens se organizam em cada espaço de features.

Entrada : outputs/features/ (cor_original.npy e deep_<backbone>_<versão>.npy)
          outputs/audit/unique.csv
Saídas  : outputs/tsne/
            coords/<features>.npy   coordenadas 2D de cada imagem (cache)
            resumo.csv              pureza da vizinhança de cada espaço
            tsne.png                cor do grão e DINOv2-S nas versões original, sem fundo e só fundo
            tsne_completo.png       3 backbones x 3 versões

O t-SNE não usa os rótulos: cada imagem vira um ponto num plano, e imagens que o
extrator acha parecidas ficam perto. As cores (nível de torra) só são pintadas
depois. Antes do t-SNE, cada espaço é padronizado e, se tiver mais de 50
dimensões, reduzido por PCA a 50 (prática comum: tira ruído e estabiliza).

O t-SNE preserva vizinhanças, não distâncias: o tamanho dos grupos e a distância
entre eles no plano não têm significado. Por isso, cada painel vem com um número
calculado no espaço ORIGINAL (antes do t-SNE):
  pureza 10-NN   fração dos 10 vizinhos mais próximos de cada imagem que são da
                 mesma classe (média sobre as imagens). Imagens do mesmo grupo da
                 auditoria (cópias, quase-duplicatas, mesmo grão) não contam como
                 vizinhas, para o número não ser inflado por fotos repetidas.
                 Acaso: ~25%.

Uso (na raiz do projeto): python -m src.tsne
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from .common import CLASSES, DEFAULT_OUT, load_unique

BACKBONES = {"resnet50": "ResNet50", "convnext_tiny": "ConvNeXt-T", "dinov2_small": "DINOv2-S"}
VERSIONS = {"original": "original", "sem_fundo": "sem fundo", "so_fundo": "só fundo"}
MAIN = ["cor", "dinov2_small/original", "dinov2_small/sem_fundo", "dinov2_small/so_fundo"]

# rampa ordinal de um só tom (mais claro = menos torrado) + marcadores distintos
CLASS_STYLE = {"Green": ("#84b9f3", "o"), "Light": ("#338ced", "s"),
               "Medium": ("#1b64be", "^"), "Dark": ("#0e3d7e", "D")}
INK, INK2, AXIS = "#191919", "#666666", "#c2c2c2"


# ------------------------------------------------------------ cálculo
def feature_paths(fdir: Path) -> dict[str, Path]:
    paths = {"cor": fdir / "cor_original.npy"}
    for v in VERSIONS:
        for b in BACKBONES:
            paths[f"{b}/{v}"] = fdir / f"deep_{b}_{v}.npy"
    return {k: p for k, p in paths.items() if p.exists()}


def label(key: str) -> str:
    if key == "cor":
        return "Cor do grão (16)"
    b, v = key.split("/")
    return f"{BACKBONES[b]} · {VERSIONS[v]}"


def prepare(X: np.ndarray, seed: int = 0) -> np.ndarray:
    """Padroniza e, se houver mais de 50 dimensões, reduz por PCA a 50."""
    Z = StandardScaler().fit_transform(X)
    if Z.shape[1] > 50:
        Z = PCA(n_components=min(50, Z.shape[0] - 1), random_state=seed).fit_transform(Z)
    return Z


def purity(Z: np.ndarray, y: np.ndarray, groups: np.ndarray, k: int = 10) -> float:
    """Fração média dos k vizinhos (fora do próprio grupo) que são da mesma classe."""
    D = cdist(Z, Z)
    D[groups[:, None] == groups[None, :]] = np.inf      # inclui a própria imagem
    nn = np.argsort(D, axis=1)[:, :k]
    return float((y[nn] == y[:, None]).mean())


def embed(Z: np.ndarray, seed: int = 0) -> np.ndarray:
    perplexity = min(30.0, (len(Z) - 1) / 3)
    return TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto",
                random_state=seed).fit_transform(Z)


# ------------------------------------------------------------ figuras
def pct(v: float) -> str:
    return f"{100 * v:.1f}%".replace(".", ",")


def draw(ax, xy, y, title, pur):
    for ci, c in enumerate(CLASSES):
        color, marker = CLASS_STYLE[c]
        m = y == ci
        ax.scatter(xy[m, 0], xy[m, 1], s=9, c=color, marker=marker, linewidths=0, alpha=0.9, label=c)
    ax.set_title(f"{title}\npureza 10-NN: {pct(pur)}", color=INK, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(AXIS)


def figure(panels, coords, pur, y, path, ncols, suptitle):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "text.color": INK})
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.75 * nrows + 0.5), squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for ax, key in zip(axes.ravel(), panels):
        if key in coords:                      # posição fixa: espaço ausente vira painel vazio
            ax.set_visible(True)
            draw(ax, coords[key], y, label(key), pur[key])
    first = next(ax for ax in axes.ravel() if ax.get_visible())
    h, lab = first.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(CLASSES), frameon=False, markerscale=2.2,
               title="Nível de torra", title_fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(suptitle, color=INK, fontsize=10, y=0.985)
    fig.tight_layout(rect=(0, 0.1 if nrows == 1 else 0.05, 1, 0.95 if nrows == 1 else 0.97))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=DEFAULT_OUT, type=Path)
    ap.add_argument("--k", type=int, default=10, help="vizinhos da pureza")
    ap.add_argument("--overwrite", action="store_true", help="recalcula as coordenadas")
    args = ap.parse_args()

    tdir = args.out / "tsne"
    (tdir / "coords").mkdir(parents=True, exist_ok=True)
    uniq = load_unique(args.out)
    y, groups = uniq.y.to_numpy(), uniq.group.to_numpy()
    paths = feature_paths(args.out / "features")
    print(f"[t-SNE] {len(uniq)} imagens, {len(paths)} espaços de features")

    coords, pur, rows = {}, {}, []
    for key, p in paths.items():
        X = np.load(p).astype(np.float64)
        if len(X) != len(uniq):
            raise SystemExit(f"{p.name} tem {len(X)} linhas e unique.csv tem {len(uniq)}: rode as etapas 2 e 3 de novo")
        Z = prepare(X)
        pur[key] = purity(Z, y, groups, args.k)
        cpath = tdir / "coords" / f"{key.replace('/', '__')}.npy"
        if cpath.exists() and not args.overwrite:
            coords[key] = np.load(cpath)
        else:
            coords[key] = embed(Z)
            np.save(cpath, coords[key])
        extr, vers = (key, "original") if key == "cor" else key.split("/")
        rows.append({"features": key, "extrator": extr, "versao": vers, "dim": X.shape[1],
                     f"pureza_{args.k}nn": pur[key]})
        print(f"[t-SNE] {label(key):26s} pureza {args.k}-NN {pct(pur[key])}")

    pd.DataFrame(rows).to_csv(tdir / "resumo.csv", index=False)
    main_panels = [k for k in MAIN if k in coords]
    if main_panels:
        figure(main_panels, coords, pur, y, tdir / "tsne.png", ncols=len(main_panels),
               suptitle="t-SNE das features (cada ponto é uma imagem; os rótulos não são usados no t-SNE)")
    full = [f"{b}/{v}" for v in VERSIONS for b in BACKBONES]
    if any(k in coords for k in full):
        figure(full, coords, pur, y, tdir / "tsne_completo.png", ncols=len(BACKBONES),
               suptitle="t-SNE das features dos backbones nas 3 versões da imagem")
    print(f"[t-SNE] figuras e resumo em {tdir}")


if __name__ == "__main__":
    main()
