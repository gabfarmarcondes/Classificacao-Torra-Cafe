"""Figuras do artigo, no tamanho da página do modelo do evento (ACM sigconf, duas colunas).

Entrada : outputs/ (audit/unique.csv, preprocess/masks.npz, robustness/resumo.csv,
          tsne/coords/ e tsne/resumo.csv) e as imagens em train/ e test/
Saídas  : artigo/figuras/
            versoes.pdf    uma imagem de cada classe nas 3 versões (largura de uma coluna)
            robustez.pdf   F1-macro com a iluminação alterada só no teste (largura da página)
            tsne.pdf       t-SNE da cor do grão e do DINOv2-S nas 3 versões (largura da página)

Diferenças para as figuras das etapas: sem título dentro da imagem (a legenda do LaTeX
faz esse papel), fontes de 7-8 pt já no tamanho impresso e PDF vetorial com as fontes
embutidas como TrueType (alguns sistemas de submissão recusam fontes Type 3).

Uso (na raiz do projeto): python -m src.figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .common import CLASSES, DEFAULT_OUT, ROOT, load_unique  # noqa: E402
from .image_versions import erase_radius, load_version  # noqa: E402
from .robustness import LEVELS, NEUTRAL, SERIES, curve, fmt  # noqa: E402
from .tsne import CLASS_STYLE  # noqa: E402

COL, PAGE = 3.335, 7.0                      # largura de uma coluna e da página, em polegadas
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
VERSIONS = {"original": "Original", "sem_fundo": "Sem fundo", "so_fundo": "Só fundo"}
TSNE_PANELS = {"cor": "Cor do grão (16 atributos)", "dinov2_small__original": "DINOv2-S, original",
               "dinov2_small__sem_fundo": "DINOv2-S, sem fundo", "dinov2_small__so_fundo": "DINOv2-S, só fundo"}
TITLES = {"exposicao": "Exposição (fator)", "temperatura": "Temperatura de cor ($t$)", "gama": "Gama"}


def style():
    plt.rcParams.update({
        "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5, "legend.fontsize": 7, "text.color": INK, "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300})


def pct(v: float) -> str:
    return f"{100 * v:.1f}%".replace(".", ",")


# ------------------------------------------------------------ figura das versões
def fig_versoes(uniq, masks, data, out, path):
    examples = [int(uniq.index[uniq.label == c][0]) for c in CLASSES]   # a 1ª imagem única de cada classe
    radius = erase_radius(masks)
    fig, axes = plt.subplots(len(VERSIONS), len(CLASSES), figsize=(COL, 2.55))
    for r, (v, vname) in enumerate(VERSIONS.items()):
        for c, i in enumerate(examples):
            ax = axes[r, c]
            ax.imshow(load_version(v, uniq.path[i], masks[i], data, out, radius), interpolation="none")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(AXIS)
                sp.set_linewidth(0.5)
            if r == 0:
                ax.set_title(CLASSES[c], pad=2)
            if c == 0:
                ax.set_ylabel(vname, color=INK, fontsize=7.5)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.935, bottom=0.005, wspace=0.04, hspace=0.04)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------ figura da robustez
def fig_robustez(res, path):
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.05), sharey=True)
    for ax, tipo in zip(axes, LEVELS):
        for model, (label, color, marker) in SERIES.items():
            x, yv = curve(res, "base", model, tipo)
            ax.plot(x, yv, color=color, lw=1.3, marker=marker, ms=3.8, label=label,
                    markeredgecolor="white", markeredgewidth=0.5)
        ticks = sorted(LEVELS[tipo] + [NEUTRAL[tipo]])
        ax.set_xticks(ticks)
        ax.set_xticklabels([fmt(t, tipo) for t in ticks])
        ax.axvline(NEUTRAL[tipo], color=AXIS, lw=0.7, ls=":", zorder=0)
        ax.set_title(TITLES[tipo], pad=3)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("F1-macro (%)")
    axes[0].set_ylim(30, 101)
    axes[0].set_yticks(range(30, 101, 10))
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(SERIES), frameon=False, bbox_to_anchor=(0.5, -0.01),
               handlelength=2.2, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.2)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------ figura do t-SNE
def fig_tsne(tdir, y, path):
    pur = pd.read_csv(tdir / "resumo.csv").set_index("features").pureza_10nn
    fig, axes = plt.subplots(1, len(TSNE_PANELS), figsize=(PAGE, 2.05))
    for ax, (key, title) in zip(axes, TSNE_PANELS.items()):
        xy = np.load(tdir / "coords" / f"{key}.npy")
        for ci, c in enumerate(CLASSES):
            color, marker = CLASS_STYLE[c]
            m = y == ci
            ax.scatter(xy[m, 0], xy[m, 1], s=2.2, c=color, marker=marker, linewidths=0, alpha=0.9,
                       label=c, rasterized=False)
        ax.set_title(f"{title}\npureza 10-NN: {pct(pur[key.replace('__', '/')])}", pad=3, linespacing=1.3)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.margins(0.05)                      # eixos do t-SNE não têm unidade: cada painel usa toda a área
        for sp in ax.spines.values():
            sp.set_color(AXIS)
            sp.set_linewidth(0.5)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(CLASSES), frameon=False, markerscale=2.6,
               title="Nível de torra", title_fontsize=7, bbox_to_anchor=(0.5, -0.03),
               handletextpad=0.3, columnspacing=1.8)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=0.8)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=ROOT, type=Path, help="pasta com train/ e test/")
    ap.add_argument("--out", default=DEFAULT_OUT, type=Path)
    ap.add_argument("--dest", default=ROOT / "artigo" / "figuras", type=Path, help="onde salvar as figuras")
    args = ap.parse_args()

    args.dest.mkdir(parents=True, exist_ok=True)
    style()
    uniq = load_unique(args.out)
    masks = np.load(args.out / "preprocess" / "masks.npz")["masks"]
    fig_versoes(uniq, masks, args.data, args.out, args.dest / "versoes.pdf")
    fig_robustez(pd.read_csv(args.out / "robustness" / "resumo.csv"), args.dest / "robustez.pdf")
    fig_tsne(args.out / "tsne", uniq.y.to_numpy(), args.dest / "tsne.pdf")
    print(f"[figuras] versoes.pdf, robustez.pdf e tsne.pdf em {args.dest}")


if __name__ == "__main__":
    main()
