"""Etapa 6 - Robustez à iluminação (e aumento de dados).

Pergunta: o modelo continua funcionando se a foto vier com outra exposição, outra
temperatura de cor ou outro contraste (outra câmera, outra luz)?

Protocolo: treina com imagens LIMPAS e testa com as imagens de teste PERTURBADAS,
nos 15 splits do protocolo principal, com regressão logística e a versão sem fundo
(o grão sobre branco, como no modelo final). A mesma máscara do grão é usada em
todas as perturbações (supõe-se que a segmentação não é afetada).

Perturbações (aplicadas à foto inteira, antes de remover o fundo):
  exposicao     multiplica R, G e B pelo mesmo fator: 0,6 / 0,8 / 1,2 / 1,4
  temperatura   R x (1 + t) e B x (1 - t): -0,2 / -0,1 (mais fria) / +0,1 / +0,2 (mais quente)
  gama          255 x (x/255)^g: 0,6 / 0,8 (tons médios mais claros) / 1,25 / 1,6 (mais escuros)

Condições de treino:
  base          treina nas imagens limpas
  normalizacao  treino e teste passam pela normalização pelo fundo (etapa 1) depois da
                perturbação. Ela é, por construção, invariante a ganhos por canal
                (exposição e temperatura), exceto onde a imagem satura em 255; a gama
                não é um ganho, então testa a normalização fora do que ela corrige.
  aumento       treina nas imagens limpas + 2 cópias de cada imagem de treino com
                exposição, temperatura e gama sorteadas (aumento fotométrico). As
                cópias ficam no mesmo grupo da original na CV interna.

Modelos: LR em cada bloco (cor, resnet50, convnext_tiny, dinov2_small) e a votação
(média das probabilidades dos 4), como na etapa 5. C escolhido por CV interna no treino.

Saídas: outputs/robustness/
          features/<condição>__<perturbação>__<bloco>.npy   cache das features
          metricas_por_split.csv
          resumo.csv                     média ± desvio por condição, modelo e perturbação
          robustez_modelos.png           F1 x intensidade, um painel por perturbação (base)
          robustez_mitigacao.png         votação: base x normalização x aumento

Uso (na raiz do projeto): python -m src.robustness
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from .classify import inner_cv, metrics
from .common import DEFAULT_OUT, ROOT, load_json, load_rgb, load_unique
from .deep_features import Backbone, extract
from .fusion import lr_pipeline, tuned
from .handcrafted import color_features
from .image_versions import remove_background
from .preprocess import normalize_by_background

BACKBONES = ["resnet50", "convnext_tiny", "dinov2_small"]
BLOCKS = ["cor"] + BACKBONES
LEVELS = {"exposicao": [0.6, 0.8, 1.2, 1.4],
          "temperatura": [-0.2, -0.1, 0.1, 0.2],
          "gama": [0.6, 0.8, 1.25, 1.6]}
NEUTRAL = {"exposicao": 1.0, "temperatura": 0.0, "gama": 1.0}
N_AUG = 2


# ------------------------------------------------------------ perturbações
def perturb(rgb: np.ndarray, exposicao=1.0, temperatura=0.0, gama=1.0) -> np.ndarray:
    x = rgb.astype(np.float64)
    x = x * exposicao
    x[..., 0] *= 1 + temperatura
    x[..., 2] *= 1 - temperatura
    x = np.clip(x, 0, 255)
    x = 255.0 * (x / 255.0) ** gama
    return np.clip(x, 0, 255).round().astype(np.uint8)


def perturbation_sets() -> list[tuple[str, str, float, dict]]:
    """(nome, tipo, nível, parâmetros). 'limpa' é a imagem sem alteração."""
    sets = [("limpa", "limpa", 0.0, {})]
    for tipo, levels in LEVELS.items():
        for v in levels:
            sets.append((f"{tipo}_{v:+.2f}" if tipo == "temperatura" else f"{tipo}_{v:.2f}",
                         tipo, v, {tipo: v}))
    return sets


def augmentation_params(copy: int, i: int) -> dict:
    """Perturbação sorteada (reprodutível) da cópia `copy` da imagem `i`."""
    rng = np.random.default_rng(1000 * (copy + 1) + i)
    return {"exposicao": rng.uniform(0.6, 1.4),
            "temperatura": rng.uniform(-0.2, 0.2),
            "gama": float(np.exp(rng.uniform(np.log(0.6), np.log(1.6))))}


def make_image(rgb, mask, params: dict, normalize: bool):
    """Foto perturbada (e normalizada, se pedido). Devolve (foto, grão sobre branco)."""
    img = perturb(rgb, **params) if params else rgb
    if normalize:
        img = normalize_by_background(img, mask, 90.0, 12)[0]
    return img, remove_background(img, mask)


# ------------------------------------------------------------ features
def feature_jobs():
    """Todas as combinações (condição, nome) que precisam de features."""
    jobs = [("base", name) for name, *_ in perturbation_sets()]
    jobs += [("normalizacao", name) for name, *_ in perturbation_sets()]
    jobs += [("aumento", f"copia{k + 1}") for k in range(N_AUG)]
    return jobs


def params_for(cond: str, name: str, i: int) -> dict:
    if cond == "aumento":
        return augmentation_params(int(name.removeprefix("copia")) - 1, i)
    for n, _, _, p in perturbation_sets():
        if n == name:
            return p
    raise ValueError(name)


def compute_features(out: Path, data_dir: Path, uniq, masks, device: str, batch: int,
                     random_weights: bool = False):
    fdir = out / "robustness" / "features"
    fdir.mkdir(parents=True, exist_ok=True)
    path = lambda c, n, b: fdir / f"{c}__{n}__{b}.npy"  # noqa: E731
    jobs = feature_jobs()

    # reaproveita o que a etapa 3 já calculou (mesma conta: foto original, sem fundo)
    reuse = {("base", "limpa", "cor"): out / "features" / "cor_original.npy"}
    for b in BACKBONES:
        reuse[("base", "limpa", b)] = out / "features" / f"deep_{b}_sem_fundo.npy"
    for (c, n, b), src in reuse.items():
        if not path(c, n, b).exists() and src.exists() and not random_weights:
            np.save(path(c, n, b), np.load(src))

    originals = None
    todo_any = any(not path(c, n, b).exists() for c, n in jobs for b in BLOCKS)
    if todo_any:
        originals = [load_rgb(data_dir / p) for p in uniq.path]

    def images(c, n):
        for i, rgb in enumerate(originals):
            yield make_image(rgb, masks[i], params_for(c, n, i), normalize=(c == "normalizacao"))

    # cor (sem rede)
    for c, n in jobs:
        if not path(c, n, "cor").exists():
            X = np.stack([color_features(img, masks[i]) for i, (img, _) in enumerate(images(c, n))])
            np.save(path(c, n, "cor"), X.astype(np.float32))
    # backbones: carrega cada rede uma vez e extrai todas as combinações que faltam
    for b in BACKBONES:
        todo = [(c, n) for c, n in jobs if not path(c, n, b).exists()]
        if not todo:
            continue
        model = Backbone(b, pretrained=not random_weights).to(device)
        for c, n in todo:
            X = extract(model, (bean for _, bean in images(c, n)), len(uniq), batch, device)
            np.save(path(c, n, b), X)
            print(f"[robustez] features {b} / {c} / {n}")
        del model

    F = {}
    for c, n in jobs:
        for b in BLOCKS:
            F[(c, n, b)] = np.load(path(c, n, b)).astype(np.float64)
    return F


# ------------------------------------------------------------ avaliação
def run_split(F, y, tr, te, groups, seed):
    rows = []
    names = [n for n, *_ in perturbation_sets()]
    info = {n: (t, v) for n, t, v, _ in perturbation_sets()}
    for cond in ("base", "normalizacao", "aumento"):
        feat_cond = "normalizacao" if cond == "normalizacao" else "base"
        probas = {n: [] for n in names}
        for b in BLOCKS:
            if cond == "aumento":
                Xtr = np.vstack([F[("base", "limpa", b)][tr]]
                                + [F[("aumento", f"copia{k + 1}", b)][tr] for k in range(N_AUG)])
                ytr = np.tile(y[tr], N_AUG + 1)
                gtr = np.tile(groups[tr], N_AUG + 1)
            else:
                Xtr, ytr, gtr = F[(feat_cond, "limpa", b)][tr], y[tr], groups[tr]
            model = tuned(lr_pipeline(), Xtr, ytr, inner_cv(ytr, gtr, seed))
            for n in names:
                p = model.predict_proba(F[(feat_cond, n, b)][te])
                probas[n].append(p)
                pred = model.classes_[p.argmax(1)]
                rows.append({"condicao": cond, "modelo": b, "perturbacao": n,
                             "tipo": info[n][0], "nivel": info[n][1], **metrics(y[te], pred)})
        classes = np.unique(y[tr])
        for n in names:
            pred = classes[np.mean(probas[n], axis=0).argmax(1)]
            rows.append({"condicao": cond, "modelo": "votacao", "perturbacao": n,
                         "tipo": info[n][0], "nivel": info[n][1], **metrics(y[te], pred)})
    return rows


# ------------------------------------------------------------ figuras
SERIES = {"cor": ("Cor (16)", "#257de0", "o"), "resnet50": ("ResNet50", "#f47230", "s"),
          "convnext_tiny": ("ConvNeXt-T", "#00b894", "^"), "dinov2_small": ("DINOv2-S", "#f2a600", "D"),
          "votacao": ("Votação", "#ee7fac", "P")}
CONDS = {"base": ("Sem mitigação", "#257de0", "o"), "normalizacao": ("Normalização pelo fundo", "#f47230", "s"),
         "aumento": ("Aumento de dados", "#00b894", "^")}
TITLES = {"exposicao": "Exposição (fator)", "temperatura": "Temperatura de cor (t)", "gama": "Gama"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def fmt(v: float, tipo: str) -> str:
    s = f"{v:+.1f}" if tipo == "temperatura" and v != 0 else f"{v:g}"
    return s.replace(".", ",").replace("-", "\u2212")


def curve(res: pd.DataFrame, cond: str, model: str, tipo: str):
    clean = res[(res.condicao == cond) & (res.modelo == model) & (res.tipo == "limpa")]
    d = res[(res.condicao == cond) & (res.modelo == model) & (res.tipo == tipo)]
    xs = list(d.nivel) + [NEUTRAL[tipo]]
    ys = list(d.f1_macro_media) + [clean.f1_macro_media.iloc[0]]
    order = np.argsort(xs)
    return np.array(xs)[order], 100 * np.array(ys)[order]


def plot(res: pd.DataFrame, series: dict, key: str, fixed: str, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    lo = 100
    for ax, tipo in zip(axes, LEVELS):
        for s, (label, color, marker) in series.items():
            cond, model = (s, fixed) if key == "condicao" else (fixed, s)
            x, yv = curve(res, cond, model, tipo)
            lo = min(lo, yv.min())
            ax.plot(x, yv, color=color, lw=2, marker=marker, ms=6, label=label,
                    markeredgecolor="white", markeredgewidth=1)
        ticks = sorted(LEVELS[tipo] + [NEUTRAL[tipo]])
        ax.set_xticks(ticks)
        ax.set_xticklabels([fmt(t, tipo) for t in ticks])
        ax.axvline(NEUTRAL[tipo], color=AXIS, lw=1, ls=":", zorder=0)
        ax.set_title(TITLES[tipo], color=INK, fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("F1-macro (%)")
    axes[0].set_ylim(max(0, np.floor(lo / 5) * 5 - 5), 101)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(series), frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, color=INK, fontsize=11, y=0.98)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=ROOT, type=Path, help="pasta com train/ e test/")
    ap.add_argument("--out", default=DEFAULT_OUT, type=Path)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--overwrite", action="store_true", help="refaz a avaliação (as features ficam em cache)")
    ap.add_argument("--random-weights", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    odir = args.out / "robustness"
    uniq = load_unique(args.out)
    y, groups = uniq.y.to_numpy(), uniq.group.to_numpy()
    folds = load_json(args.out / "audit" / "folds.json")
    masks = np.load(args.out / "preprocess" / "masks.npz")["masks"]

    F = compute_features(args.out, args.data, uniq, masks, args.device, args.batch, args.random_weights)
    per_path = odir / "metricas_por_split.csv"
    if args.overwrite or not per_path.exists():
        print(f"[robustez] avaliando: {len(folds)} splits x 3 condições x {len(BLOCKS) + 1} modelos x "
              f"{len(perturbation_sets())} perturbações")
        out_rows = Parallel(n_jobs=args.n_jobs)(
            delayed(run_split)(F, y, np.asarray(s["train"]), np.asarray(s["test"]), groups, s["rep"])
            for s in folds)
        per = pd.DataFrame([dict(r, rep=s["rep"], fold=s["fold"]) for s, rows in zip(folds, out_rows) for r in rows])
        per.to_csv(per_path, index=False)
    else:
        print("[robustez] avaliação já calculada (use --overwrite para refazer)")
        per = pd.read_csv(per_path)

    res = (per.groupby(["condicao", "modelo", "perturbacao", "tipo", "nivel"], sort=False)
           [["acc", "f1_macro", "mae", "qwk"]].agg(["mean", "std"]))
    res.columns = [f"{a}_{'media' if b == 'mean' else 'desvio'}" for a, b in res.columns]
    res = res.reset_index()
    res.to_csv(odir / "resumo.csv", index=False)

    plot(res, SERIES, "modelo", "base", odir / "robustez_modelos.png",
         "Treino com imagens limpas, teste com imagens perturbadas")
    plot(res, CONDS, "condicao", "votacao", odir / "robustez_mitigacao.png",
         "Votação: efeito da normalização pelo fundo e do aumento de dados")

    # tabela: F1 limpo e pior caso por tipo de perturbação
    rows = []
    for (cond, model), g in res.groupby(["condicao", "modelo"], sort=False):
        row = {"condição": cond, "modelo": model,
               "limpa": 100 * g[g.tipo == "limpa"].f1_macro_media.iloc[0]}
        for tipo in LEVELS:
            row[f"pior {tipo}"] = 100 * g[g.tipo == tipo].f1_macro_media.min()
        rows.append(row)
    tab = pd.DataFrame(rows).round(1)
    tab.to_csv(odir / "pior_caso.csv", index=False)
    print("\n[robustez] F1-macro (%): imagem limpa e pior nível de cada perturbação")
    print(tab.to_string(index=False))
    print(f"\n[robustez] figuras em {odir}")


if __name__ == "__main__":
    main()
