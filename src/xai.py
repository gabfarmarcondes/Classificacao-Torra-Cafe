"""Etapa 8b - Interpretação (XAI): para onde os backbones olham e que cor o modelo de cor usa.

Entrada : outputs/audit/ (unique.csv, folds.json), outputs/preprocess/masks.npz,
          outputs/features/ (cor_original.npy e deep_<backbone>_<versão>.npy)
Saídas  : outputs/xai/
            mapas/<backbone>_<versão>.npz   mapas Grad-CAM em baixa resolução (cache)
            gradcam_por_imagem.csv          métricas de cada imagem explicada
            gradcam_resumo.csv              médias por backbone e versão
            gradcam_<versão>.png            exemplos: uma imagem por classe, 3 backbones
            importancia_cor.csv             importância por permutação das features de cor

Parte 1 - Grad-CAM (backbone congelado + regressão logística)
  Para cada backbone e versão da imagem (original, sem_fundo, so_fundo), nos 5
  folds da 1ª repetição do protocolo principal: a LR é treinada no treino do fold
  (C por CV interna, como nas etapas 4 e 5) e as imagens de teste são explicadas.
  Assim, cada imagem é explicada uma vez, por um modelo que não a viu.

  Como a LR é linear (padronização + pesos), ela vira a última camada da rede e o
  gradiente da nota da classe prevista atravessa o backbone até o mapa de ativação
  da última camada: ResNet50 layer4 (7x7), ConvNeXt-T último estágio (7x7) e
  DINOv2-S entrada do último bloco (16x16 patches). O peso de cada canal é a média
  do seu gradiente; o mapa é a soma ponderada dos canais, sem os valores negativos,
  ampliado para 224x224 (Selvaraju et al., 2017).

  Métricas por imagem, com a máscara do grão (etapa 1) dilatada em --tolerancia px,
  porque o mapa tem baixa resolução (32 px por célula nas CNNs, 14 px no DINOv2):
    energia_fora   fração da soma do mapa que cai fora do grão
    area_fora      fração da imagem fora do grão = a energia_fora de um mapa uniforme
                   (referência: energia abaixo dela = mapa concentrado no grão)
    ponteiro       o ponto máximo do mapa cai no grão? (pointing game)
  O so_fundo entra como referência: ali o modelo só tem o fundo para usar.

  Checagem: as features calculadas na passagem com gradiente são comparadas com as
  da etapa 3 (mesma imagem, mesma rede) e a classe prevista com a da LR do sklearn.

Parte 2 - Importância das features de cor (LR sobre as 16 features de cor)
  Nos 15 splits do protocolo principal: queda do F1-macro no teste quando os valores
  de um grupo de features são embaralhados entre as imagens (importância por
  permutação, 10 repetições). Grupos: L* (claridade), a* (verde-vermelho), b*
  (azul-amarelo) e croma. Features correlacionadas dividem a importância entre si.

Mapas já calculados são pulados (use --overwrite para refazer); métricas, figuras e
importância são sempre recalculadas.

Uso (na raiz do projeto): python -m src.xai
     python -m src.xai --backbones dinov2_small --versoes original sem_fundo
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed
from scipy.ndimage import binary_dilation
from skimage.morphology import disk
from sklearn.metrics import f1_score

from .classify import inner_cv
from .common import CLASSES, DEFAULT_OUT, ROOT, load_json, load_unique
from .deep_features import Backbone, extract, to_tensor
from .fusion import lr_pipeline, tuned
from .handcrafted import COLOR_NAMES
from .image_versions import erase_radius, load_version

BACKBONES = {"resnet50": "ResNet50", "convnext_tiny": "ConvNeXt-T", "dinov2_small": "DINOv2-S"}
VERSIONS = {"original": "Foto original", "sem_fundo": "Grão sem fundo",
            "so_fundo": "Só o fundo (grão apagado)"}
COLOR_GROUPS = {"L* (claridade)": "L_", "a* (verde-vermelho)": "a_",
                "b* (azul-amarelo)": "b_", "croma": "croma"}
INK, INK2, AXIS = "#191919", "#666666", "#c2c2c2"
CAM_COLOR, CONTOUR = "#1b64be", "#f47230"


# ------------------------------------------------------------ Grad-CAM
class GradCAM:
    """Backbone + LR em PyTorch, com gancho no mapa de ativação da última camada."""

    def __init__(self, bb: Backbone):
        self.bb = bb
        bb.net.requires_grad_(False)
        if bb.name == "resnet50":
            layer = bb.net.layer4
        elif bb.name == "convnext_tiny":
            layer = bb.net.features[-1]
        else:   # ViT: a nota do token CLS depende dos patches que ENTRAM no último bloco
            layer = bb.net.encoder.layer[-1].norm1
        layer.register_forward_hook(self._hook)
        self.acts = None

    def _hook(self, module, inp, out):
        if out.requires_grad:
            out.retain_grad()
        self.acts = out

    def features(self, x: torch.Tensor) -> torch.Tensor:
        if self.bb.name == "dinov2_small":
            return self.bb.net(pixel_values=x).pooler_output
        return self.bb.net(x)

    def __call__(self, x: torch.Tensor, head):
        """Devolve (mapas h x w, classe prevista, features) do lote."""
        x = x.clone().requires_grad_(True)
        with torch.enable_grad():
            f = self.features(x)
            logits = head(f)
            pred = logits.argmax(1)
            logits.gather(1, pred[:, None]).sum().backward()
        A, G = self.acts.detach(), self.acts.grad.detach()
        if A.dim() == 4:                                   # CNN: (B, C, h, w)
            cam = (G.mean((2, 3), keepdim=True) * A).sum(1)
        else:                                              # ViT: (B, 1 + patches, D)
            side = x.shape[-1] // self.bb.net.config.patch_size
            Ap, Gp = A[:, -side * side:], G[:, -side * side:]
            cam = (Gp.mean(1, keepdim=True) * Ap).sum(-1).reshape(-1, side, side)
        return torch.relu(cam).cpu().numpy(), pred.cpu().numpy(), f.detach().cpu().numpy()


def torch_head(model):
    """Pipeline sklearn (StandardScaler + LR) como função PyTorch: features -> notas."""
    sc, clf = model.named_steps["scaler"], model.named_steps["clf"]
    assert list(clf.classes_) == list(range(len(CLASSES))), clf.classes_
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    mean, scale, W, b = t(sc.mean_), t(sc.scale_), t(clf.coef_), t(clf.intercept_)
    return lambda f: ((f - mean) / scale) @ W.T + b


def compute_maps(bname, version, uniq, masks, splits, groups, args, radius):
    """Mapas de todas as imagens de teste dos splits. Devolve dict para o .npz."""
    torch.manual_seed(0)
    bb = Backbone(bname, pretrained=not args.random_weights).to(args.device)
    load = lambda i: load_version(version, uniq.path[i], masks[i], args.data, args.out, radius)  # noqa: E731
    fpath = args.out / "features" / f"deep_{bname}_{version}.npy"
    if args.random_weights or not fpath.exists():      # sem cache: extrai com esta mesma rede
        X = extract(bb, (load(i) for i in range(len(uniq))), len(uniq), args.batch, args.device)
    else:
        X = np.load(fpath)
    X64, y = X.astype(np.float64), uniq.y.to_numpy()
    gc = GradCAM(bb)

    n = len(uniq)
    cams, pred, pred_sk, fold = None, np.full(n, -1), np.full(n, -1), np.full(n, -1)
    max_rel = 0.0
    for s in splits:
        tr, te = np.asarray(s["train"]), np.asarray(s["test"])
        model = tuned(lr_pipeline(), X64[tr], y[tr], inner_cv(y[tr], groups[tr], s["rep"]))
        head = torch_head(model)
        pred_sk[te] = model.predict(X64[te])
        for a in range(0, len(te), args.batch):
            idx = te[a:a + args.batch]
            x = to_tensor([load(i) for i in idx]).to(args.device)
            cam, p, f = gc(x, head)
            if cams is None:
                cams = np.full((n,) + cam.shape[1:], np.nan, dtype=np.float32)
            cams[idx], pred[idx], fold[idx] = cam, p, s["fold"]
            max_rel = max(max_rel, float(np.abs(f - X[idx]).max() / (np.abs(X[idx]).max() + 1e-12)))
        print(f"[xai] {bname} / {version}: fold {s['fold']} ({len(te)} imagens)")
    done = fold >= 0
    agree = float((pred[done] == pred_sk[done]).mean())
    print(f"[xai] {bname} / {version}: features iguais às da etapa 3 (dif. relativa máx. {max_rel:.1e}); "
          f"classe prevista igual à do sklearn em {100 * agree:.1f}%")
    if max_rel > 1e-3 or agree < 0.99:
        print("[xai] ATENÇÃO: a passagem com gradiente não reproduz a etapa 3. Confira as features.")
    return {"cam": cams, "pred": pred, "fold": fold, "dif_features": max_rel, "concordancia": agree}


# ------------------------------------------------------------ métricas
def upsample(cams: np.ndarray, size) -> np.ndarray:
    t = torch.from_numpy(np.nan_to_num(cams))[:, None]
    return F.interpolate(t, size=size, mode="bilinear", align_corners=False)[:, 0].numpy()


def map_metrics(cams, masks, inside, idx):
    """energia_fora, area_fora, ponteiro de cada imagem em idx."""
    out = []
    for a in range(0, len(idx), 128):
        chunk = idx[a:a + 128]
        up = upsample(cams[chunk], masks.shape[1:])
        for k, i in enumerate(chunk):
            m, tot = inside[i], up[k].sum()
            area = float(1 - m.mean())
            if tot <= 0:
                out.append((np.nan, area, np.nan))
                continue
            peak = np.unravel_index(up[k].argmax(), m.shape)
            out.append((float(up[k][~m].sum() / tot), area, float(m[peak])))
    return out


# ------------------------------------------------------------ figura
def example_indices(uniq) -> list[int]:
    rng = np.random.default_rng(0)
    return [int(rng.choice(np.flatnonzero(uniq.y.to_numpy() == ci))) for ci in range(len(CLASSES))]


def plot_examples(version, maps, uniq, masks, examples, path, args, radius):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, to_rgb

    plt.rcParams.update({"font.size": 9, "text.color": INK})
    bnames = [b for b in BACKBONES if (b, version) in maps]
    cam_rgb = np.array(to_rgb(CAM_COLOR))
    fig, axes = plt.subplots(len(examples), 1 + len(bnames),
                             figsize=(1.75 * (1 + len(bnames)), 1.75 * len(examples) + 1.2), squeeze=False)
    for r, i in enumerate(examples):
        img = load_version(version, uniq.path[i], masks[i], args.data, args.out, radius) / 255.0
        cells = [(img, None, "Imagem")]
        for b in bnames:
            m = maps[(b, version)]
            cam = upsample(m["cam"][[i]], masks.shape[1:])[0]
            span = cam.max() - cam.min()                  # escala de cada mapa: mín. -> máx.
            cam = (cam - cam.min()) / span if span > 0 else np.zeros_like(cam)
            a = 0.75 * cam[..., None]
            wrong = None if m["pred"][i] == uniq.y[i] else CLASSES[m["pred"][i]]
            cells.append((img * (1 - a) + cam_rgb * a, wrong, BACKBONES[b]))
        for c, (im, wrong, title) in enumerate(cells):
            ax = axes[r, c]
            ax.imshow(im)
            ax.contour(masks[i], levels=[0.5], colors=[CONTOUR], linewidths=0.8)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(title, color=INK, fontsize=9)
            if c == 0:
                ax.set_ylabel(CLASSES[uniq.y[i]], color=INK, fontsize=9)
            if wrong:
                ax.text(0.03, 0.03, f"prevista: {wrong}", transform=ax.transAxes, fontsize=7,
                        color=INK, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    fig.suptitle(VERSIONS[version], color=INK, fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0.13, 1, 0.97))
    cmap = LinearSegmentedColormap.from_list("cam", ["#ffffff", tuple(0.25 + 0.75 * cam_rgb)])
    cax = fig.add_axes([0.3, 0.085, 0.4, 0.016])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["baixa", "alta"])
    cb.outline.set_edgecolor(AXIS)
    cb.ax.tick_params(colors=INK2, labelsize=8, length=0)
    cb.set_label("relevância para a classe prevista (Grad-CAM); contorno laranja = grão",
                 color=INK2, fontsize=8)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------ importância da cor
def importance_split(X, y, tr, te, groups, seed, n_repeats=10):
    model = tuned(lr_pipeline(), X[tr], y[tr], inner_cv(y[tr], groups[tr], seed))
    base = f1_score(y[te], model.predict(X[te]), average="macro")
    rng = np.random.default_rng(seed * 100 + len(te))
    row = {"f1_base": base}
    for gname, prefix in COLOR_GROUPS.items():
        cols = [k for k, nm in enumerate(COLOR_NAMES) if nm.startswith(prefix)]
        drops = []
        for _ in range(n_repeats):
            Xp = X[te].copy()
            Xp[:, cols] = Xp[rng.permutation(len(te))][:, cols]
            drops.append(base - f1_score(y[te], model.predict(Xp), average="macro"))
        row[gname] = float(np.mean(drops))
    return row


def color_importance(args, uniq, folds, groups):
    X = np.load(args.out / "features" / "cor_original.npy").astype(np.float64)
    y = uniq.y.to_numpy()
    rows = Parallel(n_jobs=args.n_jobs)(
        delayed(importance_split)(X, y, np.asarray(s["train"]), np.asarray(s["test"]), groups, s["rep"])
        for s in folds)
    per = pd.DataFrame(rows)
    tab = pd.DataFrame({"grupo": list(COLOR_GROUPS),
                        "n_features": [sum(nm.startswith(p) for nm in COLOR_NAMES) for p in COLOR_GROUPS.values()],
                        "queda_f1_media": [100 * per[g].mean() for g in COLOR_GROUPS],
                        "queda_f1_desvio": [100 * per[g].std() for g in COLOR_GROUPS]})
    tab.to_csv(args.out / "xai" / "importancia_cor.csv", index=False)
    print(f"\n[xai] modelo de cor (F1 sem embaralhar: {100 * per.f1_base.mean():.1f}%): "
          "queda do F1-macro (pontos) ao embaralhar cada grupo")
    print(tab.round(1).to_string(index=False))


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=ROOT, type=Path, help="pasta com train/ e test/")
    ap.add_argument("--out", default=DEFAULT_OUT, type=Path)
    ap.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=list(BACKBONES))
    ap.add_argument("--versoes", nargs="+", default=list(VERSIONS), choices=list(VERSIONS))
    ap.add_argument("--rep", type=int, default=0, help="repetição dos folds usada no Grad-CAM")
    ap.add_argument("--tolerancia", type=int, default=15, help="dilatação da máscara do grão (px)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--overwrite", action="store_true", help="recalcula os mapas")
    ap.add_argument("--random-weights", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    xdir = args.out / "xai"
    (xdir / "mapas").mkdir(parents=True, exist_ok=True)
    uniq = load_unique(args.out)
    groups = uniq.group.to_numpy()
    folds = load_json(args.out / "audit" / "folds.json")
    splits = [s for s in folds if s["rep"] == args.rep]
    masks = np.load(args.out / "preprocess" / "masks.npz")["masks"]
    if len(masks) != len(uniq):
        raise SystemExit("máscaras e unique.csv com tamanhos diferentes: rode a etapa 1 de novo")
    radius = erase_radius(masks)
    inside = np.stack([binary_dilation(m, disk(args.tolerancia)) for m in masks])

    # ---- Grad-CAM
    maps, rows = {}, []
    for v in args.versoes:
        for b in args.backbones:
            path = xdir / "mapas" / f"{b}_{v}.npz"
            if path.exists() and not args.overwrite:
                d = dict(np.load(path))
            else:
                d = compute_maps(b, v, uniq, masks, splits, groups, args, radius)
                np.savez_compressed(path, **d)
            maps[(b, v)] = d
            idx = np.flatnonzero(d["fold"] >= 0)
            for i, (e, a, hit) in zip(idx, map_metrics(d["cam"], masks, inside, idx)):
                rows.append({"backbone": b, "versao": v, "idx": int(i), "y": int(uniq.y[i]),
                             "pred": int(d["pred"][i]), "fold": int(d["fold"][i]),
                             "energia_fora": e, "area_fora": a, "ponteiro_no_grao": hit})
    per = pd.DataFrame(rows)
    per.to_csv(xdir / "gradcam_por_imagem.csv", index=False)

    res = []
    for (b, v), g in per.groupby(["backbone", "versao"], sort=False):
        res.append({"backbone": b, "versao": v, "imagens": len(g),
                    "acuracia": 100 * (g.y == g.pred).mean(),
                    "energia_fora": 100 * g.energia_fora.mean(),
                    "area_fora": 100 * g.area_fora.mean(),
                    "razao_energia_area": g.energia_fora.mean() / g.area_fora.mean(),
                    "ponteiro_no_grao": 100 * g.ponteiro_no_grao.mean(),
                    "mapas_nulos": int(g.energia_fora.isna().sum())})
    res = pd.DataFrame(res)
    res.to_csv(xdir / "gradcam_resumo.csv", index=False)
    print(f"\n[xai] Grad-CAM (repetição {args.rep}, tolerância {args.tolerancia} px), em %:")
    print(res.round(2).to_string(index=False))

    examples = example_indices(uniq)
    for v in args.versoes:
        plot_examples(v, maps, uniq, masks, examples, xdir / f"gradcam_{v}.png", args, radius)

    # ---- importância das features de cor
    color_importance(args, uniq, folds, groups)
    print(f"\n[xai] resultados em {xdir}")


if __name__ == "__main__":
    main()
