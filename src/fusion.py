"""Etapa 5 - Fusão: juntar cor e backbones melhora a classificação?

Entrada : outputs/features/ (cor_original.npy e deep_<backbone>_<versão>.npy)
          outputs/audit/ (unique.csv, folds.json)
Saídas  : outputs/fusion/<versão>/
            partes/<modelo>.npz        predições e probabilidades (cache)
            metricas_por_split.csv     uma linha por split
            resumo.csv                 média ± desvio, diferença para o melhor individual
                                       e p-valor do Wilcoxon (vai para o artigo)

Tudo no protocolo principal (15 splits), com regressão logística (o melhor
classificador da etapa 4) e a versão da imagem --versao (padrão: sem_fundo).
As features de cor são sempre as calculadas só nos pixels do grão (cor/original),
então já não veem o fundo.

Modelos:
  individuais   LR em cada bloco sozinho: cor, resnet50, convnext_tiny, dinov2_small
  precoce       junta os NÚMEROS antes de classificar: cada bloco é padronizado; os
                blocos deep são reduzidos por PCA a 50 dimensões (para não abafar as
                16 features de cor); tudo é concatenado e vai para uma LR.
                Combinações: cor+cada backbone e cor+todos.
  votacao       junta as RESPOSTAS: média das probabilidades das 4 LRs individuais.
  stacking      junta as RESPOSTAS com um "juiz": uma LR aprende a combinar as
                probabilidades das 4 LRs individuais. O juiz é treinado com
                probabilidades out-of-fold (cada imagem de treino recebe a
                probabilidade de um modelo que não a viu), para não aprender a
                confiar demais em modelos que decoraram o treino.

Hiperparâmetro C de cada LR (e do juiz): CV interna de 3 folds dentro do treino,
com os mesmos grupos dos folds, escolhendo pelo F1-macro.

Comparação: cada fusão contra o melhor modelo individual, pareada split a split
(Wilcoxon, bicaudal). p < 0,05 indica diferença consistente; caso contrário, a
diferença pode ser ruído.

Uso (na raiz do projeto): python -m src.fusion
     python -m src.fusion --versao original
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .classify import CappedPCA, inner_cv, metrics
from .common import DEFAULT_OUT, load_json, load_unique

BACKBONES = ["resnet50", "convnext_tiny", "dinov2_small"]
C_GRID = [0.01, 0.1, 1.0, 10.0]


# ------------------------------------------------------------ modelos
def lr_pipeline():
    return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=3000))])


def tuned(pipe, X, y, cv):
    """GridSearch do C na CV interna; devolve o estimador ajustado no treino todo."""
    grid = {"clf__C": C_GRID}
    return GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=1).fit(X, y).best_estimator_


def early_pipeline(blocks: dict[str, slice]):
    """Padroniza cada bloco, PCA(50) nos blocos deep, concatena e classifica."""
    parts = []
    for name, cols in blocks.items():
        if name == "cor":
            parts.append((name, StandardScaler(), cols))
        else:
            parts.append((name, Pipeline([("scaler", StandardScaler()),
                                          ("pca", CappedPCA(max_components=50, random_state=0))]), cols))
    return Pipeline([("blocos", ColumnTransformer(parts)),
                     ("clf", LogisticRegression(max_iter=3000))])


def run_split(blocks: dict[str, np.ndarray], early: dict[str, list[str]], y, tr, te, groups, seed):
    """Treina todos os modelos de um split. Devolve {modelo: (pred, proba)}."""
    cv = inner_cv(y[tr], groups[tr], seed)
    out = {}

    # individuais + probabilidades out-of-fold para o stacking
    oof, test_proba = [], []
    for name, X in blocks.items():
        model = tuned(lr_pipeline(), X[tr], y[tr], cv)
        p = model.predict_proba(X[te])
        out[f"individual/{name}"] = (model.classes_[p.argmax(1)], p)
        oof.append(cross_val_predict(clone(model), X[tr], y[tr], cv=cv, method="predict_proba"))
        test_proba.append(p)

    # fusão tardia
    classes = np.unique(y[tr])
    vote = np.mean(test_proba, axis=0)
    out["tardia/votacao"] = (classes[vote.argmax(1)], vote)
    judge = tuned(lr_pipeline(), np.hstack(oof), y[tr], cv)
    p = judge.predict_proba(np.hstack(test_proba))
    out["tardia/stacking"] = (judge.classes_[p.argmax(1)], p)

    # fusão precoce
    for name, members in early.items():
        X = np.hstack([blocks[m] for m in members])
        bounds = np.cumsum([0] + [blocks[m].shape[1] for m in members])
        cols = {m: slice(int(a), int(b)) for m, a, b in zip(members, bounds[:-1], bounds[1:])}
        model = tuned(early_pipeline(cols), X[tr], y[tr], cv)
        p = model.predict_proba(X[te])
        out[f"precoce/{name}"] = (model.classes_[p.argmax(1)], p)
    return out


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=DEFAULT_OUT, type=Path)
    ap.add_argument("--versao", default="sem_fundo",
                    choices=["original", "normalizada", "sem_fundo"],
                    help="versão da imagem para os backbones (padrão: sem_fundo)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    fdir = args.out / "features"
    uniq = load_unique(args.out)
    y = uniq.y.to_numpy()
    groups = uniq.group.to_numpy()
    folds = load_json(args.out / "audit" / "folds.json")

    blocks = {"cor": np.load(fdir / "cor_original.npy").astype(np.float64)}
    for b in BACKBONES:
        path = fdir / f"deep_{b}_{args.versao}.npy"
        if not path.exists():
            raise SystemExit(f"falta {path.name}: rode python -m src.deep_features")
        blocks[b] = np.load(path).astype(np.float64)
    early = {f"cor+{b}": ["cor", b] for b in BACKBONES}
    early["cor+todos"] = ["cor"] + BACKBONES

    odir = args.out / "fusion" / args.versao
    pdir = odir / "partes"
    pdir.mkdir(parents=True, exist_ok=True)
    expected = ([f"individual/{b}" for b in blocks] + ["tardia/votacao", "tardia/stacking"]
                + [f"precoce/{e}" for e in early])
    done = all((pdir / f"{m.replace('/', '__')}.npz").exists() for m in expected)

    print(f"[fusão] versão: {args.versao} | {len(folds)} splits | "
          f"blocos: " + ", ".join(f"{k} ({v.shape[1]})" for k, v in blocks.items()))
    if args.overwrite or not done:
        results = Parallel(n_jobs=args.n_jobs)(
            delayed(run_split)(blocks, early, y, np.asarray(s["train"]), np.asarray(s["test"]),
                               groups, s["rep"])
            for s in folds)
        for m in expected:
            np.savez_compressed(
                pdir / f"{m.replace('/', '__')}.npz",
                rep=np.concatenate([[s["rep"]] * len(s["test"]) for s in folds]),
                fold=np.concatenate([[s["fold"]] * len(s["test"]) for s in folds]),
                idx=np.concatenate([s["test"] for s in folds]),
                y_true=np.concatenate([y[s["test"]] for s in folds]),
                y_pred=np.concatenate([r[m][0] for r in results]),
                proba=np.vstack([r[m][1] for r in results]))
    else:
        print("[fusão] resultados já calculados (use --overwrite para refazer)")

    summarize(odir, expected)


def summarize(odir: Path, expected: list[str]):
    rows = []
    for m in expected:
        d = np.load(odir / "partes" / f"{m.replace('/', '__')}.npz")
        for rep in np.unique(d["rep"]):
            for fold in np.unique(d["fold"][d["rep"] == rep]):
                k = (d["rep"] == rep) & (d["fold"] == fold)
                rows.append({"modelo": m, "tipo": m.split("/")[0], "rep": int(rep), "fold": int(fold),
                             **metrics(d["y_true"][k], d["y_pred"][k])})
    per = pd.DataFrame(rows)
    per.to_csv(odir / "metricas_por_split.csv", index=False)

    agg = per.groupby("modelo", sort=False)
    res = agg[["acc", "f1_macro", "mae", "qwk"]].agg(["mean", "std"])
    res.columns = [f"{a}_{'media' if b == 'mean' else 'desvio'}" for a, b in res.columns]
    res = res.reset_index()
    res.insert(1, "tipo", res.modelo.str.split("/").str[0])

    # melhor individual e Wilcoxon pareado (mesmo rep/fold)
    ind = res[res.tipo == "individual"].sort_values("f1_macro_media", ascending=False)
    best = ind.modelo.iloc[0]
    ref = per[per.modelo == best].set_index(["rep", "fold"]).f1_macro
    deltas, pvals = [], []
    for m in res.modelo:
        cur = per[per.modelo == m].set_index(["rep", "fold"]).f1_macro.reindex(ref.index)
        diff = (cur - ref).to_numpy()
        deltas.append(diff.mean())
        if m == best or np.allclose(diff, 0):
            pvals.append(np.nan if m == best else 1.0)
        else:
            pvals.append(wilcoxon(diff, zero_method="zsplit").pvalue)
    res["delta_f1_vs_melhor_individual"] = deltas
    res["p_wilcoxon"] = pvals
    res.to_csv(odir / "resumo.csv", index=False)

    show = res[["modelo", "f1_macro_media", "f1_macro_desvio", "mae_media", "qwk_media",
                "delta_f1_vs_melhor_individual", "p_wilcoxon"]].copy()
    for c in ("f1_macro_media", "f1_macro_desvio", "qwk_media", "delta_f1_vs_melhor_individual"):
        show[c] = (show[c] * 100).round(2)
    show["mae_media"] = show.mae_media.round(4)
    show["p_wilcoxon"] = show.p_wilcoxon.round(3)
    show.columns = ["modelo", "F1 (%)", "desvio", "MAE", "QWK (%)", "Δ F1 vs melhor (p.p.)", "p"]
    print(f"\n[fusão] melhor individual: {best}")
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
