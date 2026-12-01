"""Etapa 4 - Classificação: 4 classificadores x conjuntos de features x 3 protocolos.

Entrada : outputs/features/ (cor_*.npy da etapa 2 e deep_*.npy da etapa 3)
          outputs/audit/ (unique.csv, files.csv, folds.json, folds_sem_mesmo_grao.json)
Saídas  : outputs/classify/<protocolo>/
            partes/<features>__<classificador>.npz   predições e probabilidades (cache)
            metricas_por_split.csv                    uma linha por split (para o Wilcoxon)
            resumo.csv                                média ± desvio por combinação
          outputs/classify/vazamento.csv              F1 de cada combinação nos 3 protocolos

Classificadores (sempre com StandardScaler, ajustado só no treino de cada split):
  lr       regressão logística multinomial; C escolhido por CV interna
  knn      k vizinhos mais próximos; k e distância (euclidiana/cosseno) por CV interna
  rf       Random Forest, 300 árvores, max_features="sqrt" (padrão, sem busca: é
           robusto aos hiperparâmetros e a busca multiplicaria o custo)
  ordinal  logit cumulativo (src/ordinal.py), após PCA para até 50 dimensões;
           penalidade alpha por CV interna

Hiperparâmetros: CV interna com 3 folds DENTRO do treino de cada split, com os
mesmos grupos do protocolo (nunca olha o teste). Métrica da busca: F1-macro.

Protocolos:
  principal       15 splits de folds.json (cópias, quase-duplicatas e mesmo grão
                  sempre do mesmo lado). É o resultado do artigo.
  sem_mesmo_grao  15 splits de folds_sem_mesmo_grao.json (o mesmo grão pode cair no
                  treino e no teste). Comparado ao principal, mede o vazamento.
  oficial         o split do Kaggle (train/ x test/), em que o teste é cópia do
                  treino. Mostra o número inflado da literatura. Um único split.

Métricas: acurácia, F1-macro, MAE ordinal (|classe real - prevista|, em níveis de
torra) e QWK (kappa ponderado quadrático).

Combinações já calculadas são puladas (cache em partes/); use --overwrite para refazer.

Uso (na raiz do projeto): python -m src.classify
     python -m src.classify --protocolos principal --classificadores lr knn
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .common import DEFAULT_OUT, load_json, load_unique
from .ordinal import OrdinalLogistic

CLASSIFIERS = ["lr", "knn", "rf", "ordinal"]
PROTOCOLS = ["principal", "sem_mesmo_grao", "oficial"]


# ------------------------------------------------------------ modelos
class CappedPCA(PCA):
    """PCA que usa no máximo min(n_components, amostras - 1, features) componentes."""

    def _cap(self, X):
        self.n_components = min(self.max_components, X.shape[0] - 1, X.shape[1])

    def __init__(self, max_components: int = 50, random_state=None):
        self.max_components = max_components
        super().__init__(n_components=max_components, random_state=random_state)

    def fit(self, X, y=None):
        self._cap(X)
        return super().fit(X, y)

    def fit_transform(self, X, y=None):
        self._cap(X)
        return super().fit_transform(X, y)


def make_model(name: str, n_features: int, seed: int = 0):
    """Devolve (pipeline, grade de hiperparâmetros)."""
    if name == "lr":
        pipe = Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=3000))])
        return pipe, {"clf__C": [0.01, 0.1, 1.0, 10.0]}
    if name == "knn":
        pipe = Pipeline([("scaler", StandardScaler()),
                         ("clf", KNeighborsClassifier(algorithm="brute"))])
        return pipe, {"clf__n_neighbors": [1, 3, 5, 9, 15],
                      "clf__metric": ["euclidean", "cosine"]}
    if name == "rf":
        pipe = Pipeline([("scaler", StandardScaler()),
                         ("clf", RandomForestClassifier(n_estimators=300, max_features="sqrt",
                                                        random_state=seed, n_jobs=1))])
        return pipe, {}
    if name == "ordinal":
        steps = [("scaler", StandardScaler())]
        if n_features > 50:
            steps.append(("pca", CappedPCA(max_components=50, random_state=seed)))
        steps.append(("clf", OrdinalLogistic()))
        return Pipeline(steps), {"clf__alpha": [0.1, 1.0, 10.0, 100.0]}
    raise ValueError(f"classificador desconhecido: {name}")


def inner_cv(y_tr, groups_tr, seed: int):
    """3 folds dentro do treino, respeitando os grupos quando existem."""
    if groups_tr is None:
        return list(StratifiedKFold(3, shuffle=True, random_state=seed).split(y_tr, y_tr))
    return list(StratifiedGroupKFold(3, shuffle=True, random_state=seed)
                .split(y_tr, y_tr, groups_tr))


def run_split(X, y, tr, te, groups, clf_name, seed):
    """Ajusta no treino (com busca interna) e prevê o teste."""
    pipe, grid = make_model(clf_name, X.shape[1], seed)
    if grid:
        g_tr = None if groups is None else groups[tr]
        search = GridSearchCV(pipe, grid, scoring="f1_macro",
                              cv=inner_cv(y[tr], g_tr, seed), n_jobs=1, refit=True)
        search.fit(X[tr], y[tr])
        model, best = search.best_estimator_, search.best_params_
    else:
        model, best = pipe.fit(X[tr], y[tr]), {}
    proba = model.predict_proba(X[te])
    pred = model.classes_[proba.argmax(1)]
    best = {k.replace("clf__", ""): v for k, v in best.items()}
    return pred, proba, best


def metrics(y_true, y_pred) -> dict:
    return {"acc": accuracy_score(y_true, y_pred),
            "f1_macro": f1_score(y_true, y_pred, average="macro"),
            "mae": float(np.abs(y_true - y_pred).mean()),
            "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic")}


# ------------------------------------------------------------ dados
def feature_sets(fdir: Path) -> dict[str, Path]:
    """{'cor/original': caminho, 'resnet50/sem_fundo': caminho, ...}"""
    sets = {}
    for v in ("original", "normalizada"):
        p = fdir / f"cor_{v}.npy"
        if p.exists():
            sets[f"cor/{v}"] = p
    for p in sorted(fdir.glob("deep_*.npy")):
        m = re.fullmatch(r"deep_(.+?)_(original|normalizada|sem_fundo|so_fundo)", p.stem)
        if m:
            sets[f"{m.group(1)}/{m.group(2)}"] = p
    return sets


def protocol_splits(name: str, out: Path, uniq: pd.DataFrame):
    """Devolve (lista de splits, grupos para a CV interna, índice das linhas de X).

    Nos protocolos com folds, X é indexado direto por unique.csv. No oficial, cada
    arquivo do split do Kaggle é mapeado para a linha única com o mesmo md5 (as
    cópias recebem exatamente as mesmas features da original).
    """
    if name == "principal":
        return load_json(out / "audit" / "folds.json"), uniq.group.to_numpy(), None
    if name == "sem_mesmo_grao":
        path = out / "audit" / "folds_sem_mesmo_grao.json"
        if not path.exists() or "group_foto" not in uniq.columns:
            raise SystemExit("faltam os folds sem mesmo grão: rode python -m src.audit de novo")
        return load_json(path), uniq.group_foto.to_numpy(), None
    if name == "oficial":
        files = pd.read_csv(out / "audit" / "files.csv")
        row_of = {m: i for i, m in enumerate(uniq.md5)}
        rows = files.md5.map(row_of).to_numpy()
        tr = np.flatnonzero(files.split.to_numpy() == "train")
        te = np.flatnonzero(files.split.to_numpy() == "test")
        return [{"rep": 0, "fold": 0, "train": tr.tolist(), "test": te.tolist()}], None, rows
    raise ValueError(name)


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=DEFAULT_OUT, type=Path)
    ap.add_argument("--protocolos", nargs="+", default=PROTOCOLS, choices=PROTOCOLS)
    ap.add_argument("--classificadores", nargs="+", default=CLASSIFIERS, choices=CLASSIFIERS)
    ap.add_argument("--features", nargs="+", default=None,
                    help="ex.: cor/original dinov2_small/sem_fundo (padrão: todas as disponíveis)")
    ap.add_argument("--n-jobs", type=int, default=-1, help="processos em paralelo (-1 = todos os núcleos)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    uniq = load_unique(args.out)
    y_all = uniq.y.to_numpy()
    sets = feature_sets(args.out / "features")
    if args.features:
        missing = [f for f in args.features if f not in sets]
        if missing:
            raise SystemExit(f"features não encontradas: {missing}. Disponíveis: {sorted(sets)}")
        sets = {k: sets[k] for k in args.features}
    print(f"[classificação] {len(sets)} conjuntos de features x {len(args.classificadores)} "
          f"classificadores x {len(args.protocolos)} protocolos")

    for prot in args.protocolos:
        splits, groups, rows = protocol_splits(prot, args.out, uniq)
        pdir = args.out / "classify" / prot / "partes"
        pdir.mkdir(parents=True, exist_ok=True)
        jobs = []
        for fname, fpath in sets.items():
            for clf in args.classificadores:
                part = pdir / f"{fname.replace('/', '__')}__{clf}.npz"
                if part.exists() and not args.overwrite:
                    continue
                jobs.append((fname, fpath, clf, part))
        print(f"[classificação] {prot}: {len(splits)} split(s), {len(jobs)} combinação(ões) a calcular")

        for fname, fpath, clf, part in jobs:
            X = np.load(fpath).astype(np.float64)
            y = y_all
            g = groups
            if rows is not None:                     # oficial: uma linha por arquivo
                X, y = X[rows], y_all[rows]
            results = Parallel(n_jobs=args.n_jobs)(
                delayed(run_split)(X, y, np.asarray(s["train"]), np.asarray(s["test"]), g, clf, s["rep"])
                for s in splits)
            test_idx = np.concatenate([s["test"] for s in splits])
            np.savez_compressed(
                part,
                rep=np.concatenate([[s["rep"]] * len(s["test"]) for s in splits]),
                fold=np.concatenate([[s["fold"]] * len(s["test"]) for s in splits]),
                idx=test_idx, y_true=y[test_idx],
                y_pred=np.concatenate([r[0] for r in results]),
                proba=np.vstack([r[1] for r in results]),
                best=np.array([str(r[2]) for r in results]))
            f1s = [f1_score(y[np.asarray(s["test"])], r[0], average="macro") for s, r in zip(splits, results)]
            print(f"[classificação] {prot} | {fname:28s} | {clf:7s} | F1-macro {np.mean(f1s):.3f}")

        summarize(args.out / "classify" / prot, prot)
    leakage_table(args.out / "classify")


# ------------------------------------------------------------ resumos
def summarize(pdir: Path, prot: str):
    """Junta as partes em metricas_por_split.csv e resumo.csv."""
    rows = []
    for part in sorted((pdir / "partes").glob("*.npz")):
        feat_a, feat_b, clf = part.stem.split("__")
        d = np.load(part)
        for rep in np.unique(d["rep"]):
            for fold in np.unique(d["fold"][d["rep"] == rep]):
                m = (d["rep"] == rep) & (d["fold"] == fold)
                rows.append({"protocolo": prot, "features": f"{feat_a}/{feat_b}",
                             "extrator": feat_a, "versao": feat_b, "classificador": clf,
                             "rep": int(rep), "fold": int(fold),
                             **metrics(d["y_true"][m], d["y_pred"][m])})
    if not rows:
        return
    per = pd.DataFrame(rows)
    per.to_csv(pdir / "metricas_por_split.csv", index=False)
    agg = per.groupby(["features", "extrator", "versao", "classificador"])
    res = agg[["acc", "f1_macro", "mae", "qwk"]].agg(["mean", "std"])
    res.columns = [f"{a}_{'media' if b == 'mean' else 'desvio'}" for a, b in res.columns]
    res = res.reset_index()
    res.to_csv(pdir / "resumo.csv", index=False)
    piv = res.pivot(index="features", columns="classificador", values="f1_macro_media")
    print(f"\n[classificação] {prot}: F1-macro médio por features x classificador")
    print((piv * 100).round(1).to_string())
    print()


def leakage_table(cdir: Path):
    """F1 de cada combinação nos 3 protocolos, lado a lado."""
    frames = []
    for prot in PROTOCOLS:
        p = cdir / prot / "resumo.csv"
        if p.exists():
            r = pd.read_csv(p)[["features", "classificador", "f1_macro_media"]]
            frames.append(r.rename(columns={"f1_macro_media": prot}).set_index(["features", "classificador"]))
    if len(frames) < 2:
        return
    tab = pd.concat(frames, axis=1).reset_index()
    if {"principal", "sem_mesmo_grao"} <= set(tab.columns):
        tab["vazamento_mesmo_grao"] = tab.sem_mesmo_grao - tab.principal
    if {"principal", "oficial"} <= set(tab.columns):
        tab["inflacao_split_oficial"] = tab.oficial - tab.principal
    tab.to_csv(cdir / "vazamento.csv", index=False)
    print("[classificação] comparação entre protocolos (F1-macro) em outputs/classify/vazamento.csv")
    cols = [c for c in ("principal", "sem_mesmo_grao", "oficial") if c in tab.columns]
    show = tab[tab.features.str.endswith("/original")].copy()
    for c in cols + [c for c in ("vazamento_mesmo_grao", "inflacao_split_oficial") if c in tab.columns]:
        show[c] = (show[c] * 100).round(1)
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
