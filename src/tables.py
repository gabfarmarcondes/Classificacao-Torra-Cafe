"""Etapa 7 - Tabelas do artigo e testes estatísticos.

Entrada : resultados das etapas 0-8 em outputs/ (nada é recalculado, só lido)
Saídas  : outputs/tables/
            tab_*.csv     valores numéricos de cada tabela (em %, quando for o caso)
            tab_*.tex     a mesma tabela em LaTeX, com vírgula decimal, pronta para colar
            testes.csv    todos os testes estatísticos
            numeros.md    números citados no texto, com o arquivo de origem de cada um

As tabelas usam F1-macro (%) médio nos 15 splits do protocolo principal
(3 repetições x 5 folds), com imagens sem fundo, salvo indicação.

Teste estatístico: t pareado com variância corrigida para validação cruzada repetida
(Nadeau e Bengio, 2003; Bouckaert e Frank, 2004). Os 15 splits compartilham imagens
de treino, então não são 15 experimentos independentes; o Wilcoxon (usado nas
etapas 5 e 6) trata como se fossem e dá p pequenos demais. A correção multiplica a
variância das diferenças por (1/15 + n_teste/n_treino) em vez de 1/15. Dentro de cada
família de comparações, os p são ajustados por Holm. O Wilcoxon fica em testes.csv
como referência.

Uso (na raiz do projeto): python -m src.tables
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .common import DEFAULT_OUT, load_json

NAMES = {"cor": "Cor do grão", "resnet50": "ResNet50", "convnext_tiny": "ConvNeXt-T",
         "dinov2_small": "DINOv2-S", "votacao": "Votação"}
EXTRACTORS = ["cor", "resnet50", "convnext_tiny", "dinov2_small"]
CLFS = {"lr": "LR", "knn": "kNN", "rf": "RF", "ordinal": "Ordinal"}
FUSION = {"tardia/votacao": "Votação (média das probabilidades)", "tardia/stacking": "Stacking",
          "precoce/cor+dinov2_small": "Precoce: cor + DINOv2-S", "precoce/cor+todos": "Precoce: cor + 3 backbones"}
CONDITIONS = {"base": "Sem mitigação", "normalizacao": "Normalização pelo fundo", "aumento": "Aumento de dados"}
PERTURBATIONS = {"exposicao": "Exposição", "temperatura": "Temperatura", "gama": "Gama"}
VERSIONS = {"original": "Original", "sem_fundo": "Sem fundo", "so_fundo": "Só fundo"}


# ------------------------------------------------------------ estatística
def corrected_t(d: np.ndarray, ratio: float) -> float:
    """p bilateral do t pareado corrigido (Nadeau e Bengio, 2003)."""
    d = np.asarray(d, dtype=float)
    n, mu, s2 = len(d), d.mean(), d.var(ddof=1)
    if s2 == 0:
        return 1.0 if mu == 0 else 0.0
    t = mu / np.sqrt((1 / n + ratio) * s2)
    return float(2 * stats.t.sf(abs(t), n - 1))


def wilcoxon_p(d: np.ndarray) -> float:
    d = np.asarray(d, dtype=float)
    return 1.0 if not np.any(d) else float(stats.wilcoxon(d, zero_method="zsplit").pvalue)


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj, running = np.empty_like(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


class Tests:
    """Acumula comparações pareadas (a - b) por família e aplica Holm no fim."""

    def __init__(self, ratio: float):
        self.ratio, self.rows = ratio, []

    def add(self, familia: str, a: str, b: str, sa: pd.Series, sb: pd.Series):
        j = pd.concat([sa.rename("a"), sb.rename("b")], axis=1).dropna()
        d = (j.a - j.b).to_numpy()
        self.rows.append({"familia": familia, "a": a, "b": b, "splits": len(d),
                          "delta_pp": 100 * d.mean(), "p_t_corrigido": corrected_t(d, self.ratio),
                          "p_wilcoxon": wilcoxon_p(d)})

    def table(self) -> pd.DataFrame:
        df = pd.DataFrame(self.rows)
        df["p_holm"] = np.nan
        for _, g in df.groupby("familia", sort=False):
            df.loc[g.index, "p_holm"] = holm(g.p_t_corrigido.tolist())
        return df

    def get(self, df, familia, a, b):
        r = df[(df.familia == familia) & (df.a == a) & (df.b == b)]
        return r.iloc[0] if len(r) else None


# ------------------------------------------------------------ formatação
def num(x, d=1) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "---"
    s = f"{x:.{d}f}".replace(".", ",")
    return s.replace("-", "$-$") if s.startswith("-") else s


def signed(x, d=1) -> str:
    return "+" + num(x, d) if x >= 0 else num(x, d)


def pm(m, s, d=1) -> str:
    return f"{num(m, d)}\\,{{\\scriptsize$\\pm${num(s, d)}}}"


def pval(p) -> str:
    if p is None or np.isnan(p):
        return "---"
    return "$<$0,001" if p < 0.001 else num(p, 3)


def bold(s: str) -> str:
    return f"\\textbf{{{s}}}"


def tex_table(path: Path, caption: str, label: str, colspec: str, header: list[str] | str,
              rows: list[list[str]], groups: list[int] | None = None, wide: bool = False):
    """Tabela no padrão do modelo do evento (booktabs, legenda acima). header: lista de colunas ou LaTeX
    pronto; groups: linhas antes das quais vai um \\midrule; wide: ocupa as duas colunas (table*)."""
    env = "table*" if wide else "table"
    head = header if isinstance(header, str) else " & ".join(header) + " \\\\"
    lines = [f"\\begin{{{env}}}[t]", f"  \\caption{{{caption}}}", f"  \\label{{{label}}}", "  \\centering",
             "  \\small", "  \\setlength{\\tabcolsep}{4pt}",        # cabe na largura de uma coluna
             f"  \\begin{{tabular}}{{{colspec}}}", "    \\toprule", "    " + head, "    \\midrule"]
    for i, r in enumerate(rows):
        if groups and i in groups:
            lines.append("    \\midrule")
        lines.append("    " + " & ".join(r) + " \\\\")
    lines += ["    \\bottomrule", "  \\end{tabular}", f"\\end{{{env}}}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------ leitura
def per_split(df: pd.DataFrame, **filt) -> pd.Series:
    m = np.ones(len(df), bool)
    for k, v in filt.items():
        m &= (df[k] == v).to_numpy()
    return df[m].set_index(["rep", "fold"])["f1_macro"].sort_index()


# ------------------------------------------------------------ tabelas
SHORT = {"cor": "Cor (16 atrib.)", "resnet50": "ResNet50", "convnext_tiny": "ConvNeXt-T",
         "dinov2_small": "DINOv2-S", "votacao": "Votação"}


def tab_classificacao(tdir, cls):
    rows, csv = [], []
    for e in EXTRACTORS:
        feat = "cor/original" if e == "cor" else f"{e}/sem_fundo"
        r = cls[cls.features == feat].set_index("classificador")
        vals = {c: (100 * r.loc[c, "f1_macro_media"], 100 * r.loc[c, "f1_macro_desvio"]) for c in CLFS}
        best = max(vals, key=lambda c: vals[c][0])
        cells = [bold(pm(*vals[c])) if c == best else pm(*vals[c]) for c in CLFS]
        rows.append([SHORT[e]] + cells)
        csv.append({"extrator": e, "features": feat,
                    **{f"{c}_media": vals[c][0] for c in CLFS}, **{f"{c}_desvio": vals[c][1] for c in CLFS}})
    pd.DataFrame(csv).to_csv(tdir / "tab_classificacao.csv", index=False)
    tex_table(tdir / "tab_classificacao.tex",
              "F1-macro (\\%) por extrator e classificador, grão sem fundo: média e desvio nos 15 splits "
              "do protocolo principal. Em negrito, o melhor classificador de cada extrator.",
              "tab:classificacao", "lcccc", ["Extrator"] + list(CLFS.values()), rows)


def tab_fundo(tdir, cls, ofc, short, T):
    rows, csv, ps = [], [], []
    cor = cls[(cls.features == "cor/original") & (cls.classificador == "lr")].iloc[0]
    fundo = short[(short.teste == "so_fundo") & (short.features == "fundo_original")].iloc[0]
    rows.append(["Manuais", "---", num(100 * cor.f1_macro_media), num(100 * fundo.f1_media), "---"])
    csv.append({"extrator": "manual", "sem_fundo": 100 * cor.f1_macro_media, "so_fundo": 100 * fundo.f1_media})
    for e in EXTRACTORS[1:]:
        get = lambda df, v: df[(df.features == f"{e}/{v}") & (df.classificador == "lr")].iloc[0].f1_macro_media  # noqa: E731
        o, s, f, fo = (100 * get(cls, "original"), 100 * get(cls, "sem_fundo"),
                       100 * get(cls, "so_fundo"), 100 * get(ofc, "so_fundo"))
        t = T.get(T.table_, "fundo", f"{e}/sem_fundo", f"{e}/original")
        ps.append(t.p_holm)
        rows.append([NAMES[e], num(o), num(s), num(f), num(fo)])
        csv.append({"extrator": e, "original": o, "sem_fundo": s, "delta": s - o, "p_holm": t.p_holm,
                    "so_fundo": f, "so_fundo_split_oficial": fo})
    pd.DataFrame(csv).to_csv(tdir / "tab_fundo.csv", index=False)
    tex_table(tdir / "tab_fundo.tex",
              "F1-macro (\\%) da regressão logística em cada versão da imagem, no protocolo principal. "
              "Nenhuma diferença entre original e sem fundo é significativa "
              f"($p \\geq$ {num(min(ps), 2)}, teste $t$ corrigido com Holm). Manuais: cor do grão (sem fundo) "
              "e cor do papel (só fundo). Oficial: só fundo avaliado no split oficial do conjunto, "
              "cujo teste é formado por cópias do treino.",
              "tab:fundo", "lcccc", ["Extrator", "Original", "Sem fundo", "Só fundo", "Oficial"], rows)


def tab_fusao(tdir, fus, T):
    f = fus.set_index("modelo")
    order = [f"individual/{e}" for e in EXTRACTORS] + list(FUSION)
    rows, csv = [], []
    for m in order:
        r = f.loc[m]
        name = SHORT[m.split("/")[1]] if m.startswith("individual") else FUSION[m]
        t = None if m == "individual/dinov2_small" else T.get(T.table_, "fusao", m, "individual/dinov2_small")
        rows.append([name, num(100 * r.f1_macro_media, 2), num(r.mae_media, 3), num(r.qwk_media, 3),
                     "---" if t is None else signed(t.delta_pp, 2), "---" if t is None else pval(t.p_holm)])
        csv.append({"modelo": m, "f1": 100 * r.f1_macro_media, "f1_desvio": 100 * r.f1_macro_desvio,
                    "mae": r.mae_media, "qwk": r.qwk_media,
                    "delta_vs_dinov2": None if t is None else t.delta_pp, "p_holm": None if t is None else t.p_holm})
    pd.DataFrame(csv).to_csv(tdir / "tab_fusao.csv", index=False)
    tex_table(tdir / "tab_fusao.tex",
              "Modelos individuais (regressão logística) e fusões, grão sem fundo. $\\Delta$: diferença de "
              "F1-macro (p.p.) para o melhor individual (DINOv2-S); $p$ do teste $t$ corrigido com Holm.",
              "tab:fusao", "lccccc", ["Modelo", "F1 (\\%)", "MAE", "QWK", "$\\Delta$", "$p$"], rows,
              groups=[len(EXTRACTORS)])


def robustness_frames(rob_sum, rob_split):
    """Pior F1 de cada tipo de perturbação e média sobre as 12 perturbações."""
    worst = (rob_sum[rob_sum.tipo != "limpa"].groupby(["condicao", "modelo", "tipo"]).f1_macro_media.min()
             .unstack("tipo"))
    clean = rob_sum[rob_sum.tipo == "limpa"].set_index(["condicao", "modelo"]).f1_macro_media
    pert = rob_split[rob_split.tipo != "limpa"]
    mean_split = pert.groupby(["condicao", "modelo", "rep", "fold"]).f1_macro.mean()
    return worst, clean, mean_split


def tab_robustez(tdir, rob_sum, rob_split):
    worst, clean, mean_split = robustness_frames(rob_sum, rob_split)
    mean_all = mean_split.groupby(["condicao", "modelo"]).mean()
    short_cond = {"base": "Nenhuma", "normalizacao": "Normaliz.", "aumento": "Aumento"}
    csv, rows, groups = [], [], []
    for cond in CONDITIONS:
        for m in ["cor", "resnet50", "convnext_tiny", "dinov2_small", "votacao"]:
            csv.append({"condicao": cond, "modelo": m, "limpa": 100 * clean[(cond, m)],
                        **{p: 100 * worst.loc[(cond, m), p] for p in PERTURBATIONS},
                        "media_perturbada": 100 * mean_all[(cond, m)]})
        if rows:
            groups.append(len(rows))
        for m in ["cor", "dinov2_small", "votacao"]:
            rows.append([short_cond[cond] if m == "cor" else "", "Cor" if m == "cor" else NAMES[m],
                         num(100 * clean[(cond, m)])]
                        + [num(100 * worst.loc[(cond, m), p]) for p in PERTURBATIONS]
                        + [num(100 * mean_all[(cond, m)])])
    pd.DataFrame(csv).to_csv(tdir / "tab_robustez.csv", index=False)
    tex_table(tdir / "tab_robustez.tex",
              "F1-macro (\\%) com a iluminação alterada só no teste, para cada mitigação no treino: imagem "
              "limpa, pior nível de exposição, temperatura de cor e gama, e média das 12 perturbações.",
              "tab:robustez", "llccccc", ["Mitigação", "Modelo", "Limpa", "Exp.", "Temp.", "Gama", "Média"],
              rows, groups=groups)


def tab_gradcam(tdir, gc):
    g = gc.set_index(["backbone", "versao"])
    rows, csv = [], []
    for b in EXTRACTORS[1:]:
        e = [g.loc[(b, v), "energia_fora"] for v in VERSIONS]
        p = [g.loc[(b, v), "ponteiro_no_grao"] for v in VERSIONS]
        rows.append([NAMES[b]] + [num(x) for x in e] + [num(x) for x in p])
        csv.append({"backbone": b, **{f"energia_fora_{v}": x for v, x in zip(VERSIONS, e)},
                    **{f"ponteiro_{v}": x for v, x in zip(VERSIONS, p)}})
    area = gc.area_fora.mean()
    pd.DataFrame(csv).to_csv(tdir / "tab_gradcam.csv", index=False)
    head = ("& \\multicolumn{3}{c}{Energia fora do grão} & \\multicolumn{3}{c}{Pico no grão} \\\\\n"
            "    \\cmidrule(lr){2-4} \\cmidrule(lr){5-7}\n"
            "    Backbone & Orig. & Sem f. & Só f. & Orig. & Sem f. & Só f. \\\\")
    tex_table(tdir / "tab_gradcam.tex",
              "Grad-CAM nas 1194 imagens (cada uma explicada por um modelo que não a viu): fração da energia "
              "do mapa fora do grão e fração de imagens com o pico do mapa no grão, em \\% (máscara dilatada "
              f"em 15~px). Orig.: original; Sem f.: sem fundo; Só f.: só fundo. Um mapa uniforme teria {num(area)}\\% da energia fora. No sem fundo, o fundo é "
              "branco constante: a energia ali mede o quanto o método marca regiões sem informação.",
              "tab:gradcam", "lcccccc", head, rows)


def tab_metricas(tdir, cls, fus):
    items = [("cor/original", "lr", "Cor, LR"), ("dinov2_small/sem_fundo", "lr", "DINOv2-S, LR"),
             ("cor/original", "ordinal", "Cor, ordinal"), ("dinov2_small/sem_fundo", "ordinal", "DINOv2-S, ordinal")]
    rows, csv = [], []
    for feat, c, name in items:
        r = cls[(cls.features == feat) & (cls.classificador == c)].iloc[0]
        rows.append((name, r.acc_media, r.f1_macro_media, r.mae_media, r.qwk_media))
    v = fus.set_index("modelo").loc["tardia/votacao"]
    rows.append(("Votação", v.acc_media, v.f1_macro_media, v.mae_media, v.qwk_media))
    tex = []
    for name, acc, f1, mae, qwk in rows:
        dist = mae / (1 - acc) if acc < 1 else np.nan       # MAE só conta erros: MAE/(1-acc) = distância média do erro
        csv.append({"modelo": name, "acuracia": 100 * acc, "f1_macro": 100 * f1, "mae": mae, "qwk": qwk,
                    "distancia_media_do_erro": dist})
        tex.append([name, num(100 * acc, 2), num(100 * f1, 2), num(mae, 3), num(qwk, 3), num(dist, 2)])
    pd.DataFrame(csv).to_csv(tdir / "tab_metricas.csv", index=False)
    tex_table(tdir / "tab_metricas.tex",
              "As quatro métricas (grão sem fundo, 15 splits). Dist.: distância média do erro, "
              "MAE/(1$-$acurácia), em níveis de torra; vale 1 quando todo erro é para o nível vizinho.",
              "tab:metricas", "lccccc", ["Modelo", "Acur. (\\%)", "F1 (\\%)", "MAE", "QWK", "Dist."], tex)


# ------------------------------------------------------------ números do texto
def numeros(out, tdir, cls, ofc, leak, short, fus, rob_sum, T, ratio):
    rep = load_json(out / "audit" / "report.json")
    sb = load_json(out / "same_bean" / "resumo.json")
    L = ["# Números citados no texto", "",
         "Gerado por `python -m src.tables`. Entre parênteses, o arquivo de origem.", ""]
    L += ["## Auditoria (outputs/audit/report.json, outputs/same_bean/resumo.json)",
          f"- {rep['n_imagens']} imagens ({rep['por_split']['train']} treino, {rep['por_split']['test']} teste); "
          f"{rep['n_copias_exatas_removidas']} cópias exatas removidas -> {rep['n_unicas']} únicas "
          f"({', '.join(f'{k} {v}' for k, v in rep['unicas_por_classe'].items())})",
          f"- {rep['teste_com_copia_exata_no_treino']} das {rep['n_teste']} imagens do teste oficial têm cópia exata no treino",
          f"- pares quase duplicados (RMSE < {num(rep['quase_dup_limiar'])}): {rep['pares_quase_duplicados']}",
          f"- pares do mesmo grão: {sb['pares_mesmo_grao']} (limiar de {sb['limiar_ligacoes']} ligações; "
          f"máximo entre classes diferentes: {sb['max_ligacoes_classes_diferentes']}); "
          f"{sb['imagens_envolvidas']} imagens; por limiar: "
          + ", ".join(f"{k}: {v}" for k, v in sb["pares_por_limiar"].items()),
          f"- grupos para os folds: {rep['n_grupos']}; {rep['splits']}", ""]
    s = short.set_index(["teste", "features", "classes"])
    pick = lambda t, f, c: 100 * s.loc[(t, f, c), "f1_media"]  # noqa: E731
    L += ["## Atalhos com atributos manuais, LR (outputs/shortcuts/summary.csv)",
          f"- só fundo: {num(pick('so_fundo', 'fundo_original', '4 classes'))}% "
          f"(normalizado: {num(pick('so_fundo', 'fundo_normalizada', '4 classes'))}%); "
          f"só forma: {num(pick('so_forma', 'forma', '4 classes'))}%; "
          f"cor do grão: {num(pick('cor_grao', 'cor_original', '4 classes'))}% (acaso: 25%)",
          "- forma entre pares de classes (acaso 50%): "
          + ", ".join(f"{c}: {num(pick('par_forma', 'forma', c))}%" for c in ["Green x Light", "Light x Medium", "Medium x Dark"]),
          ""]
    so = ofc[ofc.versao == "so_fundo"]
    sp = cls[cls.versao == "so_fundo"]
    sub = leak[leak.features.str.contains("original|sem_fundo")]
    L += ["## Protocolo de avaliação (outputs/classify/)",
          f"- split oficial, RF: {num(100 * ofc[ofc.classificador == 'rf'].f1_macro_media.min())}–"
          f"{num(100 * ofc[ofc.classificador == 'rf'].f1_macro_media.max())}% em todas as {ofc.features.nunique()} "
          f"combinações de features, inclusive só fundo; no protocolo principal, RF só fundo: "
          f"{num(100 * sp[sp.classificador == 'rf'].f1_macro_media.min())}–{num(100 * sp[sp.classificador == 'rf'].f1_macro_media.max())}%",
          f"- só fundo, LR: principal {num(100 * sp[sp.classificador == 'lr'].f1_macro_media.min())}–"
          f"{num(100 * sp[sp.classificador == 'lr'].f1_macro_media.max())}%, split oficial "
          f"{num(100 * so[so.classificador == 'lr'].f1_macro_media.min())}–{num(100 * so[so.classificador == 'lr'].f1_macro_media.max())}%",
          f"- vazamento por mesmo grão (principal - sem agrupar mesmo grão), versões original e sem fundo: "
          f"{signed(100 * sub.vazamento_mesmo_grao.min(), 2)} a {signed(100 * sub.vazamento_mesmo_grao.max(), 2)} p.p. "
          f"(mediana {signed(100 * sub.vazamento_mesmo_grao.median(), 2)})", ""]
    gap = 100 * (cls.acc_media - cls.f1_macro_media).abs().max()
    L += ["## Métricas (outputs/classify/principal/resumo.csv)",
          f"- maior diferença entre acurácia e F1-macro em todas as {len(cls)} configurações: {num(gap, 2)} p.p. "
          "(classes balanceadas: as duas medem quase o mesmo)", ""]
    tt = T.table_
    L += ["## Testes estatísticos (outputs/tables/testes.csv)",
          f"- t pareado corrigido, razão n_teste/n_treino = {num(ratio, 3)}; Holm dentro de cada família"]
    for _, r in tt.iterrows():
        L.append(f"- [{r.familia}] {r.a} vs {r.b}: Δ {signed(r.delta_pp, 2)} p.p.; p corrigido {pval(r.p_t_corrigido)}, "
                 f"Holm {pval(r.p_holm)}; Wilcoxon {pval(r.p_wilcoxon)}")
    L.append("")
    tsne = out / "tsne" / "resumo.csv"
    if tsne.exists():
        ts = pd.read_csv(tsne)
        L += ["## t-SNE: pureza 10-NN (outputs/tsne/resumo.csv)"]
        L += [f"- {r.features}: {num(100 * r.pureza_10nn)}%" for r in ts.itertuples()] + [""]
    imp = out / "xai" / "importancia_cor.csv"
    if imp.exists():
        im = pd.read_csv(imp)
        L += ["## Importância das features de cor (outputs/xai/importancia_cor.csv)"]
        L += [f"- {r.grupo}: queda de {num(r.queda_f1_media)} ± {num(r.queda_f1_desvio)} p.p." for r in im.itertuples()]
        L.append("")
    text = "\n".join(L)
    for a, b in [("$\\pm$", "±"), ("$-$", "−"), ("$<$", "<"), ("---", "—")]:          # LaTeX -> texto
        text = text.replace(a, b)
    (tdir / "numeros.md").write_text(text, encoding="utf-8")


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=DEFAULT_OUT, type=Path)
    args = ap.parse_args()
    out = args.out
    tdir = out / "tables"
    tdir.mkdir(parents=True, exist_ok=True)

    folds = load_json(out / "audit" / "folds.json")
    ratio = float(np.mean([len(s["test"]) / len(s["train"]) for s in folds]))
    cls = pd.read_csv(out / "classify" / "principal" / "resumo.csv")
    cls_split = pd.read_csv(out / "classify" / "principal" / "metricas_por_split.csv")
    ofc = pd.read_csv(out / "classify" / "oficial" / "resumo.csv")
    leak = pd.read_csv(out / "classify" / "vazamento.csv")
    short = pd.read_csv(out / "shortcuts" / "summary.csv")
    fus = pd.read_csv(out / "fusion" / "sem_fundo" / "resumo.csv")
    fus_split = pd.read_csv(out / "fusion" / "sem_fundo" / "metricas_por_split.csv")
    rob_sum = pd.read_csv(out / "robustness" / "resumo.csv")
    rob_split = pd.read_csv(out / "robustness" / "metricas_por_split.csv")
    gc_path = out / "xai" / "gradcam_resumo.csv"

    # ---- testes
    T = Tests(ratio)
    for e in EXTRACTORS[1:]:                                   # o fundo importa? (LR)
        T.add("fundo", f"{e}/sem_fundo", f"{e}/original",
              per_split(cls_split, features=f"{e}/sem_fundo", classificador="lr"),
              per_split(cls_split, features=f"{e}/original", classificador="lr"))
    for e in EXTRACTORS:                                       # LR contra os outros classificadores
        feat = "cor/original" if e == "cor" else f"{e}/sem_fundo"
        for c in ["knn", "rf", "ordinal"]:
            T.add("classificadores", f"{feat} lr", f"{feat} {c}",
                  per_split(cls_split, features=feat, classificador="lr"),
                  per_split(cls_split, features=feat, classificador=c))
    for m in [f"individual/{e}" for e in EXTRACTORS[:3]] + list(FUSION):   # fusão contra o melhor individual
        T.add("fusao", m, "individual/dinov2_small", per_split(fus_split, modelo=m),
              per_split(fus_split, modelo="individual/dinov2_small"))
    _, _, mean_split = robustness_frames(rob_sum, rob_split)
    for m in ["cor", "resnet50", "convnext_tiny", "dinov2_small", "votacao"]:   # a mitigação ajuda?
        for cond in ["normalizacao", "aumento"]:
            T.add("robustez_mitigacao", f"{cond} {m}", f"base {m}",
                  mean_split[(cond, m)], mean_split[("base", m)])
    for m in ["cor", "resnet50", "convnext_tiny", "dinov2_small"]:              # votação contra cada modelo
        T.add("robustez_votacao_aumento", "aumento votacao", f"aumento {m}",
              mean_split[("aumento", "votacao")], mean_split[("aumento", m)])
    T.table_ = T.table()
    T.table_.to_csv(tdir / "testes.csv", index=False)

    # ---- tabelas
    tab_classificacao(tdir, cls)
    tab_fundo(tdir, cls, ofc, short, T)
    tab_fusao(tdir, fus, T)
    tab_robustez(tdir, rob_sum, rob_split)
    tab_metricas(tdir, cls, fus)
    if gc_path.exists():
        tab_gradcam(tdir, pd.read_csv(gc_path))
    numeros(out, tdir, cls, ofc, leak, short, fus, rob_sum, T, ratio)

    show = T.table_.copy()
    for c in ["delta_pp", "p_t_corrigido", "p_wilcoxon", "p_holm"]:
        show[c] = show[c].round(3)
    print(f"[tabelas] testes (t corrigido, n_teste/n_treino = {ratio:.3f}; Holm por família):")
    print(show.to_string(index=False))
    print(f"\n[tabelas] {len(list(tdir.glob('tab_*.tex')))} tabelas, testes.csv e numeros.md em {tdir}")


if __name__ == "__main__":
    main()
