# Classificação de Torra de Café

Repositório para o artigo do Computer on the Beach com o *Coffee Bean Dataset Resized (224×224)*.

Pergunta de pesquisa: O que um classificador de nível de torra aprende a partir de imagens de grãos de café: as características do grão ou pistas externas a ele, como o fundo da foto, o formato e a origem do café?

## Resultados

**Resposta curta:** o classificador aprende a cor do grão, sobretudo o eixo b\* (azul–amarelo), e não o fundo. O que engana é a avaliação: no split oficial do Kaggle, o teste é cópia do treino.

Valores em F1-macro (%), média dos 15 splits do protocolo principal (3 × 5 `StratifiedGroupKFold`, com cópias e o mesmo grão sempre do mesmo lado). Comparações pelo t pareado corrigido com ajuste de Holm. Com as classes balanceadas, acurácia e F1 diferem no máximo 0,85 p.p.

**O split oficial infla os resultados.** As 400 imagens do teste oficial têm cópia exata no treino; sem as cópias, restam 1.194 imagens únicas. No split oficial, a Random Forest chega a 100% em todas as 14 combinações de features, inclusive com só o fundo.

**O fundo carrega sinal, mas o modelo não depende dele** (LR; acaso = 25%):

| Extrator | Original | Sem fundo | Só fundo | Só fundo, split oficial |
|---|---|---|---|---|
| Atributos manuais (16 de cor / 6 do fundo) | — | 99,1 | 59,9 | — |
| ResNet50 | 97,2 | 96,1 | 66,0 | 99,7 |
| ConvNeXt-T | 99,3 | 99,1 | 72,2 | 87,2 |
| DINOv2-S | 99,5 | 99,3 | 71,8 | 91,7 |

Tirar o fundo não muda o resultado de forma significativa (p de Holm ≥ 0,46). A forma sozinha também carrega sinal: 48,7% com 4 classes e 64,8% a 70,5% em pares de classes (acaso = 50%).

**A cor do grão iguala os backbones, mas é frágil à luz** (LR, sem fundo; pior caso = nível mais forte de exposição, temperatura de cor ou gama, treinando com imagens limpas):

| Modelo | Imagem limpa | Pior caso | Pior caso, com aumento de dados |
|---|---|---|---|
| Cor do grão (16 atributos Lab) | 99,1 | 37,4 | 95,8 |
| ResNet50 | 96,1 | 85,5 | 93,3 |
| ConvNeXt-T | 99,1 | 92,6 | 97,8 |
| DINOv2-S | 99,3 | 89,9 | 98,2 |
| Votação (os 4 acima) | 99,8 | 92,4 | 99,5 |

- Com imagem limpa, a cor empata com o DINOv2-S (p de Holm = 1,0). A votação ganha +0,47 p.p. sobre o DINOv2-S, mas sem significância (p de Holm = 0,675).
- A regressão logística supera kNN, RF e o modelo ordinal nos backbones (p de Holm ≤ 0,036).
- A temperatura de cor é o que mais derruba a cor do grão. O aumento de dados (2 cópias perturbadas de cada imagem de treino) e a normalização pelo fundo melhoram todos os modelos de forma significativa. Com aumento, a votação supera cada modelo individual sob perturbação (+0,81 a +4,40 p.p.; p de Holm ≤ 0,031).

**Onde o modelo olha:**
- **Importância por permutação** da cor (queda do F1 ao embaralhar o grupo): b\* 46,4 p.p., a\* 19,3, L\* 9,4, croma 3,6.
- **t-SNE** (pureza 10-NN; acaso ≈ 25%): cor 97,8%; DINOv2-S 95,1% na original, 91,8% sem fundo e 52,7% só com o fundo.
- **Grad-CAM** na imagem original: o pico do mapa cai no grão em 89% a 97% das imagens, e a energia fora do grão (18% a 44%) fica abaixo dos 64% de um mapa uniforme. A exceção é a ResNet50 sem fundo: o pico cai no grão em só 47,6% das imagens, indo para a borda da imagem.

**Outras checagens:**
- 105 pares do mesmo grão fotografado de novo (195 imagens), agrupados nos folds. O vazamento que eles causariam é desprezível: −0,60 a +0,50 p.p.
- O modelo ordinal só erra para o nível vizinho (distância média do erro = 1,00), mas tem F1 menor: 87,3% com a cor e 93,9% com o DINOv2-S. A LR também erra quase só para o vizinho (1,08).

Os números completos saem em `outputs/tables/` ao rodar o pipeline: `numeros.md` traz cada valor com o arquivo de origem e `tab_*.csv` traz as tabelas.

## Estado

| Etapa | Script | Status |
|---|---|---|
| 0 · Auditoria de duplicatas + folds | `src/audit.py` | pronto |
| 1 · Máscara do grão + normalização pelo fundo | `src/preprocess.py` | pronto |
| 2 · Testes de atalho (fundo, forma, pares) | `src/shortcuts.py` | pronto |
| 3 · Extração com backbones (4 versões da imagem) | `src/deep_features.py` | pronto |
| 3b · Checagem de grão fotografado mais de uma vez | `src/same_bean.py` | pronto |
| 4 · Classificação (LR, kNN, RF, ordinal) em 3 protocolos | `src/classify.py` | pronto |
| 5 · Fusão (precoce e tardia) | `src/fusion.py` | pronto |
| 6 · Robustez à iluminação e aumento de dados | `src/robustness.py` | pronto |
| 7 · Tabelas do artigo e testes estatísticos | `src/tables.py` | pronto |
| 8 · t-SNE e interpretação (Grad-CAM, importância da cor) | `src/tsne.py`, `src/xai.py` | pronto |

## Estrutura

O código e o dataset ficam na mesma pasta:

```
coffe-bean-dataset/
├── src/              código do pipeline (audit, preprocess, shortcuts, ...)
├── artigo/           artigo no modelo do COTB 2027 (LaTeX, figuras e tabelas)
├── meta/             anotações manuais versionadas (pares do mesmo grão)
├── train/            Green/ Light/ Medium/ Dark/  (300 imagens cada)  * não versionado
├── test/             Green/ Light/ Medium/ Dark/  (100 imagens cada)  * não versionado
├── Coffee Bean.csv   CSV original do Kaggle                           * não versionado
├── outputs/          criado pelo pipeline                             * não versionado
└── requirements.txt
```

### Dataset

O dataset não está no repositório. Baixe o [Coffee Bean Dataset Resized (224×224)](https://www.kaggle.com/datasets/gpiosenka/coffee-bean-dataset-resized-224-x-224) e coloque as pastas `train/` e `test/` na raiz do projeto, ao lado de `src/`.

## Instalação

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

O PyTorch é instalado à parte, na versão só para CPU (o pipeline não precisa de GPU):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Modelos baixados automaticamente na primeira execução: U²-Net (etapa 1), ResNet50 e ConvNeXt-T (torchvision) e DINOv2-S (Hugging Face) na etapa 3.

## Como rodar

Rode na raiz do projeto. Como `train/` e `test/` estão ao lado de `src/`, `--data` e `--out` são opcionais (padrão: a própria raiz e `outputs/`).

```bash
python -m src.audit
python -m src.preprocess
python -m src.shortcuts
python -m src.deep_features
python -m src.same_bean
python -m src.classify
python -m src.fusion
python -m src.robustness
python -m src.tsne
python -m src.xai
python -m src.tables
python -m src.figures
```

Depois do `same_bean`, rode de novo `python -m src.audit` e `python -m src.shortcuts`: os pares do mesmo grão passam a ficar no mesmo grupo e os folds mudam. Se uma etapa muda, as que vêm depois precisam rodar de novo. O `tables` (etapa 7) e o `figures` vêm por último porque leem os resultados de todas as outras, inclusive da 8.

## Artigo

A pasta `artigo/` tem o artigo no modelo do evento (ACM sigconf, 6 páginas com referências). Cada seção traz, em cinza (`\plano{...}`), o que escrever, os números a citar e o tamanho que cabe nas 6 páginas. As tabelas em `artigo/tabelas/` são cópias de `outputs/tables/`: se os resultados mudarem, rode `python -m src.tables` e copie de novo. As figuras (`versoes.pdf`, `robustez.pdf`, `tsne.pdf`) são geradas direto em `artigo/figuras/` por `python -m src.figures`, já no tamanho da página, sem título dentro da imagem e em PDF vetorial.

```bash
cd artigo
pdflatex artigo && bibtex artigo && pdflatex artigo && pdflatex artigo
```

No Overleaf, basta enviar a pasta `artigo/` inteira.

## O que cada etapa gera

### 0 · `outputs/audit/`
- `report.json`: números da auditoria (cópias exatas, teste com cópia no treino, quase-duplicatas, menor RMSE entre imagens distintas). **Vão para o artigo.**
- `unique.csv`: uma linha por imagem única. **É a base de todas as etapas seguintes.**
- `folds.json`: 15 splits (3 repetições × 5 folds, `StratifiedGroupKFold`). Os índices apontam para linhas de `unique.csv`. Cópias, quase-duplicatas e o mesmo grão ficam sempre do mesmo lado.
- `folds_sem_mesmo_grao.json`: os mesmos 15 splits, sem agrupar o mesmo grão (só cópias e quase-duplicatas). Usado na etapa 4 para medir o vazamento.
- `files.csv`: todas as imagens, com md5 e grupo.
- `near_dups.png`: pares quase-duplicados, se houver, para conferir a olho.
- `closest_pairs.png`: os pares de imagens **distintas** mais parecidos. Mostram a margem entre "cópia" e "outro grão".

**Critério de quase-duplicata:** RMSE pixel a pixel entre as imagens reduzidas para 64×64 RGB (escala 0–255), com limiar 10 (no dataset completo, as fotos repetidas deram 3,0 e 6,9, e o par de grãos distintos seguinte, 13,2). O pHash foi testado e descartado: como toda foto é "um grão centralizado num fundo claro", ele dava distância ≤ 2 até para grãos diferentes de classes diferentes (Dark × Medium).

### 1 · `outputs/preprocess/`
- `masks.npz`: máscaras booleanas (N, 224, 224), na ordem de `unique.csv`.
- `norm/`: imagens normalizadas pelo fundo, com a mesma estrutura de pastas.
- `stats.csv`: fração de grão, cor do fundo e ganhos de cada imagem.
- `qc_<classe>.png`: contorno da máscara e imagem normalizada, para conferir.
- `suspeitas.csv`: só é criado se houver máscaras estranhas.

**Decisão de método:** a máscara usa o **U²-Net** (segmentador pré-treinado de objeto em destaque, via `rembg`). O limiar em Lab (croma/claridade) foi testado e funciona no Green e no Light, mas falha no Dark e no Medium: a sombra de contato é tão escura quanto o grão, e os reflexos são claros e sem cor como o fundo. Como a forma da máscara entra no teste de atalho, uma máscara com sombra criaria uma pista falsa (o tamanho da sombra depende da iluminação da sessão). O método por limiar continua disponível em `--method threshold`.

Para o artigo, cite o U²-Net: Qin et al., *U²-Net: Going deeper with nested U-structure for salient object detection*, Pattern Recognition, 2020.

### 2 · `outputs/shortcuts/` e `outputs/features/`
- `summary.csv`: acurácia e F1 (média ± desvio nos 15 splits) de cada teste. **Vai para o artigo.**
- `per_fold.csv`: resultado de cada split (para o Wilcoxon).
- `features/*.npy`: vetores de fundo, forma e cor por imagem, reaproveitados na etapa 3.

Testes (regressão logística):

| Teste | Usa | Acaso |
|---|---|---|
| `so_fundo` | 6 números do papel em volta do grão (original e normalizada) | 25% |
| `so_forma` | 11 números da silhueta, sem cor | 25% |
| `cor_grao` | 16 números da cor do grão: a pista legítima, como referência | 25% |
| `par_forma` | silhueta em Green×Light (mesma origem), Light×Medium e Medium×Dark (origens diferentes) | 50% |

### 3 · `outputs/features/deep_*`
- `deep_<backbone>_<versão>.npy`: uma matriz por backbone e versão da imagem (1.194 linhas, na ordem de `unique.csv`).
- `deep_meta.json`: dimensão e pesos de cada matriz.
- `versoes_exemplo.png`: as 4 versões lado a lado, uma imagem por classe.

Backbones congelados (só inferência, nenhum treino):

| Backbone | Pesos | Dimensão |
|---|---|---|
| `resnet50` | ImageNet (torchvision `IMAGENET1K_V2`) | 2048 |
| `convnext_tiny` | ImageNet (torchvision `IMAGENET1K_V1`) | 768 |
| `dinov2_small` | autossupervisionado (`facebook/dinov2-small`) | 384 |

Versões da imagem (`src/image_versions.py`):

| Versão | O que é | Para quê |
|---|---|---|
| `original` | a foto do dataset | referência |
| `normalizada` | iluminação corrigida pelo fundo (etapa 1) | testar a normalização |
| `sem_fundo` | grão original sobre branco puro | elimina a pista do fundo por construção |
| `so_fundo` | disco de raio fixo em volta do grão apagado e preenchido com o papel | controle: mede o quanto um backbone consegue usar só o fundo |

No `so_fundo`, o disco tem o mesmo tamanho em todas as imagens (cobre o maior grão do dataset, com margem), então nem o tamanho nem o formato do grão ficam visíveis. O preenchimento é uma superfície suave ajustada ao papel, para não criar manchas.

### 3b · `outputs/same_bean/` e `meta/mesmo_grao.csv`
A auditoria só detecta a mesma foto. O mesmo grão fotografado de novo (girado, deslocado, com outra luz) passa despercebido e pode cair no treino e no teste. A detecção é automática:

1. **Candidatos:** cada imagem `sem_fundo` passa pelo DINOv2 em 8 orientações. Para cada imagem, os 10 vizinhos mais parecidos da mesma classe viram pares candidatos.
2. **Verificação geométrica:** em cada par, pontos-chave SIFT detectados só dentro do grão são ligados entre as duas imagens, e o RANSAC conta quantas ligações são explicadas por uma mesma transformação (giro + deslocamento + zoom entre 0,6× e 1,6×). Mesmo grão = dezenas de ligações coerentes (rachaduras, manchas, borda); grãos diferentes = poucas, ao acaso.
3. **Limiar calibrado nos dados:** pares de classes diferentes são, com certeza, grãos diferentes. Os 5 vizinhos mais parecidos de outra classe de cada imagem são verificados do mesmo jeito; o limiar é o maior número de ligações entre eles + 1.
4. **Critério liberal, de propósito:** no dataset completo, as ligações dos pares da mesma classe formam uma faixa contínua, sem um vão entre "mesmo grão" e "grão diferente", e a inspeção visual não resolve o meio da faixa (alinhar duas fotos pela fenda faz até grãos diferentes parecerem iguais). Agrupar dois grãos diferentes por engano não prejudica nada (só os mantém do mesmo lado nos folds); deixar passar um grão repetido é vazamento. Por isso, tudo acima do que grãos distintos atingem por acaso é tratado como mesmo grão. O `resumo.json` registra quantos pares haveria com limiares mais rígidos.
5. Pares candidatos com ligações ≥ limiar são marcados como mesmo grão.

Saídas:
- `meta/mesmo_grao.csv` (versionado): uma linha por par candidato. Colunas: `similaridade` (DINOv2, usada só para escolher os candidatos), `ligacoes` (ligações SIFT coerentes entre as duas fotos) e `mesmo_grao` (`s` quando `ligacoes` ≥ limiar).
- `confirmados.png`: pares marcados, com as ligações desenhadas.
- `perto_do_limiar.png`: os rejeitados com mais ligações, para conferir a margem.
- `ligacoes.png`: distribuição das ligações (candidatos × classes diferentes).
- `resumo.json`: limiar, contagens e número de pares para limiares mais rígidos (sensibilidade). **Vai para o artigo.**

No dataset completo, os 5.376 pares de classes diferentes verificados deram no máximo 6 ligações.

### 4 · `outputs/classify/`
Classificadores (sempre com `StandardScaler` ajustado só no treino de cada split):

| Classificador | Como decide | Hiperparâmetros |
|---|---|---|
| `lr` (regressão logística) | fronteiras retas entre as classes | `C` ∈ {0,01; 0,1; 1; 10}, por CV interna |
| `knn` | voto dos *k* vizinhos mais parecidos do treino | *k* ∈ {1, 3, 5, 9, 15} e distância euclidiana ou cosseno, por CV interna |
| `rf` (Random Forest) | 300 árvores de decisão votando | fixos (`max_features="sqrt"`): é robusto aos hiperparâmetros |
| `ordinal` (logit cumulativo, `src/ordinal.py`) | um eixo de "quão torrado" cortado em 3 limiares ordenados | PCA para até 50 dimensões; penalidade `alpha` ∈ {0,1; 1; 10; 100}, por CV interna |

A CV interna usa 3 folds **dentro do treino** de cada split, com os mesmos grupos do protocolo, e escolhe pelo F1-macro. O teste nunca é usado para escolher nada.

Protocolos:

| Protocolo | Splits | Para quê |
|---|---|---|
| `principal` | `folds.json` (15) | o resultado do artigo |
| `sem_mesmo_grao` | `folds_sem_mesmo_grao.json` (15) | comparado ao principal, mede o vazamento pelo mesmo grão |
| `oficial` | split do Kaggle (`train/` × `test/`, 1) | mostra o número inflado da literatura (o teste é cópia do treino) |

Métricas: acurácia, F1-macro, MAE ordinal (erro médio em níveis de torra) e QWK (kappa ponderado quadrático).

Saídas por protocolo (`outputs/classify/<protocolo>/`):
- `partes/<features>__<classificador>.npz`: predições e probabilidades de cada imagem de teste (cache: combinações prontas são puladas; `--overwrite` refaz).
- `metricas_por_split.csv`: uma linha por split, para os testes estatísticos.
- `resumo.csv`: média ± desvio de cada combinação. **Vai para o artigo.**

E `outputs/classify/vazamento.csv`: F1 de cada combinação nos 3 protocolos, com as diferenças `vazamento_mesmo_grao` (sem_mesmo_grao − principal) e `inflacao_split_oficial` (oficial − principal).

### 5 · `outputs/fusion/<versão>/`
Fusão no protocolo principal, só com regressão logística (o melhor classificador da etapa 4) e com a versão `sem_fundo` da imagem (padrão; `--versao` muda). As features de cor são as calculadas só nos pixels do grão.

| Modelo | O que faz |
|---|---|
| `individual/<bloco>` | LR em um bloco sozinho: cor, ResNet50, ConvNeXt-T ou DINOv2-S |
| `precoce/cor+<backbone>`, `precoce/cor+todos` | junta os **números** antes de classificar: cada bloco é padronizado, os blocos deep são reduzidos por PCA a 50 dimensões (para não abafar as 16 features de cor) e tudo é concatenado |
| `tardia/votacao` | junta as **respostas**: média das probabilidades das 4 LRs individuais |
| `tardia/stacking` | junta as respostas com um "juiz" (outra LR) treinado em probabilidades *out-of-fold*: cada imagem de treino recebe a probabilidade de um modelo que não a viu |

O `C` de cada LR é escolhido por CV interna de 3 folds dentro do treino, com os mesmos grupos dos folds.

- `resumo.csv`: média ± desvio de cada modelo, diferença de F1 para o melhor individual e p-valor do teste de Wilcoxon pareado (15 splits). **Vai para o artigo.**
- `metricas_por_split.csv` e `partes/`: resultados por split e predições.

### 6 · `outputs/robustness/`
Pergunta: o modelo continua funcionando com outra exposição, outra temperatura de cor ou outro contraste (outra câmera, outra luz)? Treina com imagens **limpas** e testa com as imagens de teste **perturbadas**, nos 15 splits do protocolo principal, com regressão logística na versão sem fundo. A mesma máscara do grão é usada em todas as perturbações.

| Perturbação | O que faz | Níveis |
|---|---|---|
| Exposição | multiplica R, G e B pelo mesmo fator | 0,6 / 0,8 / 1,2 / 1,4 |
| Temperatura de cor | R × (1 + t) e B × (1 − t) | −0,2 / −0,1 (mais fria) / +0,1 / +0,2 (mais quente) |
| Gama | 255 × (x/255)^γ | 0,6 / 0,8 (tons médios mais claros) / 1,25 / 1,6 (mais escuros) |

Condições de treino:

| Condição | O que muda |
|---|---|
| `base` | treina nas imagens limpas |
| `normalizacao` | treino e teste passam pela normalização pelo fundo (etapa 1) depois da perturbação. Ela é, por construção, invariante a ganhos por canal (exposição e temperatura), exceto onde a imagem satura; a gama não é um ganho, então testa a normalização fora do que ela corrige |
| `aumento` | treina nas imagens limpas + 2 cópias de cada imagem de treino com exposição, temperatura e gama sorteadas (aumento fotométrico); as cópias ficam no mesmo grupo da original na CV interna |

Modelos: LR em cada bloco (cor, ResNet50, ConvNeXt-T, DINOv2-S) e a votação.

- `resumo.csv`: média ± desvio por condição, modelo e perturbação; `metricas_por_split.csv`: por split.
- `pior_caso.csv`: F1 com a imagem limpa e no pior nível de cada perturbação. **Vai para o artigo.**
- `robustez_modelos.png`: F1 × intensidade, um painel por perturbação (condição `base`).
- `robustez_mitigacao.png`: votação nas 3 condições.
- `features/`: cache das features perturbadas (a avaliação pode ser refeita com `--overwrite` sem recalcular as features).

### 7 · `outputs/tables/`
Não treina nada: lê os resultados das outras etapas e monta as tabelas do artigo.

- `tab_*.tex`: tabelas em LaTeX, com vírgula decimal, prontas para colar no artigo. `tab_*.csv`: os mesmos valores, em número.

| Tabela | O que mostra |
|---|---|
| `tab_classificacao` | F1-macro de cada extrator com cada classificador (sem fundo) |
| `tab_fundo` | original × sem fundo × só fundo (LR), com teste, e o só fundo no split oficial |
| `tab_fusao` | modelos individuais e fusões, com MAE, QWK e teste contra o melhor individual |
| `tab_robustez` | pior caso de cada perturbação nas 3 condições de treino |
| `tab_gradcam` | energia fora do grão e pico no grão por backbone e versão |
| `tab_metricas` | as 4 métricas lado a lado e a distância média do erro |

- `testes.csv`: todas as comparações estatísticas.
- `numeros.md`: os números citados no texto (auditoria, atalhos, protocolo, testes, t-SNE, importância da cor), com o arquivo de origem de cada um.

**Teste estatístico.** Os 15 splits repetem imagens de treino entre si, então não são 15 experimentos independentes. O Wilcoxon (usado nas etapas 5 e 6) trata como se fossem e dá p pequenos demais. Aqui o teste principal é o t pareado com variância corrigida para validação cruzada repetida (Nadeau e Bengio, 2003; Bouckaert e Frank, 2004): a variância das diferenças é multiplicada por (1/15 + n_teste/n_treino) em vez de 1/15. Dentro de cada família de comparações, os p são ajustados por Holm. O Wilcoxon fica em `testes.csv` como referência.

**Distância média do erro** = MAE / (1 − acurácia): quando o modelo erra, por quantos níveis de torra erra, em média. Vale 1 se todo erro for para o nível vizinho.

### 8 · `outputs/tsne/` e `outputs/xai/`
**t-SNE** (`src/tsne.py`): cada imagem vira um ponto num plano, e imagens que o extrator acha parecidas ficam perto. O t-SNE não usa os rótulos; as cores (nível de torra) são pintadas depois. Antes, cada espaço é padronizado e reduzido por PCA a 50 dimensões (se tiver mais).

O t-SNE preserva vizinhanças, não distâncias: o tamanho dos grupos e a distância entre eles no plano não significam nada. Por isso, cada painel traz a **pureza 10-NN**, calculada no espaço original: a fração dos 10 vizinhos mais próximos de cada imagem que são da mesma classe (imagens do mesmo grupo da auditoria não contam como vizinhas; acaso ≈ 25%).

- `tsne.png`: cor do grão e DINOv2-S nas versões original, sem fundo e só fundo. **Candidata a figura do artigo.**
- `tsne_completo.png`: os 3 backbones nas 3 versões.
- `resumo.csv`: pureza 10-NN de cada espaço; `coords/`: coordenadas (cache; `--overwrite` recalcula).

**Grad-CAM** (`src/xai.py`, parte 1): mostra que região da imagem pesou na decisão. Para cada backbone e versão (original, sem fundo, só fundo), nos 5 folds da 1ª repetição do protocolo principal, a LR é treinada no treino do fold e as imagens de teste são explicadas: cada imagem é explicada uma vez, por um modelo que não a viu. Como a LR é linear, ela vira a última camada da rede, e o gradiente da nota da classe prevista chega ao mapa de ativação da última camada (ResNet50 e ConvNeXt-T: 7×7; DINOv2-S: 16×16 patches, na entrada do último bloco).

Métricas por imagem, com a máscara do grão dilatada em 15 px (o mapa tem baixa resolução):

| Métrica | O que mede |
|---|---|
| `energia_fora` | fração do mapa que cai fora do grão |
| `area_fora` | fração da imagem fora do grão: é a `energia_fora` de um mapa uniforme (referência) |
| `ponteiro_no_grao` | o ponto máximo do mapa cai no grão? (*pointing game*) |

A versão só fundo entra como referência: ali o modelo só tem o fundo para usar. O script confere que as features da passagem com gradiente são iguais às da etapa 3 e que a classe prevista é a mesma da LR do sklearn.

- `gradcam_resumo.csv`: médias por backbone e versão. **Vai para o artigo.**
- `gradcam_por_imagem.csv`: as métricas de cada imagem.
- `gradcam_<versão>.png`: uma imagem por classe (sorteada), com o mapa dos 3 backbones e o contorno do grão.
- `mapas/`: mapas em baixa resolução (cache; `--overwrite` recalcula).

**Importância das features de cor** (`src/xai.py`, parte 2): nos 15 splits, queda do F1-macro no teste quando um grupo de features de cor é embaralhado entre as imagens (importância por permutação, 10 repetições). Grupos: L* (claridade), a* (verde–vermelho), b* (azul–amarelo) e croma. Features correlacionadas dividem a importância entre si.

- `importancia_cor.csv`: queda média ± desvio por grupo.
