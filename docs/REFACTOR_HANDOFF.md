# ETAI Group 13 — Handoff técnico da reorganização do código

> Historical record: this document describes a past checkpoint. Consult the [defense guide](DEFENSE_GUIDE.md) for current navigation and status.

**Destinatário:** colega que vai rever a branch sem ter acompanhado o refactor.
**Data da inspeção:** 11 de dezembro de 2026, Europe/Lisbon.
**Branch:** `refactor/python-codebase-organization`.
**Snapshot técnico analisado:** `c930555d2ff83522cf5f959afc028a45dd129682`.
**Base confirmada em `origin/main`:** `9ee7c78eedbca23a268932789a95674f33013512`.

Este documento distingue três tipos de evidência: código e Git inspecionados agora,
verificações históricas registadas nos commits/documentação e checks leves
executados especificamente para este handoff. Não houve treino de modelos nem
repetição de experiências nesta tarefa. Só foi criado este ficheiro; nenhuma
alteração adicional ao pipeline foi autorizada ou efetuada.

## 1. Resumo executivo

O problema inicial era a navegação: `src/` misturava infraestrutura reutilizável,
controladores de treino/avaliação e scripts de investigação. Três responsabilidades
relacionadas estavam separadas dos módulos que as utilizavam. Para uma defesa de
40 minutos, em que todos precisam de compreender o pipeline completo, esta
organização obrigava a saltar entre demasiados ficheiros e dificultava distinguir
o percurso operacional de experiências históricas.

O resultado foi uma consolidação limitada, documentação dos contratos e uma
separação explícita entre pipeline, experiências e verificação. Não se tentou
reescrever algoritmos, escolher novos modelos ou terminar Regression.

| Aspeto | Antes: merge de PR #12 | Depois: snapshot `c930555` |
| --- | --- | --- |
| Ficheiros Python versionados | 53 | 50 |
| Python em `src/` | 27, incluindo 10 scripts de investigação | 14 módulos operacionais/partilhados |
| Python em `experiments/` | Diretório inexistente | 10 scripts, sem duplicados nem forwarding modules |
| Python em `tests/` | 25 | 25; mantidos nomes e verificações, com atualizações pontuais |
| Engenharia / inner CV / cache | Três módulos autónomos adicionais | Incorporados nos respetivos módulos coesos |
| Navegação | Nomes sem mapa global de etapas | Cabeçalhos conceptuais e mapa das relações reais |
| Preparação para defesa | Documentação temática e notebook | Guia técnico aprofundado, inventário de resultados e este handoff |

A base já inclui o trabalho de Classification concluído por Pinho em
[PR #12](https://github.com/brunophenriques/etai_group13/pull/12).
O refactor reorganiza e explica esse trabalho; não é a autoria das suas
experiências de modelação. Regression, explainability mais completa e aplicação
de produção continuam em desenvolvimento.

Na inspeção, `origin/main` continuava no merge de PR #12: **não avançou desde a
auditoria anterior**. A branch tinha quatro commits próprios, sem commits de
`origin/main` em falta. A `main` local estava mais antiga, em
`c7ff0d2a6952765500a905605b8820764d9ca4e4`; não foi atualizada.
Este novo documento acrescenta um commit documental. A publicação autorizada é
apenas desta branch, sem force-push, PR automático, merge ou rebase.

Não integrar já: as branches de Regression têm alterações reais nas funções que
mudaram de localização. A secção 13 identifica os riscos concretos observados.

## 2. Estrutura original e problemas confirmados

A árvore seguinte foi reconstruída com
`git ls-tree -r --name-only 9ee7c78 -- src`, não a partir de memória:

```text
src/
  __init__.py
  analyze_feature_importance.py
  analyze_monthly_drift.py
  audit_models.py
  classification_delivery.py
  compare_rolling_calendar.py
  compare_temporal_windows.py
  data_loader.py
  diagnose_classification_threshold.py
  diagnose_rfecv.py
  diagnose_temporal_folds.py
  evaluate_feature_selection.py
  evaluate_models.py
  feature_engineering.py
  feature_selection.py
  feature_transformer.py
  fold_preprocessing.py
  imputation.py
  models.py
  outliers.py
  pipeline_preprocessing.py
  preprocessing.py
  run_feature_selection.py
  tune_models.py
  tuning_cache.py
  tuning_validation.py
  validation.py
```

**Factos confirmados:** havia fórmulas em `feature_engineering.py` separadas do
estado ajustado em `fold_preprocessing.py`; inner folds de tuning em
`tuning_validation.py` separados da validação temporal externa; e um gestor de
cache autónomo utilizado pelo tuning. Os dez scripts agora em `experiments/`
já existiam junto dos componentes operacionais. São separações de
responsabilidades relacionadas, **não prova de duplicação de algoritmos**.

**Preferências de organização:** considerar 27 módulos demasiado fragmentados é
uma avaliação de legibilidade, não um defeito estatístico. A ordem alfabética
também não torna o código incorreto. A reorganização procura facilitar leitura,
manutenção e explicação, mantendo fronteiras técnicas úteis.

Não se fundiram imputation, seleção, encoding e modelos num módulo gigante:
possuem estados, populações e contratos diferentes. Também não se numeraram os
nomes físicos dos ficheiros. Os números aparecem em cabeçalhos e mapas, evitando
renomeações de classes persistidas e entry points operacionais.

## 3. História cronológica completa da branch

Os quatro commits abaixo foram confirmados com `git log --reverse origin/main..HEAD`
antes da criação deste documento. Os títulos são os títulos reais do Git. As
listas de ficheiros foram extraídas com `git diff-tree -r -M`.

### 3.1. Consolidação e primeiro guia

**Hash:** `b354d9a9b6ee9154e09fd9a858788f4cf6152e4c`
**Título:** `Consolidate pipeline support modules and add technical defense guide`

Objetivo: retirar três unidades de fragmentação sem retirar implementações.
Moveu quatro funções de engenharia para `fold_preprocessing.py`,
`make_inner_folds` para `validation.py` e `TuningCache` para `tune_models.py`.
Atualizou imports no código, sete linhas de imports do notebook e testes;
atualizou a lista de fontes que participa no fingerprint de preparação.

Decisões: manter `NumericFeaturePreprocessor`, `TaskPipeline`, encoders e
`FittedTaskFeatures` nos módulos de origem; manter a função histórica
`apply_configured_feature_engineering`, que já existia; não criar ficheiros de
compatibilidade. Manter as políticas de split outer, tuning-inner e RFECV
distintas, mesmo quando partilham um módulo.

Impactos: imports externos antigos deixam de funcionar; hashes de código/cache
mudam. Não houve alteração de `config.yaml`, requirements ou CSVs de resultados.
Os checkpoints registam 47 testes e dois subtests, sete módulos standalone,
comparações controladas de matrizes/previsões e um percurso CatBoost completo
temporário. São resultados históricos, detalhados na secção 12; não foram todos
reexecutados para escrever este documento.

Ficheiros alterados (29 entradas):

```text
M	README.md
A	docs/DEFENSE_GUIDE.md
M	docs/README.md
M	docs/anomaly_score.md
M	docs/classification.md
M	docs/feature_engineering_selection.md
M	docs/imputation.md
M	docs/temporal_validation.md
M	notebooks/classification_modeling.ipynb
M	src/__init__.py
M	src/classification_delivery.py
M	src/compare_rolling_calendar.py
M	src/evaluate_models.py
D	src/feature_engineering.py
M	src/fold_preprocessing.py
M	src/imputation.py
M	src/models.py
M	src/preprocessing.py
M	src/tune_models.py
D	src/tuning_cache.py
D	src/tuning_validation.py
M	src/validation.py
M	tests/README.md
M	tests/test_full_temporal_preprocessing.py
M	tests/test_inner_cv.py
M	tests/test_pipeline_integration.py
M	tests/test_rolling_calendar.py
M	tests/test_sliding_window.py
M	tests/test_tuning_cache.py
```

### 3.2. Contratos e navegação para a defesa

**Hash:** `09d0554f5fe6bdf31a65b3c6ed8b49b065298669`
**Título:** `Document pipeline contracts and add numbered defense navigation`

Acrescentou cabeçalhos às 24 unidades então existentes em `src/`, docstrings
sobre parâmetros, resultados e decisões metodológicas, e expandiu o mapa e o
guia. Documentou por que as estatísticas se ajustam apenas no treino e por que a
população de Regression difere da de Classification. As configurações, defaults,
algoritmos e interfaces executáveis não foram alterados nesta fase.

A documentação do checkpoint regista igualdade de AST executável contra
`b354d9a`, 47 testes e dois subtests e quatro standalone checks. A mudança de
texto das fontes invalida conservadoramente caches, mesmo sem mudança matemática.
O texto apresentado por `--help` muda quando usa a docstring do módulo; as opções
de parsing mantêm-se.

Ficheiros alterados (27 entradas):

```text
M	README.md
M	docs/DEFENSE_GUIDE.md
M	docs/README.md
M	src/__init__.py
M	src/analyze_feature_importance.py
M	src/analyze_monthly_drift.py
M	src/audit_models.py
M	src/classification_delivery.py
M	src/compare_rolling_calendar.py
M	src/compare_temporal_windows.py
M	src/data_loader.py
M	src/diagnose_classification_threshold.py
M	src/diagnose_rfecv.py
M	src/diagnose_temporal_folds.py
M	src/evaluate_feature_selection.py
M	src/evaluate_models.py
M	src/feature_selection.py
M	src/feature_transformer.py
M	src/fold_preprocessing.py
M	src/imputation.py
M	src/models.py
M	src/outliers.py
M	src/pipeline_preprocessing.py
M	src/preprocessing.py
M	src/run_feature_selection.py
M	src/tune_models.py
M	src/validation.py
```

### 3.3. Separação dos scripts experimentais

**Hash:** `42f5ba85e9ab66feaa5c5635fe551a1a1770beb5`
**Título:** `Separate standalone experiments from operational ML pipeline`

Moveu os dez scripts, mantendo os basenames e cabeçalhos E. Os 14 módulos
restantes em `src/` ficaram byte-for-byte iguais ao commit anterior.
O exemplo de comando de rolling/calendar e a mensagem de falta de previsões em
monthly drift passaram para `experiments.*`. Não surgiram wrappers nem
`experiments/__init__.py`: é um namespace package utilizável a partir da raiz.

Atualizou referências de comandos/documentação; nenhum import operacional passou
a depender de `experiments`. Os resultados históricos ficaram no mesmo sítio.
O checkpoint regista 47 testes e dois subtests, sete standalone checks, comparação
de 25 CSVs de fixtures/resume, entry points e Windows spawn; isto não é um novo
treino completo das dez experiências.

Ficheiros alterados (16 entradas; R identifica renomeação):

```text
M	README.md
M	docs/DEFENSE_GUIDE.md
M	docs/README.md
M	docs/feature_engineering_selection.md
M	docs/temporal_validation.md
R100	src/analyze_feature_importance.py	experiments/analyze_feature_importance.py
R098	src/analyze_monthly_drift.py	experiments/analyze_monthly_drift.py
R100	src/audit_models.py	experiments/audit_models.py
R099	src/compare_rolling_calendar.py	experiments/compare_rolling_calendar.py
R100	src/compare_temporal_windows.py	experiments/compare_temporal_windows.py
R100	src/diagnose_classification_threshold.py	experiments/diagnose_classification_threshold.py
R100	src/diagnose_rfecv.py	experiments/diagnose_rfecv.py
R100	src/diagnose_temporal_folds.py	experiments/diagnose_temporal_folds.py
R100	src/evaluate_feature_selection.py	experiments/evaluate_feature_selection.py
R100	src/run_feature_selection.py	experiments/run_feature_selection.py
M	tests/README.md
```

### 3.4. Acesso explícito a resultados e proveniência

**Hash:** `c930555d2ff83522cf5f959afc028a45dd129682`
**Título:** `Audit saved classification scores and document result provenance`

Corrigiu apenas o acesso do auditor a resultados existentes: `--results` obrigatório,
`--scores-only`, validação de schema e rejeição de fold/model ambíguos. Acrescentou
nove casos de teste ao ficheiro de integração existente. Esta é uma mudança
intencional de interface/comportamento do **script de diagnóstico**, não dos
algoritmos de Classification. A inspeção opcional de features mantém os cálculos.

Os cinco ficheiros de documentação distinguem resultados originais, reruns,
thresholds no notebook, follow-up 2024 e submissões. O checkpoint regista 56
testes e dois subtests, repetição dos nove casos novos, 32 CSVs auditáveis e
integridade dos 243 ficheiros protegidos de resultados. Não treinou modelos nem
regenerou submissões. Não alterou `src/`, configuração ou Regression.

Ficheiros alterados (sete entradas):

```text
M	README.md
M	docs/DEFENSE_GUIDE.md
M	docs/README.md
M	docs/classification.md
M	experiments/audit_models.py
M	results/README.md
M	tests/test_pipeline_integration.py
```

### 3.5. Commit documental deste handoff

O trabalho atual acrescenta exclusivamente `docs/REFACTOR_HANDOFF.md`, com o título
de commit `docs: add comprehensive refactor handoff for teammates`. O seu hash
próprio deve ser obtido com `git log -1 --format=%H -- docs/REFACTOR_HANDOFF.md`:
não é possível gravar o hash de um commit dentro do próprio conteúdo sem o alterar.
O snapshot da revisão funcional continua identificado acima por `c930555`.
As verificações novas desta tarefa estão separadas na secção 12.

### 3.6. Como reconstruir e rever o diff completo

Antes deste novo ficheiro, o diff acumulado contém 45 entradas com deteção de
renomeações: **2 adições, 30 modificações, 4 eliminações e 9 renomeações**.
Uma das adições/eliminações é a migração de `audit_models.py`, cuja semelhança
cumulativa já não ultrapassa o limiar de rename do Git. O commit `42f5ba8`
comprova a sua migração. Não confundir heurística de rename com perda de código.
Com este documento, soma-se uma adição documental, sem alterar os 50 Python.

```powershell
git log --reverse --format="%H %s" origin/main..refactor/python-codebase-organization
git merge-base origin/main refactor/python-codebase-organization
git diff --stat origin/main...refactor/python-codebase-organization
git diff --name-status -M origin/main...refactor/python-codebase-organization
git diff origin/main...refactor/python-codebase-organization -- src tests notebooks
```

As listas por commit cobrem todos os ficheiros afetados. No estado acumulado,
`config.yaml`, requirements e dados experimentais mantêm-se; `results/README.md`
é a exceção documental dentro de `results/`. O notebook de Classification tem
apenas imports atualizados; as 20 células e os outputs guardados foram confirmados.

## 4. Consolidação dos módulos Python

| Origem eliminada | Destino atual | Definições deslocadas |
| --- | --- | --- |
| `src/feature_engineering.py` | [fold_preprocessing.py](../src/fold_preprocessing.py) | `configured_engineered_features`, `_days_until_event`, `add_engineered_features`, `apply_configured_feature_engineering` |
| `src/tuning_validation.py` | [validation.py](../src/validation.py) | `make_inner_folds`; o conjunto `VALID_STRATEGIES` já existe no destino com os mesmos valores |
| `src/tuning_cache.py` | [tune_models.py](../src/tune_models.py) | `TuningCache`, incluindo `__init__`, `make_key`, `get_or_compute` |

### 4.1. Engenharia e preparação numérica

As fórmulas determinísticas e o estado aprendido para as completar passaram a
estar juntos. `configured_engineered_features` resolve listas legadas e switches
booleanos; `add_engineered_features` calcula apenas as features pedidas;
`_days_until_event` mantém a distância ao próximo evento, incluindo zero no dia.
`NumericFeaturePreprocessor.fit` ajusta imputation e as medianas das features de
engenharia no treino. `transform` aplica esse estado ao treino ou a novas linhas,
sem reaprender com validação/teste. `prepare_numeric_fold` mantém o contrato de
devolver treino preparado, validação preparada e estado.

Não mudaram nomes de funções, argumentos, fórmulas, tratamento de denominadores
ou substituição de infinitos por missing. `apply_configured_feature_engineering`
é uma API já existente e preservada, não um novo forwarding module.
O import passa para `src.fold_preprocessing`; `dateutil.easter`, NumPy e pandas
continuam a ser as dependências utilizadas. Nenhuma dependência foi acrescentada.

### 4.2. Validação temporal

`validation.py` passa a reunir `temporal_split`, `temporal_cv` e `make_inner_folds`.
O primeiro exige `purchase_date + horizon < validation_start`; a desigualdade é
estrita. O outer CV tem intervalos de validação inclusivos; o tuning-inner usa
`[start, end)`, construído dentro do treino outer e com mínimos de linhas.
Sliding mantém o limite inferior em anos de calendário; expanding acumula histórico.

A consolidação não unificou estas convenções. RFECV mantém o seu splitter
`feature_selection.temporal_inner_splits` e a reconstrução de preparação dentro
dos seus inner folds. Trocar este splitter por `make_inner_folds` seria uma mudança
metodológica, não algo realizado pelo refactor.

### 4.3. Cache de tuning

`TuningCache` guarda payloads de matrizes preparadas, não modelos finalistas.
`make_key` combina hashes dos DataFrames, configuração de preprocessing, colunas,
anomaly, validação, seed e versão de código. `get_or_compute` carrega um hit ou
calcula e grava atomicamente com ficheiro temporário. A classe mudou de módulo;
o algoritmo da chave e a lógica de persistência mantiveram-se.

`preprocessing_version` continua a usar fontes e versão de sklearn. A lista
`PREPROCESSING_FILES` aponta agora para dez donos reais: `imputation.py`,
`preprocessing.py`, `fold_preprocessing.py`, `feature_transformer.py`,
`validation.py`, `data_loader.py`, `outliers.py`, `feature_selection.py`,
`pipeline_preprocessing.py` e `tune_models.py`. Alterar docstrings também muda
o hash. Um miss após o refactor é esperado e não implica que os resultados
históricos tenham sido apagados. Não se renomearam caches para forçar hits.

### 4.4. Imports, circularidade e serialização

```python
# Antes -> agora (não executar o import antigo nesta branch)
# from src.feature_engineering import add_engineered_features
from src.fold_preprocessing import add_engineered_features
# from src.tuning_validation import make_inner_folds
from src.validation import make_inner_folds
# from src.tuning_cache import TuningCache
from src.tune_models import TuningCache
```

`fold_preprocessing` usa `ImputationPreprocessor`. A implementação de
`TaskPipeline` mantém imports locais dos orquestradores/modelos para evitar a
dependência circular imputation → pipeline → preparação → imputation.
Importar `TuningCache` a partir de `tune_models` passa a carregar também as
dependências desse módulo; não é tão leve como importar o antigo módulo isolado.
Os imports foram verificados, mas terceiros têm de atualizar o ambiente completo.

As classes persistidas do pipeline não mudaram de `__module__`:
`imputation.TaskPipeline`, `imputation.ImputationPreprocessor`,
`fold_preprocessing.NumericFeaturePreprocessor`,
`pipeline_preprocessing.FittedTaskFeatures` e classes de encoding/anomaly.
Um pickle autónomo de uma função movida ou do gestor `TuningCache` pode ainda
referenciar o módulo antigo e falhar. O percurso de gravação inspecionado não
serializa o gestor como modelo; não se promete compatibilidade universal para
artefactos externos ou versões arbitrárias de sklearn/joblib.

## 5. Arquitetura final e relações de execução

```text
etai_group13/
  config.yaml
  requirements.txt
  Project_data/                       # CSVs configurados
  src/                                # 14 Python
    __init__.py
    data_loader.py
    preprocessing.py
    validation.py
    imputation.py
    fold_preprocessing.py
    feature_transformer.py
    outliers.py
    feature_selection.py
    pipeline_preprocessing.py
    models.py
    evaluate_models.py                 # CLI de comparação, ambas as tarefas
    tune_models.py                     # CLI de tuning de Classification
    classification_delivery.py         # CLI train/predict
  experiments/                        # 10 Python; ver secção 7
    analyze_feature_importance.py
    analyze_monthly_drift.py
    audit_models.py
    compare_rolling_calendar.py
    compare_temporal_windows.py
    diagnose_classification_threshold.py
    diagnose_rfecv.py
    diagnose_temporal_folds.py
    evaluate_feature_selection.py
    run_feature_selection.py
  tests/                              # 25 Python; testes e diagnósticos legados
  notebooks/
    classification_modeling.ipynb
    missing_values_analysis.ipynb
    ...                               # outros notebooks preservados
  results/
    README.md                         # inventário atual e proveniência
    organize_results.py               # 1 Python, não corrido neste handoff
    rolling_calendar_2026-12-09_01-52-21/
    tuning_finalist_analysis_*/
    tuning_finalist_holdout_*/
    kaggle_submission*.csv
    ...                               # arquivo de experiências preservado
  docs/
    README.md                         # mapa de navegação
    DEFENSE_GUIDE.md                   # estudo técnico do pipeline
    REFACTOR_HANDOFF.md                # este documento
    classification.md
    imputation.md
    anomaly_score.md
    feature_engineering_selection.md
    temporal_validation.md
    ...
  data/cache/tuning/                  # cache local; não são modelos finais
```

`models/` é o destino configurado de modelos `.joblib`, mas **não existe no
checkout auditado**; não o representamos como diretório entregue. A contagem 50
refere-se a Python versionado: 14 + 10 + 25 + 1, excluindo ambiente virtual/caches.

O grafo real tem controladores e operações repetidas:

```text
run_evaluation
  -> construir estimadores; carregar dados de desenvolvimento; preparar datas
  -> para cada outer fold: FittedTaskFeatures.fit_transform(treino)
       -> imputation -> engenharia/medianas -> elegibilidade da tarefa
       -> encoding/scaling -> anomaly opcional -> seleção de Classification
       -> fit do modelo -> transform da validação -> métricas/relatórios

run_tuning
  -> outer fold -> inner folds -> preparar/cachear matrizes por split
  -> avaliar candidatos -> escolher parâmetros/threshold quando habilitado
  -> fit outer -> score outer

classification_delivery train
  -> perfil congelado -> labels elegíveis antes do início de previsão
  -> TaskPipeline.fit -> guardar estado completo
classification_delivery predict
  -> carregar estado -> validar/ordenar IDs -> transform sem fit
  -> probabilidade -> threshold guardado -> CSV
```

RFECV repete preparação dentro dos seus splits. O cache evita trabalho repetido,
não substitui a fronteira treino/validação. Construir um estimador pode acontecer
antes de carregar dados; não significa que foi treinado antes da preparação.

## 6. Pipeline operacional: cada módulo de `src/`

Os caminhos seguintes apontam para as implementações desta branch. Os outputs
são contratos de funções, não novos resultados gerados para este documento.

### 6.1. `__init__.py` — contexto, etapa 00

[Fonte](../src/__init__.py). Contém o cabeçalho do package e orientação para os
mapas. Não tem um controlador nem executa o pipeline. Não recebe dados nem
produz previsões. O package `src` continua disponível para ambas as tarefas.

### 6.2. `data_loader.py` — etapa 01

[Fonte](../src/data_loader.py). `PROJECT_ROOT` resolve a raiz a partir de
`__file__`; `load_config` lê `config.yaml`. `load_development_data(config)`
devolve transações anteriores a `validation.holdout_year`, mantendo datas ausentes
para o passo determinístico seguinte. Não abre os CSVs de teste/customer.
`load_data(config)` lê os três datasets completos e não é equivalente ao loader
de desenvolvimento. Depende de pathlib, pandas e YAML, não de modelos. O seu
`__main__` imprime um resumo dos dados. Paths externos devem respeitar a raiz;
nem todos os scripts de resultados/cache resolvem paths da mesma forma.

### 6.3. `preprocessing.py` — etapa 02 e helpers partilhados

[Fonte](../src/preprocessing.py). `prepare_rows` prepara datas;
`prepare_model_features` combina extração de datas e exclusões via
`create_date_features`/`select_features`. Exclui IDs e ambos os targets dos
preditores. `fill_structural_missing`, `recover_historical_mean`,
`recover_recency`, `recover_categorical_missing`, `clean_spend_365d`,
`clean_prior_max_purchase_value` e `clean_historical_gaps` mantêm regras de domínio.
Há helpers legados de fit/apply de imputers, preservados sem apagar por aparente
redundância. Recebe/devolve DataFrames e estado ajustado quando aplicável; usa
pandas/NumPy/sklearn, sem depender de um controlador de modelação.
Classification e Regression partilham estes helpers, respeitando a configuração.

### 6.4. `validation.py` — etapa 03

[Fonte](../src/validation.py). `temporal_split` devolve cópias de treino/validação;
`temporal_cv` gera `(ano, treino, validação)`; `make_inner_folds` devolve uma lista
de dicionários com treino, validação e limites. Depende de pandas e valida datas,
índices, janelas e horizonte. É reutilizável, não um treino/CLI. Ambas as tarefas
usam outer CV; tuning-inner desta branch serve a pesquisa de Classification.
O import antigo de inner folds é incompatível até ser atualizado.

### 6.5. `imputation.py` — etapa 04 e `TaskPipeline`

[Fonte](../src/imputation.py). `ImputationPreprocessor.fit/transform` aprende
doadores, estatísticas e histórico permitido, distinguindo ausência estrutural
de ausência inesperada. Usa os helpers determinísticos de preprocessing e os
encoders nas experiências. `TaskPipeline.fit/predict` contém features ajustadas,
modelo e configuração; usa `FittedTaskFeatures` e `models` através de imports
locais. Recebe linhas raw com labels no fit; predict aceita inputs sem targets.
Classification devolve probabilidades, não labels; Regression devolve valores
não negativos. Os targets não entram na imputação de preditores.

`candidates`, `candidate_config`, `select`, `run` e `main` preservam também a
comparação de imputation, com seleção por tarefa/tolerâncias declaradas. O módulo
não foi partido só para tirar um runner embutido. Essa experiência não é parte
automática de cada previsão. As classes ficaram no mesmo caminho de serialização.

### 6.6. `fold_preprocessing.py` — etapa 05

[Fonte](../src/fold_preprocessing.py). Junta as quatro funções movidas e
`NumericFeaturePreprocessor`/`prepare_numeric_fold`. Entrada: frames e config;
saída: features numéricas preparadas e estado aprendido no treino. Depende de
`ImputationPreprocessor` e das bibliotecas de fórmulas/calendário. A tarefa é
transportada no preprocessor; as fórmulas atuais não receberam as extensões de
Regression observadas noutras branches. Métodos fit/transform e paths da classe
mantêm-se; os imports de funções mudaram, conforme secção 4.

### 6.7. `feature_transformer.py` — etapa 06

[Fonte](../src/feature_transformer.py). `prepare_feature_frame` obtém a schema;
`fit_feature_transformer` devolve transformer e nomes; `apply_feature_transformer`
aplica o contrato ajustado. `RareCategoryEncoder`, `FrequencyEncoder` e o helper
`_GroupedCategories` aprendem agrupamento/frequências apenas do treino. A estratégia
de encoding e scaling depende da configuração. Usa `preprocessing.prepare_model_features`
e sklearn. Entrada DataFrame, saída matriz nomeada com schema estrita; labels e
IDs ficam excluídos. Partilhado entre tarefas; classes mantidas para persistência.

### 6.8. `outliers.py` — etapa 07, opcional

[Fonte](../src/outliers.py). `AnomalyScore`, `anomaly_settings`,
`build_anomaly_scorer` e `add_anomaly_score` acrescentam um score de anomalia.
Não eliminam observações. Ajustam detector no treino e aplicam-no a queries.
O default atual é `none`; há Isolation Forest e LOF disponíveis. `compare_methods`
mantém o runner de comparação embutido, com dependências locais do avaliador.
Entrada features numéricas, saída features com uma coluna extra quando ativa.
Ambas as tarefas podem usar o detector; Regression usa a população elegível
definida pelo orquestrador. A classe não foi movida.

### 6.9. `feature_selection.py` — etapa 08

[Fonte](../src/feature_selection.py). `select_mrmr`, `select_rfecv`,
`select_boruta`, `select_logistic_l1` e `run_feature_selection` produzem decisões
por coluna; `apply_consensus_selection` aplica votos ajustados a ambas as matrizes.
O consenso é de **rejeição**, não simplesmente interseção dos conjuntos selecionados.
RFECV usa `temporal_inner_splits` e volta a ajustar preparação/encoding/anomaly
no treino de cada split, por meio de `fold_preprocessing`, `feature_transformer`
e `outliers`. Inputs incluem X, y, datas e raw training fold. Nesta branch a
seleção supervisionada é de Classification; Regression não a executa. As branches
paralelas alteram este contrato, devendo ser integradas semanticamente.

### 6.10. `pipeline_preprocessing.py` — orquestrador O1

[Fonte](../src/pipeline_preprocessing.py). `FittedTaskFeatures` faz deepcopy da
config, ajusta preparação numérica no treino e depois define elegibilidade.
Classification exige label binária; Regression usa returners com spending conhecido.
Encoding/scaling/anomaly ajustam-se na população supervisionada elegível;
seleção só ocorre para Classification. `fit_transform` devolve a matriz elegível
e guarda índices/colunas; `transform` conserva todas as linhas de query e aplica
nomes selecionados sem refit. Depende dos módulos 05–08. É partilhado pelo
avaliador, tuning e `TaskPipeline`, evitando percursos de features divergentes.

### 6.11. `models.py` — etapa 09

[Fonte](../src/models.py). `build_models` constrói estimadores ativados e faz
dispatch para `build_regression_models`; não treina. Registos ligam nomes da config
a classes sklearn/boosters. `oblique_random_forest` usa bagging de pipelines de
SparseRandomProjection + DecisionTreeClassifier; não é um novo algoritmo próprio
de otimização de hiperplanos. `with_target_transform` envolve regressores para
comparações euro/log na avaliação. Inputs são config e overrides; outputs são
estimadores não ajustados. O refactor não mudou registos, seeds ou parâmetros.

### 6.12. `evaluate_models.py` — controlador 10

[Fonte](../src/evaluate_models.py). `run_evaluation` e
`run_regression_evaluation` usam development loader, outer CV,
`FittedTaskFeatures` e `models`. `evaluate_predictions` calcula F1, precision,
recall, AP/`pr_auc` e ROC-AUC; regressão usa
`evaluate_regression_predictions`, `_rmse`, `_pearson` e métricas configuradas.
`save_results` grava scores/configuração; não guarda um modelo de produção.
Entrada config/dados de desenvolvimento; saída relatórios por fold e resumo.
CLI: `python -m src.evaluate_models --task classification` ou `--task regression`.
São comandos que treinam/comparam modelos: não foram corridos para este handoff.

### 6.13. `tune_models.py` — controlador 11

[Fonte](../src/tune_models.py). `prepare_matrices`, `get_cached_matrices`,
`TuningCache` e `preprocessing_version` gerem preparação por split.
`validate_search_space`, `make_candidates`, `suggest_optuna_parameters`,
`search_parameters` e `select_regularized_trial` implementam as políticas de
pesquisa; `optimize_threshold` usa previsões inner, não resultados outer.
`configure_regularization` distingue pesquisa constrained e finalist analysis.
`run_tuning` controla outer/inner e escreve resultados; `run_all_tuning` mantém
o batch histórico. Depende de data loader, validação, modelos e O1.
Este controlador é de Classification, não um tuning final de Regression.
`--exploratory-holdout` é explícito e exige `--finalist-analysis`; o modo normal
exclui 2024. Importar o gestor de cache mudou para este módulo.

### 6.14. `classification_delivery.py` — controlador 12

[Fonte](../src/classification_delivery.py). `delivery_config` copia config e
aplica perfil `legacy`/`finalists`; `train_classifier` ajusta `TaskPipeline` nos
labels disponíveis antes do início da previsão; `model_path` resolve o artefacto;
`write_atomic` protege a gravação. `write_submission` carrega o pipeline, valida
IDs, ordena segundo sample e aplica o threshold guardado às probabilidades.
`main` expõe `train` e `predict`. Depende de data loader, preprocessing e
`imputation.TaskPipeline`. Não é um serviço web nem uma entrega de Regression.
O nome do módulo, perfis, opções e classes persistidas foram preservados.

## 7. Scripts experimentais: mapeamento, finalidade e comandos

Todos os movimentos são `src/<nome>.py` → `experiments/<nome>.py`, sem cópias.
Os comandos são executados da raiz com ambiente e dados instalados. A tabela
documenta como executar; **não indica experiências repetidas neste handoff**.

| Caminho antigo → novo | Investigação e razão para separar | Inputs/outputs principais | Comando |
| --- | --- | --- | --- |
| `src/diagnose_temporal_folds.py` → [experiments/diagnose_temporal_folds.py](../experiments/diagnose_temporal_folds.py) | E03.1; composição temporal e drift, não transformação operacional | Config/dados; `temporal_diagnostics_*/fold_summary.csv`, `numeric_drift.csv` | `python -m experiments.diagnose_temporal_folds` |
| `src/compare_temporal_windows.py` → [experiments/compare_temporal_windows.py](../experiments/compare_temporal_windows.py) | E03.2; compara políticas expanding/sliding | Config/dados/modelo; `temporal_window_comparison_*/strategy_results.csv`, `strategy_summary.csv`, `fold_comparison.csv` | `python -m experiments.compare_temporal_windows` |
| `src/compare_rolling_calendar.py` → [experiments/compare_rolling_calendar.py](../experiments/compare_rolling_calendar.py) | E05.1; quatro ofertas de features, não etapa obrigatória de treino | Configs por variante; `rolling_calendar_*/fold_results.csv`, `comparison.csv`, `selected_new_features.csv`; suporta `--resume` e `--workers` | `python -m experiments.compare_rolling_calendar` |
| `src/run_feature_selection.py` → [experiments/run_feature_selection.py](../experiments/run_feature_selection.py) | E08.1; regista decisões de seletores | Treinos temporais/config; `feature_selection_*/selection_<ano>.csv`, `selection_all_folds.csv`, `feature_stability.csv` | `python -m experiments.run_feature_selection` |
| `src/evaluate_feature_selection.py` → [experiments/evaluate_feature_selection.py](../experiments/evaluate_feature_selection.py) | E08.2; compara thresholds de rejeição/modelos | `consensus_models_*/consensus_models_cv.csv`, `consensus_models_summary.csv`, `removed_features.csv`, `selection_votes.csv` | `python -m experiments.evaluate_feature_selection` |
| `src/diagnose_rfecv.py` → [experiments/diagnose_rfecv.py](../experiments/diagnose_rfecv.py) | E08.3; RFECV histórico sklearn sobre matriz outer-prepared | `rfecv_diagnostics_*/rfecv_scores_<ano>.csv`, `rfecv_diagnostics_summary.csv`; não é o seletor atual com inner preprocessing independente | `python -m experiments.diagnose_rfecv` |
| `src/analyze_feature_importance.py` → [experiments/analyze_feature_importance.py](../experiments/analyze_feature_importance.py) | E10.1; permutation/native importance histórico | Config/modelos; `feature_importance_*/feature_importance_by_fold.csv`, `fold_performance.csv`, `feature_importance_stability.csv` | `python -m experiments.analyze_feature_importance` |
| `src/diagnose_classification_threshold.py` → [experiments/diagnose_classification_threshold.py](../experiments/diagnose_classification_threshold.py) | E10.2; sensibilidade e calibração descritiva | `threshold_diagnostics_*/fold_metrics.csv`, `threshold_sensitivity.csv`, `calibration_by_fold.csv`, `validation_predictions.csv` | `python -m experiments.diagnose_classification_threshold` |
| `src/analyze_monthly_drift.py` → [experiments/analyze_monthly_drift.py](../experiments/analyze_monthly_drift.py) | E10.3; agrega previsões guardadas por mês | Consome CSV de previsões resolvido por `find_predictions_file`; escreve `monthly_drift_*/monthly_drift.csv` | `python -m experiments.analyze_monthly_drift` |
| `src/audit_models.py` → [experiments/audit_models.py](../experiments/audit_models.py) | E10.4; inspeciona scores guardados e, opcionalmente, features atuais | Um CSV explícito; imprime tabelas sem escrever resultados | `python -m experiments.audit_models --results results/2026-11-28_13-00-22-945575/classification_cv.csv --scores-only` |

Não são módulos chamados automaticamente pelo pipeline operacional. A seleção
operacional continua a ser `src.feature_selection.run_feature_selection`, que não
é o runner homónimo em `experiments/`. Monthly drift pode descobrir a previsão
histórica mais recente conforme o seu código; essa política foi preservada, mas
**o auditor de modelos não faz descoberta automática**.

`tests/` verifica contratos/assertions; `experiments/` investiga métodos e produz
evidência. Quatro `tests/check_*.py` legados continuam como diagnósticos manuais:
não foram movidos nesta alteração. Os runners embutidos de imputation/outliers
também ficaram nos módulos operacionais para não fragmentar novamente as classes.

Os comandos antigos `python -m src.<runner>` e os imports correspondentes deixam
de existir. `python experiments/ficheiro.py` não é a invocação suportada: usar
module mode põe a raiz no import path. Os scripts continuam um nível abaixo da
raiz; os cálculos existentes com `__file__.parents[1]` mantêm-se válidos.

Windows multiprocessing: `compare_rolling_calendar.evaluate_variant` permanece
uma função de topo importável e `main` está protegido por `if __name__ == '__main__'`.
O checkpoint de migração testou dois workers reais com spawn e fixtures de resume.
Não acrescentar trabalho de treino no import do módulo ao integrar alterações.

## 8. Navegação e documentação para a defesa

Os cabeçalhos usam **00–12**, **O1** e IDs **E**. Representam responsabilidades:
carregamento, preparação, splits, imputation, engenharia, encoding, anomaly,
seleção, modelos, avaliação, tuning e delivery. O1 coordena 04–08; E identifica
estudos relacionados. Não são nomes físicos de ficheiros nem uma ordem de imports.

O [mapa](README.md) mostra relações de fit/transform e os entry points.
O [DEFENSE_GUIDE](DEFENSE_GUIDE.md) aprofunda implementação, fórmulas, populações,
configuração, alternativas realmente experimentadas e perguntas de defesa.
As docstrings explicitam entradas/saídas, por que se ajusta estado no treino,
e as diferenças entre score, labels e target monetário. Este handoff explica a
evolução e as implicações para integração; não substitui estudar o guia e o código.

Todos devem conseguir seguir um exemplo raw → preparação → seleção → modelo →
threshold → previsão, explicar o que é repetido por fold e identificar que
resultados sustentam uma decisão. A divisão de tempo entre alunos não deve criar
proprietários exclusivos de uma etapa. Um baixo gap não prova ausência de
overfitting e um nome de feature não constitui uma explicação causal.

## 9. Classification: autoria, PR #12 e percurso completo

Merge confirmado: `9ee7c78eedbca23a268932789a95674f33013512`, título
`Merge pull request #12 from brunophenriques/pinho-classification-modelling`.
Commit de modelação de Pinho: `ebc583e52d31ccd3c40ff442972491f63db133ec`,
`Finalize classification modelling and Kaggle submissions`.
O [relatório de Classification](classification.md) e o
[notebook executado](../notebooks/classification_modeling.ipynb) são as fontes.
PR #12 finaliza/complementa estudos anteriores do grupo; a engenharia já tinha
contributos de Joana e as comparações anteriores não devem ser todas atribuídas
ao refactor ou exclusivamente a um único commit de Pinho.

1. **Target e população:** prever `repeat_purchase_90d` por compra. Os preditores
   excluem IDs e labels, usando apenas informação disponível à compra.
2. **Preparação:** correções de domínio, ausência estrutural, histórico estritamente
   anterior, imputation, engenharia e encoding ajustados por treino.
3. **Comparação inicial:** 11 classificadores mais dummy em 2020–2023, expanding,
   embargo de 90 dias, threshold 0.50. RF lidera F1 médio 0.7381; dummy 0.7097.
   O valor elevado do dummy mostra por que F1 isolado precisa de contexto.
4. **Features:** sete candidatos originais; estudos posteriores oferecem mais seis
   médias/calendário. Retenção varia por fold. Oferecer 13 não significa usar 13.
   mRMR, RFECV, Boruta e Logistic L1 participam no consenso de rejeição.
5. **Tuning:** Optuna/TPE e inner CV escolhem parâmetros dentro do treino outer.
   Estudos constrained usam regras de teto/gap; finalist analysis maximiza inner F1.
   Nos cinco finalistas, foram tentadas 15 configurações por modelo/ano.
6. **Regularização:** profundidade/folhas/boosting/coefficient regularization
   reduzem gaps, comparados com baselines das mesmas features. Não comparar um
   baseline de sete candidatos com um tuned de treze como se só mudassem parâmetros.
7. **Thresholds:** a experiência posterior testa 0.20–0.80 com passo 0.025 em
   inner validation. RF chega a 0.7471 de F1 outer médio; Logistic Regression a
   0.7391, com gap menor. Um threshold muda precision/recall/F1, não a ordenação
   das mesmas probabilidades usada por AP/ROC-AUC.
8. **2024:** cinco modelos comparados em 757 compras, com 5.403 elegíveis para treino.
   Inner selection precede 2024, mas o ano já tinha sido consultado: o follow-up
   é exploratório, não validação final intocada.
9. **Refit/Kaggle:** 6.469 labels elegíveis antes de 24-05-2025; persistir o pipeline
   completo e produzir 986 labels em sample order. Incluir antigos dados holdout
   no refit final não cria um novo score independente.

| Finalista | Threshold congelado | F1 2024 exploratório | Public Kaggle reportado |
| --- | ---: | ---: | ---: |
| Histogram Gradient Boosting | 0.450 | 0.7906 | 0.78802 |
| Logistic Regression | 0.425 | 0.7836 | 0.79136 |
| CatBoost | 0.450 | 0.7824 | 0.80303 |
| Random Forest | 0.425 | 0.7807 | 0.77750 |
| Oblique Random Forest | 0.500 | 0.7758 | 0.76530 |

**Empresa:** regularized Logistic Regression, pelo compromisso de generalização,
gap e acessibilidade de coeficientes, não por liderar todos os F1. **Kaggle entre
os cinco finalistas:** CatBoost. O anterior oblique 0.81025 é outra configuração
e ronda, com preocupações de overfitting. Não é o score do oblique finalista.
Coeficientes acessíveis não equivalem a uma análise de explainability concluída.

O refactor atualizou owners/imports e documentação desta implementação. Não
implementou os modelos, não mudou a escolha dos finalistas e não gerou novos
resultados de PR #12. A reprodução temporária CatBoost registada no primeiro
checkpoint é um check histórico de equivalência, não uma substituição dos CSVs.

## 10. Auditoria de resultados e correção do auditor

### 10.1. Inventário verificado e finalidade de cada família

O [inventário de resultados](../results/README.md) lista mais diagnósticos e
artefactos. Os caminhos seguintes existem no snapshot; um `*` agrupa famílias
históricas, não autoriza juntar experiências.

| Evidência | Localização | Leitura correta |
| --- | --- | --- |
| Comparação original | [classification_cv.csv](../results/2026-11-28_13-00-22-945575/classification_cv.csv) e sibling `classification_summary.txt` | Baseline original; F1/AP/ROC-AUC por fold e parâmetros no resumo |
| Rerun e ablação de features | [fold_results.csv](../results/rolling_calendar_2026-12-09_01-52-21/fold_results.csv), `comparison.csv`, `selected_new_features.csv`, quatro `*_config.yaml` | 192 linhas; manter variantes separadas; XGBoost original 0.7134 e rerun 0.7121 são registos diferentes |
| Experiência anterior de features | [comparison.csv de dezembro 4](../results/rolling_calendar_2026-12-04_12-45-35/comparison.csv) | Outro run, não parte indiferenciada do rerun posterior |
| Tuning histórico | [historical_tuning_train_validation.csv](../results/historical_tuning_train_validation.csv) e `results/tuning_*/{outer_results.csv,trials.csv,comparison_summary.csv,tuning_summary.txt}` | Replay de 36 linhas e searches anteriores; separar métodos/thresholds |
| Constrained regularization | `results/tuning_regularization_2026-12-09_02-48-18-764757/`, `...02-49-33-415139/`, `...02-51-06-096289/` | Política constrained distinta de finalist analysis |
| Votos/consenso | `results/feature_selection_*/`, `results/consensus_comparison_2026-11-24_18-44-46-681227/`, `results/consensus_models_2026-11-24_18-54-13-520084/` | Decisões por fold, estabilidade, removidas e métricas; não explicações finais |
| Imputation | [imputation_summary.txt](../results/imputation_selection/imputation_summary.txt), `scores.csv`, `selected.json`, `config_snapshot.yaml` e arquivo `previous_24_combinations/` | Evidência por tarefa; não recomendação final de Regression |
| Diagnósticos temporais | `results/temporal_diagnostics_2026-11-24_21-19-21-464333/`, `results/temporal_window_comparison_2026-11-24_22-50-43-681526/` | Embargo, drift, janelas e métricas de calibração |
| Threshold/calibração/drift | `results/threshold_diagnostics_2026-11-24_22-07-41-158504/`, `results/monthly_drift_2026-11-24_22-34-48-923226/` | Estudos anteriores, não os thresholds finalistas |
| Importance/RFECV/anomaly | `results/feature_importance_2026-11-24_21-49-50-061826/`, `results/rfecv_diagnostics_2026-11-24_13-46-33/`, `results/outliers_classification/` | Diagnósticos preservados, pressupostos próprios |
| Ablations de RF | Notebook, secção exploratory follow-up | Sem engineered features: F1 0.7431; class weights balanced: 0.7201, contra 0.7381; não reeleger finalistas com estes valores |

Cada diretório finalista abaixo contém `outer_results.csv`, `comparison_summary.csv`,
`trials.csv` e `tuning_summary.txt`:

| Modelo | Development, threshold 0.50 | Follow-up 2024, threshold 0.50 |
| --- | --- | --- |
| RF | [tuning_finalist_analysis_2026-12-09_03-28-01-070092](../results/tuning_finalist_analysis_2026-12-09_03-28-01-070092/outer_results.csv) | [tuning_finalist_holdout_2026-12-09_03-29-13-856936](../results/tuning_finalist_holdout_2026-12-09_03-29-13-856936/outer_results.csv) |
| Oblique RF | [tuning_finalist_analysis_2026-12-09_03-29-35-168661](../results/tuning_finalist_analysis_2026-12-09_03-29-35-168661/outer_results.csv) | [tuning_finalist_holdout_2026-12-09_03-31-09-727458](../results/tuning_finalist_holdout_2026-12-09_03-31-09-727458/outer_results.csv) |
| HGB | [tuning_finalist_analysis_2026-12-09_12-54-54-664755](../results/tuning_finalist_analysis_2026-12-09_12-54-54-664755/outer_results.csv) | [tuning_finalist_holdout_2026-12-09_12-55-22-761772](../results/tuning_finalist_holdout_2026-12-09_12-55-22-761772/outer_results.csv) |
| CatBoost | [tuning_finalist_analysis_2026-12-09_12-55-32-106430](../results/tuning_finalist_analysis_2026-12-09_12-55-32-106430/outer_results.csv) | [tuning_finalist_holdout_2026-12-09_12-56-41-905645](../results/tuning_finalist_holdout_2026-12-09_12-56-41-905645/outer_results.csv) |
| Logistic | [tuning_finalist_analysis_2026-12-09_12-57-01-967165](../results/tuning_finalist_analysis_2026-12-09_12-57-01-967165/outer_results.csv) | [tuning_finalist_holdout_2026-12-09_12-57-10-013689](../results/tuning_finalist_holdout_2026-12-09_12-57-10-013689/outer_results.csv) |

As comparações com inner-selected thresholds são outputs guardados nas células
12 e 14 do notebook (índices globais de células, a partir de zero). Não procurar
esses scores como linhas adicionais nos CSVs fixed-0.50. A auditoria anterior
confirmou as médias F1 dos dez resumos contra as respetivas linhas outer.

As oito submissões são cinco
`results/kaggle_submission_finalists_<modelo>.csv`, mais
`results/kaggle_submission.csv`, `results/kaggle_submission_catboost.csv` e
`results/kaggle_submission_oblique_random_forest.csv`. Contêm labels, não truth
Kaggle ou probabilidades. Os scores públicos da secção 9 são evidência reportada,
não recalculada a partir de CSV nem consultada em direto nesta tarefa.

`results/experiment_index.csv` e `organization_manifest.json` são registos de uma
organização anterior: os 50 destinos listados não resolvem neste checkout.
Mantiveram-se para proveniência; não servem como índice completo de PR #12.
O README atual explica os antigos paths `baselines/`, `tuning/` e
`sliding_tuning_analysis/`, ausentes. Não se executou o reorganizador para os recriar.

### 10.2. Por que o auditor tinha de mudar

O auditor esperava `results/classification_cv.csv`. Esse ficheiro não existe na
raiz de resultados, mas há CSVs válidos em pastas de experiências. Não faltavam
resultados por faltar esse path. Escolher automaticamente o mais recente seria
arriscado: poderia escolher outro baseline, uma variante, um subset de modelos
ou uma metodologia diferente. Pivotar múltiplas variantes por `(fold, model)`
também cria duplicados; fazer uma média silenciosa perderia a proveniência.

Agora `run_audit(results_path, *, scores_only=False)` e a CLI exigem uma escolha
explícita. O auditor valida `fold`, `model`, `pr_auc`, `roc_auc`, `f1`, rejeita
frames vazios, keys missing, duplicados, scores não numéricos/não finitos/fora de
[0, 1], e imprime o path absoluto. Não relabela `outer_year` como `fold`, não
agrega variantes e não cria CSVs. Valores adicionais no ficheiro mantêm-se sem
ser interpretados como novas configurações.

```powershell
.\.venv\Scripts\python.exe -B -m experiments.audit_models --results results/2026-11-28_13-00-22-945575/classification_cv.csv --scores-only
.\.venv\Scripts\python.exe -B -m experiments.audit_models --results results/rolling_calendar_2026-12-09_01-52-21/baseline/2026-12-09_01-58-07-292679/classification_cv.csv --scores-only
```

São exemplos de seleção inequívoca do original e do rerun baseline. Passar o
`fold_results.csv` combinado de rolling/calendar é intencionalmente rejeitado.
Os 32 CSVs compatíveis foram novamente auditados em modo read-only neste handoff.

`--scores-only` não carrega config nem dados raw, nem ajusta preparação. Sem a
flag, os cálculos antigos de features continuam: loader completo, primeiro fold
da config atual e contagem original/encoded. Esse output está separado como
**CURRENT-CONFIG FEATURES**, não é reconstrução do estado histórico do CSV escolhido.
Não treina um classificador. A nova interface exige atualizar callers externos
que antes chamavam `run_audit()` sem argumentos.

## 11. Reprodutibilidade e artefactos

| Objeto | Disponibilidade/contrato | O que não demonstra |
| --- | --- | --- |
| CSV/TXT/YAML/JSON versionados | Experiências e proveniência em `results/`, preservadas | Que qualquer ambiente reproduz todos os valores sem diferenças |
| Submissões Kaggle CSV | Oito ficheiros, 986 labels cada; ordem conforme sample | Score público ou estado do modelo que as gerou |
| Pipeline `.joblib` de delivery | Destino `models/classification_finalists_<modelo>.joblib`; ignorado por Git; ausente localmente | Não está disponível só por existir uma submissão |
| Cache de matrizes | `data/cache/tuning/`, chave dependente de dados/config/fontes | Não é um classificador ajustado nem prova de equivalência entre versões |
| Fixtures/modelos temporários históricos | Registos de checks anteriores no guia | Não são os binários finais originais distribuídos no checkout |

Os comandos de reprodução são implementados, mas não executados nesta tarefa:

```powershell
# Treina e grava um artefacto; predict grava a submissão correspondente.
# Só correr numa reprodução planeada, após preservar outputs existentes.
.\.venv\Scripts\python.exe -m src.classification_delivery train --profile finalists --model catboost
.\.venv\Scripts\python.exe -m src.classification_delivery predict --profile finalists --model catboost
# Recomendação para a empresa: o mesmo perfil com --model logistic_regression.
```

Outros nomes válidos: `hist_gradient_boosting`, `random_forest`,
`oblique_random_forest`. O perfil default é `legacy`; `finalists` exige `--model`.
O modelo guarda configuração/threshold, imputers, engenharia, encoding/scaling,
seleção e estimador. Predict usa o threshold guardado e alinha IDs com o sample;
não refaz seleção nem exige targets. O output é
`results/kaggle_submission_finalists_<modelo>.csv`.

Pré-requisitos: ambiente/dependências e dados configurados, modelo compatível
restaurado ou treino explícito, diretório de execução raiz. Training/predict
escrevem nos paths configurados e podem substituir outputs desse modelo; não
devem ser usados como simples smoke test de uma branch com resultados protegidos.
Não foram autorizados nem corridos aqui. O CLI foi inspecionado; a reprodução
completa mais recente continua a ser evidência histórica, não fresca.

## 12. Testes e verificações: passado, presente e limites

### 12.1. Evidência histórica registada

Fonte principal: [secção 17 do guia](https://github.com/brunophenriques/etai_group13/blob/9caa3e7f0ff422c255de22dd13793704a58b851d/docs/DEFENSE_GUIDE.md#17-verification-compatibility-and-limitations),
incluindo versões acessíveis por `git show <commit>:docs/DEFENSE_GUIDE.md`.
São registos de execução, não logs imutáveis anexados a todos os artefactos.

| Fase | Verificações registadas | Alcance / limite |
| --- | --- | --- |
| Base pré-refactor | 44 testes e dois subtests no checkpoint estrutural | PR #12 menciona 44 testes; não confundir esse texto com a nossa reexecução |
| `b354d9a` | 47 testes e dois subtests; sete módulos standalone | Três casos adicionais vieram da parametrização do fingerprint; não são três algoritmos novos |
| `b354d9a` | Seleção e 12 classificadores em quatro folds comparados com referência pré-refactor | Matrizes/labels e métricas controladas iguais; probabilidades com tolerância absoluta 1e-12 |
| `b354d9a` | Cinco pipelines de referência carregados; labels iguais; RF diferença máxima 3.33e-16 | São fixtures capturadas antes do refactor, não quaisquer binários históricos |
| `b354d9a` | CatBoost train/save/reload/predict temporário em 6.469 linhas, CSV de 986 linhas byte-for-byte igual | Reprodução local histórica; não verifica leaderboard público |
| `09d0554` | 47 testes e dois subtests; quatro standalone; comparação AST sem docstrings | Confirma fase documental; hashes de cache continuam a mudar com texto |
| `42f5ba8` | 47 testes e dois subtests; sete standalone; 14 módulos core byte-for-byte iguais | Verifica o movimento, não que todas as experiências foram retreinadas |
| `42f5ba8` | Nove main bodies com fixtures e trabalho caro substituído; 22 CSVs iguais; rolling/calendar com dois Windows spawn workers e resume, mais três CSVs iguais | 25 tabelas controladas; não resultados novos de investigação nem treino integral das quatro variantes |
| `42f5ba8` | Quatro matrizes de folds e cinco pipelines restaurados equivalentes | Separar persistência controlada de modelos finais disponíveis agora |
| `c930555` | 56 testes e dois subtests; nove casos do auditor repetidos | Inclui contratos partilhados de Classification/Regression e novo input handling |
| `c930555` | 32 CSVs auditados, dez resumos F1 consistentes, oito submissões válidas, 243 ficheiros protegidos intactos | Schema/integridade não prova reprodução numérica por novo treino |

Os sete standalone documentados são `tests.test_full_temporal_preprocessing`,
`tests.test_outliers`, `tests.test_inner_cv`, `tests.test_imputation_contract`,
`tests.test_sliding_window`, `tests.test_tuning_cache` e
`tests.test_categorical_temporal_safety`. Cobrem ambas as tarefas onde aplicável,
fit dentro do treino, persistence, masks e boundaries; não completam Regression.

**Limitações históricas que não devem desaparecer do relato:**

- Uma comparação inicial com tolerância zero falhou por roundoff de RF. A
  tolerância adotada foi 1e-12 para probabilidades e igualdade exata para labels.
- A própria referência pré-refactor não reproduziu 44 de 240 métricas do run
  December four-variant, maior diferença aproximada 0.02242, incluindo HGB,
  XGBoost, LightGBM e algumas métricas probabilísticas Logistic. A causa não foi
  estabelecida. Não atribuir sem evidência a uma biblioteca/threading nem dizer
  que todos os scores históricos foram reproduzidos.
- Assertions legadas de recuperações (194 means, 192 recencies) referem-se ao
  CSV completo. No subset development observaram-se 178 e 166; as diferenças
  também ocorreram com a base inalterada. Não se reescreveram expectativas nem
  se usou o holdout para as ajustar.
- `diagnose_rfecv` é um diagnóstico antigo sobre matriz outer-prepared; não
  estabelece a segurança do seletor atual com refit por inner split.

### 12.2. Verificações independentes deste handoff

| Check executado agora | Resultado | Limite |
| --- | --- | --- |
| Branch, Git log, merge-base, diffs e refs remotos | Base `9ee7c78`, quatro commits técnicos próprios; `main` remota não avançou; heads de Regression registados | Estado observado, não garantia sobre commits futuros |
| Pytest restrito a `-k saved_score_audit` | **9 passed, 26 deselected**, 18.62 s | Sem treino/model selection; os 56 testes históricos não foram repetidos |
| Auditor sobre CSVs existentes | **32 CSVs** com schema e keys inequívocos passaram `scores_only=True` | Apenas leitura/pivots/validação, sem reconstruir o run |
| Conteúdo de resultados protegido versus `origin/main` | **243 ficheiros iguais**, considerando line endings de Git | Exclui apenas `results/README.md`, alterado antes como documentação |
| AST de definições movidas/operacionais | 115 antes, 115 depois, zero em falta; diferenças esperadas descritas abaixo | Não prova ambiente numérico ou compatibilidade de artefactos externos |
| Notebook Classification | 20 células, outputs guardados iguais à base | Não executado de novo |
| Disponibilidade de modelos | `models/` continua ausente | Não há previsão final nem serialização de delivery verificadas agora |
| Imports/CLI e referências deste documento | **24 módulos** compilam/importam; **cinco CLI help checks** passam; links locais e hashes completos resolvem | Não executa runners de investigação |

Os cinco `--help` executados foram `src.classification_delivery`,
`src.evaluate_models`, `src.tune_models`, `experiments.compare_rolling_calendar`
e `experiments.audit_models`. Os exemplos de treino, investigação, instalação,
checkout e integração foram revistos quanto às opções/paths no código e Git,
mas não executados: fazê-lo excederia uma validação documental sem treino nem
mudança de working tree. A publicação autorizada é a única operação remota de
escrita prevista; o seu resultado é confirmado na entrega após o push normal.

A comparação AST verificou **115 definições de topo antes e 115 depois**, sem
definições em falta. Excluindo docstrings e normalizando apenas os três imports
relocados, 113 são estruturalmente iguais. As duas diferenças esperadas são
`find_predictions_file` (texto da instrução de comando) e `run_audit` (interface
aprovada). Esta análise compara sintaxe executável, não é uma prova formal de
igualdade de ambientes, resolução de todos os imports externos ou resultados de
qualquer pickle. Corrobora a preservação das implementações operacionais.

Foram confirmadas as 20 células e os outputs do notebook iguais à base. O diff
é de imports; o notebook não foi executado. Os ficheiros protegidos de resultados
foram comparados ao Git com normalização de line endings, como se aplica no
checkout Windows. A documentação é a única alteração em `results/` na branch.

### 12.3. Não executado nesta tarefa

Não se repetiram os 56 testes completos, os standalone que ajustam modelos,
o controlo numérico dos 12 classificadores, os testes Windows spawn, treinos
finalistas, notebooks, tuning, submissões, leaderboard ou experiências de
Regression remota. Os resultados da secção 12.1 permanecem históricos.
O aggregate `python -m tests` inclui loaders/checks full-data e não equivale a
pytest; unrestricted `pytest tests` pode importar verificações legadas do holdout.
Usar a lista explícita de [tests/README.md](../tests/README.md).

## 13. Compatibilidade com Regression e desenvolvimento paralelo

### 13.1. Comparação remota read-only, sem mudar de branch

Foram obtidos refs remotos com `git fetch` e lidos commits/diffs via `git show` e
`git diff`. Isso atualiza referências de tracking, não a branch de trabalho de
um colega. Nenhuma destas branches foi checkout, modificada, fundida ou publicada:

| Branch remota inspecionada | Commit observado | Estado relativo a este refactor |
| --- | --- | --- |
| `origin/beatriz-regression-analysis` | `efa0c9b3eb0a9c26f8e1abd7a4a688cf294bb48f` | Base comum PR #12, alterações próprias não integradas |
| `origin/joana--regression-data-quality-and-features` | `efa0c9b3eb0a9c26f8e1abd7a4a688cf294bb48f` | Mesmo snapshot que analysis nesta inspeção |
| `origin/beatriz-regression-tuning` | `43b6abed4a7603aeda57b6215a665848bd080195` | Inclui extensões anteriores e tuning próprio adicional |

Os três têm como merge-base com esta branch
`9ee7c78eedbca23a268932789a95674f33013512`. A existência de novo trabalho remoto
não implica que esteja já disponível neste checkout. O guia atual descreve a
implementação desta branch; após futura integração terá de ser atualizado.

### 13.2. Riscos concretos, não apenas hipotéticos

| Área | Alteração observada nas branches de Regression | Ação futura necessária |
| --- | --- | --- |
| `src/feature_engineering.py` | Acrescenta `_enabled_features`, argumentos `task=None`, `regression_features` e fórmulas específicas | A origem foi eliminada aqui: portar essas alterações para `fold_preprocessing.py`, não restaurar cegamente o ficheiro antigo |
| `src/fold_preprocessing.py` | Passa `self.task` às funções de engenharia | Conciliar com as funções agora no mesmo módulo; manter assinaturas/semântica novas de Regression |
| `src/pipeline_preprocessing.py` | Ativa seleção também em Regression sobre `log1p(spend)` e altera a gestão da config | Reconciliar metodologia e testes com os autores; não conservar só a versão Classification ou só docstrings |
| `src/run_feature_selection.py` | Acrescenta CLI `--task`, percurso Regression e prefixo dos outputs | Rename/modify: transportar a funcionalidade para `experiments/run_feature_selection.py` e atualizar os comandos |
| `src/tune_regression.py` (só tuning) | Novo controlador; importa `make_inner_folds` de `src.tuning_validation` | Atualizar import para `src.validation`, validar os seus contratos; não afirmar que esse controlador já existe nesta branch |
| Notebook `regression_data_cleaning_feature.ipynb` | Importa `add_engineered_features` do módulo eliminado | Atualizar para `src.fold_preprocessing`, preservando outputs e a nova API por tarefa |
| Avaliação/modelos/preprocessing/imputation/seleção | Ambas as linhas modificam esses módulos partilhados | Rever hunk a hunk; muitos hunks nossos são documentação, mas deslocações podem ocultar conflitos semânticos |
| `config.yaml` / testes novos | Regression tem configuração, testes e resultados próprios | Preservar trabalho remoto, sem aplicar o nosso ficheiro inteiro por cima; executar testes de ambas as linhas |

Há sobreposição confirmada em `docs/feature_engineering_selection.md`,
`src/evaluate_models.py`, `src/feature_engineering.py`, `src/feature_selection.py`,
`src/fold_preprocessing.py`, `src/imputation.py`, `src/models.py`,
`src/pipeline_preprocessing.py`, `src/preprocessing.py`,
`tests/test_full_temporal_preprocessing.py` e `tests/test_pipeline_integration.py`.
Acresce o rename/modify de `src/run_feature_selection.py`, que uma interseção simples
dos nomes de destino pode omitir. São **riscos potenciais de conflito textual ou
semântico**, não um resultado de merge simulado: não se tentou merge/rebase.

Nesses snapshots também persistem imports antigos em `src/evaluate_models.py`,
`src/tune_models.py`, `src/compare_rolling_calendar.py`, notebook Classification e
testes de cache/inner CV/sliding. A atualização não deve limitar-se ao novo ficheiro
de tuning. Pesquisar todos os consumidores após resolver os hunks.

```powershell
# Read-only: ver trabalho remoto sem trocar a working tree.
git diff origin/main...origin/beatriz-regression-tuning -- src tests config.yaml
git show origin/beatriz-regression-tuning:src/tune_regression.py
# Depois de uma integração futura, procurar referências antigas:
rg -n 'src\.(feature_engineering|tuning_cache|tuning_validation)' src experiments tests notebooks
```

O refactor mantém o comportamento de Regression que já estava em PR #12. Não
promete preservar automaticamente funcionalidades ainda não integradas destas
branches. A preservação delas depende de resolução consciente e testes coordenados.
Não usar `checkout --ours/--theirs` sobre módulos completos para resolver tudo.

## 14. Compatibilidade e limitações pendentes

- **Paths removidos:** três módulos consolidados e dez paths de runners. Imports
  externos exigem atualização; não há wrappers nem import hooks.
- **CLI experimental:** namespace `experiments.*`; auditor exige agora source
  explícito. O CLI operacional `src.classification_delivery` mantém-se.
- **Serialização:** paths de classes de modelos mantidos; funções movidas/gestor
  cache isoladamente pickled e ambientes incompatíveis podem falhar. Layouts
  `TaskPipeline` antigos já rejeitados continuam a exigir retraining.
- **Caches:** fingerprints de fontes mudaram; novos misses são esperados. Não
  reutilizar um payload antigo sob uma chave nova sem validação de compatibilidade.
- **Modelos locais:** ausentes no diretório de delivery. CSVs e caches não os
  substituem. Não se verificou uma previsão final fresca neste handoff.
- **Reprodução:** o refactor tem evidência controlada, mas não resolveu a divergência
  numérica histórica descrita na secção 12 nem repetiu todas as experiências.
- **Diagnósticos legados:** alguns usam loader completo e percursos antigos de
  preparação; foram preservados como investigação, não promovidos a caminho final.
- **Confiança estatística:** 2024 foi revisitado; Kaggle público também pode orientar
  escolhas. Não apresentar scores como garantia independente de generalização.
- **Integração:** novas features, seleção e tuning de Regression ainda não pertencem
  a esta branch. O handoff identifica o estado remoto numa data, não futuros commits.
- **Projeto:** não há declaração de Regression final, SHAP completo, serviço web ou
  benefício causal de negócio. Estes componentes precisam de trabalho próprio.

## 15. Instruções práticas para o colega

### 15.1. Rever no GitHub e obter uma working tree isolada

[Branch para revisão](https://github.com/brunophenriques/etai_group13/tree/refactor/python-codebase-organization)
e [este ficheiro no GitHub](https://github.com/brunophenriques/etai_group13/blob/refactor/python-codebase-organization/docs/REFACTOR_HANDOFF.md).
A disponibilidade dos links depende da publicação; confirmar o SHA remoto, não
assumir que uma cópia local antiga está sincronizada.

No PowerShell, primeiro preservar trabalho em curso: commit numa branch própria
ou escolher um worktree separado. Não executar reset/clean nem trocar de branch
com alterações por resolver.

```powershell
git status --short
git fetch origin
git log --oneline origin/main..origin/refactor/python-codebase-organization
# Worktree separado: não mexe nos ficheiros da tua branch atual.
# Escolher outro destino/nome local se estes já existirem.
git worktree add -b review-etai-refactor ../etai-refactor-review origin/refactor/python-codebase-organization
Set-Location ../etai-refactor-review
```

Um worktree novo não herda automaticamente `.venv/`, caches ou modelos ignorados.
Preparar um ambiente próprio e garantir os dados configurados. Instalação opcional,
não executada como parte deste handoff:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Para quem tem working tree limpa e prefere checkout, a alternativa é
`git switch --track origin/refactor/python-codebase-organization` se a branch
local ainda não existir. Não aplicar essa alternativa por cima de trabalho não guardado.

### 15.2. Roteiro de leitura e verificação

1. Ler as secções 4–7 deste handoff e o [mapa](README.md).
2. Seguir `evaluate_models.run_evaluation` → `FittedTaskFeatures` → componentes de
   fit/transform; depois observar `TaskPipeline`/delivery e o percurso de tuning.
3. Estudar o [guia de defesa](DEFENSE_GUIDE.md) e ligar cada conclusão a um artefacto
   do [inventário](../results/README.md), distinguindo threshold e população.
4. Correr primeiro o auditor em `--scores-only` com um dos paths da secção 10.
5. Executar os testes abaixo num ambiente preparado. Os completos ajustam modelos
   em fixtures/desenvolvimento e podem demorar; não são todos checks de leitura.
6. Comparar imports/API da Regression; listar dependências antigas antes de integrar.
7. Rever o diff, configurações e integridade dos resultados antes de aprovar merge.

```powershell
# Leve: os nove casos do auditor não treinam modelos.
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_pipeline_integration.py -k saved_score_audit
# Suite explícita de integração; usar dados/dependências configurados.
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_pipeline_integration.py tests/test_feature_selection.py tests/test_tuning_cache.py tests/test_rolling_calendar.py tests/test_regularization_tuning.py
```

Em Linux/macOS, trocar o executável por `.venv/bin/python`; a invocação `-m` e
os paths relativos de argumentos mantêm-se. Os standalone recomendados e as
exceções legadas estão em [tests/README.md](../tests/README.md).
Para delivery, ler a secção 11 antes de treinar ou escrever qualquer submissão.

## 16. Integração futura em `main`: processo coordenado, não executado

1. Reconfirmar heads com `git fetch origin` e `git ls-remote --heads origin`.
   Se `main` avançou, registar a nova base e rever o diff atualizado. Nunca assumir
   que o estado observado em 11-12-2026 continua válido.
2. Combinar a ordem de integração com os autores de Regression e identificar
   qual branch/snapshot contém o trabalho mais recente. A comparação de hoje
   não cobre alterações futuras ou não publicadas.
3. Criar uma branch/worktree de integração dedicada, com trabalho de todos guardado.
   Escolher merge/rebase apenas nessa decisão futura, não como parte deste handoff.
4. Resolver a deslocação de engenharia e runner, assinaturas `task`, seleção de
   Regression e imports do novo tuning. Preservar features/testes/resultados de
   ambos os lados. Não voltar a criar wrappers para esconder conflitos semânticos.
5. Rever configuração de ambas as tarefas, horizonte, elegibilidade, thresholds e
   modelos congelados. Configuração de Regression não deve mudar Classification
   sem intenção explicitamente discutida.
6. Repetir a suite explícita e os testes novos da Regression, imports, CLI,
   cache/persistência e Windows spawn quando afetado. Planejar separadamente
   qualquer treino caro ou reprodução final; não sobrescrever resultados históricos.
7. Confirmar que os artefactos protegidos mantêm o conteúdo e que os guias refletem
   o estado realmente integrado. Verificar no diff que outputs de notebooks não
   mudaram incidentalmente.
8. Preparar/rever o Pull Request apenas quando houver coordenação. Nenhum PR
   merge-ready é criado automaticamente nesta publicação. Só fazer merge após
   aprovação da equipa e verificações atualizadas.

Para consulta agora, sem integrar:

```powershell
git diff --name-status -M origin/main...refactor/python-codebase-organization
git diff origin/main...origin/beatriz-regression-tuning -- src tests config.yaml
git log --left-right --oneline origin/main...refactor/python-codebase-organization
```

## 17. Síntese final

Foram consolidados três módulos relacionados, movidos dez runners e melhorados
contratos, navegação e documentação de defesa. Mantêm-se 50 ficheiros Python,
os algoritmos operacionais, parâmetros, configurações e resultados de Classification.
O auditor passou a aceder explicitamente à evidência existente, sem escolher ou
juntar experiências. PR #12 continua a ser a origem do fecho da modelação de
Classification, não uma realização deste refactor.

Agora é mais fácil distinguir pipeline, investigação e verificação, seguir estado
ajustado versus transform e defender decisões com resultados identificados.
Não desaparecem as limitações: holdout revisitado, divergências históricas não
explicadas, modelos finais ausentes e interfaces antigas removidas.

A branch está preparada para **revisão**, não para integração cega. O trabalho
remoto de Regression tem alterações concretas nas mesmas responsabilidades;
preservá-las exige coordenação, atualização de imports e testes de ambos os lados.
A publicação normal desta branch não modifica `main`, não conclui Regression e
não autoriza o merge. O hash próprio e o estado da publicação devem ser
confirmados com Git e com a mensagem final da entrega.
