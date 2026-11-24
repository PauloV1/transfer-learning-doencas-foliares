# Transfer Learning e Volume de Dados na Classificação de Doenças Foliares

Código e resultados do projeto de Metodologia Científica (IF676): como o pré-treinamento e a quantidade
de dados rotulados afetam a generalização de uma CNN do laboratório (PlantVillage) para o campo (PlantDoc e
PlantWild v1).

**Pergunta de pesquisa.** Como a estratégia de treino (do zero, *backbone* congelado ou ajuste fino completo) e o
volume de dados rotulados afetam a generalização de uma ResNet-18 do laboratório para o campo?

**Hipóteses (definidas antes dos experimentos).**
- H1: com poucos dados, o pré-treinamento supera o treino do zero no mesmo domínio.
- H2: a vantagem do pré-treinamento é maior no campo do que no mesmo domínio.
- H3: a diferença entre as estratégias diminui conforme cresce a quantidade de dados de treino.

A comparação entre congelar o *backbone* e ajustar a rede inteira é **exploratória** (formulada depois de ver os dados).

## Estrutura

```
configs/class_mapping.csv   mapeamento das 27 classes comuns às três bases
src/prepare.py              redimensiona, calcula o pHash e salva .npz
src/splits.py               deduplicação e divisões sem vazamento
src/train.py                uma execução (estratégia, fração, semente)
src/sweep.py                ajuste da taxa de aprendizado e varredura completa
src/analyze.py              tabelas, testes estatísticos e figuras de análise
src/make_paper_figures.py   figuras de resultados (PDF vetorial)
src/make_sample_figure.py   exemplos das bases (precisa das imagens)
notebooks/colab_run.ipynb   roteiro para rodar tudo no Google Colab (GPU)
results/                    execuções, análise final, ajuste de taxa e deduplicação
```

## Como reproduzir

Os dados **não estão** neste repositório (veja a seção *Dados*). O caminho mais simples é o notebook
`notebooks/colab_run.ipynb`, que baixa as bases, prepara os dados e executa a varredura no Colab. Pela linha de comando:

```bash
pip install -r requirements.txt
python -m src.prepare --dataset plantvillage --root <.../plantvillage/color>
python -m src.prepare --dataset plantdoc     --root <.../PlantDoc-Dataset>
python -m src.prepare --dataset plantwild    --root <.../plantwild/images>
python -m src.splits
python -m src.sweep --tune --tune_out results/tune      # taxa de aprendizado, pela validação
python -m src.sweep --lr scratch=0.003 linear_probe=0.01 finetune=0.003
python -m src.analyze --runs results/runs --out results --lr scratch=0.003 linear_probe=0.01 finetune=0.003
```

A varredura é retomável: execuções já salvas são puladas. Uma GPU é necessária na prática (cada execução leva
de 1 a 4 minutos em uma Tesla T4).

## Resultados incluídos (`results/`)

- `runs/`: JSON e predições de **116 execuções**. Inclui 16 execuções de uma rodada preliminar com taxas de
  aprendizado padrão, descartadas, e 25 execuções do *backbone* congelado com taxa de `3e-3`, usadas só na análise
  de robustez. A análise principal escolhe as execuções com `--lr` (valores acima).
- `summary.csv`, `stats.csv`: análise final (média e desvio por conjunto, estratégia e fração; testes pareados).
- `tune_val_acc.csv`: acurácia de validação de cada taxa de aprendizado (10% dos dados, semente 100).
- `dedup_resumo.json`: contagens da deduplicação e da divisão por grupos.

Taxas escolhidas (maior acurácia de validação): treino do zero `3e-3`, ajuste fino `3e-3`, *backbone* congelado `1e-2`.

## Dados (não incluídos)

| Base | Origem | Licença |
|---|---|---|
| PlantVillage | https://github.com/spMohanty/PlantVillage-Dataset (pasta `raw/color`) ou Kaggle | confira na origem |
| PlantDoc | https://github.com/pratikkayal/PlantDoc-Dataset | CC BY 4.0 |
| PlantWild v1 | https://huggingface.co/datasets/uqtwei2/PlantWild (`plantwild.zip`) | CC BY-NC-ND 4.0 |

O download do PlantVillage pelo Kaggle exige um token (`kaggle.json`). **Nunca versione esse arquivo**; ele está no `.gitignore`.

## Ressalvas metodológicas

- O PlantVillage não tem identificador de folha: a divisão por grupos de quase-duplicatas (pHash) reduz, mas não elimina, o vazamento.
- Duas classes têm correspondência aproximada entre as bases (`corn_northern_leaf_blight` e `bell_pepper_bacterial_spot`).
- A grade de taxas de aprendizado foi estendida (de `3e-3` para `1e-2`) depois de ver resultados de teste da primeira rodada, motivada por o melhor valor estar na borda da grade na validação.
- Os rótulos dos conjuntos de campo, obtidos na internet, não foram verificados.
