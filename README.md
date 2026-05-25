# HEAL+ / REDISUS

Arquitetura auditavel de IA medica para analise assistiva de feridas a partir de imagens. O projeto combina um pipeline classico e explicavel de visao computacional com uma camada neural experimental para propostas de ROI, tecidos e classificacao provavel.

> **Aviso clinico:** o HEAL+ e um prototipo assistivo, experimental e educacional. Ele nao substitui avaliacao profissional, diagnostico medico, decisao terapeutica ou validacao clinica formal.

## O Que Existe Aqui

- `heal_model_standalone.py`: motor principal headless para analise de uma imagem ou pasta.
- `heal_uncertainty.py`, `heal_temporal.py`, `heal_normalization.py`, `heal_calibration.py`, `heal_evaluation.py`: modulos de apoio para incerteza, comparacao temporal, normalizacao, calibracao e metricas.
- `healplus_arquitetura_ia_medica_auditavel.ipynb`: notebook demonstrativo para Google Colab.
- `neural/`: camada PyTorch experimental para ROI, propostas teciduais, pre-treinamento e classificacao.
- `scripts/`: utilitarios de validacao, calibracao, treinamento e geracao de relatorios.
- `presets/`: configuracoes de captura e limiares.
- `01_*.md`, `02_*.md`, `03_*.md`: documentacao tecnica e requisitos.

## Inicio Rapido

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python heal_model_standalone.py --input data/input/exemplo_ferida_sintetica.png --output outputs/demo
```

Para usar o notebook, abra `healplus_arquitetura_ia_medica_auditavel.ipynb` no Google Colab e execute as celulas em ordem. Se nenhuma imagem for enviada, o notebook cria uma imagem sintetica nao clinica para demonstracao.

## Camada Neural Experimental

A camada neural e opcional e depende de PyTorch:

```bash
pip install -r requirements-neural.txt
```

Leia [README_neural.md](README_neural.md) antes de treinar ou inferir com modelos neurais. Pesos, checkpoints, datasets e resultados de treinamento nao devem ser versionados no Git.

## Geracao De Relatorios

Alguns scripts em `scripts/` geram documentos `.docx` a partir dos materiais Markdown:

```bash
pip install -r requirements-docs.txt
python scripts/build_heal_reports_docx.py
```

Os `.docx`, PDFs e renders gerados ficam fora do repositorio por padrao para manter o Git limpo e evitar duplicidade.

## Estrutura Recomendada

```text
.
|-- data/input/                         # exemplo sintetico e entradas locais
|-- neural/                             # codigo neural experimental
|-- presets/                            # presets de processamento
|-- scripts/                            # automacoes e validacoes
|-- outputs/                            # artefatos gerados localmente
|-- logs/                               # logs auditaveis locais
|-- heal_model_standalone.py            # pipeline principal
`-- healplus_arquitetura_ia_medica_auditavel.ipynb
```

## O Que Nao Deve Ir Para O Git

Este repositorio foi preparado para **nao publicar**:

- imagens clinicas reais ou identificaveis;
- datasets brutos ou extraidos;
- checkpoints, pesos e modelos exportados;
- arquivos `.docx`, PDFs e renders gerados;
- logs de execucao e saidas de analise;
- arquivos temporarios de ambiente local.

Veja [DATA_POLICY.md](DATA_POLICY.md) para a politica de dados e privacidade.

## Limitacoes

- A segmentacao classica e heuristica e demonstrativa.
- A camada neural ainda e experimental e exige validacao independente.
- Nao ha declaracao de acuracia clinica, sensibilidade, especificidade ou autorizacao regulatoria.
- Resultados dependem de iluminacao, foco, distancia, angulo, fundo, escala e padronizacao fotografica.

## Licenca

Licenca ainda nao definida. Antes de uso publico, defina uma licenca compativel com o objetivo do projeto e com as fontes de dados utilizadas.
