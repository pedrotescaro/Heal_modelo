# Politica De Dados

Este projeto lida com processamento de imagens potencialmente sensiveis. Para publicacao no GitHub, a regra padrao e manter somente codigo, documentacao tecnica e exemplos sinteticos.

## Pode Ser Versionado

- codigo-fonte;
- notebooks demonstrativos sem dados reais embutidos;
- arquivos Markdown de documentacao;
- presets e configuracoes genericas;
- imagem sintetica de demonstracao em `data/input/exemplo_ferida_sintetica.png`.

## Nao Deve Ser Versionado

- imagens reais de pacientes;
- imagens com qualquer identificador direto ou indireto;
- datasets baixados, extraidos ou derivados;
- mascaras, overlays e relatorios gerados a partir de imagens reais;
- checkpoints, pesos, modelos ONNX/PT/PTH e tensores NumPy;
- logs de auditoria de execucoes reais;
- documentos finais contendo dados clinicos ou informacao identificavel.

## Antes De Usar Dados Reais

Qualquer uso com dados clinicos reais deve passar por governanca adequada, base legal, controle de acesso, anonimizacao quando aplicavel, revisao etica e conformidade com a LGPD. Este repositorio nao deve ser tratado como ambiente de armazenamento de dados sensiveis.
