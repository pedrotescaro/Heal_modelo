# HEAL+ / REDISUS

## Relatorio tecnico principal do projeto

**Titulo:** HEAL+ / REDISUS: modulo de apoio ao registro, acompanhamento e analise assistiva de feridas  
**Natureza do documento:** relatorio tecnico para revisao academica e profissional  
**Versao:** minuta tecnica consolidada  
**Data:** 18 de maio de 2026  
**Instituicao:** Faculdade de Tecnologia de Ferraz de Vasconcelos / Projeto REDISUS  
**Observacao:** este documento organiza o material existente e marca como "informacao a complementar" os pontos que dependem de confirmacao.

---

## Fontes internas utilizadas

Este relatorio foi estruturado a partir dos seguintes materiais disponiveis na pasta do projeto:

- `tcc_heal_corrigido.docx`;
- `Relatorio tecnico_Modelos IA e HEAL+_AOno_Marcia.docx`;
- `relatorio_entregas_redisus (1).docx`;
- `relatorio_redisus_resolucao_com_imagens.docx`;
- `relatorio_medetec_pressao_resolucao_minima_operacional.docx`;
- `Relatorio de Entregas Tecnicas_RNP_V02.docx`;
- `9638800b-d66a-4cc0-a4cd-76e3e21e9ee1.jpg`, identificado como infografico de requisitos clinicos e caracterizacao tecidual.

Foram utilizados tambem documentos de apoio para checagem conceitual: Bates-Jensen Wound Assessment Tool, Lei Geral de Protecao de Dados Pessoais, orientacoes da OMS sobre inteligencia artificial em saude e material clinico de referencia sobre lesoes por pressao. As referencias externas estao listadas ao final.

---

## Resumo executivo

O HEAL+ / REDISUS e apresentado como um modulo de saude digital voltado ao registro estruturado, acompanhamento longitudinal e analise assistiva de feridas cronicas, lesoes por pressao, ulceras venosas, feridas cirurgicas e lesoes associadas ao pe diabetico. A proposta organiza dados clinicos, imagens, regiao de interesse, historico evolutivo, relatorios e experimentos de inteligencia artificial em um fluxo tecnico rastreavel.

O projeto deve ser comunicado como ferramenta de apoio a documentacao, triagem, acompanhamento e apoio a decisao profissional. Os resultados de IA, quando presentes, devem permanecer assistivos, experimentais ou exploratorios ate que haja validacao tecnica robusta, validacao clinica, revisao por profissionais habilitados, governanca de dados e aprovacao etica quando houver uso de dados reais de pacientes.

O material analisado indica uma base tecnica consistente, especialmente em arquitetura modular, pipelines de IA, MLOps, avaliacao, rastreabilidade, LGPD e etica. Para ganhar formato de relatorio tecnico, este documento separa os elementos ja existentes, os elementos em desenvolvimento e as propostas futuras.

---

## 1. Visao geral do projeto

O HEAL+ / REDISUS e um modulo especializado em feridas no contexto da Rede de Saude Digital Inteligente. Sua finalidade e apoiar profissionais da saude na organizacao de registros clinicos, imagens, historico evolutivo, regioes de interesse, observacoes, condutas e relatorios de acompanhamento.

O sistema nao deve ser descrito como ferramenta autonoma de diagnostico, prescricao, estadiamento definitivo ou decisao clinica independente. A interpretacao final, a definicao de conduta e a validacao de qualquer achado permanecem sob responsabilidade de profissional de saude habilitado.

---

## 2. Objetivos

### 2.1 Objetivo geral

Desenvolver e documentar uma solucao digital para registro, acompanhamento e analise evolutiva de feridas, apoiando profissionais da saude na organizacao de dados clinicos, imagens e relatorios, com preparacao para uso assistivo de inteligencia artificial e visao computacional.

### 2.2 Objetivos especificos

- Formalizar requisitos tecnicos, clinicos, eticos e de seguranca do modulo HEAL+.
- Organizar requisitos funcionais, nao funcionais, regras de negocio e matriz de responsabilidade.
- Estruturar requisitos clinicos associados a avaliacao de feridas, incluindo tecido predominante, exsudato, bordas, pele perilesional, dor, sinais de infeccao e evolucao.
- Documentar arquitetura modular, fluxo geral da solucao, pipeline de IA, avaliacao e praticas de MLOps.
- Diferenciar claramente artefatos existentes, funcionalidades em desenvolvimento e propostas futuras.
- Reforcar LGPD, governanca etica, rastreabilidade, anonimização/pseudonimizacao e necessidade de revisao profissional.

---

## 3. Justificativa

Feridas cronicas e lesoes por pressao exigem acompanhamento continuo, documentacao longitudinal e comunicacao clara entre profissionais. O material analisado aponta que registros fragmentados, fotografias descentralizadas e falta de padronizacao dificultam a comparacao entre atendimentos, a avaliacao da evolucao e a continuidade do cuidado.

Do ponto de vista tecnico, o HEAL+ busca reduzir essa fragmentacao por meio de cadastro de pacientes, registro de feridas, associacao de imagens, marcacao de ROI, historico, relatorios e experimentos de IA documentados. Do ponto de vista institucional, a formalizacao de requisitos melhora a rastreabilidade, a seguranca, a preparacao para avaliacao etica e a comunicacao entre equipe tecnica, equipe clinica, orientadores e parceiros do REDISUS.

---

## 4. Situacao atual do projeto

### 4.1 O que ja existe ou esta documentado

| Eixo | Evidencia no material analisado | Situacao |
|---|---|---|
| Requisitos tecnicos, clinicos e eticos | TCC corrigido com requisitos clinicos, funcionais, nao funcionais, regras de negocio, perfis, matriz de rastreabilidade, riscos e criterios de validacao | Documentado |
| Aviso de limitacao clinica | Apendice do TCC com declaracao de que o HEAL+ nao substitui avaliacao, diagnostico, prescricao, estadiamento ou decisao profissional | Documentado |
| Fluxo de pacientes, feridas, imagens e relatorios | Material indica backend clinico, API, dashboard, persistencia local e relatorios | Parcialmente implementado, a confirmar na revisao tecnica |
| ROI manual e multiplas ROIs | TCC registra ROI manual obrigatoria ou recomendada, com poligono, desenho livre, circulo e suporte a multiplas regioes | Implementado no fluxo de analise, segundo material interno |
| Base publica PIID | TCC registra acervo local PIID com 1.091 imagens em quatro estagios; relatorio de resolucao registra split de teste com 165 imagens | Experimental |
| Pipeline de IA | Materiais descrevem inferencia, segmentacao tecidual classica, classificadores experimentais, model card e registro de modelos | Experimental |
| Relatorio de arquitetura modular | Documento tecnico descreve quatro pipelines, camadas de dados, modelos, avaliacao, MLOps e disclaimer clinico | Documentado |
| Infografico de requisitos clinicos | Arquivo JPG apresenta caracterizacao tecidual, classes, percentuais e aviso de uso assistivo | Pronto para anexo |

### 4.2 O que esta em desenvolvimento

| Eixo | Descricao | Ponto de atencao |
|---|---|---|
| Cadastro, login e permissoes | Requisitos indicam cadastro de usuarios, autenticacao, controle de sessao e RBAC | Confirmar estado real no repositorio tecnico antes da versao final |
| Cadastro de pacientes e feridas | Fluxo parcialmente implementado para pacientes, lesoes, avaliacoes e registros | Validar campos minimos com equipe clinica |
| Historico evolutivo e comparacao de imagens | Previsto para exibir registros em ordem cronologica e comparar imagens de datas diferentes | Precisa de validacao de usabilidade |
| Relatorios | Geracao de relatorio com dados, imagens, observacoes e aviso de limitacao | Garantir rastreabilidade, data, responsavel e fonte dos dados |
| Metricas e experimentos de IA | Registro de dataset, split, modelo, parametros, metricas e limitacoes | Tratar como experimental, sem alegacao clinica |
| FHIR/RNDS | Camada FHIR R4 descrita como exploratoria ou planejada | Nao afirmar integracao real em producao |
| Validacao por bases publicas | PIID e Medetec aparecem nos materiais como fontes experimentais | Harmonizar resultados entre relatorios antes da entrega final |

### 4.3 O que e proposta futura

| Proposta | Descricao | Dependencia |
|---|---|---|
| Validacao clinica com dados reais | Avaliar desempenho e utilidade do sistema em cenario real de cuidado | CEP, TCLE, governanca de dados, protocolo clinico e revisao profissional |
| Pilotos multicentricos | Testar fluxo em mais de um ambiente ou instituicao | Plano de avaliacao, indicadores, governanca e treinamento |
| Integracao com prontuario e SUS Digital | Evoluir camada FHIR para interoperabilidade operacional | Contrato de dados, validacao institucional e seguranca |
| Monitoramento MLOps em producao | Acompanhar deriva, taxa de rejeicao, desempenho e necessidade de retreinamento | Modelos validados, dados governados e logs confiaveis |
| Portal do paciente | Permitir visualizacao de informacoes proprias em modulo futuro | Regras especificas de consentimento, autenticacao e linguagem |
| Expansao de categorias etiologicas | Ampliar classificacao de tipos de lesao | Bases anotadas, revisao clinica e validacao externa |

---

## 5. Arquitetura modular

O relatorio tecnico de modelos de IA descreve o HEAL+ como arquitetura modular formada por quatro pipelines independentes e complementares.

| Pipeline | Finalidade | Tecnologia ou abordagem indicada | Situacao |
|---|---|---|---|
| P1 - Segmentacao de tecidos | Delimitar ferida e quantificar tecidos como granulação, esfacelo e necrose | DeepLabV3-ResNet50 e fallback OpenCV | Proposta/experimental |
| P2 - Classificacao e explicabilidade | Classificar tipo de lesao e apresentar mapa visual de explicabilidade | ResNet50 e Grad-CAM | Proposta/experimental |
| P3 - Evolucao longitudinal | Comparar metricas ao longo de visitas clinicas | Historico e comparacao temporal | Planejado |
| P4 - Laudo por templates | Converter dados estruturados em relatorio textual em portugues | Templates deterministicos e JSON | Planejado/parcial |

Essa separacao favorece manutencao, substituicao de modelos, auditoria, reprodutibilidade e reducao de acoplamento entre componentes. A comunicacao entre pipelines deve usar dados estruturados e metadados versionados.

---

## 6. Fluxo geral da solucao

O fluxo consolidado do HEAL+ pode ser descrito em etapas:

1. Autenticacao do usuario e verificacao de perfil.
2. Selecao ou cadastro do paciente, respeitando minimizacao de dados.
3. Registro da ferida, com localizacao anatomica, tipo informado, observacoes e data.
4. Upload ou captura de imagem, vinculada a paciente, ferida e avaliacao.
5. Marcacao de ROI unica ou multipla para reduzir interferencias externas.
6. Pre-processamento controlado da imagem, quando aplicavel.
7. Analise assistiva por IA ou pipeline classico, com registro de modelo, versao, parametros e limitacoes.
8. Revisao humana dos resultados por profissional habilitado.
9. Registro de avaliacao clinica, conduta ou plano de cuidado quando aplicavel.
10. Geracao de relatorio com aviso de limitacao clinica.
11. Armazenamento rastreavel e registro de logs/auditoria.

---

## 7. Pipeline de IA

O pipeline de IA descrito nos materiais deve ser apresentado como experimental e assistivo. Ele pode apoiar tarefas de segmentacao, quantificacao tecidual, classificacao exploratoria, comparacao longitudinal e geracao de relatorios, mas nao substitui exame fisico, historia clinica, julgamento profissional ou protocolos institucionais.

### 7.1 Camadas de dados

| Camada | Finalidade |
|---|---|
| Dados brutos | Preservar imagens originais sem modificacao, garantindo rastreabilidade |
| Pre-processamento | Aplicar filtros, normalizacao, CLAHE, correcao de brilho ou redimensionamento quando testados |
| ROI | Delimitar area de interesse e reduzir interferencias de fundo |
| Mascaras | Armazenar mascaras binarias e multiclasse de tecidos |
| Metadados | Registrar identificador, data, parametros, modelo, versao e metricas |
| Avaliacao | Guardar metricas, matrizes de erro, exemplos visuais e relatorios |

### 7.2 Resultados experimentais mencionados

Os materiais internos citam experimentos com PIID e Medetec:

- No PIID, o relatorio de resolucao com imagens registra processamento de 165 imagens do split de teste, aceitacao de 98,18% como ferida valida, tempo medio de 1429,78 ms por imagem e acuracia global de 70,91% no classificador de estagio. Esses dados devem ser tratados como resultados locais e exploratorios.
- O TCC registra o acervo PIID local com 1.091 imagens, distribuidas em quatro estagios, e informa baseline inicial de acuracia de teste de 0,7030 no model card.
- O relatorio Medetec registra 175 imagens unicas de lesoes por pressao e recomenda 320 x 320 como menor resolucao operacional aceitavel para o pipeline avaliado, enquanto outro material indica 224 x 224 como minimo operacional recomendado para o sistema unificado.

**Ponto de harmonizacao:** antes da entrega final, recomenda-se alinhar os relatórios de resolucao para deixar claro que os resultados pertencem a recortes experimentais diferentes. Nao se deve apresentar um unico limiar universal sem explicar dataset, pipeline, criterio e data do experimento.

---

## 8. MLOps, rastreabilidade e monitoramento

As praticas de MLOps devem organizar o ciclo de vida dos modelos e experimentos. O material tecnico recomenda:

- versionamento de datasets, modelos, parametros e metricas;
- registro de split de treino, validacao e teste;
- model cards para documentar finalidade, dados, limitacoes e resultados;
- armazenamento de logs de inferencia e desempenho;
- deteccao de deriva de dados por mudanca de camera, iluminacao, protocolo de captura ou perfil populacional;
- alertas para queda de desempenho, aumento de rejeicao de imagens ou necessidade de retreinamento;
- manutencao de exemplos de falha, vieses e limitacoes.

Essas praticas devem ser implementadas de forma proporcional ao estagio do projeto. No estado atual, a linguagem adequada e "preparacao para MLOps" ou "estrutura prevista de MLOps", salvo quando houver evidencia operacional concreta.

---

## 9. Avaliacao do sistema

A avaliacao deve ser dividida em camadas, evitando confundir desempenho computacional com validade clinica.

| Camada | Criterio | Evidencia esperada |
|---|---|---|
| Funcional | Cadastro, edicao e consulta funcionam | Testes manuais e automatizados |
| Seguranca | Acesso restrito por perfil | Teste de autorizacao e logs |
| Usabilidade | Profissional registra ferida sem dificuldade critica | Roteiro de teste e devolutiva dos usuarios |
| Imagens | Upload, vinculo e exibicao funcionam | Casos de teste com imagens permitidas |
| ROI | ROI unica e multipla podem ser criadas e editadas | Teste visual e registro de mascara |
| Relatorio | Documento contem dados essenciais, imagens e aviso | PDF/HTML/tela revisada |
| IA experimental | Metricas registram dataset, split, modelo e versao | Relatorio de experimento e model card |
| Etica | Protocolo contem TCLE, riscos e plano de dados | Checklist CEP |
| LGPD | Dados sensiveis tem finalidade, acesso restrito e minimizacao | Revisao documental |
| Rastreabilidade | Requisitos criticos possuem testes associados | Matriz atualizada |

---

## 10. Etica, seguranca, privacidade e LGPD

O HEAL+ trata informacoes de saude, fotografias de feridas, historico de acompanhamento, relatorios e possiveis resultados de IA. Esses dados devem ser tratados como sensiveis e protegidos por medidas tecnicas e administrativas.

Diretrizes minimas:

- coletar apenas os dados necessarios para a finalidade definida;
- informar finalidade de uso e base legal aplicavel;
- restringir acesso por perfil e vinculo assistencial;
- registrar logs de acesso, alteracao, exportacao e exclusao;
- evitar uso de dados reais em ambiente de teste;
- anonimizar ou pseudonimizar dados para pesquisa, quando aplicavel;
- manter plano de armazenamento, retencao e descarte;
- nao compartilhar dados com terceiros sem autorizacao, base legal ou instrumento adequado;
- submeter pesquisa com dados reais de pacientes ao CEP/CONEP quando aplicavel;
- explicitar que a IA nao realiza diagnostico definitivo.

---

## 11. Limitacoes atuais

- O sistema nao deve ser apresentado como produto clinico validado.
- Os modelos de IA e metricas existentes sao exploratorios, locais ou experimentais.
- Nao ha evidencia, nos materiais analisados, de validacao clinica multicentrica concluida.
- Uso de imagens reais de pacientes depende de aprovacao etica, TCLE e governanca de dados.
- Integracao RNDS/SUS Digital em producao deve ser tratada como futura ou exploratoria ate confirmacao institucional.
- Os resultados de resolucao espacial devem ser harmonizados entre os documentos PIID e Medetec.
- As categorias clinicas e computacionais precisam ser revisadas por profissional habilitado, especialmente requisitos clinicos e interpretacao tecidual.

---

## 12. Proximas etapas recomendadas

| Prioridade | Acao | Responsavel sugerido |
|---|---|---|
| Alta | Revisar requisitos clinicos com Thamires e/ou profissional habilitado | Equipe clinica |
| Alta | Confirmar status real das funcionalidades no repositorio tecnico | Equipe de desenvolvimento |
| Alta | Harmonizar resultados PIID, Medetec e resolucao minima operacional | Equipe IA / orientacao |
| Alta | Consolidar aviso clinico e linguagem assistiva em todos os documentos | Coordenacao tecnica |
| Media | Atualizar matriz de responsabilidade com nomes e instituicoes | Coordenacao do projeto |
| Media | Preparar checklist CEP, minuta de TCLE e plano de dados | Orientacao / equipe etica |
| Media | Validar licencas e termos de uso das bases publicas | Pesquisadores |
| Media | Organizar anexos: infografico, evidencias de experimentos, model cards e relatorios | Equipe documental |
| Futura | Planejar piloto com roteiro de avaliacao e indicadores | Coordenacao clinica e tecnica |

---

## 13. Anexos

**Anexo A - Infografico de requisitos clinicos e caracterizacao tecidual**  
Arquivo: `9638800b-d66a-4cc0-a4cd-76e3e21e9ee1.jpg`.

**Anexo B - Documento de requisitos do sistema**  
Arquivo recomendado: `02_requisitos_sistema_healplus_redisus.md`.

**Anexo C - Documento de requisitos clinicos**  
Arquivo recomendado: `03_requisitos_clinicos_healplus_redisus.md`.

**Anexo D - Relatorios tecnicos de avaliacao por imagens publicas**  
Arquivos relacionados: `relatorio_redisus_resolucao_com_imagens.docx` e `relatorio_medetec_pressao_resolucao_minima_operacional.docx`.

**Anexo E - Checklist CEP e modelo de aviso de limitacao clinica**  
Base: apendices do `tcc_heal_corrigido.docx`.

---

## Referencias externas de apoio

- AGENCY FOR CLINICAL INNOVATION. *Bates-Jensen Wound Assessment Tool*. Disponivel em: https://aci.health.nsw.gov.au/__data/assets/pdf_file/0010/388243/22.-Bates-Jensen-wound-assessment-tool-BWAT.pdf.
- BRASIL. *Lei nº 13.709/2018 - Lei Geral de Protecao de Dados Pessoais*. Disponivel em: https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709compilado.htm.
- MERCK MANUAL PROFESSIONAL EDITION. *Pressure Injuries*. Disponivel em: https://www.merckmanuals.com/professional/dermatologic-disorders/pressure-injury/pressure-injuries.
- WORLD HEALTH ORGANIZATION. *Ethics and governance of artificial intelligence for health*. Disponivel em: https://www.who.int/publications/i/item/9789240029200.
- WORLD HEALTH ORGANIZATION. *Regulatory considerations on artificial intelligence for health*. Disponivel em: https://www.who.int/westernpacific/publications/i/item/9789240078871.

