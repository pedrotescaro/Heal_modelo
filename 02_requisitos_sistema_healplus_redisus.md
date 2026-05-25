# HEAL+ / REDISUS

## Documento tecnico de requisitos do sistema

**Natureza do documento:** requisitos funcionais, requisitos nao funcionais, regras de negocio e matriz de responsabilidade  
**Versao:** minuta tecnica consolidada  
**Data:** 18 de maio de 2026  
**Uso previsto:** revisao academica, tecnica e profissional antes de conversao para Word/PDF

---

## 1. Finalidade

Este documento organiza os requisitos do sistema HEAL+ / REDISUS em formato tecnico. O objetivo e separar requisitos do sistema dos requisitos clinicos detalhados, mantendo rastreabilidade, status e responsabilidade.

O HEAL+ deve ser tratado como modulo de apoio ao registro, acompanhamento e analise evolutiva de feridas. Resultados de inteligencia artificial, quando utilizados, devem ser apresentados como assistivos, revisaveis e experimentais ate validacao adequada.

---

## 2. Escopo

### 2.1 Incluido no escopo inicial

- Cadastro de usuarios e perfis.
- Login e autenticacao.
- Cadastro de pacientes.
- Registro de feridas.
- Upload ou captura de imagens.
- Marcacao de ROI unica e multipla.
- Historico evolutivo.
- Comparacao de registros e imagens.
- Geracao de relatorios.
- Observacoes profissionais.
- Controle de permissoes.
- Logs de auditoria.
- Experimentos com bases publicas.
- Registro de metricas de IA.
- Aviso de limitacao clinica.
- Preparacao para anonimização/pseudonimizacao em pesquisa.
- Preparacao para interoperabilidade FHIR.
- Registro de condutas, curativos, terapias e insumos quando aplicavel.

### 2.2 Fora do escopo inicial

- Diagnostico medico automatico definitivo.
- Prescricao automatizada.
- Substituicao de profissional de saude.
- Decisao clinica autonoma.
- Uso de imagens reais de pacientes sem aprovacao etica e base legal adequada.
- Comercializacao antes de validacao tecnica, clinica e regulatoria.
- Integracao nacional em producao sem validacao institucional.
- Alegacoes de desempenho clinico sem estudo formal.

---

## 3. Legenda de status

| Status | Significado |
|---|---|
| Implementado | O material interno indica existencia funcional no fluxo atual |
| Implementado/parcial | Existe evidencia de implementacao, mas depende de confirmacao tecnica |
| Parcial | Funcionalidade prevista e parcialmente descrita ou iniciada |
| Planejado/parcial | Parte do fluxo existe, mas a consolidacao ainda e futura |
| Planejado | Requisito previsto, sem evidencia de implementacao completa |
| Experimental | Requisito ligado a pesquisa, IA ou base publica |
| Exploratorio | Requisito conceitual ou prototipo tecnico sem producao |
| Informacao a complementar | Campo depende de validacao com equipe tecnica, clinica ou orientacao |

---

## 4. Requisitos funcionais

| Codigo | Nome | Descricao | Status |
|---|---|---|---|
| RF01 | Cadastro de usuarios | Permitir cadastro de usuarios com papel e vinculo institucional. | Parcial |
| RF02 | Login e autenticacao | Permitir acesso seguro com controle de sessao e identidade. | Parcial |
| RF03 | Cadastro de pacientes | Criar registro de paciente com dados minimos. | Implementado/parcial |
| RF04 | Registro de feridas | Criar ferida vinculada ao paciente, com localizacao e descricao. | Parcial |
| RF05 | Upload de imagens | Anexar imagens da ferida por upload ou captura. | Implementado/parcial |
| RF06 | Marcacao de ROI | Delimitar regiao de interesse para reduzir ruido visual. | Implementado |
| RF07 | Multiplas ROIs | Permitir mais de uma regiao de interesse na mesma imagem. | Implementado |
| RF08 | Historico evolutivo | Exibir registros anteriores em ordem cronologica. | Parcial |
| RF09 | Comparacao por imagens | Comparar imagens de diferentes datas. | Planejado/parcial |
| RF10 | Relatorio | Gerar relatorio com dados, imagens, observacoes e aviso de limitacao. | Parcial |
| RF11 | Observacoes clinicas | Registrar observacoes textuais por avaliacao. | Parcial |
| RF12 | Painel de pacientes | Exibir lista, filtros e resumo de acompanhamento. | Parcial |
| RF13 | Controle de permissoes | Aplicar permissoes por perfil no backend. | Parcial |
| RF14 | Exportacao de dados | Exportar relatorios ou dados estruturados autorizados. | Parcial |
| RF15 | Bases publicas | Registrar experimentos com imagens publicas sem dados locais identificaveis. | Experimental |
| RF16 | Metricas de IA | Armazenar metricas como acuracia, Dice, IoU, mAP, sensibilidade e especificidade. | Experimental |
| RF17 | Avisos de limitacao | Exibir mensagens de que o sistema nao substitui diagnostico profissional. | Planejado/parcial |
| RF18 | Logs de auditoria | Registrar acoes relevantes para rastreabilidade. | Parcial |
| RF19 | Anonimizacao para pesquisa | Preparar dados e imagens para pesquisa removendo identificadores diretos. | Planejado |
| RF20 | Exportacao FHIR | Gerar pacote FHIR do caso clinico quando aplicavel. | Exploratorio |
| RF21 | Registro de condutas | Registrar procedimentos, curativos, terapias aplicadas e insumos relevantes no acompanhamento. | Planejado/parcial |

---

## 5. Requisitos nao funcionais

| Codigo | Categoria | Descricao | Criterio |
|---|---|---|---|
| RNF01 | Seguranca | Proteger acesso por autenticacao e autorizacao. | RBAC |
| RNF02 | Privacidade | Coletar apenas dados necessarios. | LGPD |
| RNF03 | Confidencialidade | Restringir dados sensiveis a usuarios autorizados. | Controle de acesso |
| RNF04 | Rastreabilidade | Registrar acoes relevantes para auditoria. | Logs |
| RNF05 | Usabilidade | Reduzir etapas desnecessarias para profissionais. | Teste de uso |
| RNF06 | Disponibilidade | Manter disponibilidade adequada ao contexto academico. | Monitoramento |
| RNF07 | Desempenho | Responder em tempo aceitavel nas telas principais. | Tempo de resposta |
| RNF08 | Compatibilidade | Priorizar navegadores atuais e evolucao mobile. | Teste multiplataforma |
| RNF09 | Manutenibilidade | Manter codigo modular, documentado e testavel. | Revisao tecnica |
| RNF10 | Escalabilidade | Permitir evolucao para integracoes e IA. | Arquitetura |
| RNF11 | Integridade | Evitar perda, duplicidade e inconsistencia de registros. | Validacoes |
| RNF12 | Etica | Respeitar aprovacao etica, consentimento e anonimização/pseudonimizacao. | CEP |
| RNF13 | Explicabilidade | Apresentar limitacoes, confianca e evidencias visuais em IA. | Relatorio de IA |
| RNF14 | Reprodutibilidade | Registrar dataset, versao, parametros e metricas. | Manifestos |
| RNF15 | Interoperabilidade | Manter abertura para padroes como HL7 FHIR R4. | Documentacao |
| RNF16 | Acessibilidade | Manter interface compreensivel e utilizavel por perfis distintos de usuarios. | Revisao de uso |

---

## 6. Regras de negocio

| Codigo | Regra | Descricao |
|---|---|---|
| RN01 | Acesso autenticado | Nenhum dado clinico deve ser acessado sem autenticacao. |
| RN02 | Perfis diferenciados | Permissoes variam conforme perfil do usuario. |
| RN03 | Vinculo assistencial | Profissionais acessam apenas pacientes sob responsabilidade ou autorizacao. |
| RN04 | Imagem vinculada | Toda imagem deve estar ligada a paciente, ferida e avaliacao. |
| RN05 | Finalidade definida | Toda imagem deve ter finalidade registrada. |
| RN06 | ROI recomendada | Analise visual ou computacional deve priorizar ROI quando aplicavel. |
| RN07 | IA como apoio | Resultados de IA sao assistivos ou experimentais, nunca diagnostico definitivo. |
| RN08 | Responsabilidade profissional | Interpretacao clinica final pertence ao profissional habilitado. |
| RN09 | Paciente real | Imagens reais em pesquisa dependem de CEP, TCLE e governanca. |
| RN10 | Bases publicas | Bases publicas devem respeitar licenca, origem e finalidade academica. |
| RN11 | Relatorio rastreavel | Relatorios indicam data, responsavel e registros utilizados. |
| RN12 | Exclusao controlada | Exclusoes devem ser restritas, auditaveis e compativeis com politica institucional. |
| RN13 | Minimizacao | O sistema evita dados pessoais desnecessarios. |
| RN14 | Exportacao protegida | Exportacoes devem ser autorizadas, rastreadas e anonimizadas quando aplicavel. |
| RN15 | Validacao antes de producao | O sistema nao deve ser apresentado como clinicamente validado antes de estudos adequados. |

---

## 7. Perfis de usuario e permissoes

| Perfil | Permissoes principais | Restricoes |
|---|---|---|
| Administrador | Gerenciar usuarios, permissoes, configuracoes e auditoria. | Nao altera conduta clinica sem perfil profissional. |
| Enfermeiro | Cadastrar pacientes, registrar feridas, inserir imagens, marcar ROI e gerar relatorios. | Acesso limitado aos casos autorizados. |
| Medico | Consultar registros, revisar relatorios e apoiar conduta clinica. | Acesso conforme vinculo assistencial. |
| Estomaterapeuta | Apoiar avaliacao especializada e criterios clinicos. | Atuacao conforme autorizacao institucional. |
| Pesquisador | Acessar dados anonimizados, bases publicas e metricas experimentais. | Nao acessa dados identificaveis sem aprovacao etica. |
| Orientador | Acompanhar documentacao, metodologia e entregas. | Acesso a dados reais somente se previsto no protocolo. |
| Desenvolvedor | Implementar funcionalidades, testes e documentacao. | Nao acessa dados reais sem autorizacao formal. |
| Paciente | Visualizar informacoes proprias em modulo futuro. | Sem acesso a dados de outros pacientes. |

---

## 8. Matriz de responsabilidade

| Atividade | Responsavel primario | Participantes | Evidencia esperada |
|---|---|---|---|
| Governanca geral do projeto | Coordenacao academica e tecnica | Orientadores, equipe HEAL+ / REDISUS | Ata, plano de trabalho, versoes dos documentos |
| Requisitos clinicos | Profissional de saude habilitado / equipe clinica | Enfermagem, estomaterapia, medicina, pesquisadores | Documento de requisitos clinicos revisado |
| Requisitos funcionais e nao funcionais | Equipe de engenharia de software | Desenvolvedores, orientacao, usuarios-chave | Matriz de requisitos versionada |
| Implementacao backend/API | Equipe de desenvolvimento | Arquitetura, QA, seguranca | Codigo, testes, documentacao de endpoints |
| Implementacao frontend/dashboard | Equipe de desenvolvimento | Usuarios-chave e design de fluxo | Prototipo navegavel, testes de uso |
| Pipeline de IA | Equipe de IA / pesquisadores | Profissionais revisores e desenvolvedores | Model cards, metricas, scripts, relatorios |
| Validacao com bases publicas | Pesquisadores | Equipe IA, orientacao | Manifestos, licencas, split, relatorio experimental |
| Validacao clinica futura | Coordenacao clinica | CEP, profissionais, pesquisadores | Protocolo aprovado, TCLE, relatorio de validacao |
| LGPD e protecao de dados | Coordenacao do projeto / responsavel institucional | Administrador, desenvolvedores, juridico se houver | Plano de dados, politica de acesso, logs |
| CEP/CONEP | Pesquisador responsavel | Orientacao, instituicao, equipe clinica | Protocolo, TCLE, aprovacao ou parecer |
| Interoperabilidade FHIR | Equipe tecnica REDISUS | Backend, arquitetura, parceiros | Contrato de dados e testes de integracao |
| Relatorios e anexos | Equipe documental | Coordenacao, equipe clinica, equipe IA | Relatorio final, anexos, evidencias |

**Informacao a complementar:** substituir os papeis genericos por nomes, instituicoes, contatos e responsaveis formais antes da entrega final.

---

## 9. Matriz de rastreabilidade

| ID | Objetivo | Requisitos | Criterio de validacao |
|---|---|---|---|
| MT01 | Organizar usuarios e acesso | RF01, RF02, RF13, RNF01 | Usuario acessa apenas funcionalidades permitidas. |
| MT02 | Registrar pacientes | RF03, RNF11 | Paciente pode ser criado, editado e consultado. |
| MT03 | Registrar feridas | RF04, requisitos clinicos | Ferida vinculada ao paciente com campos minimos. |
| MT04 | Inserir imagens | RF05, RNF03 | Imagem vinculada a avaliacao e exibida corretamente. |
| MT05 | Usar ROI | RF06, RF07, RN06 | Usuario marca uma ou mais regioes de interesse. |
| MT06 | Comparar evolucao | RF08, RF09 | Sistema apresenta historico e comparacao temporal. |
| MT07 | Gerar relatorios | RF10, RN11 | Relatorio contem dados, imagens, observacoes e aviso. |
| MT08 | Garantir seguranca | RF18, RNF01, RNF04 | Acoes relevantes aparecem no log. |
| MT09 | Apoiar pesquisa com IA | RF15, RF16, RNF14 | Experimentos registram dataset, versao, parametros e metricas. |
| MT10 | Cumprir LGPD e etica | RF17, RF19, RN09, RN13 | Fluxo documenta consentimento, anonimização/pseudonimizacao e aprovacao etica. |
| MT11 | Validar bases publicas | RF15, RN10 | Dataset tem origem, licenca e finalidade documentadas. |
| MT12 | Preparar interoperabilidade | RF20, RNF15 | Arquitetura mantem exportacao padronizada futura. |
| MT13 | Registrar condutas e planos | RF21, requisito clinico de conduta | Conduta, terapia, insumo e orientacao ficam vinculados ao acompanhamento. |

---

## 10. Criterios de validacao

| ID | Camada | Criterio | Evidencia |
|---|---|---|---|
| CV01 | Funcional | Cadastro, edicao e consulta funcionam. | Testes automatizados/manuais |
| CV02 | Seguranca | Acesso restrito por perfil. | Teste de autorizacao |
| CV03 | Usabilidade | Profissional registra ferida sem dificuldade critica. | Roteiro de teste |
| CV04 | Imagens | Upload, vinculo e relatorio funcionam. | Casos de teste |
| CV05 | ROI | ROI unica e multipla sao criadas e editadas. | Teste visual |
| CV06 | Relatorio | Documento traz dados essenciais e aviso. | PDF/tela |
| CV07 | IA experimental | Metricas tem dataset, split e versao. | Relatorio de experimento |
| CV08 | Etica | Protocolo possui TCLE, riscos e plano de dados. | Checklist CEP |
| CV09 | LGPD | Dados sensiveis tem finalidade e acesso restrito. | Revisao documental |
| CV10 | Rastreabilidade | Requisito critico possui teste associado. | Matriz atualizada |

---

## 11. Pendencias para consolidacao

- Confirmar, no repositorio tecnico, o status real de cada requisito marcado como parcial, implementado/parcial ou planejado/parcial.
- Inserir nomes formais dos responsaveis na matriz de responsabilidade.
- Validar requisitos clinicos com profissional habilitado antes de usar o documento em entrega oficial.
- Harmonizar resultados dos relatorios PIID e Medetec sobre resolucao minima operacional.
- Confirmar licencas e termos de uso das bases publicas citadas.
- Revisar todos os textos para remover qualquer formulacao que sugira diagnostico automatico ou decisao autonoma.

