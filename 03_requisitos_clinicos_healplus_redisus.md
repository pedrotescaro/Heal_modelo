# HEAL+ / REDISUS

## Documento tecnico de requisitos clinicos

**Natureza do documento:** requisitos clinicos para apoio ao registro e acompanhamento de feridas  
**Versao:** minuta tecnica consolidada  
**Data:** 18 de maio de 2026  
**Uso previsto:** revisao por equipe clinica, orientacao academica e equipe tecnica

---

## 1. Finalidade

Este documento organiza requisitos clinicos para o modulo HEAL+ / REDISUS, com foco no registro estruturado, acompanhamento longitudinal e caracterizacao assistiva de feridas. O conteudo deve ser revisado por profissional de saude habilitado antes de uso em entrega oficial, protocolo de pesquisa ou produto.

O HEAL+ deve apoiar documentacao, triagem, acompanhamento, visualizacao, comparacao e discussao tecnica. A ferramenta nao substitui avaliacao fisica, historia clinica, diagnostico, prescricao, estadiamento, curativo ou decisao de profissional habilitado.

---

## 2. Fontes utilizadas

Fontes internas:

- `tcc_heal_corrigido.docx`;
- `Relatorio tecnico_Modelos IA e HEAL+_AOno_Marcia.docx`;
- `relatorio_redisus_resolucao_com_imagens.docx`;
- `relatorio_medetec_pressao_resolucao_minima_operacional.docx`;
- `9638800b-d66a-4cc0-a4cd-76e3e21e9ee1.jpg`.

Fontes clinicas e normativas de apoio:

- Bates-Jensen Wound Assessment Tool, que contempla tamanho, profundidade, bordas, necrose, exsudato, pele ao redor, edema, induracao, granulação e epitelizacao.
- Materiais sobre lesoes por pressao, que reforcam que estadiamento e interpretacao dependem de avaliacao profissional.
- Orientacoes da OMS sobre IA em saude, com enfase em supervisao humana, transparencia, seguranca, equidade e responsabilidade.

---

## 3. Principios clinicos para o HEAL+

- Registrar dados clinicos minimos de forma padronizada.
- Vincular toda imagem a paciente, ferida, avaliacao, data e responsavel.
- Usar ROI para reduzir interferencias externas, sem ocultar contexto clinico necessario.
- Registrar tecido predominante e composicao tecidual como apoio documental.
- Registrar exsudato, bordas, pele perilesional, dor, sinais de infeccao e evolucao temporal.
- Exibir resultados de IA como assistivos, com incerteza, versao do modelo, dataset, limites e necessidade de revisao humana.
- Evitar qualquer texto que apresente a IA como diagnostica, prescritiva ou decisoria.
- Garantir LGPD, minimizacao de dados, controle de acesso, logs e aprovacao etica quando houver dados reais de pacientes em pesquisa.

---

## 4. Requisitos clinicos minimos

| Codigo | Informacao | Descricao | Obrigatorio |
|---|---|---|---|
| RC01 | Identificacao do paciente | Dados minimos para diferenciar o paciente, respeitando minimizacao. | Sim |
| RC02 | Historico relevante | Comorbidades, recorrencias, contexto e historico da ferida. | Sim |
| RC03 | Localizacao anatomica | Regiao corporal onde a ferida esta localizada. | Sim |
| RC04 | Tipo de ferida | Lesao por pressao, ferida cirurgica, ulcera venosa, pe diabetico ou outra classificacao informada. | Sim |
| RC05 | Dimensoes | Comprimento, largura e profundidade quando possivel, preferencialmente com escala. | Sim |
| RC06 | Tecido predominante | Granulação, esfacelo, necrose, epitelizacao ou achado visual relevante. | Sim |
| RC07 | Sinais de infeccao | Odor, rubor, calor, dor aumentada, secrecao ou piora visual. | Sim |
| RC08 | Exsudato | Presenca, quantidade e aspecto do exsudato. | Sim |
| RC09 | Dor | Intensidade relatada pelo paciente ou observada pelo profissional. | Nao |
| RC10 | Bordas | Maceracao, descolamento, epitelizacao ou outras caracteristicas. | Sim |
| RC11 | Pele ao redor | Condicao perilesional, como hiperemia, edema ou maceracao. | Sim |
| RC12 | Evolucao temporal | Comparacao entre registros ao longo do tempo. | Sim |
| RC13 | Imagens padronizadas | Registro fotografico com orientacao de foco, distancia, enquadramento e iluminacao. | Sim |
| RC14 | Observacoes profissionais | Campo livre para descricao clinica complementar. | Sim |
| RC15 | Relatorio clinico | Consolidacao dos registros em documento de acompanhamento. | Sim |
| RC16 | Conduta e plano de cuidado | Registro de procedimento, curativo, terapia aplicada, insumo relevante e orientacao de continuidade, quando aplicavel. | Sim |

---

## 5. Caracterizacao tecidual

A caracterizacao tecidual identifica e quantifica os tipos de tecido presentes no leito da ferida ou na ROI selecionada. No HEAL+, essa caracterizacao deve ser usada como apoio ao registro, acompanhamento e discussao profissional, nao como conclusao diagnostica automatica.

### 5.1 Granulacao

| Dimensao | Descricao |
|---|---|
| Significado clinico | Tecido associado ao processo de reparo, geralmente vermelho, umido, vascularizado e com aspecto granular. Indica formacao de novo tecido de preenchimento, mas sua interpretacao depende do contexto clinico. |
| Como observar ou registrar | Registrar presenca, percentual aproximado, distribuicao no leito da ferida, cor, umidade e aspecto. Quando possivel, associar a imagem, ROI e data da avaliacao. |
| Consideracao computacional | Pode ser estimada por segmentacao de pixels dentro da ROI, usando cor, textura, brilho e modelos supervisionados ou regras classicas. O sistema pode calcular percentual de area e gerar overlay. |
| Cuidados | Hipergranulacao, iluminacao, sangue, brilho e variacao de camera podem confundir a leitura. O resultado computacional deve ser revisado por profissional. |

### 5.2 Necrose

| Dimensao | Descricao |
|---|---|
| Significado clinico | Tecido nao viavel ou morto, frequentemente escuro, marrom ou preto, podendo estar seco ou umido. Pode dificultar visualizacao da profundidade e de estruturas subjacentes. |
| Como observar ou registrar | Registrar tipo visual predominante, quantidade aproximada, aderencia, localizacao e se ha cobertura do leito da ferida. |
| Consideracao computacional | Pode ser estimada por padroes de cor escura, textura e contraste dentro da ROI. A segmentacao deve diferenciar necrose de sombra, fundo, curativo, sangue seco ou artefatos da imagem. |
| Cuidados | A presenca de necrose nao deve levar o sistema a definir conduta ou estagio. Em lesoes por pressao, tecido necrotico ou esfacelo pode impedir avaliacao completa da profundidade; a decisao e profissional. |

### 5.3 Esfacelo ou fibrina

| Dimensao | Descricao |
|---|---|
| Significado clinico | Material amarelado, esbranquicado ou acinzentado, umido ou aderido, associado a tecido desvitalizado, fibrina ou debris. |
| Como observar ou registrar | Registrar presenca, quantidade, aderencia, distribuicao e aspecto predominante. Diferenciar, quando possivel, de exsudato, pus, curativo residual ou reflexo de luz. |
| Consideracao computacional | Pode ser estimado por cores amarelas ou palidas, textura e segmentacao por pixel dentro da ROI. Modelos devem considerar variabilidade de iluminacao e tons de pele. |
| Cuidados | O sistema nao deve inferir infeccao ou necessidade de debridamento. A classificacao visual precisa de avaliacao clinica e contexto do paciente. |

### 5.4 Epitelizacao

| Dimensao | Descricao |
|---|---|
| Significado clinico | Processo de recobrimento por novo epitelio, geralmente rosado ou avermelhado, podendo aparecer nas bordas ou no leito em feridas de espessura parcial. |
| Como observar ou registrar | Registrar extensao aproximada, presenca nas bordas, avanco em direcao ao centro, aspecto e comparacao com registros anteriores. |
| Consideracao computacional | Pode ser estimada por padroes de cor rosada, localizacao periferica e variacao temporal entre imagens, especialmente quando ha padronizacao de captura. |
| Cuidados | Pele clara, maceracao, reflexo, inflamacao e iluminacao podem gerar falsos positivos. A leitura deve apoiar acompanhamento, nao substituir avaliacao. |

### 5.5 Nao classificado ou baixa confianca

| Dimensao | Descricao |
|---|---|
| Significado clinico | Area que nao pode ser classificada com seguranca pela imagem ou pelo modelo. Pode ocorrer por baixa qualidade, sombra, curativo, sangue, secrecao, foco inadequado ou ausencia de confianca. |
| Como observar ou registrar | Registrar motivo provavel, qualidade da imagem, necessidade de nova captura e revisao profissional. |
| Consideracao computacional | Deve existir classe ou marcador de incerteza para evitar classificacao forcada. O sistema deve apresentar percentual nao classificado quando aplicavel. |
| Cuidados | A incerteza deve ser visivel no relatorio. O sistema deve evitar converter baixa confianca em conclusao clinica. |

---

## 6. Exsudato

| Dimensao | Descricao |
|---|---|
| Significado clinico | Fluido presente na ferida ou curativo. Pode variar em quantidade e aspecto, como seroso, serossanguinolento, sanguinolento, purulento ou com odor. |
| Como observar ou registrar | Registrar presenca, quantidade estimada, cor, consistencia, odor quando avaliado, saturacao do curativo e evolucao temporal. |
| Consideracao computacional | A imagem pode sugerir brilho, umidade e cor, mas a avaliacao de quantidade, odor e consistencia depende fortemente do exame presencial. |
| Cuidados | A IA nao deve diagnosticar infeccao com base apenas em exsudato visual. Odor, dor, calor, febre, contexto clinico e exame fisico dependem do profissional. |

---

## 7. Bordas da ferida

| Dimensao | Descricao |
|---|---|
| Significado clinico | As bordas ajudam a acompanhar progressao, epitelizacao, maceracao, descolamento, hiperqueratose, enrolamento ou aderencia ao leito. |
| Como observar ou registrar | Registrar se as bordas sao definidas, aderidas, descoladas, maceradas, epitelizadas, hiperqueratosicas ou irregulares. |
| Consideracao computacional | A segmentacao de contorno, ROI e comparacao temporal podem apoiar medicao de area, perimetro e mudanca visual. |
| Cuidados | Bordas podem ser alteradas por sombra, escala inadequada, angulo da camera e marcacao incorreta da ROI. Medicoes devem ter padronizacao. |

---

## 8. Pele perilesional

| Dimensao | Descricao |
|---|---|
| Significado clinico | A pele ao redor da ferida pode indicar maceracao, hiperemia, edema, induracao, ressecamento, descamacao ou irritacao. |
| Como observar ou registrar | Registrar alteracoes ao redor da ferida, preferencialmente com distancia aproximada, descricao visual e comparacao com avaliacao anterior. |
| Consideracao computacional | Pode ser analisada como zona ao redor da ROI, mas exige cuidado para nao confundir tons de pele, iluminacao e contexto anatomico. |
| Cuidados | Alteracoes em pele escura podem ter menor contraste visual; o sistema deve evitar vies por tons de pele e exigir revisao humana. |

---

## 9. Dor, sinais de infeccao e evolucao clinica

### 9.1 Dor

A dor deve ser registrada preferencialmente a partir do relato do paciente, com escala definida pela equipe clinica. O sistema pode guardar intensidade, localizacao, data e observacao, mas nao deve inferir dor por imagem.

### 9.2 Sinais de infeccao

Sinais como odor, rubor, calor, dor aumentada, secrecao, piora visual, edema, febre ou outros achados devem ser registrados pelo profissional. A IA pode apoiar documentacao visual, mas nao deve diagnosticar infeccao.

### 9.3 Evolucao temporal

A evolucao deve comparar registros por data, imagem, dimensoes, tecido predominante, exsudato, bordas, pele perilesional, dor e observacoes profissionais. O HEAL+ pode apresentar graficos, percentuais e comparacoes, desde que mantenha historico, metodo e aviso de limitacao.

---

## 10. Requisitos de captura de imagem

| Requisito | Descricao |
|---|---|
| Foco | A ferida deve estar nitida para avaliacao visual e computacional. |
| Iluminacao | Evitar sombra forte, reflexo excessivo e alteracao artificial de cor. |
| Enquadramento | Incluir ferida completa e contexto perilesional necessario. |
| Distancia | Padronizar distancia sempre que possivel. |
| Escala | Usar escala ou referencia metrificada quando permitido pelo protocolo. |
| ROI | Delimitar a regiao da ferida para analise assistiva, mantendo rastreabilidade. |
| Repetibilidade | Usar protocolo semelhante entre visitas para comparacao longitudinal. |
| Privacidade | Evitar elementos identificaveis desnecessarios na imagem. |

---

## 11. Uso computacional dos requisitos clinicos

| Item clinico | Possivel representacao no sistema | Saida assistiva |
|---|---|---|
| Dimensoes | Medidas manuais ou assistidas, preferencialmente com escala | Comprimento, largura, area ou observacao |
| Tecido predominante | Segmentacao por classe dentro da ROI | Percentual por tecido e overlay |
| Exsudato | Registro estruturado pelo profissional | Tipo, quantidade e evolucao |
| Bordas | Contorno, anotacao e descricao | Estado das bordas e comparacao |
| Pele perilesional | Zona ao redor da ROI e observacao clinica | Alteracoes registradas |
| Dor | Campo estruturado preenchido pelo profissional | Escala e comentario |
| Sinais de infeccao | Checklist profissional | Presenca/ausencia e observacoes |
| Evolucao | Historico por datas | Grafico, tabela e relatorio |
| IA | Modelo, versao, metrica, confianca e limitacao | Resultado assistivo revisavel |

---

## 12. Aviso de limitacao clinica recomendado

O HEAL+ e uma ferramenta de apoio ao registro, acompanhamento e analise evolutiva de feridas. As informacoes apresentadas pelo sistema, incluindo imagens, relatorios, percentuais teciduais e eventuais resultados de inteligencia artificial, nao substituem avaliacao, diagnostico, prescricao, estadiamento ou decisao de profissional de saude habilitado. Qualquer interpretacao clinica deve ser realizada por profissional responsavel, considerando o contexto completo do paciente.

---

## 13. Pendencias para validacao clinica

- Revisar nomenclatura de tecidos com profissional de enfermagem, estomaterapia, dermatologia ou area equivalente.
- Definir escala de dor adotada pelo projeto.
- Definir escala de exsudato e campos obrigatorios.
- Definir protocolo de fotografia clinica, incluindo distancia, iluminacao, escala e privacidade.
- Definir quando a ROI sera obrigatoria e quando sera opcional.
- Validar linguagem do relatorio para evitar interpretacao diagnostica.
- Definir criterios de qualidade minima de imagem.
- Revisar vieses potenciais por tom de pele, dispositivo, ambiente e tipo de ferida.
- Definir se o termo "estagio" sera usado apenas para lesao por pressao e sob revisao profissional.
- Harmonizar infografico, requisitos clinicos e relatorio tecnico antes da entrega final.

---

## 14. Anexo indicado

**Anexo A - Infografico de caracterizacao tecidual de feridas cronicas**  
Arquivo: `9638800b-d66a-4cc0-a4cd-76e3e21e9ee1.jpg`.

O infografico deve ser usado como material complementar visual. Os percentuais apresentados no infografico devem ser descritos como resultado local ou amostra especifica, nao como prevalencia populacional.

---

## Referencias externas de apoio

- AGENCY FOR CLINICAL INNOVATION. *Bates-Jensen Wound Assessment Tool*. Disponivel em: https://aci.health.nsw.gov.au/__data/assets/pdf_file/0010/388243/22.-Bates-Jensen-wound-assessment-tool-BWAT.pdf.
- MERCK MANUAL PROFESSIONAL EDITION. *Pressure Injuries*. Disponivel em: https://www.merckmanuals.com/professional/dermatologic-disorders/pressure-injury/pressure-injuries.
- WORLD HEALTH ORGANIZATION. *Ethics and governance of artificial intelligence for health*. Disponivel em: https://www.who.int/publications/i/item/9789240029200.
- WORLD HEALTH ORGANIZATION. *Regulatory considerations on artificial intelligence for health*. Disponivel em: https://www.who.int/westernpacific/publications/i/item/9789240078871.

