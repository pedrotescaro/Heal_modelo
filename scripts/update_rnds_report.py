from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.text.paragraph import Paragraph
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
BASE_DOC = ROOT / "Relatório técnico_ Integracao_HEAL_REDI-SUS_com_RNDS_v1.0.docx"
OUT_DOC = ROOT / "Relatorio_tecnico_Integracao_HEAL_REDI-SUS_com_RNDS_v1.1_revisado.docx"
FIGURE_PATH = ROOT / "outputs" / "figura_evidencia_healplus_pipeline_demo.png"


def set_run_font(run, *, bold=False, italic=False, size=11, color=None, font="Arial"):
    run.font.name = font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor(*color)


def set_paragraph_spacing(paragraph, *, before=0, after=6, line=1.08):
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = line


def style_paragraph(paragraph, *, heading_level: int | None = None, bullet=False, body=True):
    set_paragraph_spacing(paragraph, before=2 if body else 0, after=6)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    if heading_level:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.keep_with_next = True
        for run in paragraph.runs:
            set_run_font(
                run,
                bold=True,
                size=12 if heading_level == 1 else 11,
                color=(31, 78, 121),
            )
        return
    if bullet:
        try:
            paragraph.style = "List Bullet"
        except KeyError:
            try:
                paragraph.style = "List Paragraph"
            except KeyError:
                pass
        paragraph.paragraph_format.left_indent = Cm(0.5)
    for run in paragraph.runs:
        set_run_font(run, size=10.5)


def add_paragraph_after(paragraph, text="", *, style=None):
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_paragraph = Paragraph(new_p, paragraph._parent)
    if style:
        new_paragraph.style = style
    if text:
        new_paragraph.add_run(text)
    return new_paragraph


def add_paragraph_after_xml(doc: Document, anchor_xml, text=""):
    new_p = OxmlElement("w:p")
    anchor_xml.addnext(new_p)
    paragraph = Paragraph(new_p, doc._body)
    if text:
        paragraph.add_run(text)
    return paragraph


def insert_table_after(paragraph, rows, widths_cm=None):
    doc = paragraph._parent
    table = doc.add_table(rows=len(rows), cols=len(rows[0]), width=Cm(16))
    table._tbl.getparent().remove(table._tbl)
    paragraph._p.addnext(table._tbl)
    try:
        table.style = "Table Grid"
    except KeyError:
        pass
    for r_idx, row in enumerate(rows):
        for c_idx, value in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(str(value))
            set_run_font(
                run,
                bold=(r_idx == 0),
                size=8.5 if len(str(value)) > 95 else 9,
                color=(255, 255, 255) if r_idx == 0 else None,
            )
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if r_idx == 0:
                shade_cell(cell, "1F4E79")
            else:
                shade_cell(cell, "F8FBFD" if r_idx % 2 else "FFFFFF")
    if widths_cm:
        for row in table.rows:
            for c_idx, width in enumerate(widths_cm):
                row.cells[c_idx].width = Cm(width)
    return table


def shade_cell(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def delete_paragraph(paragraph):
    element = paragraph._element
    element.getparent().remove(element)
    paragraph._p = paragraph._element = None


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def find_paragraph(doc: Document, startswith: str):
    for paragraph in doc.paragraphs:
        if normalize_text(paragraph.text).startswith(startswith):
            return paragraph
    raise ValueError(f"Paragraph not found: {startswith}")


def create_evidence_figure():
    items = [
        (
            "Imagem sintetica de entrada",
            ROOT / "data" / "input" / "exemplo_ferida_sintetica.png",
        ),
        (
            "Overlay tecidual gerado",
            ROOT
            / "outputs"
            / "overlays"
            / "healplus_20260520T174043Z_ac9fefb8_p1_overlay.png",
        ),
        (
            "Mapa tecidual",
            ROOT
            / "outputs"
            / "masks"
            / "healplus_20260520T174043Z_ac9fefb8_p1_tissue_map.png",
        ),
        (
            "Evolucao longitudinal demonstrativa",
            ROOT
            / "outputs"
            / "longitudinal"
            / "healplus_20260520T174043Z_ac9fefb8_p3_evolucao.png",
        ),
    ]
    cell_w, cell_h, label_h = 760, 390, 42
    margin = 30
    sheet = Image.new(
        "RGB",
        (cell_w * 2 + margin * 3, (cell_h + label_h) * 2 + margin * 3),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    for idx, (label, path) in enumerate(items):
        image = Image.open(path).convert("RGB")
        image.thumbnail((cell_w - 30, cell_h - 30))
        col = idx % 2
        row = idx // 2
        x0 = margin + col * (cell_w + margin)
        y0 = margin + row * (cell_h + label_h + margin)
        draw.rectangle(
            [x0, y0, x0 + cell_w, y0 + cell_h + label_h],
            outline=(200, 210, 218),
            width=2,
        )
        draw.text((x0 + 14, y0 + 12), label, fill=(20, 50, 70))
        img_x = x0 + (cell_w - image.width) // 2
        img_y = y0 + label_h + (cell_h - image.height) // 2
        sheet.paste(image, (img_x, img_y))
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(FIGURE_PATH, quality=95)


def replace_sources(doc: Document):
    replacements = {
        "docs/architecture/fhir-r4-interoperability.md; s": "docs/architecture/fhir-r4-interoperability.md;",
        "rc/interoperability/fhir_r4/README.md;": "src/interoperability/fhir_r4/README.md;",
        "tests/test_fhir_case_export_api.py; e": "tests/test_fhir_case_export_api.py;",
    }
    for paragraph in doc.paragraphs:
        text = normalize_text(paragraph.text)
        if text in replacements:
            paragraph.text = replacements[text]
            style_paragraph(paragraph, bullet=True)


def clean_form_noise(doc: Document):
    for paragraph in list(doc.paragraphs):
        if normalize_text(paragraph.text) in {
            "Parte superior do formulário",
            "Parte inferior do formulário",
        }:
            delete_paragraph(paragraph)


def add_front_matter_page_break(doc: Document):
    target = find_paragraph(doc, "IDENTIFICAÇÃO DO DOCUMENTO")
    breaker = target.insert_paragraph_before("")
    breaker.add_run().add_break(WD_BREAK.PAGE)


def update_metadata_tables(doc: Document):
    info = doc.tables[0]
    fields = {
        "Versão": "1.1",
        "Data de emissão": "21/05/2026",
        "Status": "Minuta técnica revisada com proposta de interoperabilidade e evidências de testes",
        "Arquivo-fonte": "Relatório RNDS em edição + relatórios HEAL+ 18/05/2026 + repo C:/Users/PEDRO/Documents/redisus + revisão Codex 21/05/2026",
    }
    for row in info.rows:
        key = normalize_text(row.cells[0].text)
        if key in fields:
            row.cells[1].text = fields[key]
    versions = doc.tables[1]
    versions.cell(5, 1).text = "20/05/2026"
    versions.cell(6, 2).text = "Equipe HEAL+ / REDI-SUS (Coordenação do projeto: Marcia Bissaco)"
    empty = versions.rows[-1]
    values = [
        "1.1",
        "21/05/2026",
        "Equipe HEAL+ / REDI-SUS; revisão documental/técnica assistida por Codex",
        "Reformulação das sugestões finais em formato de relatório, separando componentes implementados, proposta futura, lacunas RNDS, evidências de testes e figura demonstrativa do pipeline HEAL+.",
    ]
    for cell, value in zip(empty.cells, values):
        cell.text = value


def add_heading(anchor, text, level=1):
    p = add_paragraph_after(anchor, text)
    style_paragraph(p, heading_level=level)
    return p


def add_body(anchor, text):
    p = add_paragraph_after(anchor, text)
    style_paragraph(p)
    return p


def add_bullet(anchor, text):
    p = add_paragraph_after(anchor, text)
    style_paragraph(p, bullet=True)
    return p


def replace_suggested_section(doc: Document):
    start = find_paragraph(doc, "Componentes da arquitetura proposta")
    end = find_paragraph(doc, "REFERÊNCIAS")
    to_delete = []
    collect = False
    for paragraph in doc.paragraphs:
        if paragraph._element is start._element:
            collect = True
        if paragraph._element is end._element:
            break
        if collect:
            to_delete.append(paragraph)

    for paragraph in to_delete:
        delete_paragraph(paragraph)
    anchor = end.insert_paragraph_before("")

    current = add_heading(anchor, "COMPONENTES DA ARQUITETURA PROPOSTA", 1)
    current = add_body(
        current,
        "A proposta de interoperabilidade deve ser apresentada como evolução incremental do que já existe no repositório REDI-SUS. No estado atual, o projeto possui uma camada preparatória FHIR R4, endpoint interno de exportação de caso clínico e testes automatizados. A integração real com a RNDS permanece uma etapa futura, dependente de definição institucional do perfil-alvo, credenciamento, autenticação, ambiente de homologação e validação contra os modelos computacionais brasileiros aplicáveis.",
    )
    current = add_body(
        current,
        "Para evitar ambiguidade documental, a arquitetura foi separada em dois blocos: componentes já identificados/implementados e componentes propostos para futura homologação.",
    )
    page_break = add_paragraph_after(current)
    page_break.add_run().add_break(WD_BREAK.PAGE)
    current = page_break

    table_rows = [
        ("Componente", "Artefato no repositório", "Função", "Situação"),
        (
            "Frontend e jornada clínica",
            "web/redisus-frontend/",
            "Registro de pacientes, avaliações, imagens, ROI, relatórios e fluxos de uso.",
            "Parcialmente implementado/prototipado.",
        ),
        (
            "API clínica",
            "apps/api/app.py; src/dashboard/clinical_dashboard.py",
            "Contratos HTTP para pacientes, avaliações, imagens, análise assistiva e relatórios.",
            "Implementado em ambiente local/teste.",
        ),
        (
            "Camada FHIR R4",
            "src/interoperability/fhir_r4/",
            "Modelos, mapeadores, validação estrutural, cliente FHIR, exemplos e adaptação Google Cloud Healthcare.",
            "Implementada como camada preparatória.",
        ),
        (
            "Exportação do caso HEAL+",
            "GET /api/v1/lesions/<case_id>/fhir",
            "Gera Bundle collection/transaction com paciente, avaliação, imagens, inferência, plano de cuidado e proveniência.",
            "Implementada e coberta por teste.",
        ),
        (
            "Publicação controlada",
            "src/interoperability/fhir_r4/publication.py",
            "Validação do Bundle, hash estável, idempotência, retentativas e auditoria local.",
            "Implementada sem envio RNDS real.",
        ),
        (
            "Segurança de API",
            "apps/api/app.py; packages/shared/security.py; tests/test_api_security.py",
            "Autenticação, escopo de paciente, rejeição de campos inesperados e controle de escrita por perfil.",
            "Coberta por testes locais.",
        ),
    ]
    table = insert_table_after(current, table_rows, [3.2, 4.0, 5.7, 3.1])
    current = add_paragraph_after_xml(doc, table._tbl, "")

    current = add_heading(current, "TECNOLOGIAS ATUAIS E TECNOLOGIAS FUTURAS", 1)
    current = add_body(
        current,
        "A lista de tecnologias deve diferenciar o que já compõe a base técnica do REDI-SUS daquilo que é apenas opção de evolução. Na versão atual, a proposta não deve afirmar a existência de conector RNDS produtivo, barramento de mensageria operacional ou publicação homologada.",
    )
    table_rows = [
        ("Categoria", "Itens", "Uso no relatório"),
        (
            "Base atual identificada",
            "Python/Flask, frontend React/Next/Firebase, Firebase Storage/Firestore quando aplicável, camada FHIR R4, validação estrutural, exportação interna e auditoria local.",
            "Descrever como capacidade existente ou preparatória.",
        ),
        (
            "Evolução opcional",
            "Fila/eventos, RabbitMQ, AWS SNS/SQS, GCP Pub/Sub, ledger persistente, dashboard operacional de publicação e adapter RNDS.",
            "Descrever como proposta futura, condicionada a decisão arquitetural e homologação.",
        ),
        (
            "Fora do escopo atual",
            "Envio real para RNDS em produção, credenciamento institucional concluído, certificado digital configurado, token RNDS ativo e perfil nacional validado.",
            "Não declarar como implementado.",
        ),
    ]
    table = insert_table_after(current, table_rows, [4.2, 7.5, 4.3])
    current = add_paragraph_after_xml(doc, table._tbl, "")

    current = add_heading(current, "FLUXO OPERACIONAL PROPOSTO", 1)
    flow_items = [
        "O módulo HEAL+ seleciona um caso clínico com paciente, avaliação da ferida, imagens, ROI, composição tecidual, inferência, profissional, unidade/equipe e plano de cuidado quando disponível.",
        "O serviço interno ClinicalCaseFHIRExportService consolida o caso e aciona o RedisusFHIRMapper para gerar recursos FHIR R4.",
        "O Bundle é montado como collection ou transaction, contendo Patient, Practitioner, PractitionerRole, Organization, Encounter, Condition, Observation, Media, DiagnosticReport, CarePlan e Provenance, conforme disponibilidade do caso.",
        "Antes de qualquer envio externo, o pacote passa por validação estrutural, cálculo de hash estável, chave de idempotência e registro de auditoria.",
        "Em etapa futura, um RNDS Adapter / Connector Boundary deverá obter token, aplicar certificados/headers exigidos, submeter o Bundle ao endpoint oficial e persistir resposta, Location, erro, retentativas e status final.",
    ]
    for item in flow_items:
        current = add_bullet(current, item)

    current = add_heading(current, "EVENTO INTERNO DE SOLICITAÇÃO", 1)
    current = add_body(
        current,
        "O evento abaixo representa a solicitação interna de exportação FHIR do caso HEAL+. Ele não deve ser confundido com mensagem RNDS oficial; trata-se de contrato interno proposto para acionar a camada de interoperabilidade.",
    )
    table_rows = [
        ("Campo", "Exemplo/descrição"),
        ("event_type", "heal.wound_case.fhir_export_requested"),
        ("source_system", "HEAL+ / REDISUS"),
        ("case_id", "Identificador interno da lesão/caso clínico."),
        ("evaluation_id", "Identificador da avaliação selecionada; se omitido, usa a avaliação mais recente."),
        ("bundle_type", "collection ou transaction."),
        (
            "resources_expected",
            "Patient, Practitioner, PractitionerRole, Encounter, Condition, Observation, Media, DiagnosticReport, CarePlan e Provenance.",
        ),
        ("requires_professional_review", "true, reforçando o caráter assistivo e supervisionado do HEAL+."),
    ]
    table = insert_table_after(current, table_rows, [4.2, 11.8])
    current = add_paragraph_after_xml(doc, table._tbl, "")

    current = add_heading(current, "PERSISTÊNCIA, GOVERNANÇA E LGPD", 1)
    current = add_body(
        current,
        "Como o HEAL+ manipula dados de saúde, imagens clínicas e relatórios assistivos, a integração precisa prever persistência mínima para auditoria, rastreabilidade, base legal, controle de acesso e separação entre ambiente experimental e ambiente assistencial. A RNDS e a LGPD reforçam a necessidade de segurança, privacidade, finalidade e uso restrito dos dados de saúde.",
    )
    table_rows = [
        ("Grupo", "Campos mínimos recomendados"),
        (
            "Identificação e status",
            "id, event_id, source_system, case_id, evaluation_id, patient_id, status, retry_count, created_at, updated_at.",
        ),
        (
            "Governança",
            "consent_status, legal_basis, data_minimization_flag, created_by, reviewed_by, professional_cns, facility_cnes.",
        ),
        (
            "Interoperabilidade",
            "bundle_type, fhir_bundle_hash, idempotency_key, resources_expected, external_location, target_profile.",
        ),
        (
            "Auditoria e erro",
            "audit_trail, error_code, error_detail, retry_after, request_timestamp, response_timestamp.",
        ),
    ]
    table = insert_table_after(current, table_rows, [4.0, 12.0])
    current = add_paragraph_after_xml(doc, table._tbl, "")

    current = add_heading(current, "LACUNAS TÉCNICAS ANTES DA HOMOLOGAÇÃO RNDS", 1)
    gaps = [
        "Confirmar qual necessidade de troca de informação da RNDS será atendida pelo caso HEAL+ de feridas, evitando assumir que exemplos de exames/laboratório se aplicam automaticamente.",
        "Validar o perfil brasileiro/RNDS exigido para o evento escolhido e verificar se a combinação Patient, Encounter, Condition, Observation, Media, DiagnosticReport, CarePlan e Provenance é suficiente.",
        "Definir endpoint oficial, ambiente de homologação, certificado digital, cache de token, headers exigidos, CNS do profissional, CNES do estabelecimento e tratamento de Location/resposta.",
        "Estabelecer governança documental: finalidade, base legal, consentimento quando aplicável, minimização, retenção, logs, anonimização/pseudonimização e segregação entre pesquisa e assistência.",
        "Manter a linguagem clínica como assistiva e experimental: a IA do HEAL+ não deve ser apresentada como diagnóstico autônomo nem como recomendação prescritiva.",
    ]
    for gap in gaps:
        current = add_bullet(current, gap)

    current = add_heading(current, "EVIDÊNCIAS INTERNAS E TESTES REALIZADOS", 1)
    current = add_body(
        current,
        "Nesta revisão, foram consolidadas evidências de documentação, código e testes automatizados. Em 21/05/2026, no ambiente local do repositório REDISUS, foram executados 46 testes relacionados à interoperabilidade FHIR, contratos clínicos, publicação controlada e segurança básica de API, todos com resultado aprovado.",
    )
    table_rows = [
        ("Evidência", "Artefato", "Resultado/estado", "Limite declarado"),
        (
            "Arquitetura FHIR R4",
            "docs/architecture/fhir-r4-interoperability.md; src/interoperability/fhir_r4/README.md",
            "Documenta recursos suportados, endpoint interno, validação estrutural, adapter cloud e limites da camada.",
            "Não implementa integração RNDS real nesta etapa.",
        ),
        (
            "Exportação de caso clínico",
            "tests/test_fhir_case_export_api.py",
            "Teste confirma Bundle transaction com Patient, Practitioner, PractitionerRole, Condition, Encounter, Media, Observation, DiagnosticReport, CarePlan e Provenance.",
            "Exportação interna; envio externo depende de conector e homologação.",
        ),
        (
            "Camada FHIR e publicação",
            "tests/test_fhir_r4_layer.py; tests/test_fhir_publication.py; tests/test_fhir_examples_snapshot.py; tests/test_fhir_client.py",
            "29 testes aprovados em 21/05/2026: mapeamento, validação, snapshots, cliente, idempotência e retentativas.",
            "Validação estrutural local, não conformance completa contra perfil RNDS.",
        ),
        (
            "Contratos clínicos e segurança",
            "tests/test_clinical_api_contracts.py; tests/test_api_security.py; tests/test_workflow_headless_adapter.py",
            "17 testes aprovados em 21/05/2026: contratos de API, escopo de paciente, rejeição de campos indevidos e adaptação do resultado do analisador.",
            "Não substitui teste de usabilidade, pentest ou validação clínica.",
        ),
        (
            "Validação de pipeline em PIID",
            "relatorio_redisus_resolucao_com_imagens (1).docx; output/validation/piid_heal_analyzer_validation_test_current.json",
            "165/165 imagens processadas; 98,18% aceitas como ferida; tempo médio de 1429,78 ms; acurácia global de estágio 70,91% no classificador avaliado.",
            "Resultado experimental local; não é validação clínica multicêntrica.",
        ),
        (
            "Demonstração HEAL+ com imagem sintética",
            "healplus_arquitetura_ia_medica_auditavel.ipynb; outputs/reports/laudo_assistivo.txt",
            "Pipeline demonstrativo gerou ROI, overlay tecidual, Grad-CAM didático, evolução longitudinal e laudo assistivo.",
            "Saída heurística/simulada, sem dado real de paciente e sem valor diagnóstico.",
        ),
    ]
    table = insert_table_after(current, table_rows, [3.4, 4.2, 5.2, 3.2])
    current = add_paragraph_after_xml(doc, table._tbl, "")

    current = add_heading(current, "EVIDÊNCIA VISUAL DE EXECUÇÃO DO HEAL+", 1)
    current = add_body(
        current,
        "A figura a seguir usa imagem sintética e artefatos demonstrativos gerados localmente, sem exposição de imagem clínica real. A finalidade é apenas comprovar que o fluxo técnico de análise assistiva produz saídas rastreáveis que podem alimentar o pacote clínico futuro.",
    )
    pic_paragraph = add_paragraph_after(current)
    pic_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = pic_paragraph.add_run()
    run.add_picture(str(FIGURE_PATH), width=Cm(14.5))
    current = pic_paragraph
    current = add_body(
        current,
        "Figura 4 - Evidência visual demonstrativa do pipeline HEAL+ com imagem sintética: entrada, overlay, mapa tecidual e evolução longitudinal. Fonte: outputs gerados em 20/05/2026 no diretório Heal_modelo.",
    )

    current = add_heading(current, "SÍNTESE PARA VALIDAÇÃO TÉCNICA", 1)
    current = add_body(
        current,
        "Em síntese, o HEAL+ / REDI-SUS já possui início concreto de preparação para interoperabilidade: há modelagem FHIR R4, exportação estruturada de caso clínico, validação mínima, publicação controlada em camada abstrata, exemplos JSON e testes automatizados. O que ainda não existe é a integração homologada com a RNDS. Assim, recomenda-se apresentar a entrega como proposta técnica e camada preparatória, mantendo a futura integração RNDS condicionada à definição institucional do perfil de informação, credenciamento, autenticação, segurança, governança e validação técnica externa.",
    )
    add_body(
        current,
        "Essa redação permite que o documento informe corretamente que o trabalho já foi iniciado, sem prometer capacidade produtiva ainda não validada.",
    )
    delete_paragraph(anchor)


def add_internal_references(doc: Document):
    refs = find_paragraph(doc, "REFERÊNCIAS")
    insert = refs
    refs_to_add = [
        "REDISUS. Arquitetura de interoperabilidade FHIR R4. Arquivo local: docs/architecture/fhir-r4-interoperability.md. Consulta em: 21 maio 2026.",
        "REDISUS. Camada REDISUS FHIR R4. Arquivo local: src/interoperability/fhir_r4/README.md. Consulta em: 21 maio 2026.",
        "REDISUS. Testes automatizados de interoperabilidade FHIR. Arquivos locais: tests/test_fhir_r4_layer.py, tests/test_fhir_case_export_api.py, tests/test_fhir_publication.py, tests/test_fhir_examples_snapshot.py e tests/test_fhir_client.py. Execução local: 29 testes aprovados em 21 maio 2026.",
        "REDISUS. Testes automatizados de contratos clínicos e segurança. Arquivos locais: tests/test_clinical_api_contracts.py, tests/test_api_security.py e tests/test_workflow_headless_adapter.py. Execução local: 17 testes aprovados em 21 maio 2026.",
        "BRASIL. Ministério da Saúde. Guia RNDS - Introdução. Disponível em: https://rnds-guia.saude.gov.br/docs/introducao/. Acesso em: 21 maio 2026.",
        "BRASIL. Ministério da Saúde. Guia RNDS - Conector. Disponível em: https://rnds-guia.saude.gov.br/docs/conector/. Acesso em: 21 maio 2026.",
        "BRASIL. Ministério da Saúde. Guia RNDS - Ecossistema FHIR. Disponível em: https://rnds-guia.saude.gov.br/docs/rnds/tecnologias/. Acesso em: 21 maio 2026.",
    ]
    for reference in reversed(refs_to_add):
        p = add_paragraph_after(refs, reference)
        style_paragraph(p)


def polish_document(doc: Document):
    for section in doc.sections:
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.2)
        section.right_margin = Cm(2.2)
    for paragraph in doc.paragraphs:
        for run in paragraph.runs:
            if run.text:
                if not run.font.name:
                    set_run_font(run, size=10.5)
                color = run.font.color.rgb if run.font.color and run.font.color.rgb else None
                if color:
                    rgb = str(color).upper()
                    is_red_markup = (
                        rgb != "FFFFFF"
                        and int(rgb[0:2], 16) > 170
                        and int(rgb[2:4], 16) < 110
                        and int(rgb[4:6], 16) < 110
                    )
                    if is_red_markup:
                        run.font.color.rgb = RGBColor(0, 0, 0)
    for paragraph in list(doc.paragraphs):
        if normalize_text(paragraph.text) in {
            "(Documentação FHIR no Postman)",
            "Guia do conector",
        }:
            delete_paragraph(paragraph)


def main():
    create_evidence_figure()
    doc = Document(BASE_DOC)
    update_metadata_tables(doc)
    replace_sources(doc)
    clean_form_noise(doc)
    add_front_matter_page_break(doc)
    replace_suggested_section(doc)
    add_internal_references(doc)
    polish_document(doc)
    doc.save(OUT_DOC)
    print(OUT_DOC)


if __name__ == "__main__":
    main()
