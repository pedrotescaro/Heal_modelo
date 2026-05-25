from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, RGBColor
from docx.text.paragraph import Paragraph
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
REDISUS_ROOT = Path(r"C:\Users\PEDRO\Documents\redisus")
BASE_DOC = next(
    p
    for p in ROOT.glob("Relat*.docx")
    if "Integracao_HEAL_REDI-SUS_com_RNDS_v1.0" in p.name
)
OUT_DOC = ROOT / "Relatorio_tecnico_Integracao_HEAL_REDI-SUS_com_RNDS_v1.2_formatado.docx"
FIG_DIR = ROOT / "outputs" / "evidencias_relatorio_rnds"
FIG_REPROCESS = FIG_DIR / "evidencia_reprocessamentos_stage_4381.png"
FIG_DEMO = FIG_DIR / "evidencia_pipeline_healplus_demo.png"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def find_paragraph(doc: Document, startswith: str):
    for p in doc.paragraphs:
        if norm(p.text).startswith(startswith):
            return p
    raise ValueError(startswith)


def delete_paragraph(paragraph):
    element = paragraph._element
    element.getparent().remove(element)
    paragraph._p = paragraph._element = None


def add_paragraph_after(paragraph, text: str = ""):
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    p = Paragraph(new_p, paragraph._parent)
    if text:
        p.add_run(text)
    return p


def add_paragraph_after_xml(doc: Document, anchor_xml, text: str = ""):
    new_p = OxmlElement("w:p")
    anchor_xml.addnext(new_p)
    p = Paragraph(new_p, doc._body)
    if text:
        p.add_run(text)
    return p


def copy_paragraph_format(dst, src):
    dst.style = src.style
    dst.alignment = src.alignment
    dst.paragraph_format.left_indent = src.paragraph_format.left_indent
    dst.paragraph_format.right_indent = src.paragraph_format.right_indent
    dst.paragraph_format.first_line_indent = src.paragraph_format.first_line_indent
    dst.paragraph_format.space_before = src.paragraph_format.space_before
    dst.paragraph_format.space_after = src.paragraph_format.space_after
    dst.paragraph_format.line_spacing = src.paragraph_format.line_spacing


def add_heading(anchor, text, proto):
    p = add_paragraph_after(anchor)
    copy_paragraph_format(p, proto)
    run = p.add_run(text)
    run.bold = True
    return p


def add_subheading(anchor, text, proto):
    p = add_paragraph_after(anchor)
    copy_paragraph_format(p, proto)
    run = p.add_run(text)
    run.bold = True
    return p


def add_body(anchor, text, proto):
    p = add_paragraph_after(anchor)
    copy_paragraph_format(p, proto)
    p.add_run(text)
    return p


def add_bullet(anchor, text, proto):
    p = add_paragraph_after(anchor, "•   " + text)
    copy_paragraph_format(p, proto)
    return p


def insert_table_after(anchor, rows, table_proto=None):
    doc = anchor._parent
    table = doc.add_table(rows=len(rows), cols=len(rows[0]), width=Cm(15))
    if table_proto is not None and table_proto.style is not None:
        table.style = table_proto.style
    else:
        table.style = "TableGrid"
    table._tbl.getparent().remove(table._tbl)
    anchor._p.addnext(table._tbl)
    for r_idx, row in enumerate(rows):
        for c_idx, value in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.text = ""
            p = cell.paragraphs[0]
            if value:
                run = p.add_run(str(value))
                if r_idx == 0:
                    run.bold = True
    return table


def replace_text_in_tables(doc: Document):
    fields = {
        "Versão": "1.2",
        "Data de emissão": "21/05/2026",
        "Status": "Minuta técnica revisada em formato do relatório original, com proposta de interoperabilidade e evidências ampliadas de testes",
        "Arquivo-fonte": "Relatório RNDS em edição + relatórios HEAL+ 18/05/2026 + repo C:/Users/PEDRO/Documents/redisus + revisão 21/05/2026",
    }
    table = doc.tables[0]
    for row in table.rows:
        key = norm(row.cells[0].text)
        if key in fields:
            row.cells[1].text = fields[key]
    versions = doc.tables[1]
    versions.cell(5, 1).text = "20/05/2026"
    versions.cell(6, 2).text = "Equipe HEAL+ / REDI-SUS (Coordenação do projeto: Marcia Bissaco)"
    row = versions.rows[-1]
    values = [
        "1.2",
        "21/05/2026",
        "Equipe HEAL+ / REDI-SUS; revisão documental/técnica assistida por Codex",
        "Ajuste da redação final ao formato original do relatório, remoção de marcações de sugestão, separação entre proposta e implementação, e ampliação das evidências de testes, reprocessamentos e saídas geradas.",
    ]
    for cell, value in zip(row.cells, values):
        cell.text = value


def summarize_csv(path: Path, max_rows: int = 6):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows[:max_rows], len(rows)


def get_validation_summaries():
    summaries = {}
    piid = REDISUS_ROOT / "output" / "validation" / "piid_heal_analyzer_validation_test_current.json"
    if piid.exists():
        data = json.loads(piid.read_text(encoding="utf-8", errors="replace"))
        s = data["summary"]
        summaries["piid"] = (
            f"{s['total_images']} imagens no split de teste; {s['analyzer_success']} processadas; "
            f"{s['analyzer_valid_wound_rate']*100:.2f}% aceitas como ferida; "
            f"tempo médio {s['analyzer_avg_processing_time_ms']:.2f} ms; "
            f"acurácia de estágio {s['pressure_stage_accuracy']*100:.2f}%."
        )
    med = REDISUS_ROOT / "output" / "validation" / "medetec_pressure_multiresolution_validation.json"
    if med.exists():
        data = json.loads(med.read_text(encoding="utf-8", errors="replace"))
        ds = data["dataset"]
        vs = data["summary"]["vs_native"]
        parts = []
        for size in ("512", "448", "320", "256", "224", "160"):
            if size in vs:
                item = vs[size]
                parts.append(
                    f"{size}x{size}: tecido {item.get('dominant_tissue_agreement', 0)*100:.2f}%"
                )
        summaries["medetec"] = f"{ds.get('total_images', 0)} imagens Medetec em validação multirresolução; " + "; ".join(parts[:6]) + "."
    spatial = REDISUS_ROOT / "output" / "reports" / "piid_spatial_resolution_experiment.json"
    if spatial.exists():
        data = json.loads(spatial.read_text(encoding="utf-8", errors="replace"))
        summaries["spatial"] = (
            f"Experimento PIID com {data['n_images']} imagens, baseline {data['baseline_resolution_px']} px "
            f"e resolução mínima recomendada no arquivo: {data['recommended_min_resolution_px']} px, "
            "devendo ser tratado como evidência técnica local, não parâmetro clínico universal."
        )
    return summaries


def create_contact_sheet(items, out_path: Path, *, cols=3, cell_w=500, cell_h=340):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    label_h = 46
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w, rows * (cell_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for idx, (label, path) in enumerate(items):
        if not path.exists():
            continue
        image = Image.open(path).convert("RGB")
        image.thumbnail((cell_w - 24, cell_h - 24))
        col = idx % cols
        row = idx // cols
        x0 = col * cell_w
        y0 = row * (cell_h + label_h)
        draw.rectangle([x0 + 6, y0 + 6, x0 + cell_w - 6, y0 + cell_h + label_h - 6], outline=(190, 190, 190), width=1)
        draw.text((x0 + 14, y0 + 14), label, fill=(0, 0, 0))
        x = x0 + (cell_w - image.width) // 2
        y = y0 + label_h + (cell_h - image.height) // 2
        sheet.paste(image, (x, y))
    sheet.save(out_path, quality=95)


def make_figures():
    create_contact_sheet(
        [
            ("Original stage_3_4381", ROOT / "outputs" / "_fix_stage_4381_cv" / "stage_3_4381_original_original.jpg"),
            ("CV overlay", ROOT / "outputs" / "_fix_stage_4381_cv" / "stage_3_4381_original_overlay.png"),
            ("Neural overlay", ROOT / "outputs" / "_fix_stage_4381_neural" / "stage_3_4381_original_neural_overlay.png"),
            ("Auto neural v2", ROOT / "outputs" / "_fix_stage_4381_auto_neural_v2" / "stage_3_4381_original_neural_overlay.png"),
            ("Explicit off overlay", ROOT / "outputs" / "_fix_stage_4381_explicit_off" / "stage_3_4381_original_overlay.png"),
            ("Mapa de incerteza", ROOT / "outputs" / "_fix_stage_4381_neural" / "stage_3_4381_original_neural_uncertainty.png"),
        ],
        FIG_REPROCESS,
        cols=3,
    )
    create_contact_sheet(
        [
            ("Entrada sintetica", ROOT / "data" / "input" / "exemplo_ferida_sintetica.png"),
            ("Overlay tecidual", ROOT / "outputs" / "overlays" / "healplus_20260520T174043Z_ac9fefb8_p1_overlay.png"),
            ("Mapa tecidual", ROOT / "outputs" / "masks" / "healplus_20260520T174043Z_ac9fefb8_p1_tissue_map.png"),
            ("Grad-CAM demo", ROOT / "outputs" / "gradcam" / "healplus_20260520T174043Z_ac9fefb8_p2_gradcam_demo.png"),
            ("Evolucao longitudinal", ROOT / "outputs" / "longitudinal" / "healplus_20260520T174043Z_ac9fefb8_p3_evolucao.png"),
        ],
        FIG_DEMO,
        cols=2,
        cell_w=620,
        cell_h=360,
    )


def remove_suggested_section_and_insert(doc: Document):
    heading_proto = find_paragraph(doc, "INTEGRAÇÃO ENTRE APLICAÇÕES")
    subheading_proto = find_paragraph(doc, "Contextualização da integração")
    body_proto = find_paragraph(doc, "Este relatório técnico constitui")
    table_proto = doc.tables[0]

    start = find_paragraph(doc, "Componentes da arquitetura proposta")
    end = find_paragraph(doc, "REFERÊNCIAS")
    collect = False
    for p in list(doc.paragraphs):
        if p._element is start._element:
            collect = True
        if p._element is end._element:
            break
        if collect:
            delete_paragraph(p)

    anchor = end.insert_paragraph_before("")

    cur = add_heading(anchor, "COMPONENTES DA ARQUITETURA PROPOSTA", heading_proto)
    cur = add_body(cur, "A proposta de interoperabilidade deve ser apresentada como evolução incremental do que já existe no repositório REDI-SUS. No estado atual, o projeto possui camada preparatória FHIR R4, endpoint interno de exportação de caso clínico, validação estrutural, publicação controlada e testes automatizados. A integração homologada com a RNDS permanece etapa futura, dependente de definição institucional do perfil de informação, credenciamento, autenticação, ambiente de homologação, certificado digital e validação contra os modelos computacionais aplicáveis.", body_proto)
    cur = add_body(cur, "Para manter precisão técnica, este relatório separa componentes já existentes de componentes planejados.", body_proto)
    table = insert_table_after(cur, [
        ["Componente", "Artefato/evidência", "Situação no relatório"],
        ["Camada FHIR R4", "src/interoperability/fhir_r4/; docs/architecture/fhir-r4-interoperability.md", "Preparatória/implementada localmente; sem afirmar envio RNDS real."],
        ["Exportação de caso clínico", "GET /api/v1/lesions/<case_id>/fhir; tests/test_fhir_case_export_api.py", "Gera Bundle collection/transaction para uso interno e validação técnica."],
        ["Publicação controlada", "src/interoperability/fhir_r4/publication.py", "Prevê hash, idempotência, retentativas e auditoria local; não substitui conector RNDS homologado."],
        ["Frontend/API clínica", "web/redisus-frontend/; apps/api/app.py", "Base para registros, imagens, ROI, avaliações, relatórios e autenticação local."],
        ["Adapter RNDS", "A definir após perfil, credenciamento, certificado e ambiente de homologação", "Proposta futura."],
    ], table_proto)
    cur = add_paragraph_after_xml(doc, table._tbl)

    cur = add_heading(cur, "TESTES E EVIDÊNCIAS TÉCNICAS REALIZADAS", heading_proto)
    cur = add_body(cur, "As evidências abaixo consolidam testes automatizados, validações com bases públicas/sintéticas e reprocessamentos locais feitos ao longo do desenvolvimento. Esses resultados demonstram avanço técnico e reprodutibilidade parcial, mas não constituem validação clínica, homologação RNDS ou autorização para uso assistencial autônomo.", body_proto)

    validation = get_validation_summaries()
    rows = [
        ["Grupo de evidência", "Arquivos/saídas", "Resultado documentável"],
        ["Testes FHIR e API executados em 21/05/2026", "tests/test_fhir_r4_layer.py; test_fhir_case_export_api.py; test_fhir_publication.py; test_fhir_examples_snapshot.py; test_fhir_client.py; test_clinical_api_contracts.py; test_api_security.py; test_workflow_headless_adapter.py", "46 testes aprovados: 29 FHIR/interoperabilidade e 17 contratos clínicos/segurança."],
        ["Validação PIID", "redisus/output/validation/piid_heal_analyzer_validation_test_current.json", validation.get("piid", "Arquivo de validação PIID identificado.")],
        ["Validação Medetec multirresolução", "redisus/output/validation/medetec_pressure_multiresolution_validation.json", validation.get("medetec", "Arquivo de validação Medetec identificado.")],
        ["Experimento PIID de resolução espacial", "redisus/output/reports/piid_spatial_resolution_experiment.json", validation.get("spatial", "Experimento de resolução identificado.")],
        ["Pré-processamento OpenCV", "redisus/outputs/preprocessing_experiments/reports/preprocessing_results.csv; comparison_grids/synthetic_wound_comparison_grid.jpg", "10 variantes geradas: original, mediana, gaussiana, equalização, CLAHE e combinações. Execução sobre imagem sintética, sem dado real de paciente."],
        ["HEAL+ MVP demonstrativo", "Heal_modelo/outputs/reports/analysis_result.json; laudo_assistivo.txt; masks/; overlays/; gradcam/; longitudinal/", "Geração de ROI, máscara, mapa tecidual, overlay, Grad-CAM demonstrativo, gráfico longitudinal e laudo assistivo."],
        ["Reprocessamentos locais repetidos", "Heal_modelo/outputs/_dl_validation_smoke*, _classic_smoke, _neural_*, _fix_stage_4381_* e outputs/processing_log.txt", "Rodadas sucessivas documentam comparação entre caminho clássico, neural, auto-neural, desligamento explícito e ajustes de ROI/tecido."],
    ]
    table = insert_table_after(cur, rows, table_proto)
    cur = add_paragraph_after_xml(doc, table._tbl)

    cur = add_subheading(cur, "Evidências de reprocessamento de imagens", subheading_proto)
    cur = add_body(cur, "Foram identificados 25 arquivos processing_log.txt no diretório Heal_modelo/outputs, além do processing_log.txt do repositório redisus. Esses logs registram execuções entre 11/05/2026 e 15/05/2026, incluindo testes smoke, comparação de pré-processamento, validações DL, integração WSeg/WSNet, tentativas neural/classic e correções sucessivas para o caso stage_3_4381.", body_proto)
    rows = [
        ["Período/rodada", "Diretórios/arquivos", "Evidência gerada"],
        ["11/05 a 12/05/2026", "outputs/processing_log.txt; outputs/resumo_resultados.csv", "Processamento de imagens stage_3_1192, stage_3_1760, stage_3_4381, stage_3_11492 e stage_3_18798, com CSV consolidado."],
        ["12/05/2026", "outputs/_preprocess_compare_smoke; _preprocess_compare_final; _extent_*", "Comparações de extensão e pré-processamento em imagens stage_3_1192, stage_3_1403 e stage_3_4907."],
        ["13/05/2026", "outputs/_dl_validation_smoke, _dl_validation_smoke2, _dl_validation_smoke3, _classic_smoke, _neural_*", "Rodadas repetidas para comparar caminho clássico, validação DL e propostas neurais."],
        ["15/05/2026", "outputs/_fix_stage_4381_cv; _fix_stage_4381_neural; _fix_stage_4381_auto_neural; _fix_stage_4381_auto_neural_v2; _fix_stage_4381_explicit_off", "Comparação direta de tentativas sobre a mesma imagem, com original, ROI, máscara final, overlay clássico, overlay neural, mapa tecidual, incerteza e relatório JSON."],
        ["20/05/2026", "outputs/reports/analysis_result.json; laudo_assistivo.txt; masks/; overlays/; gradcam/; longitudinal/", "Execução modular P1-P4 demonstrativa em imagem sintética, com arquivos auditáveis e sem exposição de paciente real."],
    ]
    table = insert_table_after(cur, rows, table_proto)
    cur = add_paragraph_after_xml(doc, table._tbl)

    cur = add_subheading(cur, "Figura 4 - Comparação de reprocessamentos do caso stage_3_4381", subheading_proto)
    p = add_paragraph_after(cur)
    p.add_run().add_picture(str(FIG_REPROCESS), width=Cm(13.8))
    cur = p
    cur = add_body(cur, "Fonte: elaboração própria a partir dos diretórios outputs/_fix_stage_4381_cv, outputs/_fix_stage_4381_neural, outputs/_fix_stage_4381_auto_neural_v2 e outputs/_fix_stage_4381_explicit_off.", body_proto)

    pre_grid = REDISUS_ROOT / "outputs" / "preprocessing_experiments" / "reports" / "comparison_grids" / "synthetic_wound_comparison_grid.png"
    if pre_grid.exists():
        cur = add_subheading(cur, "Figura 5 - Grade de comparação de pré-processamento OpenCV", subheading_proto)
        p = add_paragraph_after(cur)
        p.add_run().add_picture(str(pre_grid), width=Cm(13.8))
        cur = p
        cur = add_body(cur, "Fonte: redisus/outputs/preprocessing_experiments/reports/comparison_grids/synthetic_wound_comparison_grid.png. A execução foi feita com imagem sintética e registra variantes de mediana, gaussiana, equalização e CLAHE.", body_proto)

    cur = add_subheading(cur, "Figura 6 - Evidência demonstrativa do pipeline HEAL+", subheading_proto)
    p = add_paragraph_after(cur)
    p.add_run().add_picture(str(FIG_DEMO), width=Cm(13.8))
    cur = p
    cur = add_body(cur, "Fonte: Heal_modelo/outputs gerados em 20/05/2026. A figura usa imagem sintética e artefatos demonstrativos, sem imagem clínica real de paciente.", body_proto)

    cur = add_heading(cur, "SÍNTESE PARA VALIDAÇÃO TÉCNICA", heading_proto)
    cur = add_body(cur, "Com base nos documentos, códigos e artefatos avaliados, é adequado afirmar que o HEAL+ / REDI-SUS já iniciou a preparação para interoperabilidade: existe camada FHIR R4, exportação estruturada de caso clínico, validação estrutural, publicação controlada em camada abstrata, exemplos JSON, testes automatizados e várias evidências de processamento de imagens. Ainda não é adequado afirmar integração RNDS homologada ou envio real em produção.", body_proto)
    cur = add_body(cur, "A redação recomendada para a equipe técnica é: proposta técnica de interoperabilidade e camada preparatória para futura integração RNDS, condicionada à definição institucional do perfil de informação, credenciamento, autenticação, governança, segurança, homologação e validação técnica externa.", body_proto)

    delete_paragraph(anchor)


def clean_form_noise_and_red(doc: Document):
    for p in list(doc.paragraphs):
        if norm(p.text) in {
            "Parte superior do formulário",
            "Parte inferior do formulário",
            "(Documentação FHIR no Postman)",
            "Guia do conector",
        }:
            delete_paragraph(p)
            continue
        for run in p.runs:
            color = run.font.color.rgb if run.font.color and run.font.color.rgb else None
            if color:
                rgb = str(color).upper()
                is_red_markup = (
                    int(rgb[0:2], 16) > 170
                    and int(rgb[2:4], 16) < 80
                    and int(rgb[4:6], 16) < 80
                )
                if is_red_markup:
                    run.font.color.rgb = RGBColor(0, 0, 0)


def add_references(doc: Document):
    refs = find_paragraph(doc, "REFERÊNCIAS")
    paragraphs = doc.paragraphs
    idx = next(i for i, p in enumerate(paragraphs) if p._element is refs._element)
    ref_proto = None
    for p in paragraphs[idx + 1 :]:
        if norm(p.text):
            ref_proto = p
            break
    if ref_proto is None:
        ref_proto = refs
    additions = [
        "REDISUS. Arquitetura de interoperabilidade FHIR R4. Arquivo local: docs/architecture/fhir-r4-interoperability.md. Consulta em: 21 maio 2026.",
        "REDISUS. Camada REDISUS FHIR R4. Arquivo local: src/interoperability/fhir_r4/README.md. Consulta em: 21 maio 2026.",
        "REDISUS. Testes automatizados de interoperabilidade FHIR e contratos clínicos. Arquivos locais: tests/test_fhir_r4_layer.py, tests/test_fhir_case_export_api.py, tests/test_fhir_publication.py, tests/test_fhir_examples_snapshot.py, tests/test_fhir_client.py, tests/test_clinical_api_contracts.py, tests/test_api_security.py e tests/test_workflow_headless_adapter.py. Execução local: 46 testes aprovados em 21 maio 2026.",
        "REDISUS. Evidências de processamento HEAL+. Arquivos locais: Heal_modelo/outputs/processing_log.txt, Heal_modelo/outputs/resumo_resultados.csv e subdiretórios outputs/_fix_stage_4381_*. Consulta em: 21 maio 2026.",
        "REDISUS. Experimentos de pré-processamento OpenCV. Arquivo local: redisus/outputs/preprocessing_experiments/reports/preprocessing_results.csv. Consulta em: 21 maio 2026.",
    ]
    for item in reversed(additions):
        p = add_paragraph_after(refs, item)
        copy_paragraph_format(p, ref_proto)


def main():
    make_figures()
    doc = Document(BASE_DOC)
    replace_text_in_tables(doc)
    clean_form_noise_and_red(doc)
    remove_suggested_section_and_insert(doc)
    add_references(doc)
    doc.save(OUT_DOC)
    print(OUT_DOC)


if __name__ == "__main__":
    main()
