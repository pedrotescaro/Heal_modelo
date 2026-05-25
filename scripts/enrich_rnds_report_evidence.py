from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

from docx import Document
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(r"C:\Users\PEDRO\Documents\Heal_modelo")
REDISUS = Path(r"C:\Users\PEDRO\Documents\redisus")

SOURCE_DOCX = ROOT / "Relatorio_tecnico_Integracao_HEAL_REDI-SUS_com_RNDS_v1.2_formatado.docx"
OUTPUT_DOCX = ROOT / "Relatorio_tecnico_Integracao_HEAL_REDI-SUS_com_RNDS_v1.3_evidencias.docx"
EVIDENCE_DIR = ROOT / "outputs" / "evidencias_relatorio_rnds"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path(r"C:\Windows\Fonts\arialbd.ttf") if bold else Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\calibrib.ttf") if bold else Path(r"C:\Windows\Fonts\calibri.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


FONT_TITLE = font(28, True)
FONT_SUBTITLE = font(20, True)
FONT_BODY = font(17)
FONT_SMALL = font(14)
FONT_TINY = font(12)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, fnt, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        bbox = draw.textbbox((0, 0), candidate, font=fnt)
        if bbox[2] - bbox[0] <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def paste_fit(canvas: Image.Image, image_path: Path, box: tuple[int, int, int, int]) -> None:
    x, y, w, h = box
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([x, y, x + w, y + h], fill=(248, 248, 248), outline=(170, 170, 170), width=1)
    if not image_path.exists():
        draw.text((x + 8, y + 8), "arquivo não encontrado", font=FONT_SMALL, fill=(80, 80, 80))
        return
    im = Image.open(image_path).convert("RGB")
    im.thumbnail((w - 10, h - 10), Image.Resampling.LANCZOS)
    px = x + (w - im.width) // 2
    py = y + (h - im.height) // 2
    canvas.paste(im, (px, py))


def create_processing_sheet() -> Path:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    out = EVIDENCE_DIR / "evidencia_processamento_atual_redisus.png"
    width, height = 1500, 940
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((40, 28), "Evidência visual de processamento atual no repositório REDI-SUS", font=FONT_TITLE, fill=(25, 25, 25))
    subtitle = "Saídas existentes em redisus/outputs: imagem original, máscara/ROI, mapa tecidual e overlay produzido pelo pipeline."
    for i, line in enumerate(wrap_text(draw, subtitle, FONT_BODY, width - 80)):
        draw.text((40, 70 + i * 24), line, font=FONT_BODY, fill=(55, 55, 55))

    samples = [
        (
            "IMG1000",
            [
                REDISUS / "outputs" / "IMG1000_original.jpg",
                REDISUS / "outputs" / "IMG1000_roi_mask.png",
                REDISUS / "outputs" / "IMG1000_tissue_map.png",
                REDISUS / "outputs" / "IMG1000_overlay.jpg",
            ],
        ),
        (
            "stage_4_18902",
            [
                REDISUS / "outputs" / "stage_4_18902_original.jpg",
                REDISUS / "outputs" / "stage_4_18902_roi_mask.png",
                REDISUS / "outputs" / "stage_4_18902_tissue_map.png",
                REDISUS / "outputs" / "stage_4_18902_overlay.jpg",
            ],
        ),
    ]
    labels = ["Original", "ROI/máscara", "Mapa tecidual", "Overlay"]
    left, top = 40, 135
    box_w, box_h = 335, 270
    gap_x, gap_y = 20, 88
    for row, (sample, paths) in enumerate(samples):
        row_y = top + row * (box_h + gap_y)
        draw.text((left, row_y - 30), sample, font=FONT_SUBTITLE, fill=(20, 20, 20))
        for col, path in enumerate(paths):
            x = left + col * (box_w + gap_x)
            paste_fit(canvas, path, (x, row_y, box_w, box_h))
            draw.text((x + 8, row_y + box_h + 8), labels[col], font=FONT_SMALL, fill=(40, 40, 40))
            rel = str(path.relative_to(REDISUS)).replace("\\", "/")
            for j, line in enumerate(wrap_text(draw, rel, FONT_TINY, box_w - 16)[:2]):
                draw.text((x + 8, row_y + box_h + 28 + j * 16), line, font=FONT_TINY, fill=(90, 90, 90))

    note = "Observação: as imagens são evidências técnicas de processamento local, não material clínico validado para diagnóstico."
    draw.rectangle([40, height - 60, width - 40, height - 25], fill=(245, 245, 245), outline=(180, 180, 180))
    draw.text((55, height - 52), note, font=FONT_SMALL, fill=(55, 55, 55))
    canvas.save(out, quality=95)
    return out


def draw_bar_chart(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, labels: list[str], values: list[float], title: str, suffix: str = "%") -> None:
    draw.text((x, y), title, font=FONT_SUBTITLE, fill=(20, 20, 20))
    chart_y = y + 45
    chart_h = h - 95
    max_val = max(values + [1.0])
    bar_gap = 18
    bar_w = max(26, (w - bar_gap * (len(values) + 1)) // len(values))
    draw.line([x + 48, chart_y, x + 48, chart_y + chart_h], fill=(70, 70, 70), width=2)
    draw.line([x + 48, chart_y + chart_h, x + w - 10, chart_y + chart_h], fill=(70, 70, 70), width=2)
    for grid in [0.25, 0.5, 0.75, 1.0]:
        gy = chart_y + chart_h - int(chart_h * grid)
        draw.line([x + 48, gy, x + w - 10, gy], fill=(225, 225, 225), width=1)
        draw.text((x + 5, gy - 8), f"{int(grid*100)}%", font=FONT_TINY, fill=(80, 80, 80))
    for i, (label, value) in enumerate(zip(labels, values)):
        bx = x + 62 + i * (bar_w + bar_gap)
        bh = int(chart_h * (value / max_val))
        by = chart_y + chart_h - bh
        shade = 65 + i * 35
        draw.rectangle([bx, by, bx + bar_w, chart_y + chart_h], fill=(shade, shade, shade), outline=(40, 40, 40))
        draw.text((bx - 2, by - 22), f"{value*100:.1f}{suffix}", font=FONT_TINY, fill=(20, 20, 20))
        draw.text((bx - 2, chart_y + chart_h + 8), label, font=FONT_TINY, fill=(40, 40, 40))


def draw_line_chart(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, sizes: list[int], tissue: list[float], stage: list[float], health: list[float]) -> None:
    draw.text((x, y), "Medetec: estabilidade vs. resolução", font=FONT_SUBTITLE, fill=(20, 20, 20))
    chart_x, chart_y = x + 55, y + 48
    chart_w, chart_h = w - 90, h - 110
    draw.rectangle([chart_x, chart_y, chart_x + chart_w, chart_y + chart_h], outline=(90, 90, 90), width=2)
    for grid in [0.5, 0.75, 0.9, 1.0]:
        gy = chart_y + chart_h - int(chart_h * grid)
        draw.line([chart_x, gy, chart_x + chart_w, gy], fill=(225, 225, 225), width=1)
        draw.text((x + 5, gy - 8), f"{int(grid*100)}%", font=FONT_TINY, fill=(80, 80, 80))
    threshold_y = chart_y + chart_h - int(chart_h * 0.9)
    for dash_x in range(chart_x, chart_x + chart_w, 18):
        draw.line([dash_x, threshold_y, dash_x + 10, threshold_y], fill=(30, 30, 30), width=1)
    def points(vals: list[float]) -> list[tuple[int, int]]:
        pts = []
        for i, val in enumerate(vals):
            px = chart_x + int(i * chart_w / (len(vals) - 1))
            py = chart_y + chart_h - int(chart_h * val)
            pts.append((px, py))
        return pts
    tissue_pts = points(tissue)
    stage_pts = points(stage)
    draw.line(tissue_pts, fill=(25, 25, 25), width=4)
    draw.line(stage_pts, fill=(115, 115, 115), width=4)
    for pts, color in [(tissue_pts, (25, 25, 25)), (stage_pts, (115, 115, 115))]:
        for px, py in pts:
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=color)
    for i, size in enumerate(sizes):
        px = chart_x + int(i * chart_w / (len(sizes) - 1))
        draw.text((px - 16, chart_y + chart_h + 10), str(size), font=FONT_TINY, fill=(40, 40, 40))
    draw.text((chart_x, chart_y + chart_h + 32), "resolução quadrada testada (px)", font=FONT_TINY, fill=(70, 70, 70))
    draw.rectangle([x + w - 235, y + 48, x + w - 20, y + 116], fill=(248, 248, 248), outline=(180, 180, 180))
    draw.line([x + w - 220, y + 67, x + w - 180, y + 67], fill=(25, 25, 25), width=4)
    draw.text((x + w - 170, y + 57), "Acordo tecido", font=FONT_TINY, fill=(40, 40, 40))
    draw.line([x + w - 220, y + 94, x + w - 180, y + 94], fill=(115, 115, 115), width=4)
    draw.text((x + w - 170, y + 84), "Acordo estágio", font=FONT_TINY, fill=(40, 40, 40))
    # Health-score delta mini bars
    base_y = y + h - 35
    draw.text((x, base_y - 56), "Delta médio do health score: menor é melhor", font=FONT_SMALL, fill=(40, 40, 40))
    max_h = max(health)
    for i, val in enumerate(health):
        px = chart_x + int(i * chart_w / (len(health) - 1))
        bh = int(45 * val / max_h)
        draw.rectangle([px - 10, base_y - bh, px + 10, base_y], fill=(165, 165, 165), outline=(80, 80, 80))


def create_metrics_sheet() -> Path:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    out = EVIDENCE_DIR / "evidencia_metricas_validacao_piid_medetec.png"
    piid = json.loads((REDISUS / "output" / "validation" / "piid_heal_analyzer_validation_test_current.json").read_text(encoding="utf-8"))
    med = json.loads((REDISUS / "output" / "validation" / "medetec_pressure_multiresolution_validation.json").read_text(encoding="utf-8"))
    width, height = 1500, 900
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((40, 26), "Evidências quantitativas de testes e validações técnicas", font=FONT_TITLE, fill=(25, 25, 25))

    # Current test result callout.
    draw.rectangle([40, 72, width - 40, 152], fill=(246, 246, 246), outline=(175, 175, 175))
    callout = (
        "Execução atual em 21/05/2026: pytest focado em FHIR/RNDS, API, segurança, workflow e processamento de imagem "
        "coletou 172 testes; resultado 172 passed em 70,42 s."
    )
    for i, line in enumerate(wrap_text(draw, callout, FONT_BODY, width - 110)):
        draw.text((58, 88 + i * 24), line, font=FONT_BODY, fill=(40, 40, 40))

    per_stage = piid["summary"]["pressure_stage_per_stage"]
    labels = ["E1", "E2", "E3", "E4"]
    values = [per_stage[f"stage_{i}"]["accuracy"] for i in range(1, 5)]
    draw_bar_chart(
        draw,
        40,
        190,
        620,
        330,
        labels,
        values,
        f"PIID: acurácia por estágio (global {piid['summary']['pressure_stage_accuracy']*100:.1f}%)",
    )
    piid_text = (
        f"PIID test split: {piid['summary']['total_images']} imagens; "
        f"{piid['summary']['analyzer_success']} processadas; "
        f"{piid['summary']['analyzer_valid_wound_rate']*100:.2f}% aceitas como ferida; "
        f"tempo médio {piid['summary']['analyzer_avg_processing_time_ms']:.2f} ms."
    )
    for i, line in enumerate(wrap_text(draw, piid_text, FONT_SMALL, 590)):
        draw.text((60, 512 + i * 20), line, font=FONT_SMALL, fill=(55, 55, 55))

    sizes = [512, 448, 320, 256, 224, 192, 160]
    vs = med["summary"]["vs_native"]
    tissue = [vs[f"resized_{s}"]["primary_tissue_agreement_rate"] for s in sizes]
    stage = [vs[f"resized_{s}"]["predicted_stage_agreement_rate"] for s in sizes]
    health = [vs[f"resized_{s}"]["avg_abs_health_score_delta"] for s in sizes]
    draw_line_chart(draw, 740, 190, 700, 330, sizes, tissue, stage, health)
    med_text = (
        f"Medetec: {med['dataset']['total_images']} imagens, validação nativo vs. múltiplas resoluções. "
        "O ponto 320x320 manteve acordo de tecido 92,57% e estágio 94,86%; 224x224 caiu para 74,86% no tecido."
    )
    for i, line in enumerate(wrap_text(draw, med_text, FONT_SMALL, 660)):
        draw.text((760, 512 + i * 20), line, font=FONT_SMALL, fill=(55, 55, 55))

    # Minimal preprocessing summary.
    pre_csv = REDISUS / "outputs" / "preprocessing_experiments" / "reports" / "preprocessing_results.csv"
    pre_count = 0
    methods: list[str] = []
    if pre_csv.exists():
        with pre_csv.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        pre_count = len(rows)
        methods = [row["preprocessing_method"] for row in rows]
    box_y = 625
    draw.rectangle([40, box_y, width - 40, height - 40], fill=(250, 250, 250), outline=(185, 185, 185))
    draw.text((58, box_y + 20), "Outras evidências complementares já consolidadas", font=FONT_SUBTITLE, fill=(25, 25, 25))
    bullets = [
        f"Pré-processamento OpenCV: {pre_count} variantes documentadas em imagem sintética ({', '.join(methods[:5])}...).",
        "Reprocessamentos HEAL_modelo: logs e saídas stage_3_4381/stage_3_18798 registram máscaras, mapas, overlays, incerteza e relatórios JSON.",
        "HEAL+ MVP demonstrativo: análise em 20/05/2026 gerou máscara, mapa tecidual, overlay, Grad-CAM demonstrativo, evolução longitudinal e laudo assistivo JSON/TXT.",
    ]
    y = box_y + 65
    for bullet in bullets:
        draw.text((65, y), "•", font=FONT_BODY, fill=(40, 40, 40))
        for j, line in enumerate(wrap_text(draw, bullet, FONT_BODY, width - 145)):
            draw.text((88, y + j * 24), line, font=FONT_BODY, fill=(45, 45, 45))
        y += 62

    canvas.save(out, quality=95)
    return out


def add_bold_paragraph_before(target, text: str):
    p = target.insert_paragraph_before()
    p.style = target.style
    p.alignment = 0
    p.paragraph_format.space_after = target.paragraph_format.space_after
    r = p.add_run(text)
    r.bold = True
    return p


def add_plain_paragraph_before(target, text: str):
    p = target.insert_paragraph_before()
    p.style = target.style
    r = p.add_run(text)
    return p


def insert_picture_before(target, image_path: Path, width_emu: int):
    p = target.insert_paragraph_before()
    p.style = target.style
    p.alignment = 1
    run = p.add_run()
    run.add_picture(str(image_path), width=width_emu)
    return p


def enrich_docx(processing_img: Path, metrics_img: Path) -> None:
    shutil.copy2(SOURCE_DOCX, OUTPUT_DOCX)
    doc = Document(str(OUTPUT_DOCX))
    for p in doc.paragraphs:
        if p.text.startswith("REDISUS. Testes automatizados de interoperabilidade FHIR e contratos clínicos."):
            p.text = (
                "REDISUS. Testes automatizados de interoperabilidade, contratos clínicos, segurança, workflow e "
                "processamento de imagem. Arquivos locais: testes FHIR/RNDS, API, segurança, workflow headless, "
                "pré-processamento, detector de ferida, analisador tecidual, analisador clínico, reconhecimento de "
                "imagem, métricas de segmentação e HEAL+ standalone. Execução local: 172 testes aprovados em 21 maio 2026."
            )
            break
    target = None
    for p in doc.paragraphs:
        if p.text.strip() == "SÍNTESE PARA VALIDAÇÃO TÉCNICA":
            target = p
            break
    if target is None:
        raise RuntimeError("Não encontrei a seção de síntese para inserir o complemento.")

    section = doc.sections[0]
    available_width = section.page_width - section.left_margin - section.right_margin

    add_bold_paragraph_before(target, "Evidências complementares acrescentadas após revisão")
    add_plain_paragraph_before(
        target,
        "Após a leitura dos relatórios de entregas, resolução com imagens, Medetec, TCC técnico e requisitos, foram acrescentadas evidências complementares sem alterar os textos e tabelas já revisados. O objetivo é registrar o estado técnico atual de forma rastreável, mantendo a interpretação assistiva e experimental do HEAL+.",
    )
    add_plain_paragraph_before(
        target,
        "Na execução local de 21/05/2026, o conjunto focado de testes automatizados coletou 172 casos e finalizou com 172 passed em 70,42 s. O pacote incluiu testes de FHIR/RNDS, exportação de caso clínico, publicação controlada, cliente FHIR, contratos clínicos, segurança de API, workflow headless, filtros de pré-processamento, detector de ferida, analisador tecidual, analisador clínico, reconhecimento de imagem, métricas de segmentação e versão standalone do HEAL+.",
    )
    add_plain_paragraph_before(
        target,
        "Como evidência de processamento em bases públicas, o relatório PIID documenta 165 imagens no split de teste, todas lidas e processadas pelo analisador, com 98,18% aceitas como ferida e acurácia global de estágio de 70,91%. O relatório Medetec documenta 175 imagens avaliadas em resolução nativa e versões redimensionadas, apontando 320 x 320 como menor ponto estável dentro dos critérios do experimento e mostrando degradação relevante abaixo disso, especialmente em 224 x 224 e 160 x 160.",
    )
    add_bold_paragraph_before(target, "Figura 7 - Saídas atuais de processamento no repositório REDI-SUS")
    insert_picture_before(target, processing_img, available_width)
    add_plain_paragraph_before(
        target,
        "Fonte: redisus/outputs/IMG1000_* e redisus/outputs/stage_4_18902_*. A figura reúne saídas locais já geradas pelo pipeline: imagem original, ROI/máscara, mapa tecidual e overlay.",
    )
    add_bold_paragraph_before(target, "Figura 8 - Evidências quantitativas de testes e validações")
    insert_picture_before(target, metrics_img, available_width)
    add_plain_paragraph_before(
        target,
        "Fonte: execução local de pytest em 21/05/2026; JSON de validação PIID e Medetec; CSV de pré-processamento OpenCV.",
    )
    add_plain_paragraph_before(
        target,
        "Essas evidências reforçam que já existe material técnico reprodutível para processamento de imagens, comparação de pré-processamento, validação com bases públicas e testes automatizados. Ainda assim, os resultados permanecem caracterizados como validação técnica local e não como validação clínica, homologação RNDS ou uso assistencial em produção.",
    )
    doc.save(str(OUTPUT_DOCX))


def main() -> None:
    processing_img = create_processing_sheet()
    metrics_img = create_metrics_sheet()
    enrich_docx(processing_img, metrics_img)
    print(OUTPUT_DOCX)
    print(processing_img)
    print(metrics_img)


if __name__ == "__main__":
    main()
