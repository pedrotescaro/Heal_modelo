from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "outputs"
OUT_PNG = REPORT_DIR / "infografico_composicao_tecidual_healplus.png"
OUT_PDF = REPORT_DIR / "infografico_composicao_tecidual_healplus.pdf"
OUT_CSV = REPORT_DIR / "infografico_composicao_tecidual_healplus_dados.csv"

WIDTH = 1800
HEIGHT = 2500

CATEGORIES = [
    ("granulacao", "Granulação", "reparo", "percentual_granulacao", "#C93438"),
    ("esfacelo", "Esfacelo-fibrina", "tecido desvitalizado", "percentual_esfacelo", "#DFA817"),
    ("necrose", "Necrose", "tecido morto", "percentual_necrose", "#3A2B24"),
    ("epitelizacao", "Epitelização", "fechamento", "percentual_epitelizacao", "#E69AB8"),
    ("nao_classificado", "Não classificado", "incerteza / revisão clínica", "percentual_nao_classificado", "#99A2AA"),
]

COLORS = {
    "bg": "#F4F7F7",
    "paper": "#FFFFFF",
    "ink": "#17212B",
    "muted": "#566777",
    "muted2": "#6C7A86",
    "line": "#DDE7EA",
    "line2": "#ECF1F3",
    "teal": "#286E73",
    "teal_dark": "#1E4F55",
    "green": "#4D8A72",
    "blue": "#315B7D",
    "footer": "#1F333D",
    "shadow": "#D7E0E3",
    "chip": "#EEF6F4",
}


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    candidates = {
        "regular": [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"],
        "bold": [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"],
        "italic": [r"C:\Windows\Fonts\segoeuii.ttf", r"C:\Windows\Fonts\ariali.ttf"],
    }[name]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


FONTS = {
    "eyebrow": font("bold", 22),
    "title": font("bold", 62),
    "subtitle": font("regular", 28),
    "h2": font("bold", 34),
    "h3": font("bold", 27),
    "body": font("regular", 22),
    "body_bold": font("bold", 22),
    "small": font("regular", 18),
    "small_bold": font("bold", 18),
    "tiny": font("regular", 15),
    "label": font("bold", 22),
    "percent": font("bold", 25),
    "bar": font("bold", 17),
}


def load_reports() -> list[dict]:
    rows: list[dict] = []
    for path in sorted(REPORT_DIR.glob("*_report.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data.get("ferida_valida", False):
            continue
        row = {
            "arquivo": data.get("nome_arquivo") or path.name.replace("_report.json", ""),
            "predominante": data.get("tecido_predominante", ""),
            "decisao": data.get("final_decision", "CV rules"),
        }
        total_known = 0.0
        for key, _label, _desc, source_key, _color in CATEGORIES[:-1]:
            value = float(data.get(source_key, 0.0) or 0.0)
            row[key] = value
            total_known += value
        row["nao_classificado"] = float(
            data.get("percentual_nao_classificado", max(0.0, 100.0 - total_known)) or 0.0
        )
        rows.append(row)
    return rows


def mean_rows(rows: list[dict]) -> dict[str, float]:
    return {key: sum(float(row[key]) for row in rows) / max(len(rows), 1) for key, *_rest in CATEGORIES}


def write_csv(rows: list[dict], means: dict[str, float]) -> None:
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "arquivo",
                "granulacao",
                "esfacelo_fibrina",
                "necrose",
                "epitelizacao",
                "nao_classificado",
                "predominante",
                "decisao",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["arquivo"],
                    f"{row['granulacao']:.4f}",
                    f"{row['esfacelo']:.4f}",
                    f"{row['necrose']:.4f}",
                    f"{row['epitelizacao']:.4f}",
                    f"{row['nao_classificado']:.4f}",
                    row["predominante"],
                    row["decisao"],
                ]
            )
        writer.writerow([])
        writer.writerow(
            [
                "MEDIA",
                f"{means['granulacao']:.4f}",
                f"{means['esfacelo']:.4f}",
                f"{means['necrose']:.4f}",
                f"{means['epitelizacao']:.4f}",
                f"{means['nao_classificado']:.4f}",
            ]
        )


def rounded_rect(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    radius: int,
    fill: str,
    outline: str | None = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def draw_card(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    *,
    radius: int = 24,
    fill: str = "#FFFFFF",
    outline: str = COLORS["line"],
) -> None:
    x1, y1, x2, y2 = xy
    for offset, shade in [(10, "#E6ECEE"), (5, COLORS["shadow"])]:
        draw.rounded_rectangle((x1, y1 + offset, x2, y2 + offset), radius=radius, fill=shade)
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=1)


def text_w(draw: ImageDraw.ImageDraw, text: str, font_obj: ImageFont.FreeTypeFont) -> int:
    box = draw.textbbox((0, 0), text, font=font_obj)
    return box[2] - box[0]


def draw_text_box(
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: tuple[int, int],
    max_width: int,
    font_obj: ImageFont.FreeTypeFont,
    fill: str = COLORS["ink"],
    line_spacing: int = 8,
) -> int:
    x, y = xy
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        if text_w(draw, trial, font_obj) <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    for line in lines:
        draw.text((x, y), line, font=font_obj, fill=fill)
        y += font_obj.size + line_spacing
    return y


def draw_icon(draw: ImageDraw.ImageDraw, x: int, y: int, kind: str, color: str = COLORS["teal"]) -> None:
    draw.rounded_rectangle((x, y, x + 48, y + 48), radius=14, fill="#EEF6F4", outline="#D6E6E2")
    cx, cy = x + 24, y + 24
    if kind == "shield":
        pts = [(cx, y + 11), (x + 36, y + 16), (x + 33, y + 34), (cx, y + 40), (x + 15, y + 34), (x + 12, y + 16)]
        draw.line(pts + [pts[0]], fill=color, width=3, joint="curve")
        draw.line((x + 19, y + 25, x + 23, y + 30, x + 31, y + 19), fill=color, width=3)
    elif kind == "method":
        nodes = [(x + 15, y + 17), (x + 33, y + 17), (x + 24, y + 34)]
        draw.line((nodes[0], nodes[1], nodes[2], nodes[0]), fill=color, width=3)
        for px, py in nodes:
            draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill="#FFFFFF", outline=color, width=3)
    elif kind == "book":
        draw.rounded_rectangle((x + 12, y + 12, x + 36, y + 37), radius=3, outline=color, width=3)
        draw.line((x + 23, y + 12, x + 23, y + 37), fill=color, width=2)
        draw.line((x + 16, y + 19, x + 21, y + 19), fill=color, width=2)
        draw.line((x + 27, y + 19, x + 34, y + 19), fill=color, width=2)
    elif kind == "review":
        draw.ellipse((x + 13, y + 12, x + 31, y + 30), outline=color, width=3)
        draw.line((x + 29, y + 29, x + 38, y + 38), fill=color, width=3)
        draw.line((x + 18, y + 21, x + 26, y + 21), fill=color, width=2)
    else:
        draw.line((cx, y + 12, cx, y + 36), fill=color, width=3)
        draw.line((x + 12, cy, x + 36, cy), fill=color, width=3)


def draw_badge(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    *,
    font_obj: ImageFont.FreeTypeFont = FONTS["small_bold"],
    fill: str = COLORS["chip"],
    outline: str = "#CFE1DD",
    ink: str = COLORS["teal_dark"],
    pad_x: int = 16,
    pad_y: int = 8,
) -> tuple[int, int, int, int]:
    x, y = xy
    box = draw.textbbox((0, 0), text, font=font_obj)
    w = box[2] - box[0] + pad_x * 2
    h = box[3] - box[1] + pad_y * 2
    rounded_rect(draw, (x, y, x + w, y + h), h // 2, fill, outline)
    draw.text((x + pad_x, y + pad_y - 1), text, font=font_obj, fill=ink)
    return (x, y, x + w, y + h)


def dominant_key(label: str) -> str:
    normalized = label.casefold()
    if "granula" in normalized:
        return "granulacao"
    if "esfacelo" in normalized or "fibrina" in normalized:
        return "esfacelo"
    if "necrose" in normalized:
        return "necrose"
    if "epitel" in normalized:
        return "epitelizacao"
    return "nao_classificado"


def draw_donut(draw: ImageDraw.ImageDraw, center: tuple[int, int], radius: int, inner_radius: int, values: dict[str, float], n: int) -> None:
    cx, cy = center
    draw.ellipse((cx - radius - 10, cy - radius + 8, cx + radius + 10, cy + radius + 28), fill="#E7EEF0")
    bbox = (cx - radius, cy - radius, cx + radius, cy + radius)
    total = sum(max(0.0, values[key]) for key, *_ in CATEGORIES)
    start = -90.0
    for key, _label, _desc, _source, color in CATEGORIES:
        angle = 360.0 * (max(0.0, values[key]) / max(total, 1e-6))
        draw.pieslice(bbox, start=start, end=start + angle, fill=color, outline="#FFFFFF")
        start += angle
    draw.ellipse((cx - inner_radius, cy - inner_radius, cx + inner_radius, cy + inner_radius), fill=COLORS["paper"])
    draw.text((cx, cy - 32), "média", anchor="mm", font=FONTS["h3"], fill=COLORS["ink"])
    draw.text((cx, cy + 8), f"n={n}", anchor="mm", font=FONTS["subtitle"], fill=COLORS["muted"])
    draw.text((cx, cy + 48), "imagens", anchor="mm", font=FONTS["small"], fill=COLORS["muted2"])


def draw_mean_legend(draw: ImageDraw.ImageDraw, values: dict[str, float], x: int, y: int) -> None:
    for key, label, desc, _source, color in CATEGORIES:
        rounded_rect(draw, (x, y + 3, x + 38, y + 41), 9, color)
        draw.text((x + 56, y), label, font=FONTS["label"], fill=COLORS["ink"])
        draw.text((x + 345, y), f"{values[key]:.1f}%", font=FONTS["percent"], fill=COLORS["ink"])
        draw.text((x + 455, y + 4), desc, font=FONTS["small"], fill=COLORS["muted"])
        y += 62


def draw_bullets(
    draw: ImageDraw.ImageDraw,
    items: Iterable[str],
    x: int,
    y: int,
    width: int,
    *,
    font_obj: ImageFont.FreeTypeFont,
    bullet_color: str = COLORS["blue"],
    line_spacing: int = 6,
) -> int:
    for item in items:
        draw.rounded_rectangle((x, y + 7, x + 10, y + 17), radius=3, fill=bullet_color)
        y = draw_text_box(draw, item, (x + 24, y), width - 24, font_obj, COLORS["ink"], line_spacing=line_spacing)
        y += 10
    return y


def make_bar_image(row: dict, bar_w: int, bar_h: int) -> Image.Image:
    bar_img = Image.new("RGBA", (bar_w, bar_h), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(bar_img)
    total = sum(max(0.0, float(row[key])) for key, *_ in CATEGORIES)
    current = 0
    for idx, (key, _label, _desc, _source, color) in enumerate(CATEGORIES):
        value = max(0.0, float(row[key]))
        if idx == len(CATEGORIES) - 1:
            seg_w = bar_w - current
        else:
            seg_w = int(round(bar_w * value / max(total, 1e-6)))
        if seg_w > 0:
            bdraw.rectangle((current, 0, current + seg_w, bar_h), fill=color)
        current += seg_w
    mask = Image.new("L", (bar_w, bar_h), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle((0, 0, bar_w, bar_h), radius=11, fill=255)
    clipped = Image.new("RGBA", (bar_w, bar_h), (0, 0, 0, 0))
    clipped.paste(bar_img, (0, 0), mask)
    return clipped


def draw_stacked_bars(img: Image.Image, draw: ImageDraw.ImageDraw, rows: list[dict], x: int, y: int, width: int) -> None:
    label_w = 250
    bar_w = 900
    chip_x = x + label_w + bar_w + 30
    bar_h = 38
    gap = 31
    draw_icon(draw, x, y - 5, "review", COLORS["blue"])
    draw.text((x + 64, y), "Percentuais reais por imagem", font=FONTS["h2"], fill=COLORS["ink"])
    draw.text(
        (x + 64, y + 43),
        "Cada barra soma 100% do leito/ROI analisado; cinza indica pixels não classificados ou sob incerteza.",
        font=FONTS["small"],
        fill=COLORS["muted"],
    )
    y += 100
    for row in rows:
        name = Path(str(row["arquivo"])).stem.replace("_original", "")
        draw.text((x, y + 6), name, font=FONTS["small_bold"], fill="#243343")
        bx = x + label_w
        rounded_rect(draw, (bx - 1, y - 1, bx + bar_w + 1, y + bar_h + 1), 12, "#E9EEF0")
        img.alpha_composite(make_bar_image(row, bar_w, bar_h), (bx, y))

        total = sum(max(0.0, float(row[key])) for key, *_ in CATEGORIES)
        current = bx
        for idx, (key, _label, _desc, _source, color) in enumerate(CATEGORIES):
            value = max(0.0, float(row[key]))
            if idx == len(CATEGORIES) - 1:
                seg_w = bx + bar_w - current
            else:
                seg_w = int(round(bar_w * value / max(total, 1e-6)))
            if seg_w >= 70 and value >= 5.0:
                txt = f"{value:.1f}"
                text_color = "#FFFFFF" if key in {"granulacao", "necrose"} else COLORS["ink"]
                draw.text((current + seg_w / 2, y + bar_h / 2), txt, anchor="mm", font=FONTS["bar"], fill=text_color)
            current += max(0, seg_w)

        dom = str(row["predominante"]).replace("Tecido de ", "")
        key = dominant_key(dom)
        color = dict((k, c) for k, _l, _d, _s, c in CATEGORIES).get(key, COLORS["muted"])
        draw_badge(
            draw,
            (chip_x, y + 1),
            dom,
            font_obj=FONTS["small_bold"],
            fill="#FFFFFF",
            outline=color,
            ink=COLORS["ink"],
            pad_x=14,
            pad_y=7,
        )
        y += bar_h + gap


def draw_header(draw: ImageDraw.ImageDraw, n: int) -> None:
    draw.rectangle((0, 0, WIDTH, 310), fill="#ECF4F2")
    draw.rectangle((0, 292, WIDTH, 310), fill=COLORS["teal"])
    draw.rounded_rectangle((90, 58, 108, 220), radius=9, fill=COLORS["teal"])
    draw.text((130, 54), "HEAL+", font=font("bold", 44), fill=COLORS["teal_dark"])
    draw.text((130, 108), "Composição tecidual em feridas crônicas", font=FONTS["title"], fill=COLORS["ink"])
    draw.text(
        (132, 190),
        "Infográfico científico calculado a partir dos relatórios locais do pipeline HEAL+",
        font=FONTS["subtitle"],
        fill=COLORS["muted"],
    )
    draw_badge(draw, (1338, 74), f"dados locais: n={n}", fill="#FFFFFF", outline="#C8DCD8", ink=COLORS["teal_dark"])
    draw_icon(draw, 1602, 70, "shield", COLORS["teal"])
    draw.text((1660, 76), "assistivo", font=FONTS["small_bold"], fill=COLORS["teal_dark"])
    draw.text((1660, 103), "não diagnóstico", font=FONTS["small_bold"], fill=COLORS["teal_dark"])


def create_infographic(rows: list[dict]) -> None:
    means = mean_rows(rows)
    write_csv(rows, means)

    base = Image.new("RGBA", (WIDTH, HEIGHT), COLORS["bg"])
    draw = ImageDraw.Draw(base)
    draw_header(draw, len(rows))

    draw_card(draw, (90, 360, 1710, 960))
    draw.text((130, 405), "Média da composição", font=FONTS["h2"], fill=COLORS["ink"])
    draw_text_box(
        draw,
        "Média simples entre imagens; não representa prevalência populacional.",
        (130, 450),
        510,
        FONTS["small"],
        COLORS["muted"],
        line_spacing=5,
    )
    draw_donut(draw, (430, 700), 200, 88, means, len(rows))
    draw.line((720, 415, 720, 900), fill=COLORS["line2"], width=2)
    draw.text((770, 405), "Classes teciduais HEAL+", font=FONTS["h2"], fill=COLORS["ink"])
    draw_mean_legend(draw, means, 770, 480)
    draw_icon(draw, 770, 808, "review", COLORS["blue"])
    note = (
        "Os percentuais são calculados por pixel dentro da ROI/leito da ferida. "
        "A classe cinza agrupa pixels não classificados, incerteza técnica ou necessidade de revisão clínica."
    )
    draw_text_box(draw, note, (835, 806), 760, FONTS["body"], "#334155", line_spacing=8)

    draw_card(draw, (90, 1015, 1710, 1620))
    draw_stacked_bars(base, draw, rows, 130, 1060, 1540)

    draw_card(draw, (90, 1680, 875, 2270))
    draw_icon(draw, 130, 1723, "method", COLORS["teal"])
    draw.text((194, 1725), "Método", font=FONTS["h2"], fill=COLORS["ink"])
    method_items = [
        "Segmentação da ROI/leito e cálculo da composição tecidual por pixel.",
        "Pipeline CV explicável: HSV, LAB, textura, zonas e regras clínicas auditáveis.",
        "Camada neural experimental: U-Net/WSNetPatchFusion para ROI; TissueProposalUNet para proposta tecidual.",
        "Treino auxiliar com adaptação adversarial, pseudo-rótulos fracos e validação por Dice/IoU/matriz de confusão.",
        "Resultado assistivo para triagem, documentação e discussão; não substitui avaliação profissional.",
    ]
    draw_bullets(draw, method_items, 130, 1802, 690, font_obj=FONTS["body"], bullet_color=COLORS["teal"])

    draw_card(draw, (925, 1680, 1710, 2270))
    draw_icon(draw, 965, 1723, "book", COLORS["green"])
    draw.text((1029, 1725), "Bases e literatura", font=FONTS["h2"], fill=COLORS["ink"])
    refs = [
        "WoundTissue: 147 imagens; granulation, slough, maceration, necrosis, bone, tendon. Kabir et al., 2025, arXiv:2502.10652.",
        "CO2Wounds-V2: 607 imagens rotuladas + 157 sem rótulo; feridas crônicas por smartphone. Sanchez et al., 2024, DOI:10.17632/s2w7rjwz49.2.",
        "FUSeg/AZH-UWM: 1210 imagens de úlcera de pé, 889 pacientes; ROI binária. FUSeg 2024 Information; Wang et al., 2020 Sci Rep.",
        "WSNet/WoundSeg: arquitetura global-local para segmentação de feridas. Oota et al., 2023 WACV.",
        "HEAL+ pseudo-labels locais: usados apenas como dado fraco/comparativo, não como ground truth clínico.",
    ]
    draw_bullets(draw, refs, 965, 1802, 690, font_obj=FONTS["small"], bullet_color=COLORS["green"], line_spacing=6)

    draw.rectangle((0, 2320, WIDTH, HEIGHT), fill=COLORS["footer"])
    draw_icon(draw, 90, 2350, "shield", "#D7F0EA")
    draw.text((154, 2351), "Aviso ético", font=FONTS["body_bold"], fill="#F6F8FA")
    footer = (
        "HEAL+ é uma ferramenta assistiva e experimental. A interpretação clínica deve ser feita por profissional habilitado, "
        "considerando exame físico, história e evolução da ferida."
    )
    draw_text_box(draw, footer, (154, 2388), 1370, FONTS["body"], "#EEF4F5", line_spacing=7)
    draw.text(
        (90, 2460),
        f"Fonte dos dados locais: {REPORT_DIR}\\*_report.json | arte gerada automaticamente",
        font=FONTS["tiny"],
        fill="#B9C7CC",
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    rgb = base.convert("RGB")
    rgb.save(OUT_PNG, quality=98)
    rgb.save(OUT_PDF, "PDF", resolution=300.0)


if __name__ == "__main__":
    REPORT_ROWS = load_reports()
    if not REPORT_ROWS:
        raise SystemExit("Nenhum relatório válido encontrado em outputs/*_report.json")
    create_infographic(REPORT_ROWS)
    print(OUT_PNG)
    print(OUT_PDF)
    print(OUT_CSV)
