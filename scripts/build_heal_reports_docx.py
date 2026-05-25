from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "relatorios_docx_abnt"

SOURCES = [
    (
        ROOT / "01_relatorio_tecnico_principal_healplus_redisus (1).md",
        OUT_DIR / "01_relatorio_tecnico_principal_healplus_redisus.docx",
    ),
    (
        ROOT / "02_requisitos_sistema_healplus_redisus.md",
        OUT_DIR / "02_requisitos_sistema_healplus_redisus.docx",
    ),
    (
        ROOT / "03_requisitos_clinicos_healplus_redisus.md",
        OUT_DIR / "03_requisitos_clinicos_healplus_redisus.docx",
    ),
]

BODY_FONT = "Times New Roman"
ACCENT = RGBColor(0, 0, 0)
ACCENT_DARK = RGBColor(0, 0, 0)
MUTED = RGBColor(0, 0, 0)
TABLE_HEADER = "D9D9D9"
TABLE_ALT = "FFFFFF"
TABLE_BORDER = "000000"


WORD_FIXES = {
    "acao": "ação",
    "acoes": "ações",
    "acuracia": "acurácia",
    "academica": "acadêmica",
    "academico": "acadêmico",
    "aceitacao": "aceitação",
    "aceitavel": "aceitável",
    "aderencia": "aderência",
    "alem": "além",
    "alegacao": "alegação",
    "alegacoes": "alegações",
    "alteracao": "alteração",
    "alteracoes": "alterações",
    "analise": "análise",
    "analises": "análises",
    "anatomica": "anatômica",
    "anatomico": "anatômico",
    "angulo": "ângulo",
    "anonimizacao": "anonimização",
    "anotacao": "anotação",
    "apendice": "apêndice",
    "apendices": "apêndices",
    "aplicavel": "aplicável",
    "aprovacao": "aprovação",
    "area": "área",
    "associacao": "associação",
    "ate": "até",
    "atencao": "atenção",
    "atuacao": "atuação",
    "auditaveis": "auditáveis",
    "ausencia": "ausência",
    "autenticacao": "autenticação",
    "automatica": "automática",
    "automatico": "automático",
    "autorizacao": "autorização",
    "autonoma": "autônoma",
    "avaliacao": "avaliação",
    "avaliacoes": "avaliações",
    "basica": "básica",
    "binaria": "binária",
    "binarias": "binárias",
    "camera": "câmera",
    "caracteristicas": "características",
    "caracterizacao": "caracterização",
    "cenario": "cenário",
    "cirurgica": "cirúrgica",
    "cirurgicas": "cirúrgicas",
    "classica": "clássica",
    "classicas": "clássicas",
    "classico": "clássico",
    "classificacao": "classificação",
    "clinica": "clínica",
    "clinicas": "clínicas",
    "clinico": "clínico",
    "clinicos": "clínicos",
    "codigo": "código",
    "codigos": "códigos",
    "comentario": "comentário",
    "comercializacao": "comercialização",
    "comparacao": "comparação",
    "comparacoes": "comparações",
    "compativeis": "compatíveis",
    "composicao": "composição",
    "compreensivel": "compreensível",
    "comunicacao": "comunicação",
    "conclusao": "conclusão",
    "condicao": "condição",
    "confianca": "confiança",
    "confiaveis": "confiáveis",
    "configuracoes": "configurações",
    "confirmacao": "confirmação",
    "concluida": "concluída",
    "consideracao": "consideração",
    "consistencia": "consistência",
    "consolidacao": "consolidação",
    "contem": "contém",
    "conteudo": "conteúdo",
    "continuo": "contínuo",
    "conversao": "conversão",
    "coordenacao": "coordenação",
    "correcao": "correção",
    "criterio": "critério",
    "criterios": "critérios",
    "critica": "crítica",
    "critico": "crítico",
    "criticos": "críticos",
    "cronica": "crônica",
    "cronicas": "crônicas",
    "cronologica": "cronológica",
    "decisao": "decisão",
    "decisoria": "decisória",
    "declaracao": "declaração",
    "definicao": "definição",
    "dependencia": "dependência",
    "deriva": "deriva",
    "descamacao": "descamação",
    "descricao": "descrição",
    "desnecessarios": "desnecessários",
    "deteccao": "detecção",
    "deterministicos": "determinísticos",
    "diabetico": "diabético",
    "diagnostica": "diagnóstica",
    "diagnostico": "diagnóstico",
    "dimensao": "dimensão",
    "dimensoes": "dimensões",
    "direcao": "direção",
    "discussao": "discussão",
    "disponivel": "disponível",
    "disponiveis": "disponíveis",
    "distancia": "distância",
    "distribuicao": "distribuição",
    "distribuida": "distribuída",
    "distribuidas": "distribuídas",
    "documentacao": "documentação",
    "edicao": "edição",
    "enfase": "ênfase",
    "epitelio": "epitélio",
    "epitelizacao": "epitelização",
    "especifica": "específica",
    "especificas": "específicas",
    "especificos": "específicos",
    "estao": "estão",
    "estagio": "estágio",
    "estagios": "estágios",
    "etica": "ética",
    "eticas": "éticas",
    "etico": "ético",
    "eticos": "éticos",
    "etiologicas": "etiológicas",
    "evidencia": "evidência",
    "evidencias": "evidências",
    "evolucao": "evolução",
    "exclusao": "exclusão",
    "exclusoes": "exclusões",
    "exibicao": "exibição",
    "existencia": "existência",
    "expansao": "expansão",
    "exploratoria": "exploratória",
    "exploratorio": "exploratório",
    "exploratorios": "exploratórios",
    "exportacao": "exportação",
    "exportacoes": "exportações",
    "extensao": "extensão",
    "fisica": "física",
    "fisico": "físico",
    "formacao": "formação",
    "formalizacao": "formalização",
    "formulacao": "formulação",
    "fotografico": "fotográfico",
    "fragmentacao": "fragmentação",
    "genericos": "genéricos",
    "geracao": "geração",
    "grafico": "gráfico",
    "graficos": "gráficos",
    "governanca": "governança",
    "granulacao": "granulação",
    "harmonizacao": "harmonização",
    "hipergranulacao": "hipergranulação",
    "hiperqueratosicas": "hiperqueratósicas",
    "ha": "há",
    "historia": "história",
    "historico": "histórico",
    "identificacao": "identificação",
    "identificaveis": "identificáveis",
    "iluminacao": "iluminação",
    "implementacao": "implementação",
    "inconsistencia": "inconsistência",
    "induracao": "induração",
    "infeccao": "infecção",
    "inferencia": "inferência",
    "interferencias": "interferências",
    "inflamacao": "inflamação",
    "infografico": "infográfico",
    "informacao": "informação",
    "informacoes": "informações",
    "instituicao": "instituição",
    "instituicoes": "instituições",
    "integracao": "integração",
    "integracoes": "integrações",
    "inteligencia": "inteligência",
    "interpretacao": "interpretação",
    "irritacao": "irritação",
    "ja": "já",
    "juridico": "jurídico",
    "licenca": "licença",
    "licencas": "licenças",
    "limitacao": "limitação",
    "limitacoes": "limitações",
    "lesao": "lesão",
    "lesoes": "lesões",
    "localizacao": "localização",
    "maceracao": "maceração",
    "macaras": "máscaras",
    "manutencao": "manutenção",
    "marcacao": "marcação",
    "mascara": "máscara",
    "mascaras": "máscaras",
    "medicao": "medição",
    "medicoes": "medições",
    "medico": "médico",
    "media": "média",
    "metrica": "métrica",
    "metricas": "métricas",
    "medio": "médio",
    "minimizacao": "minimização",
    "metodo": "método",
    "minima": "mínima",
    "minimas": "mínimas",
    "minimo": "mínimo",
    "minimos": "mínimos",
    "modificacao": "modificação",
    "modulo": "módulo",
    "multicentrica": "multicêntrica",
    "multicentricos": "multicêntricos",
    "multipla": "múltipla",
    "multiplas": "múltiplas",
    "nao": "não",
    "navegavel": "navegável",
    "necrotico": "necrótico",
    "necessario": "necessário",
    "necessarios": "necessários",
    "negocio": "negócio",
    "nitida": "nítida",
    "normalizacao": "normalização",
    "observacao": "observação",
    "observacoes": "observações",
    "obrigatoria": "obrigatória",
    "obrigatorio": "obrigatório",
    "obrigatorios": "obrigatórios",
    "operacional": "operacional",
    "orientacao": "orientação",
    "orientacoes": "orientações",
    "organizacao": "organização",
    "parametros": "parâmetros",
    "paciente": "paciente",
    "papeis": "papéis",
    "padrao": "padrão",
    "padroes": "padrões",
    "padronizacao": "padronização",
    "palidas": "pálidas",
    "pe": "pé",
    "permissoes": "permissões",
    "periferica": "periférica",
    "pendencias": "pendências",
    "persistencia": "persistência",
    "politica": "política",
    "possivel": "possível",
    "possiveis": "possíveis",
    "portugues": "português",
    "praticas": "práticas",
    "pre": "pré",
    "preparacao": "preparação",
    "prescricao": "prescrição",
    "presenca": "presença",
    "pressao": "pressão",
    "prevalencia": "prevalência",
    "primario": "primário",
    "principios": "princípios",
    "producao": "produção",
    "progressao": "progressão",
    "prontuario": "prontuário",
    "proxima": "próxima",
    "proximas": "próximas",
    "proteção": "proteção",
    "protecao": "proteção",
    "publica": "pública",
    "publicas": "públicas",
    "proprias": "próprias",
    "prototipo": "protótipo",
    "provavel": "provável",
    "pseudonimizacao": "pseudonimização",
    "quantificacao": "quantificação",
    "rastreavel": "rastreável",
    "reducao": "redução",
    "referencia": "referência",
    "referencias": "referências",
    "regiao": "região",
    "regioes": "regiões",
    "regulatoria": "regulatória",
    "rejeicao": "rejeição",
    "relatorio": "relatório",
    "relatorios": "relatórios",
    "repositorio": "repositório",
    "representacao": "representação",
    "repetibilidade": "repetibilidade",
    "resolucao": "resolução",
    "responsavel": "responsável",
    "responsaveis": "responsáveis",
    "revisao": "revisão",
    "revisavel": "revisável",
    "revisaveis": "revisáveis",
    "restricoes": "restrições",
    "retencao": "retenção",
    "sao": "são",
    "saturacao": "saturação",
    "saude": "saúde",
    "secrecao": "secreção",
    "seguranca": "segurança",
    "segmentacao": "segmentação",
    "selecao": "seleção",
    "sensiveis": "sensíveis",
    "sensivel": "sensível",
    "separacao": "separação",
    "sera": "será",
    "sessao": "sessão",
    "situacao": "situação",
    "solucao": "solução",
    "substituicao": "substituição",
    "supervisao": "supervisão",
    "tambem": "também",
    "tecnica": "técnica",
    "tecnicas": "técnicas",
    "tecnico": "técnico",
    "tecnicos": "técnicos",
    "tecidual": "tecidual",
    "tecido": "tecido",
    "titulo": "título",
    "testavel": "testável",
    "transparencia": "transparência",
    "ulceras": "úlceras",
    "umido": "úmido",
    "unica": "única",
    "unicas": "únicas",
    "unico": "único",
    "usuario": "usuário",
    "usuarios": "usuários",
    "utilizavel": "utilizável",
    "valida": "válida",
    "validacao": "validação",
    "validacoes": "validações",
    "variacao": "variação",
    "verificacao": "verificação",
    "versao": "versão",
    "versoes": "versões",
    "viavel": "viável",
    "visao": "visão",
    "visivel": "visível",
    "visualizacao": "visualização",
    "vies": "viés",
    "vieses": "vieses",
    "vinculo": "vínculo",
}

PHRASE_FIXES = [
    (r"\bO objetivo e\b", "O objetivo é"),
    (r"\bO HEAL\+ / REDISUS e\b", "O HEAL+ / REDISUS é"),
    (r"\bO HEAL\+ e\b", "O HEAL+ é"),
    (r"\bA proposta e\b", "A proposta é"),
    (r"\bA separacao e\b", "A separação é"),
    (r"\bA interpretacao final e\b", "A interpretação final é"),
    (r"\bO sistema e\b", "O sistema é"),
    (r"\bEste documento e\b", "Este documento é"),
    (r"\bEsse documento e\b", "Esse documento é"),
    (r"\bResultado computacional e\b", "Resultado computacional é"),
    (r"\bO resultado computacional e\b", "O resultado computacional é"),
    (r"\bO que e proposta futura\b", "O que é proposta futura"),
    (r"\ba consolidacao ainda e futura\b", "a consolidação ainda é futura"),
    (r"\bA consolidacao ainda e futura\b", "A consolidação ainda é futura"),
    (r"\ba decisao e profissional\b", "a decisão é profissional"),
    (r"\bA decisao e profissional\b", "A decisão é profissional"),
    (r"\blinguagem adequada e\b", "linguagem adequada é"),
    (r"\bLinguagem adequada e\b", "Linguagem adequada é"),
    (r"\besta documentado\b", "está documentado"),
    (r"\besta em desenvolvimento\b", "está em desenvolvimento"),
    (r"\besta localizada\b", "está localizada"),
]


def repair_mojibake(text: str) -> str:
    if "Ã" not in text and "Â" not in text:
        return text
    try:
        repaired = text.encode("latin-1").decode("utf-8")
    except UnicodeError:
        return text.replace("Âº", "º")
    return repaired


def preserve_case(source: str, replacement: str) -> str:
    if source.isupper():
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def fix_text(text: str) -> str:
    text = repair_mojibake(text)
    for pattern, replacement in PHRASE_FIXES:
        text = re.sub(pattern, replacement, text)
    for plain, accented in WORD_FIXES.items():
        pattern = re.compile(rf"(?<![\w]){re.escape(plain)}(?![\w])", flags=re.IGNORECASE)
        text = pattern.sub(lambda m: preserve_case(m.group(0), accented), text)
    return text


def set_font(run, name: str = BODY_FONT, size: float | None = None) -> None:
    run.font.name = name
    if run._element.rPr is None:
        run._element.get_or_add_rPr()
    run._element.rPr.rFonts.set(qn("w:ascii"), name)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), name)
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top: int = 90, start: int = 110, bottom: int = 90, end: int = 110) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table, color: str = TABLE_BORDER, size: str = "4") -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = f"w:{edge}"
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_cell_width(cell, width_cm: float) -> None:
    cell.width = Cm(width_cm)
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.first_child_found_in("w:tcW")
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:type"), "dxa")
    tc_w.set(qn("w:w"), str(int(width_cm / 2.54 * 1440)))


def clear_paragraph(paragraph) -> None:
    for run in list(paragraph.runs):
        paragraph._p.remove(run._r)


def add_field(paragraph, instruction: str, fallback: str = "") -> None:
    fld_simple = OxmlElement("w:fldSimple")
    fld_simple.set(qn("w:instr"), instruction)
    run = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")
    r_fonts = OxmlElement("w:rFonts")
    r_fonts.set(qn("w:ascii"), BODY_FONT)
    r_fonts.set(qn("w:hAnsi"), BODY_FONT)
    size = OxmlElement("w:sz")
    size.set(qn("w:val"), "18")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "000000")
    r_pr.extend([r_fonts, size, color])
    text = OxmlElement("w:t")
    text.text = fallback
    run.extend([r_pr, text])
    fld_simple.append(run)
    paragraph._p.append(fld_simple)


def set_language_ptbr(doc: Document) -> None:
    settings = doc.settings._element
    lang = settings.find(qn("w:themeFontLang"))
    if lang is None:
        lang = OxmlElement("w:themeFontLang")
        settings.append(lang)
    lang.set(qn("w:val"), "pt-BR")


def configure_section_page(section) -> None:
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(3)
    section.bottom_margin = Cm(2)
    section.left_margin = Cm(3)
    section.right_margin = Cm(2)


def restart_page_number(section, start: int = 1) -> None:
    sect_pr = section._sectPr
    pg_num_type = sect_pr.find(qn("w:pgNumType"))
    if pg_num_type is None:
        pg_num_type = OxmlElement("w:pgNumType")
        sect_pr.append(pg_num_type)
    pg_num_type.set(qn("w:start"), str(start))


def configure_styles(doc: Document) -> None:
    styles = doc.styles

    normal = styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(12)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.first_line_indent = Cm(1.25)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    title = styles["Title"]
    title.font.name = BODY_FONT
    title.font.size = Pt(12)
    title.font.bold = True
    title.font.color.rgb = ACCENT_DARK
    title.paragraph_format.space_after = Pt(0)
    title.paragraph_format.line_spacing = 1.5
    title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    subtitle = styles.add_style("Cover Subtitle", 1)
    subtitle.base_style = normal
    subtitle.font.size = Pt(12)
    subtitle.font.color.rgb = ACCENT
    subtitle.paragraph_format.space_after = Pt(0)
    subtitle.paragraph_format.first_line_indent = Cm(0)
    subtitle.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    meta = styles.add_style("Metadata", 1)
    meta.base_style = normal
    meta.font.size = Pt(10)
    meta.font.color.rgb = RGBColor(0, 0, 0)
    meta.paragraph_format.space_after = Pt(0)
    meta.paragraph_format.line_spacing = 1.0
    meta.paragraph_format.first_line_indent = Cm(0)

    for name, size, color, before, after in [
        ("Heading 1", 12, ACCENT_DARK, 12, 6),
        ("Heading 2", 12, ACCENT, 10, 4),
        ("Heading 3", 12, ACCENT, 8, 4),
    ]:
        style = styles[name]
        style.font.name = BODY_FONT
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.line_spacing = 1.5
        style.paragraph_format.first_line_indent = Cm(0)
        style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        style.paragraph_format.keep_with_next = True

    bullet = styles["List Bullet"]
    bullet.font.name = BODY_FONT
    bullet.font.size = Pt(12)
    bullet.paragraph_format.space_after = Pt(0)
    bullet.paragraph_format.line_spacing = 1.5
    bullet.paragraph_format.left_indent = Cm(1.25)
    bullet.paragraph_format.first_line_indent = Cm(-0.4)
    bullet.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    code = styles.add_style("Inline Code", 2)
    code.font.name = "Consolas"
    code.font.size = Pt(9.2)
    code.font.color.rgb = RGBColor(51, 65, 75)

    note = styles.add_style("Report Note", 1)
    note.base_style = normal
    note.font.size = Pt(10)
    note.font.color.rgb = RGBColor(0, 0, 0)
    note.paragraph_format.left_indent = Cm(4)
    note.paragraph_format.right_indent = Cm(0)
    note.paragraph_format.space_before = Pt(6)
    note.paragraph_format.space_after = Pt(8)
    note.paragraph_format.line_spacing = 1.0


def parse_front_matter(text: str) -> tuple[str, str, list[tuple[str, str]], list[str]]:
    lines = text.splitlines()
    brand = ""
    doc_heading = ""
    metadata: list[tuple[str, str]] = []
    first_rule = None

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if idx == 0 and stripped.startswith("# "):
            brand = stripped[2:].strip()
        elif not doc_heading and stripped.startswith("## "):
            doc_heading = stripped[3:].strip()
        elif stripped == "---":
            first_rule = idx
            break
        elif stripped.startswith("**") and ":**" in stripped:
            match = re.match(r"\*\*(.+?):\*\*\s*(.+?)\s*$", stripped)
            if match:
                metadata.append((match.group(1).strip(), match.group(2).strip()))

    body = lines[first_rule + 1 :] if first_rule is not None else lines
    return brand, doc_heading, metadata, body


def split_inline(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pattern = re.compile(r"(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|https?://\S+)")
    pos = 0
    for match in pattern.finditer(text):
        if match.start() > pos:
            tokens.append(("plain", text[pos : match.start()]))
        raw = match.group(0)
        if raw.startswith("**"):
            tokens.append(("bold", raw[2:-2]))
        elif raw.startswith("`"):
            tokens.append(("code", raw[1:-1]))
        elif raw.startswith("*"):
            tokens.append(("italic", raw[1:-1]))
        else:
            tokens.append(("url", raw.rstrip(".")))
            trailing = raw[len(raw.rstrip(".")) :]
            if trailing:
                tokens.append(("plain", trailing))
        pos = match.end()
    if pos < len(text):
        tokens.append(("plain", text[pos:]))
    return tokens


def add_inline(paragraph, text: str, size: float | None = None) -> None:
    for kind, value in split_inline(text):
        if not value:
            continue
        if kind in {"plain", "bold", "italic"}:
            value = fix_text(value)
        run = paragraph.add_run(value)
        set_font(run, BODY_FONT, size)
        if kind == "bold":
            run.bold = True
        elif kind == "italic":
            run.italic = True
        elif kind == "code":
            set_font(run, "Consolas", 9.2 if size is None else max(size - 0.5, 8))
            run.font.highlight_color = WD_COLOR_INDEX.GRAY_25
        elif kind == "url":
            run.font.color.rgb = ACCENT
            run.underline = True


def parse_table(lines: list[str], start: int) -> tuple[list[list[str]], int]:
    table_lines: list[str] = []
    i = start
    while i < len(lines) and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
        table_lines.append(lines[i].strip())
        i += 1

    rows: list[list[str]] = []
    for raw in table_lines:
        cells = [cell.strip() for cell in raw.strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) for c in cells):
            continue
        rows.append(cells)
    return rows, i


def column_widths(headers: list[str], usable_cm: float) -> list[float]:
    n = len(headers)
    normalized = [h.lower() for h in headers]
    if n == 2:
        weights = [0.28, 0.72]
    elif n == 3:
        if any("codigo" in h or h == "id" for h in normalized[:1]):
            weights = [0.16, 0.30, 0.54]
        else:
            weights = [0.28, 0.34, 0.38]
    elif n == 4:
        if any("codigo" in h for h in normalized[:1]):
            weights = [0.13, 0.24, 0.46, 0.17]
        elif normalized[0] == "id":
            weights = [0.12, 0.30, 0.24, 0.34]
        else:
            weights = [0.25, 0.25, 0.25, 0.25]
    else:
        weights = [1 / n] * n
    return [round(usable_cm * w, 2) for w in weights]


def add_markdown_table(doc: Document, rows: list[list[str]], usable_cm: float) -> None:
    if not rows:
        return
    col_count = max(len(row) for row in rows)
    for row in rows:
        row.extend([""] * (col_count - len(row)))

    if len(rows) > 17:
        header = rows[0][:]
        data_rows = [row[:] for row in rows[1:]]
        for start in range(0, len(data_rows), 14):
            if start:
                doc.add_page_break()
            add_markdown_table(doc, [header] + data_rows[start : start + 14], usable_cm)
        return

    widths = column_widths(rows[0], usable_cm)
    table = doc.add_table(rows=1, cols=col_count)
    table.autofit = False
    set_table_borders(table)
    set_repeat_table_header(table.rows[0])

    for cell_idx, text in enumerate(rows[0]):
        cell = table.rows[0].cells[cell_idx]
        set_cell_width(cell, widths[min(cell_idx, len(widths) - 1)])
        set_cell_shading(cell, TABLE_HEADER)
        set_cell_margins(cell, top=110, bottom=110)
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.first_line_indent = Cm(0)
        add_inline(paragraph, text, size=10)
        for run in paragraph.runs:
            run.bold = True
            run.font.color.rgb = RGBColor(0, 0, 0)

    for row_idx, source_row in enumerate(rows[1:], start=1):
        cells = table.add_row().cells
        for cell_idx, text in enumerate(source_row):
            cell = cells[cell_idx]
            set_cell_width(cell, widths[min(cell_idx, len(widths) - 1)])
            set_cell_margins(cell)
            if row_idx % 2 == 0:
                set_cell_shading(cell, TABLE_ALT)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.paragraph_format.first_line_indent = Cm(0)
            if len(text) <= 18 or rows[0][cell_idx].lower() in {"codigo", "id", "status", "obrigatorio"}:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            add_inline(paragraph, text, size=10)

    after = doc.add_paragraph()
    after.paragraph_format.space_after = Pt(3)


def add_cover(doc: Document, brand: str, doc_heading: str, metadata: list[tuple[str, str]], source_name: str) -> str:
    title_value = fix_text(next((v for k, v in metadata if k.lower() == "titulo"), doc_heading))
    doc_heading = fix_text(doc_heading)
    section = doc.sections[0]
    configure_section_page(section)

    institution = fix_text(
        next(
            (v for k, v in metadata if k.lower() == "instituicao"),
            "Faculdade de Tecnologia de Ferraz de Vasconcelos / Projeto REDISUS",
        )
    )
    year_match = re.search(r"\b(20\d{2})\b", " ".join(value for _, value in metadata))
    year = year_match.group(1) if year_match else "2026"

    top = doc.add_paragraph()
    top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    top.paragraph_format.first_line_indent = Cm(0)
    top.paragraph_format.space_after = Pt(0)
    top.paragraph_format.line_spacing = 1.5
    run = top.add_run(institution.upper())
    set_font(run, size=12)
    run.bold = True

    project = doc.add_paragraph()
    project.alignment = WD_ALIGN_PARAGRAPH.CENTER
    project.paragraph_format.first_line_indent = Cm(0)
    project.paragraph_format.line_spacing = 1.5
    add_inline(project, brand or "HEAL+ / REDISUS")

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(180)
    spacer.paragraph_format.first_line_indent = Cm(0)

    p = doc.add_paragraph(style="Title")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_inline(p, title_value.upper())

    sub = doc.add_paragraph(style="Cover Subtitle")
    sub.paragraph_format.space_before = Pt(18)
    add_inline(sub, doc_heading)

    bottom_spacer = doc.add_paragraph()
    bottom_spacer.paragraph_format.space_before = Pt(250)
    bottom_spacer.paragraph_format.first_line_indent = Cm(0)

    city = doc.add_paragraph()
    city.alignment = WD_ALIGN_PARAGRAPH.CENTER
    city.paragraph_format.first_line_indent = Cm(0)
    city.paragraph_format.space_after = Pt(0)
    add_inline(city, "Ferraz de Vasconcelos")

    year_p = doc.add_paragraph()
    year_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    year_p.paragraph_format.first_line_indent = Cm(0)
    add_inline(year_p, year)

    body_section = doc.add_section(WD_SECTION.NEW_PAGE)
    configure_section_page(body_section)
    restart_page_number(body_section, 2)

    usable_cm = (body_section.page_width.cm - body_section.left_margin.cm - body_section.right_margin.cm) - 0.2
    id_heading = doc.add_paragraph(style="Heading 1")
    add_inline(id_heading, "Identificação do documento".upper())
    rows = [["Campo", "Informação"]]
    for key, value in metadata:
        rows.append([key, value])
    rows.append(["Arquivo-fonte", source_name])
    add_markdown_table(doc, rows, usable_cm)
    return title_value


def configure_header_footer(doc: Document, title_value: str) -> None:
    short_title = re.sub(r"\s+", " ", title_value)
    if len(short_title) > 74:
        short_title = short_title[:71].rstrip() + "..."
    sections = list(doc.sections)
    if len(sections) > 1:
        for paragraph in (
            sections[0].header.paragraphs[0],
            sections[0].footer.paragraphs[0],
            sections[0].first_page_header.paragraphs[0],
            sections[0].first_page_footer.paragraphs[0],
        ):
            clear_paragraph(paragraph)
        target_sections = sections[1:]
    else:
        target_sections = sections

    for section in target_sections:
        section.different_first_page_header_footer = False
        section.header.is_linked_to_previous = False
        section.footer.is_linked_to_previous = False

        header = section.header.paragraphs[0]
        clear_paragraph(header)
        header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        header.paragraph_format.space_after = Pt(2)
        header.paragraph_format.first_line_indent = Cm(0)
        add_field(header, "PAGE", "2")

        footer = section.footer.paragraphs[0]
        clear_paragraph(footer)


def add_body(doc: Document, body_lines: list[str], usable_cm: float) -> None:
    i = 0
    while i < len(body_lines):
        line = body_lines[i]
        stripped = line.strip()
        if not stripped or stripped == "---":
            i += 1
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            rows, i = parse_table(body_lines, i)
            add_markdown_table(doc, rows, usable_cm)
            continue

        heading = re.match(r"^(#{1,6})\s+(.+?)\s*$", stripped)
        if heading:
            level = len(heading.group(1))
            text = heading.group(2)
            if level <= 2:
                style = "Heading 1"
            elif level == 3:
                style = "Heading 2"
            else:
                style = "Heading 3"
            paragraph = doc.add_paragraph(style=style)
            add_inline(paragraph, text)
            i += 1
            continue

        if stripped.startswith("- "):
            paragraph = doc.add_paragraph(style="List Bullet")
            bullet_run = paragraph.add_run("• ")
            set_font(bullet_run, size=10.3)
            bullet_run.font.color.rgb = ACCENT
            add_inline(paragraph, stripped[2:])
            i += 1
            continue

        paragraph = doc.add_paragraph()
        add_inline(paragraph, stripped)
        i += 1


def add_body_abnt(doc: Document, body_lines: list[str], usable_cm: float) -> None:
    i = 0
    while i < len(body_lines):
        stripped = body_lines[i].strip()
        if not stripped or stripped == "---":
            i += 1
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            rows, i = parse_table(body_lines, i)
            add_markdown_table(doc, rows, usable_cm)
            continue

        heading = re.match(r"^(#{1,6})\s+(.+?)\s*$", stripped)
        if heading:
            level = len(heading.group(1))
            text = fix_text(heading.group(2))
            text = re.sub(r"^(\d+(?:\.\d+)*)\.\s+", r"\1 ", text)
            if level <= 2:
                style = "Heading 1"
                text = text.upper()
            elif level == 3:
                style = "Heading 2"
            else:
                style = "Heading 3"
            paragraph = doc.add_paragraph(style=style)
            add_inline(paragraph, text)
            i += 1
            continue

        if stripped.startswith("- "):
            paragraph = doc.add_paragraph(style="List Bullet")
            bullet_run = paragraph.add_run("\u2022 ")
            set_font(bullet_run, size=12)
            bullet_run.font.color.rgb = RGBColor(0, 0, 0)
            add_inline(paragraph, stripped[2:])
            i += 1
            continue

        ordered = re.match(r"^(\d+)\.\s+(.+)$", stripped)
        if ordered:
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.left_indent = Cm(1.25)
            paragraph.paragraph_format.first_line_indent = Cm(-0.65)
            paragraph.paragraph_format.line_spacing = 1.5
            paragraph.paragraph_format.space_after = Pt(0)
            number_run = paragraph.add_run(f"{ordered.group(1)}. ")
            set_font(number_run, size=12)
            add_inline(paragraph, ordered.group(2))
            i += 1
            continue

        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        paragraph.paragraph_format.first_line_indent = Cm(1.25)
        paragraph.paragraph_format.line_spacing = 1.5
        paragraph.paragraph_format.space_after = Pt(0)
        add_inline(paragraph, stripped)
        i += 1


def build_docx(md_path: Path, out_path: Path) -> None:
    text = md_path.read_text(encoding="utf-8")
    brand, doc_heading, metadata, body = parse_front_matter(text)

    doc = Document()
    set_language_ptbr(doc)
    configure_styles(doc)

    title_value = add_cover(doc, brand, doc_heading, metadata, md_path.name)
    configure_header_footer(doc, title_value)

    section = doc.sections[-1]
    usable_cm = (section.page_width.cm - section.left_margin.cm - section.right_margin.cm) - 0.2
    add_body_abnt(doc, body, usable_cm)

    doc.core_properties.title = title_value
    doc.core_properties.subject = fix_text(doc_heading)
    doc.core_properties.author = "HEAL+ / REDISUS"
    doc.core_properties.keywords = "HEAL+, REDISUS, relatório técnico, feridas, saúde digital"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)


def main() -> None:
    for src, dst in SOURCES:
        build_docx(src, dst)
        print(dst)


if __name__ == "__main__":
    main()
