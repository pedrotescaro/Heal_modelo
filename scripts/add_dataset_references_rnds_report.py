from __future__ import annotations

import shutil
from pathlib import Path

from docx import Document


ROOT = Path(r"C:\Users\PEDRO\Documents\Heal_modelo")
SOURCE_DOCX = ROOT / "Relatorio_tecnico_Integracao_HEAL_REDI-SUS_com_RNDS_v1.3_evidencias.docx"
OUTPUT_DOCX = ROOT / "Relatorio_tecnico_Integracao_HEAL_REDI-SUS_com_RNDS_v1.4_referencias_datasets.docx"


DATASET_REFERENCES = [
    (
        "AY, Betul; TASAR, Beyda; UTLU, Zeynep; AY, Kevser; AYDIN, Galip. "
        "Deep transfer learning-based visual classification of pressure injuries stages. "
        "Neural Computing and Applications, v. 34, p. 16157-16168, 2022. "
        "Apresenta o Pressure Injury Images Dataset (PIID). "
        "Disponível em: https://doi.org/10.1007/s00521-022-07274-6. Acesso em: 21 maio 2026."
    ),
    (
        "MEDETEC. Pressure ulcer images. Medetec Medical Images. Base pública de imagens de lesões por pressão "
        "utilizada no recorte Medetec do projeto. Disponível em: "
        "https://www.medetec.co.uk/slide%20scans/pressure-ulcer-images-a/index.html. "
        "Acesso em: 21 maio 2026."
    ),
    (
        "SANCHEZ, Karen; HINOJOSA, Carlos; CORREA, Claudia V.; ARGUELLO, Paula; MONROY, Brayan; "
        "MIELES, Olinto; ROJAS, Fernando; ZHAO, Chen; GHANEM, Bernard; ARGUELLO FUENTES, Henry. "
        "CO2Wounds-V2: Extended Chronic Wounds Dataset From Leprosy Patients. Mendeley Data, v. 2, 2024. "
        "DOI: 10.17632/s2w7rjwz49.2. Disponível em: https://data.mendeley.com/datasets/s2w7rjwz49/2. "
        "Acesso em: 21 maio 2026."
    ),
    (
        "SANCHEZ, Karen; HINOJOSA, Carlos; MIELES, Olinto; ZHAO, Chen; GHANEM, Bernard; "
        "ARGUELLO FUENTES, Henry. CO2Wounds-V2: Extended Chronic Wounds Dataset From Leprosy Patients. "
        "arXiv, 2024. Disponível em: https://arxiv.org/abs/2408.10827. Acesso em: 21 maio 2026."
    ),
    (
        "WANG, Chuanbo; MAHBOD, Amirreza; ELLINGER, Isabella; GALDRAN, Adrian; GOPALAKRISHNAN, Sandeep; "
        "NIEZGODA, Jeffrey; YU, Zeyun. FUSeg: The Foot Ulcer Segmentation Challenge. "
        "Information, v. 15, n. 3, 140, 2024. DOI: 10.3390/info15030140. "
        "Disponível em: https://www.mdpi.com/2078-2489/15/3/140. Acesso em: 21 maio 2026."
    ),
    (
        "UWM BIGDATA. Foot Ulcer Segmentation Challenge dataset. Repositório wound-segmentation. "
        "Disponível em: https://github.com/uwm-bigdata/wound-segmentation/tree/master/data/Foot%20Ulcer%20Segmentation%20Challenge. "
        "Acesso em: 21 maio 2026."
    ),
    (
        "SUBBAREDDYOOTA. wseg_dataset. Hugging Face Datasets. Base de segmentação de feridas utilizada como "
        "referência para testes WSeg/WSNet. Disponível em: https://huggingface.co/datasets/subbareddyoota/wseg_dataset. "
        "Acesso em: 21 maio 2026."
    ),
]


def paragraph_style_like(reference_paragraph):
    return reference_paragraph.style


def insert_after(paragraph, text: str):
    new_p = paragraph.insert_paragraph_before("")
    # move the newly inserted paragraph after the anchor by XML order
    paragraph._p.addnext(new_p._p)
    new_p.style = paragraph.style
    new_p.paragraph_format.alignment = paragraph.paragraph_format.alignment
    new_p.paragraph_format.left_indent = paragraph.paragraph_format.left_indent
    new_p.paragraph_format.right_indent = paragraph.paragraph_format.right_indent
    new_p.paragraph_format.first_line_indent = paragraph.paragraph_format.first_line_indent
    new_p.paragraph_format.space_before = paragraph.paragraph_format.space_before
    new_p.paragraph_format.space_after = paragraph.paragraph_format.space_after
    new_p.paragraph_format.line_spacing = paragraph.paragraph_format.line_spacing
    new_p.add_run(text)
    return new_p


def main() -> None:
    shutil.copy2(SOURCE_DOCX, OUTPUT_DOCX)
    doc = Document(str(OUTPUT_DOCX))

    existing = "\n".join(p.text for p in doc.paragraphs)
    refs_to_add = [ref for ref in DATASET_REFERENCES if ref[:40] not in existing]
    if not refs_to_add:
        print(OUTPUT_DOCX)
        return

    anchor = None
    for p in doc.paragraphs:
        if p.text.startswith("REDISUS. Experimentos de pré-processamento OpenCV."):
            anchor = p
            break
    if anchor is None:
        for p in doc.paragraphs:
            if p.text.strip() == "REFERÊNCIAS":
                anchor = p
                break
    if anchor is None:
        raise RuntimeError("Não encontrei a seção de referências.")

    current = anchor
    for ref in refs_to_add:
        current = insert_after(current, ref)

    doc.save(str(OUTPUT_DOCX))
    print(OUTPUT_DOCX)


if __name__ == "__main__":
    main()
