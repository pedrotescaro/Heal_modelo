# -*- coding: utf-8 -*-
"""
HEAL+ / REDISUS — Métricas Formais de Avaliação

Script independente para validação quantitativa da segmentação tecidual.
Calcula Dice, IoU, confusion matrix e compara versões de thresholds.

Uso CLI:
    python heal_evaluation.py --predictions outputs/ --ground-truth gt_masks/ --output eval_results/

Formatos de Ground Truth aceitos:
    1. Máscaras separadas: <nome>_gt_necrosis.png, <nome>_gt_slough.png, etc.
    2. Mapa unificado: <nome>_gt.png com cores do TISSUE_COLORS
    3. Mapa com IDs: <nome>_gt.png grayscale (1=necrose, 2=esfacelo, 3=granulação, 4=epitelização)
"""
from __future__ import annotations

import os
import csv
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Classes de tecido (ordem = ID no mapa)
TISSUE_CLASSES = ["necrosis", "slough", "granulation", "epithelialization"]

TISSUE_NAMES_PT = {
    "necrosis": "Necrose",
    "slough": "Esfacelo",
    "granulation": "Granulação",
    "epithelialization": "Epitelização",
}

# Cores BGR esperadas no mapa de segmentação do pipeline
TISSUE_COLORS_BGR = {
    "necrosis": (30, 30, 60),
    "slough": (80, 220, 220),
    "granulation": (60, 60, 220),
    "epithelialization": (200, 180, 255),
}

# IDs de tecido usados em mapas grayscale
TISSUE_IDS = {
    "necrosis": 1,
    "slough": 2,
    "granulation": 3,
    "epithelialization": 4,
}


# ────────────────────────────────────────────────────────────
# Métricas pixel-level
# ────────────────────────────────────────────────────────────

def dice_coefficient(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice coefficient (F1) entre duas máscaras binárias."""
    pred_bool = pred.astype(bool)
    gt_bool = gt.astype(bool)
    intersection = np.sum(pred_bool & gt_bool)
    total = np.sum(pred_bool) + np.sum(gt_bool)
    if total == 0:
        return 1.0  # Ambas vazias = perfeito
    return float(2.0 * intersection / total)


def iou_score(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection over Union entre duas máscaras binárias."""
    pred_bool = pred.astype(bool)
    gt_bool = gt.astype(bool)
    intersection = np.sum(pred_bool & gt_bool)
    union = np.sum(pred_bool | gt_bool)
    if union == 0:
        return 1.0
    return float(intersection / union)


def pixel_accuracy(pred_map: np.ndarray, gt_map: np.ndarray) -> float:
    """Acurácia pixel-a-pixel entre dois mapas de classe."""
    valid = (gt_map > 0) | (pred_map > 0)
    if not np.any(valid):
        return 1.0
    return float(np.sum(pred_map[valid] == gt_map[valid]) / np.sum(valid))


def build_confusion_matrix(
    pred_map: np.ndarray,
    gt_map: np.ndarray,
    n_classes: int = 4,
) -> np.ndarray:
    """
    Confusion matrix (n_classes+1 x n_classes+1).
    Classe 0 = não classificado/fundo.

    Args:
        pred_map: Mapa de predição (IDs: 0=fundo, 1-4=tecidos)
        gt_map: Mapa de ground truth (mesma convenção)
        n_classes: Número de classes de tecido

    Returns:
        Confusion matrix (n_classes+1 x n_classes+1)
    """
    size = n_classes + 1  # +1 para classe 0 (não classificado)
    cm = np.zeros((size, size), dtype=np.int64)

    for gt_class in range(size):
        for pred_class in range(size):
            cm[gt_class, pred_class] = int(
                np.sum((gt_map == gt_class) & (pred_map == pred_class))
            )

    return cm


# ────────────────────────────────────────────────────────────
# Parsing de máscaras
# ────────────────────────────────────────────────────────────

def load_prediction_masks(
    tissue_map_path: Path,
) -> Dict[str, np.ndarray]:
    """
    Carrega o tissue_map.png do pipeline e extrai máscaras binárias por tecido.
    """
    tissue_map = cv2.imread(str(tissue_map_path), cv2.IMREAD_COLOR)
    if tissue_map is None:
        raise FileNotFoundError(f"Não encontrado: {tissue_map_path}")

    masks = {}
    for tissue, color in TISSUE_COLORS_BGR.items():
        color_arr = np.array(color, dtype=np.uint8)
        # Tolerância de ±5 para possíveis artefatos de compressão
        lower = np.clip(color_arr.astype(np.int16) - 5, 0, 255).astype(np.uint8)
        upper = np.clip(color_arr.astype(np.int16) + 5, 0, 255).astype(np.uint8)
        mask = cv2.inRange(tissue_map, lower, upper)
        masks[tissue] = mask

    return masks


def load_gt_masks(
    gt_dir: Path,
    stem: str,
) -> Optional[Dict[str, np.ndarray]]:
    """
    Carrega ground truth masks. Tenta 3 formatos:
    1. Máscaras separadas: {stem}_gt_necrosis.png, etc.
    2. Mapa colorido: {stem}_gt.png
    3. Mapa grayscale com IDs: {stem}_gt.png
    """
    masks = {}

    # Formato 1: Máscaras separadas
    all_found = True
    for tissue in TISSUE_CLASSES:
        gt_path = gt_dir / f"{stem}_gt_{tissue}.png"
        if gt_path.exists():
            mask = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                masks[tissue] = np.where(mask > 127, 255, 0).astype(np.uint8)
            else:
                all_found = False
        else:
            all_found = False

    if masks:
        # Preenche tecidos faltantes com zeros
        h, w = next(iter(masks.values())).shape[:2]
        for tissue in TISSUE_CLASSES:
            if tissue not in masks:
                masks[tissue] = np.zeros((h, w), dtype=np.uint8)
        return masks

    # Formato 2/3: Mapa unificado
    gt_path = gt_dir / f"{stem}_gt.png"
    if not gt_path.exists():
        return None

    gt_img = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED)
    if gt_img is None:
        return None

    if gt_img.ndim == 3:
        # Formato 2: Mapa colorido → extrai por cor
        for tissue, color in TISSUE_COLORS_BGR.items():
            color_arr = np.array(color, dtype=np.uint8)
            lower = np.clip(color_arr.astype(np.int16) - 10, 0, 255).astype(np.uint8)
            upper = np.clip(color_arr.astype(np.int16) + 10, 0, 255).astype(np.uint8)
            masks[tissue] = cv2.inRange(gt_img, lower, upper)
    else:
        # Formato 3: Mapa grayscale com IDs
        for tissue, tid in TISSUE_IDS.items():
            masks[tissue] = np.where(gt_img == tid, 255, 0).astype(np.uint8)

    return masks if masks else None


def masks_to_id_map(masks: Dict[str, np.ndarray]) -> np.ndarray:
    """Converte dicionário de masks binárias para mapa de IDs."""
    h, w = next(iter(masks.values())).shape[:2]
    id_map = np.zeros((h, w), dtype=np.uint8)
    for tissue, tid in TISSUE_IDS.items():
        if tissue in masks:
            id_map[masks[tissue] > 0] = tid
    return id_map


# ────────────────────────────────────────────────────────────
# Report de avaliação
# ────────────────────────────────────────────────────────────

@dataclass
class ImageEvaluation:
    """Avaliação de uma imagem."""
    name: str
    dice_per_tissue: Dict[str, float]
    iou_per_tissue: Dict[str, float]
    pixel_acc: float
    confusion_matrix: np.ndarray
    roi_dice: Optional[float] = None
    roi_iou: Optional[float] = None

    def to_dict(self) -> Dict:
        data = {
            "name": self.name,
            "dice": {k: round(v, 4) for k, v in self.dice_per_tissue.items()},
            "iou": {k: round(v, 4) for k, v in self.iou_per_tissue.items()},
            "pixel_accuracy": round(self.pixel_acc, 4),
        }
        if self.roi_dice is not None:
            data["roi_dice"] = round(float(self.roi_dice), 4)
        if self.roi_iou is not None:
            data["roi_iou"] = round(float(self.roi_iou), 4)
        return data


@dataclass
class EvaluationSummary:
    """Resumo de avaliação para N imagens."""
    evaluations: List[ImageEvaluation] = field(default_factory=list)
    version_label: str = "v3"

    @property
    def n_images(self) -> int:
        return len(self.evaluations)

    def mean_dice(self) -> Dict[str, float]:
        result = {}
        for tissue in TISSUE_CLASSES:
            values = [e.dice_per_tissue.get(tissue, 0) for e in self.evaluations]
            result[tissue] = float(np.mean(values)) if values else 0.0
        return result

    def mean_iou(self) -> Dict[str, float]:
        result = {}
        for tissue in TISSUE_CLASSES:
            values = [e.iou_per_tissue.get(tissue, 0) for e in self.evaluations]
            result[tissue] = float(np.mean(values)) if values else 0.0
        return result

    def std_dice(self) -> Dict[str, float]:
        result = {}
        for tissue in TISSUE_CLASSES:
            values = [e.dice_per_tissue.get(tissue, 0) for e in self.evaluations]
            result[tissue] = float(np.std(values)) if values else 0.0
        return result

    def mean_roi_metrics(self) -> Dict[str, float]:
        dice_values = [e.roi_dice for e in self.evaluations if e.roi_dice is not None]
        iou_values = [e.roi_iou for e in self.evaluations if e.roi_iou is not None]
        return {
            "dice": float(np.mean(dice_values)) if dice_values else 0.0,
            "iou": float(np.mean(iou_values)) if iou_values else 0.0,
        }

    def aggregate_confusion_matrix(self) -> np.ndarray:
        if not self.evaluations:
            return np.zeros((5, 5), dtype=np.int64)
        return sum(e.confusion_matrix for e in self.evaluations)

    def to_dict(self) -> Dict:
        return {
            "version": self.version_label,
            "n_images": self.n_images,
            "mean_dice": {k: round(v, 4) for k, v in self.mean_dice().items()},
            "mean_iou": {k: round(v, 4) for k, v in self.mean_iou().items()},
            "std_dice": {k: round(v, 4) for k, v in self.std_dice().items()},
            "mean_roi": {k: round(v, 4) for k, v in self.mean_roi_metrics().items()},
            "per_image": [e.to_dict() for e in self.evaluations],
        }

    def to_markdown_table(self) -> str:
        """Gera tabela markdown com métricas por tecido."""
        md = self.mean_dice()
        mi = self.mean_iou()
        sd = self.std_dice()

        lines = [
            f"## Avaliação — {self.version_label} ({self.n_images} imagens)\n",
            "| Tecido | Dice (média±std) | IoU (média) |",
            "|--------|-----------------|-------------|",
        ]
        for tissue in TISSUE_CLASSES:
            name = TISSUE_NAMES_PT.get(tissue, tissue)
            dice_str = f"{md[tissue]:.4f} ± {sd[tissue]:.4f}"
            iou_str = f"{mi[tissue]:.4f}"
            lines.append(f"| {name} | {dice_str} | {iou_str} |")

        # Médias gerais
        avg_dice = np.mean(list(md.values()))
        avg_iou = np.mean(list(mi.values()))
        lines.append(f"| **Média Geral** | **{avg_dice:.4f}** | **{avg_iou:.4f}** |")
        roi = self.mean_roi_metrics()
        if roi["dice"] > 0 or roi["iou"] > 0:
            lines.append(f"| **ROI/Leito** | **{roi['dice']:.4f}** | **{roi['iou']:.4f}** |")

        return "\n".join(lines)


# ────────────────────────────────────────────────────────────
# Confusion matrix visualization (OpenCV, sem matplotlib)
# ────────────────────────────────────────────────────────────

def render_confusion_matrix_image(
    cm: np.ndarray,
    labels: Optional[List[str]] = None,
    cell_size: int = 80,
) -> np.ndarray:
    """
    Renderiza confusion matrix como imagem BGR (sem matplotlib).
    """
    if labels is None:
        labels = ["N/C"] + [TISSUE_NAMES_PT.get(t, t)[:6] for t in TISSUE_CLASSES]

    n = len(labels)
    margin = 100
    img_size = margin + n * cell_size
    img = np.ones((img_size, img_size, 3), dtype=np.uint8) * 255

    # Normaliza para colorir
    cm_float = cm.astype(np.float64)
    max_val = max(cm_float.max(), 1)

    for i in range(n):
        for j in range(n):
            x = margin + j * cell_size
            y = margin + i * cell_size

            # Cor: diagonal = verde, off-diagonal = vermelho proporcional
            val = cm[i, j]
            intensity = val / max_val

            if i == j:
                color = (
                    int(255 * (1 - intensity * 0.7)),
                    int(200 + 55 * intensity),
                    int(255 * (1 - intensity * 0.7)),
                )
            else:
                color = (
                    int(255 * (1 - intensity * 0.5)),
                    int(255 * (1 - intensity * 0.7)),
                    int(200 + 55 * intensity),
                )

            cv2.rectangle(img, (x, y), (x + cell_size, y + cell_size), color, -1)
            cv2.rectangle(img, (x, y), (x + cell_size, y + cell_size), (180, 180, 180), 1)

            # Valor numérico
            text = str(val)
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
            tx = x + (cell_size - text_size[0]) // 2
            ty = y + (cell_size + text_size[1]) // 2
            cv2.putText(img, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

    # Labels
    for i, label in enumerate(labels):
        # Linha (GT)
        y = margin + i * cell_size + cell_size // 2 + 5
        cv2.putText(img, label, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)

        # Coluna (Pred)
        x = margin + i * cell_size + 5
        cv2.putText(img, label, (x, margin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)

    # Axis labels
    cv2.putText(img, "GT", (5, margin // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 150), 1)
    cv2.putText(img, "Pred", (img_size // 2, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 150), 1)

    return img


# ────────────────────────────────────────────────────────────
# Executor de avaliação
# ────────────────────────────────────────────────────────────

def evaluate_single_image(
    pred_masks: Dict[str, np.ndarray],
    gt_masks: Dict[str, np.ndarray],
    name: str = "",
    pred_roi_mask: Optional[np.ndarray] = None,
) -> ImageEvaluation:
    """Avalia uma única imagem."""
    # Garante que ambos têm o mesmo tamanho
    ref_shape = next(iter(gt_masks.values())).shape[:2]
    for tissue in TISSUE_CLASSES:
        if tissue in pred_masks and pred_masks[tissue].shape[:2] != ref_shape:
            pred_masks[tissue] = cv2.resize(
                pred_masks[tissue], (ref_shape[1], ref_shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

    dice = {}
    iou = {}
    for tissue in TISSUE_CLASSES:
        pred = pred_masks.get(tissue, np.zeros(ref_shape, dtype=np.uint8))
        gt = gt_masks.get(tissue, np.zeros(ref_shape, dtype=np.uint8))
        dice[tissue] = dice_coefficient(pred, gt)
        iou[tissue] = iou_score(pred, gt)

    pred_id_map = masks_to_id_map(pred_masks)
    gt_id_map = masks_to_id_map(gt_masks)
    px_acc = pixel_accuracy(pred_id_map, gt_id_map)
    cm = build_confusion_matrix(pred_id_map, gt_id_map)
    roi_dice = None
    roi_iou = None
    if pred_roi_mask is not None:
        if pred_roi_mask.shape[:2] != ref_shape:
            pred_roi_mask = cv2.resize(
                pred_roi_mask, (ref_shape[1], ref_shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        gt_roi = np.zeros(ref_shape, dtype=np.uint8)
        for tissue in TISSUE_CLASSES:
            gt_roi = cv2.bitwise_or(gt_roi, gt_masks.get(tissue, np.zeros(ref_shape, dtype=np.uint8)))
        roi_dice = dice_coefficient(pred_roi_mask, gt_roi)
        roi_iou = iou_score(pred_roi_mask, gt_roi)

    return ImageEvaluation(
        name=name,
        dice_per_tissue=dice,
        iou_per_tissue=iou,
        pixel_acc=px_acc,
        confusion_matrix=cm,
        roi_dice=roi_dice,
        roi_iou=roi_iou,
    )


def evaluate_directory(
    predictions_dir: Path,
    gt_dir: Path,
    version_label: str = "v3",
) -> EvaluationSummary:
    """
    Avalia todas as imagens em um diretório.
    Espera: predictions_dir/<stem>_tissue_map.png
            gt_dir/<stem>_gt*.png
    """
    summary = EvaluationSummary(version_label=version_label)

    # Encontra tissue maps
    tissue_maps = sorted(predictions_dir.glob("*_tissue_map.png"))
    if not tissue_maps:
        logger.warning(f"Nenhum tissue_map.png encontrado em {predictions_dir}")
        return summary

    for tm_path in tissue_maps:
        stem = tm_path.stem.replace("_tissue_map", "")

        try:
            pred_masks = load_prediction_masks(tm_path)
        except Exception as e:
            logger.warning(f"Erro ao carregar predição {tm_path}: {e}")
            continue

        gt_masks = load_gt_masks(gt_dir, stem)
        if gt_masks is None:
            logger.info(f"Sem GT para {stem}, pulando")
            continue

        pred_roi = None
        roi_path = predictions_dir / f"{stem}_roi_mask.png"
        if roi_path.exists():
            pred_roi = cv2.imread(str(roi_path), cv2.IMREAD_GRAYSCALE)
            if pred_roi is not None:
                pred_roi = np.where(pred_roi > 127, 255, 0).astype(np.uint8)

        evaluation = evaluate_single_image(
            pred_masks,
            gt_masks,
            name=stem,
            pred_roi_mask=pred_roi,
        )
        summary.evaluations.append(evaluation)
        logger.info(
            f"{stem}: Dice médio = {np.mean(list(evaluation.dice_per_tissue.values())):.4f}"
        )

    return summary


def compare_versions(
    summaries: List[EvaluationSummary],
) -> str:
    """Gera tabela markdown comparando múltiplas versões."""
    lines = [
        "## Comparação de Versões\n",
        "| Versao | Imagens | Dice Medio | IoU Medio | ROI Dice | ROI IoU |",
        "|--------|---------|------------|-----------|----------|---------|",
    ]

    for s in summaries:
        md = s.mean_dice()
        mi = s.mean_iou()
        roi = s.mean_roi_metrics()
        avg_dice = np.mean(list(md.values())) if md else 0
        avg_iou = np.mean(list(mi.values())) if mi else 0
        lines.append(
            f"| {s.version_label} | {s.n_images} | {avg_dice:.4f} | {avg_iou:.4f} | {roi['dice']:.4f} | {roi['iou']:.4f} |"
        )

    # Tabela detalhada por tecido
    lines.append("\n### Dice por Tecido\n")
    header = "| Tecido |"
    separator = "|--------|"
    for s in summaries:
        header += f" {s.version_label} |"
        separator += "--------|"
    lines.append(header)
    lines.append(separator)

    for tissue in TISSUE_CLASSES:
        name = TISSUE_NAMES_PT.get(tissue, tissue)
        row = f"| {name} |"
        for s in summaries:
            val = s.mean_dice().get(tissue, 0)
            row += f" {val:.4f} |"
        lines.append(row)

    return "\n".join(lines)


# ────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(
        description="HEAL+ Avaliação Formal de Segmentação Tecidual"
    )
    parser.add_argument(
        "--predictions", default="",
        help="Diretório com tissue_map.png do pipeline",
    )
    parser.add_argument(
        "--ground-truth", required=True,
        help="Diretório com masks GT (*_gt*.png)",
    )
    parser.add_argument(
        "--output", default="eval_results",
        help="Diretório de saída para resultados",
    )
    parser.add_argument(
        "--version", default="v3",
        help="Label da versão sendo avaliada",
    )
    parser.add_argument(
        "--compare",
        nargs="*",
        default=[],
        help="Comparar versões no formato label=caminho_predictions.",
    )
    args = parser.parse_args()

    gt_dir = Path(args.ground_truth)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.compare:
        summaries: List[EvaluationSummary] = []
        for spec in args.compare:
            if "=" in spec:
                label, path = spec.split("=", 1)
            else:
                path = spec
                label = Path(path).name
            summary = evaluate_directory(Path(path), gt_dir, version_label=label)
            summaries.append(summary)

        comparison_md = compare_versions(summaries)
        comparison_path = out_dir / "comparison.md"
        with open(comparison_path, "w", encoding="utf-8") as f:
            f.write(comparison_md)
        comparison_json = out_dir / "comparison.json"
        with open(comparison_json, "w", encoding="utf-8") as f:
            json.dump([s.to_dict() for s in summaries], f, indent=2, ensure_ascii=False)
        print(f"Comparação salva: {comparison_path}")
        print("\n" + comparison_md)
        return

    if not args.predictions:
        parser.error("--predictions é obrigatório quando --compare não é usado.")

    pred_dir = Path(args.predictions)

    summary = evaluate_directory(pred_dir, gt_dir, version_label=args.version)

    if summary.n_images == 0:
        print("Nenhuma imagem avaliada (sem GT correspondente).")
        return

    # Salva resultados
    # 1. JSON
    json_path = out_dir / f"evaluation_{args.version}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary.to_dict(), f, indent=2, ensure_ascii=False)
    print(f"JSON salvo: {json_path}")

    # 2. Markdown
    md_path = out_dir / f"evaluation_{args.version}.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(summary.to_markdown_table())
    print(f"Markdown salvo: {md_path}")

    # 3. Confusion matrix image
    cm = summary.aggregate_confusion_matrix()
    cm_img = render_confusion_matrix_image(cm)
    cm_path = out_dir / f"confusion_matrix_{args.version}.png"
    cv2.imwrite(str(cm_path), cm_img)
    print(f"Confusion matrix salva: {cm_path}")

    # 4. Print resumo
    print("\n" + summary.to_markdown_table())


if __name__ == "__main__":
    main()
