# -*- coding: utf-8 -*-
"""
HEAL+ / REDISUS — Módulo de Incerteza (Uncertainty Mapping)

Gera mapa de incerteza pixel-a-pixel para a segmentação tecidual.
Identifica pixels onde as regras de classificação dão sinais conflitantes
e registra os critérios que conflitaram.

Uso:
    from heal_uncertainty import compute_uncertainty_map, UncertaintyReport

    report = compute_uncertainty_map(
        tissue_scores={"necrosis": score_map, ...},
        wound_mask=mask,
    )
    cv2.imwrite("uncertainty_map.png", report.uncertainty_map)
    print(report.to_dict())
"""
from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, List


# ────────────────────────────────────────────────────────────
# Dataclass de resultado
# ────────────────────────────────────────────────────────────

@dataclass
class UncertaintyReport:
    """Resultado da análise de incerteza."""
    uncertainty_map: np.ndarray          # uint8 grayscale (0=certo, 255=máxima dúvida)
    pixels_conflitantes: int             # pixels com score de incerteza > threshold
    percentual_conflitante: float        # % da ROI com incerteza alta
    criterios_que_conflitaram: Dict[str, int]  # ex: {"vermelho_forte_textura_baixa": 823}
    conflict_details: List[str]          # descrições legíveis dos conflitos
    mean_uncertainty: float              # incerteza média na ROI
    max_uncertainty: float               # incerteza máxima

    def to_dict(self) -> Dict:
        main_conflict = ""
        if self.criterios_que_conflitaram:
            main_conflict = max(
                self.criterios_que_conflitaram.items(),
                key=lambda item: item[1],
            )[0]
        explanations = {
            "vermelho_forte_mas_textura_baixa": "Regioes vermelhas com textura baixa podem ser granulacao lisa, epitelizacao ou pele inflamada.",
            "amarelo_claro_vs_pele_macerada": "Regioes claras pouco saturadas podem representar esfacelo claro ou pele macerada periferica.",
            "rosa_claro_vs_pele_rosada": "Rosa claro na borda pode ser epitelizacao ou pele rosada perilesional.",
            "necrose_vs_fundo_escuro": "Pixels muito escuros e lisos podem ser necrose ou fundo/sombra residual.",
            "necrose_vs_esfacelo_oliva": "Tons oliva podem oscilar entre necrose umida e esfacelo desvitalizado.",
            "granulation_vs_epithelialization": "Vermelho/rosa claro com baixa margem pode ser granulacao superficial ou epitelizacao inicial.",
            "slough_vs_epithelialization": "Area clara pode ser fibrina/esfacelo claro ou epitelio/periferia em maturacao.",
            "slough_vs_granulation": "Mistura amarelo-vermelha pode indicar fibrina sobre tecido de granulacao.",
            "necrosis_vs_granulation": "Vermelho escurecido pode ser granulacao sombreada ou tecido necrotico.",
            "necrosis_vs_slough": "Tons escuros amarelados podem alternar entre necrose umida e esfacelo.",
        }
        return {
            "pixels_conflitantes": self.pixels_conflitantes,
            "percentual_conflitante": round(self.percentual_conflitante, 2),
            "criterios_que_conflitaram": self.criterios_que_conflitaram,
            "conflict_details": self.conflict_details,
            "conflito_principal": main_conflict,
            "explicacao_curta_conflito_principal": explanations.get(
                main_conflict,
                "Scores de tecido muito proximos; revisar visualmente esta regiao.",
            ) if main_conflict else "",
            "mean_uncertainty": round(self.mean_uncertainty, 4),
            "max_uncertainty": round(self.max_uncertainty, 4),
        }


# ────────────────────────────────────────────────────────────
# Funções principais
# ────────────────────────────────────────────────────────────

def compute_tissue_scores(
    image_bgr: np.ndarray,
    wound_mask: np.ndarray,
    hsv: np.ndarray,
    lab: np.ndarray,
    local_var: np.ndarray,
    peripheral_zone: np.ndarray,
    core_zone: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Calcula scores de pertencimento (0.0 – 1.0) por tecido para cada pixel.

    Retorna um dicionário com arrays float32 do tamanho da imagem,
    onde cada valor representa o quão fortemente aquele pixel
    atende aos critérios daquele tecido (antes da resolução de
    sobreposições por prioridade).
    """
    h, w = wound_mask.shape[:2]
    roi = wound_mask > 0

    # Canais pré-computados
    hue = hsv[:, :, 0].astype(np.float32)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    light = lab[:, :, 0].astype(np.float32)
    a_ch = lab[:, :, 1].astype(np.float32)
    b_ch = lab[:, :, 2].astype(np.float32)

    bgr_f = image_bgr.astype(np.float32)
    blue, green, red = cv2.split(bgr_f)

    red_excess = red - np.maximum(green, blue)
    red_gap = red - green

    scores = {}

    # ── Necrose: pixels escuros, marrom/neutro ──
    dark_score = np.clip((100.0 - light) / 100.0, 0, 1) * 0.5
    dark_score += np.clip((80.0 - val) / 80.0, 0, 1) * 0.3
    # Favorece crominância neutra ou marrom
    neutral = np.clip(1.0 - np.sqrt((a_ch - 128) ** 2 + (b_ch - 128) ** 2) / 30.0, 0, 1) * 0.2
    necro_score = (dark_score + neutral)
    necro_score[~roi] = 0
    # Viés espacial: core > periferia
    spatial_w = np.zeros((h, w), dtype=np.float32)
    spatial_w[core_zone > 0] = 1.0
    spatial_w[peripheral_zone > 0] = 0.5
    necro_score *= np.maximum(spatial_w, 0.3)
    scores["necrosis"] = np.clip(necro_score, 0, 1)

    # ── Esfacelo: amarelo/branco, L médio-alto ──
    yellow_signal = np.clip((b_ch - 128.0) / 40.0, 0, 1) * 0.4
    bright_signal = np.clip((light - 120.0) / 80.0, 0, 1) * 0.3
    low_sat_signal = np.clip((130.0 - sat) / 100.0, 0, 1) * 0.3
    slough_score = yellow_signal + bright_signal + low_sat_signal
    slough_score[~roi] = 0
    scores["slough"] = np.clip(slough_score, 0, 1)

    # ── Granulação: vermelho forte, textura alta ──
    red_signal = np.clip((a_ch - 140.0) / 40.0, 0, 1) * 0.35
    red_excess_signal = np.clip(red_excess / 50.0, 0, 1) * 0.3
    texture_signal = np.clip(local_var / 800.0, 0, 1) * 0.2
    sat_signal = np.clip((sat - 80.0) / 100.0, 0, 1) * 0.15
    gran_score = red_signal + red_excess_signal + texture_signal + sat_signal
    gran_score[~roi] = 0
    scores["granulation"] = np.clip(gran_score, 0, 1)

    # ── Epitelização: rosa claro, textura baixa, periferia ──
    pink_signal = np.clip((a_ch - 128.0) / 25.0, 0, 1) * 0.3
    light_signal = np.clip((light - 165.0) / 60.0, 0, 1) * 0.25
    low_texture = np.clip((500.0 - local_var) / 400.0, 0, 1) * 0.2
    border_signal = np.zeros((h, w), dtype=np.float32)
    border_signal[peripheral_zone > 0] = 1.0
    epi_score = pink_signal + light_signal + low_texture + border_signal * 0.25
    epi_score[~roi] = 0
    scores["epithelialization"] = np.clip(epi_score, 0, 1)

    return scores


def compute_uncertainty_map(
    tissue_scores: Dict[str, np.ndarray],
    wound_mask: np.ndarray,
    *,
    conflict_threshold: float = 0.15,
    high_uncertainty_threshold: float = 0.40,
) -> UncertaintyReport:
    """
    Calcula mapa de incerteza a partir dos scores por tecido.

    Incerteza = 1 - (score_maximo - score_segundo_maximo).
    Quanto mais próximos os dois maiores scores, maior a incerteza.

    Args:
        tissue_scores: Dict com score (float32, 0-1) por tecido e por pixel
        wound_mask: Máscara binária da ROI (255=ferida)
        conflict_threshold: Margem mínima entre 1º e 2º score para considerar "certo"
        high_uncertainty_threshold: Acima deste valor, pixel é "conflitante"

    Returns:
        UncertaintyReport com mapa e estatísticas
    """
    h, w = wound_mask.shape[:2]
    roi = wound_mask > 0

    # Stack dos scores: shape (N_tissues, H, W)
    tissue_keys = list(tissue_scores.keys())
    score_stack = np.stack([tissue_scores[k] for k in tissue_keys], axis=0)

    # Para cada pixel: ordena scores do maior ao menor
    sorted_scores = np.sort(score_stack, axis=0)[::-1]  # descending

    # Score do melhor e do segundo melhor
    best_score = sorted_scores[0]
    second_score = sorted_scores[1] if len(tissue_keys) > 1 else np.zeros_like(best_score)

    # Margem = diferença entre 1º e 2º
    margin = best_score - second_score

    # Incerteza = 1 - margin (normalizada)
    # Quando margin → 0, incerteza → 1 (alta dúvida)
    # Quando margin → 1, incerteza → 0 (certeza)
    uncertainty = np.clip(1.0 - margin / max(np.max(margin), 1e-6), 0, 1)

    # Fator adicional: se NENHUM score é alto, também há incerteza
    max_score_low = (best_score < 0.3).astype(np.float32) * 0.3
    uncertainty = np.clip(uncertainty + max_score_low, 0, 1)

    # Zera fora da ROI
    uncertainty[~roi] = 0

    # Converte para uint8
    uncertainty_u8 = (uncertainty * 255).astype(np.uint8)

    # ── Estatísticas ──
    roi_uncertainty = uncertainty[roi]
    mean_unc = float(np.mean(roi_uncertainty)) if roi_uncertainty.size > 0 else 0.0
    max_unc = float(np.max(roi_uncertainty)) if roi_uncertainty.size > 0 else 0.0

    # Pixels conflitantes (incerteza alta)
    conflitantes = uncertainty > high_uncertainty_threshold
    conflitantes_in_roi = np.logical_and(conflitantes, roi)
    n_conflitantes = int(np.sum(conflitantes_in_roi))
    total_roi = max(int(np.sum(roi)), 1)
    pct_conflitante = float(n_conflitantes / total_roi * 100)

    # ── Identificar tipos de conflito ──
    criterios = {}
    conflict_details = []

    # Para pixels conflitantes, identifica quais dois tecidos estão próximos
    if n_conflitantes > 0:
        best_idx = np.argmax(score_stack, axis=0)
        # Zera o melhor para achar o segundo
        score_stack_copy = score_stack.copy()
        for i in range(len(tissue_keys)):
            score_stack_copy[i][best_idx == i] = -1
        second_idx = np.argmax(score_stack_copy, axis=0)

        for i, key_a in enumerate(tissue_keys):
            for j, key_b in enumerate(tissue_keys):
                if i >= j:
                    continue
                conflict_mask = (
                    conflitantes_in_roi
                    & (
                        ((best_idx == i) & (second_idx == j))
                        | ((best_idx == j) & (second_idx == i))
                    )
                )
                count = int(np.sum(conflict_mask))
                if count > 0:
                    label = f"{key_a}_vs_{key_b}"
                    criterios[label] = count
                    conflict_details.append(
                        f"{count} px: {key_a} ↔ {key_b}"
                    )

    return UncertaintyReport(
        uncertainty_map=uncertainty_u8,
        pixels_conflitantes=n_conflitantes,
        percentual_conflitante=pct_conflitante,
        criterios_que_conflitaram=criterios,
        conflict_details=conflict_details,
        mean_uncertainty=mean_unc,
        max_uncertainty=max_unc,
    )


def compute_uncertainty_from_raw_signals(
    image_bgr: np.ndarray,
    wound_mask: np.ndarray,
    hsv: np.ndarray,
    lab: np.ndarray,
    local_var: np.ndarray,
    peripheral_zone: np.ndarray,
    core_zone: np.ndarray,
    **kwargs,
) -> UncertaintyReport:
    """
    Wrapper de conveniência: calcula scores e depois incerteza.
    Aceita a imagem raw e calcula tudo internamente.
    """
    scores = compute_tissue_scores(
        image_bgr, wound_mask, hsv, lab, local_var,
        peripheral_zone, core_zone,
    )
    report = compute_uncertainty_map(scores, wound_mask, **kwargs)
    signal_conflicts = describe_signal_conflicts(
        image_bgr=image_bgr,
        wound_mask=wound_mask,
        hsv=hsv,
        lab=lab,
        local_var=local_var,
        peripheral_zone=peripheral_zone,
        uncertainty_map=report.uncertainty_map,
    )
    for label, count in signal_conflicts.items():
        report.criterios_que_conflitaram[label] = (
            report.criterios_que_conflitaram.get(label, 0) + int(count)
        )
        report.conflict_details.append(f"{int(count)} px: {label}")
    return report


def describe_signal_conflicts(
    *,
    image_bgr: np.ndarray,
    wound_mask: np.ndarray,
    hsv: np.ndarray,
    lab: np.ndarray,
    local_var: np.ndarray,
    peripheral_zone: np.ndarray,
    uncertainty_map: np.ndarray,
    uncertainty_cutoff: int = 102,
) -> Dict[str, int]:
    """Conta conflitos explicáveis de sinais clínicos em pixels incertos."""
    if image_bgr is None or image_bgr.size == 0:
        return {}

    roi_uncertain = (wound_mask > 0) & (uncertainty_map >= int(uncertainty_cutoff))
    if not np.any(roi_uncertain):
        return {}

    hue = hsv[:, :, 0].astype(np.float32)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    light = lab[:, :, 0].astype(np.float32)
    a_ch = lab[:, :, 1].astype(np.float32)
    b_ch = lab[:, :, 2].astype(np.float32)

    bgr_f = image_bgr.astype(np.float32)
    blue, green, red = cv2.split(bgr_f)
    red_excess = red - np.maximum(green, blue)
    chroma_dev = np.sqrt((a_ch - 128.0) ** 2 + (b_ch - 128.0) ** 2)

    criteria = {
        "vermelho_forte_mas_textura_baixa": (
            roi_uncertain
            & (red_excess >= 35.0)
            & (a_ch >= 145.0)
            & (local_var <= 220.0)
        ),
        "amarelo_claro_vs_pele_macerada": (
            roi_uncertain
            & (b_ch >= 140.0)
            & (light >= 145.0)
            & (sat <= 95.0)
        ),
        "rosa_claro_vs_pele_rosada": (
            roi_uncertain
            & (peripheral_zone > 0)
            & (light >= 160.0)
            & (a_ch >= 128.0)
            & (a_ch <= 152.0)
            & (sat <= 105.0)
        ),
        "necrose_vs_fundo_escuro": (
            roi_uncertain
            & (light <= 80.0)
            & (val <= 70.0)
            & (chroma_dev <= 14.0)
            & (local_var <= 35.0)
        ),
        "necrose_vs_esfacelo_oliva": (
            roi_uncertain
            & (hue >= 25.0)
            & (hue <= 70.0)
            & (light >= 65.0)
            & (light <= 145.0)
            & (b_ch >= 132.0)
        ),
    }
    return {
        label: int(np.count_nonzero(mask))
        for label, mask in criteria.items()
        if np.count_nonzero(mask) > 0
    }
