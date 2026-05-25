# -*- coding: utf-8 -*-
"""
HEAL+ / REDISUS — Normalização Avançada de Iluminação

Aplica white balance orientado pela pele perilesional e normalização
por "card virtual" (usando a média de pele como referência de cor/brilho)
ANTES da segmentação tecidual.

Uso:
    from heal_normalization import perilesional_white_balance, virtual_card_normalization

    corrected = perilesional_white_balance(image_bgr, wound_mask)
    normalized = virtual_card_normalization(corrected, wound_mask)
"""
from __future__ import annotations

import cv2
import numpy as np
from typing import Dict, Optional, Tuple


def _image_lab_stats(image_bgr: np.ndarray) -> Dict:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    return {
        "mean_L": round(float(np.mean(lab[:, :, 0])), 2),
        "median_lab": {
            "L": round(float(np.median(lab[:, :, 0])), 1),
            "a": round(float(np.median(lab[:, :, 1])), 1),
            "b": round(float(np.median(lab[:, :, 2])), 1),
        },
    }


def _trimmed_channel_mean(samples: np.ndarray, channel: int) -> float:
    values = samples[:, channel].astype(np.float32)
    if values.size < 20:
        return float(np.mean(values)) if values.size else 0.0
    lo, hi = np.percentile(values, [5, 95])
    trimmed = values[(values >= lo) & (values <= hi)]
    return float(np.mean(trimmed)) if trimmed.size else float(np.mean(values))


# ────────────────────────────────────────────────────────────
# Perilesional White Balance
# ────────────────────────────────────────────────────────────

def _sample_periwound_skin(
    image_bgr: np.ndarray,
    wound_mask: np.ndarray,
    *,
    inner_dilation_px: int = 15,
    outer_dilation_px: int = 40,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """
    Amostra pixels de pele perilesional (anel ao redor da ferida)
    excluindo fundo cirúrgico (azul/verde/cinza).

    Returns:
        (skin_pixels_lab, periwound_mask)
        skin_pixels_lab: array (N, 3) com os pixels LAB da pele, ou None se insuficiente
        periwound_mask: máscara do anel perilesional
    """
    h, w = image_bgr.shape[:2]

    kernel_inner = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * inner_dilation_px + 1, 2 * inner_dilation_px + 1),
    )
    kernel_outer = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * outer_dilation_px + 1, 2 * outer_dilation_px + 1),
    )

    inner_ring = cv2.dilate(wound_mask, kernel_inner)
    outer_ring = cv2.dilate(wound_mask, kernel_outer)
    periwound = cv2.bitwise_and(outer_ring, cv2.bitwise_not(inner_ring))

    # Exclui fundo cirúrgico
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    drape = np.zeros((h, w), dtype=np.uint8)
    # Azul hospitalar
    drape = cv2.bitwise_or(
        drape, cv2.inRange(hsv, np.array([90, 30, 20]), np.array([130, 255, 255]))
    )
    # Verde cirúrgico
    drape = cv2.bitwise_or(
        drape, cv2.inRange(hsv, np.array([55, 60, 35]), np.array([95, 255, 255]))
    )
    # Cinza acromático
    drape = cv2.bitwise_or(
        drape, cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 20, 100]))
    )
    # Muito escuro (fundo de câmera)
    drape = cv2.bitwise_or(
        drape, cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 25]))
    )

    skin_sample = cv2.bitwise_and(periwound, cv2.bitwise_not(drape))

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    skin_pixels = lab[skin_sample > 0]

    if len(skin_pixels) < 50:
        return None, periwound

    return skin_pixels, periwound


def perilesional_white_balance(
    image_bgr: np.ndarray,
    wound_mask: np.ndarray,
    *,
    strength: float = 0.7,
) -> Tuple[np.ndarray, Dict]:
    """
    White balance orientado pela pele perilesional.

    Amostra a pele ao redor da ferida e calcula fatores de correção
    para que os canais BGR tenham média equilibrada, usando a pele
    como referência de "branco verdadeiro".

    Args:
        image_bgr: Imagem BGR original
        wound_mask: Máscara da ferida (255=ferida)
        strength: Força da correção (0=nenhuma, 1=total)

    Returns:
        (corrected_image, metadata)
    """
    metadata = {
        "method": "perilesional_white_balance",
        "applied": False,
        "strength": strength,
        "before_image": _image_lab_stats(image_bgr),
    }

    skin_pixels_lab, periwound = _sample_periwound_skin(image_bgr, wound_mask)
    if skin_pixels_lab is None:
        metadata["reason"] = "insufficient_periwound_skin"
        return image_bgr.copy(), metadata

    # Amostra em BGR para calcular fatores de WB
    bgr_periwound = image_bgr[
        cv2.bitwise_and(
            cv2.dilate(wound_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))),
            cv2.bitwise_not(cv2.dilate(wound_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))),
        ) > 0
    ]

    if len(bgr_periwound) < 50:
        metadata["reason"] = "insufficient_bgr_samples"
        return image_bgr.copy(), metadata

    # Médias BGR da pele perilesional
    b_mean = _trimmed_channel_mean(bgr_periwound, 0)
    g_mean = _trimmed_channel_mean(bgr_periwound, 1)
    r_mean = _trimmed_channel_mean(bgr_periwound, 2)

    gray_target = (b_mean + g_mean + r_mean) / 3.0

    # Fatores de correção
    b_factor = gray_target / max(b_mean, 1e-6)
    g_factor = gray_target / max(g_mean, 1e-6)
    r_factor = gray_target / max(r_mean, 1e-6)

    # Limita fatores para evitar distorções extremas
    b_factor = np.clip(b_factor, 0.7, 1.5)
    g_factor = np.clip(g_factor, 0.7, 1.5)
    r_factor = np.clip(r_factor, 0.7, 1.5)

    # Interpola com strength
    b_factor = 1.0 + (b_factor - 1.0) * strength
    g_factor = 1.0 + (g_factor - 1.0) * strength
    r_factor = 1.0 + (r_factor - 1.0) * strength

    # Aplica correção
    result = image_bgr.astype(np.float32)
    result[:, :, 0] *= b_factor
    result[:, :, 1] *= g_factor
    result[:, :, 2] *= r_factor
    result = np.clip(result, 0, 255).astype(np.uint8)

    metadata.update({
        "applied": True,
        "factors": {
            "blue": round(b_factor, 4),
            "green": round(g_factor, 4),
            "red": round(r_factor, 4),
        },
        "periwound_means_bgr": {
            "blue": round(b_mean, 1),
            "green": round(g_mean, 1),
            "red": round(r_mean, 1),
        },
        "after_image": _image_lab_stats(result),
    })

    return result, metadata


# ────────────────────────────────────────────────────────────
# Virtual Card Normalization
# ────────────────────────────────────────────────────────────

def virtual_card_normalization(
    image_bgr: np.ndarray,
    wound_mask: np.ndarray,
    *,
    target_L: float = 145.0,
    target_a: float = 128.0,
    target_b: float = 128.0,
    strength: float = 0.5,
) -> Tuple[np.ndarray, Dict]:
    """
    Normaliza a imagem usando a média da pele perilesional como
    referência de cor/brilho — "cartão de calibração virtual".

    Calcula o deslocamento LAB entre a pele perilesional e o
    alvo (pele caucasiana média por default: L=145, a=128, b=128)
    e aplica esse shift em toda a imagem.

    Args:
        image_bgr: Imagem BGR
        wound_mask: Máscara da ferida
        target_L: Luminosidade alvo para pele de referência
        target_a: Canal a* alvo
        target_b: Canal b* alvo
        strength: Força da normalização (0-1)

    Returns:
        (normalized_image, metadata)
    """
    metadata = {
        "method": "virtual_card_normalization",
        "applied": False,
        "strength": strength,
        "before_image": _image_lab_stats(image_bgr),
    }

    skin_pixels_lab, _ = _sample_periwound_skin(image_bgr, wound_mask)
    if skin_pixels_lab is None:
        metadata["reason"] = "insufficient_periwound_skin"
        return image_bgr.copy(), metadata

    # Mediana da pele (mais robusta que média contra outliers)
    skin_L = float(np.median(skin_pixels_lab[:, 0]))
    skin_a = float(np.median(skin_pixels_lab[:, 1]))
    skin_b = float(np.median(skin_pixels_lab[:, 2]))

    # Shift necessário para alinhar pele → alvo
    # Ajusta target_L baseado no tom real para não branquear pele escura
    # Se pele é escura (L < 100), não forçar para 145
    adaptive_target_L = min(target_L, skin_L + 30)
    adaptive_target_L = max(adaptive_target_L, skin_L - 10)

    shift_L = (adaptive_target_L - skin_L) * strength
    shift_a = (target_a - skin_a) * strength
    shift_b = (target_b - skin_b) * strength

    # Limita shifts para evitar distorções
    shift_L = np.clip(shift_L, -30, 30)
    shift_a = np.clip(shift_a, -15, 15)
    shift_b = np.clip(shift_b, -15, 15)

    # Aplica no espaço LAB
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] += shift_L
    lab[:, :, 1] += shift_a
    lab[:, :, 2] += shift_b
    lab = np.clip(lab, 0, 255).astype(np.uint8)

    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    metadata.update({
        "applied": True,
        "skin_reference_lab": {
            "L": round(skin_L, 1),
            "a": round(skin_a, 1),
            "b": round(skin_b, 1),
        },
        "target_lab": {
            "L": round(adaptive_target_L, 1),
            "a": round(target_a, 1),
            "b": round(target_b, 1),
        },
        "applied_shift": {
            "L": round(shift_L, 2),
            "a": round(shift_a, 2),
            "b": round(shift_b, 2),
        },
        "after_image": _image_lab_stats(result),
    })

    return result, metadata
