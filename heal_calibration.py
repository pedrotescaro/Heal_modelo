# -*- coding: utf-8 -*-
"""
HEAL+ / REDISUS — Calibração Orientada por Dataset

Gerencia presets de thresholds por perfil de foto (boa luz, sombra,
campo cirúrgico, celular X) e implementa calibração semi-automática
via curva ROC manual por tecido.

Uso:
    from heal_calibration import CalibrationPreset, PresetManager, auto_select_preset

    manager = PresetManager("presets/")
    preset = manager.load("boa_luz")
    # ou
    preset = auto_select_preset(image_bgr, wound_mask, manager)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────
# CalibrationPreset
# ────────────────────────────────────────────────────────────

@dataclass
class CalibrationPreset:
    """
    Conjunto de thresholds calibrados para segmentação tecidual.
    Substitui os thresholds adaptativos do _build_adaptive_tissue_masks
    quando um preset é carregado.
    """
    name: str = "default"
    description: str = ""
    profile: str = "generic"  # boa_luz, sombra_forte, campo_cirurgico, celular_generico

    # Thresholds de necrose
    dark_l_thr: float = 82.0       # L máximo para considerar escuro
    dark_v_thr: float = 72.0       # V máximo para considerar escuro
    dark_signal_thr: float = 120.0 # Signal combinado escuridão

    # Thresholds de granulação
    red_a_thr: float = 146.0       # a* mínimo para vermelho
    red_gap_thr: float = 22.0      # R-G mínimo
    red_excess_thr: float = 18.0   # R-max(G,B) mínimo

    # Thresholds de esfacelo
    yellow_b_thr: float = 145.0    # b* mínimo para amarelo
    yellow_sig_thr: float = 18.0   # Signal combinado amarelo
    light_l_thr: float = 118.0     # L mínimo para esfacelo claro

    # Thresholds de epitelização
    pink_l_thr: float = 170.0      # L mínimo para rosa
    pink_signal_thr: float = 6.0   # Signal combinado rosa

    # Textura
    low_texture_thr: float = 220.0  # Variância < este = textura baixa
    high_texture_thr: float = 520.0 # Variância > este = textura alta
    sat_soft_thr: float = 95.0      # Saturação para esfacelo

    # Metadados de calibração
    calibrated_on: str = ""         # Data/hora da calibração
    calibrated_images: int = 0      # Número de imagens usadas
    mean_dice: float = 0.0         # Dice médio obtido na calibração

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "CalibrationPreset":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


# ────────────────────────────────────────────────────────────
# Presets padrão por perfil
# ────────────────────────────────────────────────────────────

DEFAULT_PRESETS = {
    "boa_luz": CalibrationPreset(
        name="boa_luz",
        description="Boa iluminação natural ou artificial difusa. "
                    "Cores fiéis, sombras suaves.",
        profile="boa_luz",
        dark_l_thr=78.0,
        dark_v_thr=68.0,
        red_a_thr=148.0,
        yellow_b_thr=148.0,
        pink_l_thr=172.0,
        low_texture_thr=200.0,
        high_texture_thr=550.0,
    ),
    "sombra_forte": CalibrationPreset(
        name="sombra_forte",
        description="Iluminação desigual com sombras pronunciadas. "
                    "Requer thresholds mais relaxados para necrose.",
        profile="sombra_forte",
        dark_l_thr=95.0,    # Mais permissivo (sombra escurece tudo)
        dark_v_thr=85.0,
        dark_signal_thr=100.0,
        red_a_thr=142.0,    # Mais permissivo (sombra dessatura)
        yellow_b_thr=140.0,
        pink_l_thr=165.0,
        low_texture_thr=250.0,
        sat_soft_thr=85.0,
    ),
    "campo_cirurgico": CalibrationPreset(
        name="campo_cirurgico",
        description="Campo cirúrgico com lençol azul/verde, "
                    "iluminação focada, reflexos especulares.",
        profile="campo_cirurgico",
        dark_l_thr=75.0,    # Mais restritivo (lençol escuro não é necrose)
        dark_v_thr=65.0,
        dark_signal_thr=130.0,
        red_a_thr=150.0,    # Mais restritivo
        red_excess_thr=22.0,
        yellow_b_thr=150.0,
        pink_l_thr=175.0,
        high_texture_thr=480.0,
    ),
    "celular_generico": CalibrationPreset(
        name="celular_generico",
        description="Foto de celular com auto-white-balance, "
                    "possível ruído, flash variável.",
        profile="celular_generico",
        dark_l_thr=85.0,
        dark_v_thr=75.0,
        red_a_thr=144.0,
        red_gap_thr=20.0,
        yellow_b_thr=142.0,
        pink_l_thr=168.0,
        low_texture_thr=230.0,
        high_texture_thr=500.0,
        sat_soft_thr=90.0,
    ),
}


# ────────────────────────────────────────────────────────────
# PresetManager
# ────────────────────────────────────────────────────────────

class PresetManager:
    """Carrega e salva presets de calibração como JSON."""

    def __init__(self, presets_dir: str | Path = "presets"):
        self.presets_dir = Path(presets_dir)

    def list_presets(self) -> List[str]:
        """Lista nomes de presets disponíveis (built-in + salvos)."""
        names = list(DEFAULT_PRESETS.keys())
        if self.presets_dir.exists():
            for f in self.presets_dir.glob("*.json"):
                name = f.stem
                if name not in names:
                    names.append(name)
        return sorted(names)

    def load(self, name: str) -> CalibrationPreset:
        """Carrega preset por nome. Tenta arquivo primeiro, depois built-in."""
        # Tenta arquivo salvo
        json_path = self.presets_dir / f"{name}.json"
        if json_path.exists():
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                logger.info(f"Preset carregado de arquivo: {json_path}")
                return CalibrationPreset.from_dict(data)
            except Exception as e:
                logger.warning(f"Erro ao carregar preset {json_path}: {e}")

        # Tenta built-in
        if name in DEFAULT_PRESETS:
            logger.info(f"Preset built-in: {name}")
            return DEFAULT_PRESETS[name]

        logger.warning(f"Preset '{name}' não encontrado. Usando default.")
        return CalibrationPreset()

    def save(self, preset: CalibrationPreset) -> Path:
        """Salva preset como JSON."""
        self.presets_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.presets_dir / f"{preset.name}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(preset.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info(f"Preset salvo: {json_path}")
        return json_path

    def save_defaults(self) -> None:
        """Salva todos os presets built-in como JSON (para edição manual)."""
        for name, preset in DEFAULT_PRESETS.items():
            self.save(preset)


# ────────────────────────────────────────────────────────────
# Auto-seleção de preset
# ────────────────────────────────────────────────────────────

def auto_select_preset(
    image_bgr: np.ndarray,
    wound_mask: Optional[np.ndarray] = None,
    manager: Optional[PresetManager] = None,
) -> CalibrationPreset:
    """
    Seleciona automaticamente o preset mais adequado baseado nas
    estatísticas globais da imagem.

    Critérios:
    - Brilho médio → sombra_forte se < 80
    - Uniformidade → sombra_forte se < 0.6
    - Presença de azul/verde forte → campo_cirurgico
    - Brilho alto + uniformidade boa → boa_luz
    - Default → celular_generico
    """
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)

    # Brilho médio (canal L do LAB)
    mean_L = float(np.mean(lab[:, :, 0]))

    # Uniformidade (desvio padrão do L dividido por grid)
    grid_h, grid_w = 4, 4
    cell_h, cell_w = h // grid_h, w // grid_w
    cell_means = []
    for i in range(grid_h):
        for j in range(grid_w):
            cell = lab[
                i * cell_h:(i + 1) * cell_h,
                j * cell_w:(j + 1) * cell_w,
                0,
            ]
            cell_means.append(float(np.mean(cell)))
    uniformity = 1.0 - (np.std(cell_means) / (np.mean(cell_means) + 1e-6))
    uniformity = float(np.clip(uniformity, 0, 1))

    # Detecção de campo cirúrgico (azul/verde)
    drape_blue = cv2.inRange(hsv, np.array([90, 30, 20]), np.array([130, 255, 255]))
    drape_green = cv2.inRange(hsv, np.array([55, 60, 35]), np.array([95, 255, 255]))
    drape_mask = cv2.bitwise_or(drape_blue, drape_green)
    drape_ratio = float(np.sum(drape_mask > 0) / max(h * w, 1))

    # Decisão
    if drape_ratio > 0.15:
        profile = "campo_cirurgico"
    elif mean_L < 80 or uniformity < 0.6:
        profile = "sombra_forte"
    elif mean_L > 130 and uniformity > 0.75:
        profile = "boa_luz"
    else:
        profile = "celular_generico"

    logger.info(
        f"Auto-preset: {profile} "
        f"(L={mean_L:.0f}, uniformidade={uniformity:.2f}, drape={drape_ratio:.2%})"
    )

    if manager:
        return manager.load(profile)
    elif profile in DEFAULT_PRESETS:
        return DEFAULT_PRESETS[profile]
    return CalibrationPreset(name=profile, profile=profile)


# ────────────────────────────────────────────────────────────
# Calibração semi-automática (ROC por tecido)
# ────────────────────────────────────────────────────────────

def calibrate_thresholds(
    images_dir: Path,
    gt_dir: Path,
    base_preset: Optional[CalibrationPreset] = None,
    *,
    param_name: str = "dark_l_thr",
    param_range: Tuple[float, float] = (60.0, 120.0),
    n_steps: int = 15,
    target_tissue: str = "necrosis",
    max_images: Optional[int] = None,
) -> List[Dict]:
    """
    Varia um threshold e calcula Dice para cada valor,
    gerando dados para uma curva ROC manual.

    Retorna lista de dicts: [{"threshold": 80.0, "dice": 0.72, "iou": 0.56}, ...]

    NOTA: Esta função requer o heal_evaluation module e imagens+GT.
    É projetada para ser chamada em notebook ou script de calibração.
    """
    try:
        from heal_evaluation import (
            load_gt_masks,
            dice_coefficient,
            iou_score,
            TISSUE_COLORS_BGR,
        )
        from heal_model_standalone import ClinicalWoundAnalyzer
    except ImportError:
        logger.error("heal_evaluation.py necessário para calibração.")
        return []

    if base_preset is None:
        base_preset = CalibrationPreset()

    low, high = param_range
    thresholds = np.linspace(low, high, n_steps)
    results = []
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
    image_paths = [
        p for p in sorted(Path(images_dir).iterdir())
        if p.is_file() and p.suffix.lower() in valid_exts
    ]
    if max_images is not None:
        image_paths = image_paths[: max(0, int(max_images))]

    def seg_map_to_masks(seg_map: np.ndarray) -> Dict[str, np.ndarray]:
        masks: Dict[str, np.ndarray] = {}
        for tissue, color in TISSUE_COLORS_BGR.items():
            color_arr = np.array(color, dtype=np.uint8)
            lower = np.clip(color_arr.astype(np.int16) - 5, 0, 255).astype(np.uint8)
            upper = np.clip(color_arr.astype(np.int16) + 5, 0, 255).astype(np.uint8)
            masks[tissue] = cv2.inRange(seg_map, lower, upper)
        return masks

    for thr_val in thresholds:
        # Cria preset com o threshold variado
        preset = CalibrationPreset(**base_preset.to_dict())
        setattr(preset, param_name, float(thr_val))
        analyzer = ClinicalWoundAnalyzer(calibration_preset=None, auto_preset=False)
        analyzer._calibration_preset = preset

        dice_values: List[float] = []
        iou_values: List[float] = []
        evaluated = 0
        failures = 0

        # Executa cada imagem anotada com o preset candidato e mede Dice/IoU.
        for img_path in image_paths:
            gt_masks = load_gt_masks(Path(gt_dir), img_path.stem)
            if gt_masks is None or target_tissue not in gt_masks:
                continue
            image = cv2.imread(str(img_path))
            if image is None:
                failures += 1
                continue
            try:
                report = analyzer.analyze(image)
            except Exception as exc:
                logger.warning(f"Falha ao analisar {img_path.name}: {exc}")
                failures += 1
                continue
            if not report.is_valid_wound or report.segmentation_map is None:
                failures += 1
                continue

            pred_masks = seg_map_to_masks(report.segmentation_map)
            pred = pred_masks.get(target_tissue)
            gt = gt_masks.get(target_tissue)
            if pred is None or gt is None:
                continue
            if pred.shape[:2] != gt.shape[:2]:
                pred = cv2.resize(
                    pred, (gt.shape[1], gt.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            dice_values.append(dice_coefficient(pred, gt))
            iou_values.append(iou_score(pred, gt))
            evaluated += 1

        results.append({
            "threshold_name": param_name,
            "threshold_value": round(float(thr_val), 2),
            "target_tissue": target_tissue,
            # Dice/IoU serão preenchidos pelo executor
            "dice": round(float(np.mean(dice_values)), 4) if dice_values else 0.0,
            "iou": round(float(np.mean(iou_values)), 4) if iou_values else 0.0,
            "evaluated_images": evaluated,
            "failures": failures,
        })

    return results


DEFAULT_CALIBRATION_SWEEPS = [
    {
        "name": "necrose_vs_fundo_escuro",
        "param_name": "dark_v_thr",
        "param_range": (55.0, 100.0),
        "n_steps": 7,
        "target_tissue": "necrosis",
    },
    {
        "name": "esfacelo_claro_vs_pele_macerada",
        "param_name": "yellow_b_thr",
        "param_range": (132.0, 158.0),
        "n_steps": 7,
        "target_tissue": "slough",
    },
    {
        "name": "epitelizacao_vs_pele_rosada",
        "param_name": "pink_l_thr",
        "param_range": (150.0, 185.0),
        "n_steps": 8,
        "target_tissue": "epithelialization",
    },
]
