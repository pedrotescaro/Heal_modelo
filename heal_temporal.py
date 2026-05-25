# -*- coding: utf-8 -*-
"""
HEAL+ / REDISUS — Tracking Temporal de Epitelização

Mantém histórico de análises por paciente para:
1. Aumentar peso de regiões que sistematicamente "clareiam" ao longo do tempo
2. Anti-falso-positivo: rejeitar epitelização onde houve necrose/esfacelo recente

Uso:
    from heal_temporal import TemporalTracker

    tracker = TemporalTracker("temporal_data/")
    tracker.add_frame("paciente01", image, tissue_masks, wound_mask, timestamp="2026-05-10")
    weight_map = tracker.get_epithelialization_weight_map("paciente01")
    anti_fp = tracker.get_anti_false_positive_mask("paciente01", n_frames=3)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class FrameRecord:
    """Registro de um frame/imagem processada."""
    timestamp: str = ""
    wound_area_px: int = 0
    tissue_percentages: Dict[str, float] = field(default_factory=dict)
    # Masks são armazenadas como paths (não em memória)
    masks_path: str = ""


class TemporalTracker:
    """
    Gerencia histórico temporal de análises por paciente.

    Armazena masks comprimidas (.npz) e metadados (JSON) em disco.
    """

    def __init__(self, data_dir: str | Path = "temporal_data"):
        self.data_dir = Path(data_dir)
        self._cache: Dict[str, List[Dict]] = {}  # patient_id → list of frame dicts

    def _patient_dir(self, patient_id: str) -> Path:
        return self.data_dir / patient_id

    def _load_history(self, patient_id: str) -> List[Dict]:
        """Carrega histórico do paciente do disco."""
        if patient_id in self._cache:
            return self._cache[patient_id]

        pdir = self._patient_dir(patient_id)
        meta_path = pdir / "history.json"

        if not meta_path.exists():
            self._cache[patient_id] = []
            return []

        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                history = json.load(f)
            self._cache[patient_id] = history
            return history
        except Exception as e:
            logger.warning(f"Erro ao carregar histórico de {patient_id}: {e}")
            self._cache[patient_id] = []
            return []

    def _save_history(self, patient_id: str, history: List[Dict]) -> None:
        pdir = self._patient_dir(patient_id)
        pdir.mkdir(parents=True, exist_ok=True)
        meta_path = pdir / "history.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
        self._cache[patient_id] = history

    def add_frame(
        self,
        patient_id: str,
        tissue_masks: Dict[str, np.ndarray],
        wound_mask: np.ndarray,
        *,
        timestamp: str = "",
        tissue_percentages: Optional[Dict[str, float]] = None,
    ) -> None:
        """
        Registra um novo frame no histórico do paciente.

        Args:
            patient_id: Identificador do paciente
            tissue_masks: Dict com masks binárias por tecido
            wound_mask: Máscara da ferida
            timestamp: Data/hora da análise (ISO format ou string)
            tissue_percentages: Percentuais de tecido (opcional, calculados se None)
        """
        pdir = self._patient_dir(patient_id)
        pdir.mkdir(parents=True, exist_ok=True)

        history = self._load_history(patient_id)
        frame_idx = len(history)

        # Salva masks comprimidas
        masks_file = pdir / f"frame_{frame_idx:04d}.npz"
        save_dict = {"wound_mask": wound_mask}
        for tissue, mask in tissue_masks.items():
            save_dict[tissue] = mask
        np.savez_compressed(str(masks_file), **save_dict)

        # Calcula percentuais se não fornecidos
        if tissue_percentages is None:
            total = max(int(np.sum(wound_mask > 0)), 1)
            tissue_percentages = {
                k: float(np.sum(v > 0) / total * 100)
                for k, v in tissue_masks.items()
            }

        frame_record = {
            "index": frame_idx,
            "timestamp": timestamp,
            "wound_area_px": int(np.sum(wound_mask > 0)),
            "tissue_percentages": tissue_percentages,
            "masks_path": str(masks_file),
        }

        history.append(frame_record)
        self._save_history(patient_id, history)
        logger.info(f"Frame {frame_idx} salvo para paciente {patient_id}")

    def _load_frame_masks(
        self, masks_path: str
    ) -> Optional[Dict[str, np.ndarray]]:
        """Carrega masks de um frame do disco."""
        try:
            data = np.load(masks_path)
            return {k: data[k] for k in data.files}
        except Exception as e:
            logger.warning(f"Erro ao carregar masks de {masks_path}: {e}")
            return None

    def get_frame_count(self, patient_id: str) -> int:
        """Retorna número de frames no histórico."""
        return len(self._load_history(patient_id))

    def get_epithelialization_weight_map(
        self,
        patient_id: str,
        *,
        decay_factor: float = 0.7,
    ) -> Optional[np.ndarray]:
        """
        Gera mapa de pesos para epitelização baseado no histórico temporal.

        Regiões que sistematicamente "clareiam" (↑L, ↓necrose) nas últimas
        N avaliações recebem peso maior, indicando epitelização progressiva
        genuína.

        O mapa tem valores float32 em [0, 2]:
        - 1.0 = peso neutro (sem evidência temporal)
        - > 1.0 = reforço (região consistentemente clareando)
        - < 1.0 = penalidade (região instável)

        Args:
            patient_id: ID do paciente
            decay_factor: Peso do frame mais antigo vs mais recente (0-1)

        Returns:
            Weight map (float32, h×w) ou None se < 2 frames
        """
        history = self._load_history(patient_id)
        if len(history) < 2:
            return None

        # Carrega últimos frames (máximo 5)
        recent = history[-5:]
        frame_data = []
        for record in recent:
            masks = self._load_frame_masks(record["masks_path"])
            if masks is None:
                continue
            frame_data.append(masks)

        if len(frame_data) < 2:
            return None

        # Referência: último frame
        ref_shape = frame_data[-1].get("wound_mask", np.zeros((1, 1))).shape[:2]
        weight_map = np.ones(ref_shape, dtype=np.float32)

        # Para cada par de frames consecutivos, detecta "clareamento"
        for i in range(1, len(frame_data)):
            prev = frame_data[i - 1]
            curr = frame_data[i]

            # Alinha tamanhos
            prev_wound = prev.get("wound_mask", np.zeros(ref_shape, dtype=np.uint8))
            curr_wound = curr.get("wound_mask", np.zeros(ref_shape, dtype=np.uint8))
            if prev_wound.shape[:2] != ref_shape:
                prev_wound = cv2.resize(prev_wound, (ref_shape[1], ref_shape[0]),
                                        interpolation=cv2.INTER_NEAREST)

            # Regiões onde necrose/esfacelo DIMINUIU (→ clareamento)
            prev_necrotic = np.zeros(ref_shape, dtype=np.uint8)
            curr_necrotic = np.zeros(ref_shape, dtype=np.uint8)
            for tissue in ["necrosis", "slough"]:
                prev_t = prev.get(tissue, np.zeros(ref_shape, dtype=np.uint8))
                curr_t = curr.get(tissue, np.zeros(ref_shape, dtype=np.uint8))
                if prev_t.shape[:2] != ref_shape:
                    prev_t = cv2.resize(prev_t, (ref_shape[1], ref_shape[0]),
                                        interpolation=cv2.INTER_NEAREST)
                if curr_t.shape[:2] != ref_shape:
                    curr_t = cv2.resize(curr_t, (ref_shape[1], ref_shape[0]),
                                        interpolation=cv2.INTER_NEAREST)
                prev_necrotic = cv2.bitwise_or(prev_necrotic, prev_t)
                curr_necrotic = cv2.bitwise_or(curr_necrotic, curr_t)

            # Clareamento = era necrótico, agora não é
            clearing = cv2.bitwise_and(prev_necrotic, cv2.bitwise_not(curr_necrotic))

            # Peso temporal (frames mais recentes pesam mais)
            age_weight = decay_factor ** (len(frame_data) - 1 - i)
            boost = (clearing.astype(np.float32) / 255.0) * 0.3 * age_weight

            weight_map += boost

        # Penaliza regiões instáveis (alternando entre tecidos)
        # TODO: Implementar se houver > 3 frames

        return np.clip(weight_map, 0.5, 2.0)

    def get_anti_false_positive_mask(
        self,
        patient_id: str,
        *,
        n_frames: int = 3,
        necrosis_threshold: float = 0.2,
    ) -> Optional[np.ndarray]:
        """
        Retorna máscara onde NÃO aceitar epitelização porque houve
        necrose/esfacelo significativo nas últimas N imagens.

        Args:
            patient_id: ID do paciente
            n_frames: Quantos frames recentes considerar
            necrosis_threshold: Fração mínima de necrose para bloquear

        Returns:
            Mask uint8 (255=bloquear epitelização aqui) ou None se sem histórico
        """
        history = self._load_history(patient_id)
        if len(history) < 1:
            return None

        recent = history[-n_frames:]
        ref_masks = self._load_frame_masks(recent[-1]["masks_path"])
        if ref_masks is None:
            return None

        ref_shape = ref_masks.get(
            "wound_mask", np.zeros((1, 1), dtype=np.uint8)
        ).shape[:2]

        # Acumula presença de necrose/esfacelo nas últimas N imagens
        necrotic_accumulator = np.zeros(ref_shape, dtype=np.float32)

        for record in recent:
            masks = self._load_frame_masks(record["masks_path"])
            if masks is None:
                continue

            for tissue in ["necrosis", "slough"]:
                t_mask = masks.get(tissue, np.zeros(ref_shape, dtype=np.uint8))
                if t_mask.shape[:2] != ref_shape:
                    t_mask = cv2.resize(t_mask, (ref_shape[1], ref_shape[0]),
                                        interpolation=cv2.INTER_NEAREST)
                necrotic_accumulator += (t_mask > 0).astype(np.float32) / len(recent)

        # Bloqueia onde a média temporal de necrose > threshold
        block_mask = (necrotic_accumulator > necrosis_threshold).astype(np.uint8) * 255

        # Limpeza morfológica
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        block_mask = cv2.morphologyEx(block_mask, cv2.MORPH_CLOSE, kernel)

        return block_mask
