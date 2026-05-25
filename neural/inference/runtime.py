from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from neural import CLINICAL_WARNING
from neural.data import TISSUE_CLASSES, WOUND_TYPE_CLASSES
from neural.models import build_model


TISSUE_COLORS_BGR = {
    0: (0, 0, 0),
    1: (128, 128, 128),
    2: (60, 60, 220),
    3: (80, 220, 220),
    4: (30, 30, 60),
    5: (200, 180, 255),
}


def _load_checkpoint(path: str | Path, device: torch.device) -> Dict[str, Any]:
    ckpt = torch.load(str(path), map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt
    return {"state_dict": ckpt, "config": {}}


def _bgr_to_tensor(image_bgr: np.ndarray, image_size: int, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
    return tensor


def tissue_argmax_to_bgr(argmax: np.ndarray) -> np.ndarray:
    out = np.zeros((*argmax.shape, 3), dtype=np.uint8)
    for cls, color in TISSUE_COLORS_BGR.items():
        out[argmax == cls] = color
    return out


def draw_neural_overlay(image_bgr: np.ndarray, argmax: np.ndarray, uncertainty: np.ndarray) -> np.ndarray:
    tissue_bgr = tissue_argmax_to_bgr(argmax)
    overlay = image_bgr.copy()
    wound_like = argmax > 0
    if np.any(wound_like):
        alpha = np.clip(0.42 - 0.22 * uncertainty, 0.15, 0.45).astype(np.float32)
        alpha3 = alpha[..., None]
        blended = (overlay.astype(np.float32) * (1.0 - alpha3) + tissue_bgr.astype(np.float32) * alpha3)
        overlay[wound_like] = blended[wound_like].astype(np.uint8)
        contours, _ = cv2.findContours((wound_like.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (80, 255, 80), 2, cv2.LINE_AA)
    return overlay


def _mask_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    points = cv2.findNonZero(np.where(mask > 0, 255, 0).astype(np.uint8))
    if points is None:
        return None
    x, y, w, h = cv2.boundingRect(points)
    return x, y, x + w, y + h


def _fill_binary_holes(mask: np.ndarray) -> np.ndarray:
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    h, w = binary.shape[:2]
    flood = binary.copy()
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    return cv2.bitwise_or(binary, holes)


def _keep_relevant_components(
    mask: np.ndarray,
    *,
    min_area_px: int,
    keep_secondary_ratio: float = 0.08,
    max_components: int = 4,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    components = []
    for label_idx in range(1, num):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        components.append((label_idx, area))
    components.sort(key=lambda item: item[1], reverse=True)
    if not components:
        return np.zeros_like(binary), {"kept_components": 0, "removed_components": 0, "areas_px": []}

    largest = components[0][1]
    area_floor = max(int(min_area_px), int(largest * keep_secondary_ratio))
    keep = [label for label, area in components if area >= area_floor][:max_components]
    if not keep:
        keep = [components[0][0]]
    filtered = np.zeros_like(binary)
    for label_idx in keep:
        filtered[labels == label_idx] = 255
    kept_areas = [area for label, area in components if label in keep]
    return filtered, {
        "kept_components": int(len(keep)),
        "removed_components": int(max(0, len(components) - len(keep))),
        "areas_px": kept_areas,
        "largest_component_px": int(largest),
        "min_area_px": int(area_floor),
    }


def _postprocess_roi_probability(
    probability: np.ndarray,
    *,
    threshold: float,
    image_shape: Tuple[int, int],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    h, w = image_shape
    prob = np.asarray(probability, dtype=np.float32)
    if prob.shape[:2] != (h, w):
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    raw = np.where(prob >= threshold, 255, 0).astype(np.uint8)
    min_area_px = max(40, int(0.0015 * h * w))
    mask = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    mask = _fill_binary_holes(mask)
    mask, component_meta = _keep_relevant_components(
        mask,
        min_area_px=min_area_px,
        keep_secondary_ratio=0.08,
        max_components=4,
    )
    if np.any(mask > 0):
        smooth = cv2.GaussianBlur(mask, (5, 5), 0)
        mask = np.where(smooth >= 127, 255, 0).astype(np.uint8)
        mask = _fill_binary_holes(mask)
        mask, component_meta_after = _keep_relevant_components(
            mask,
            min_area_px=min_area_px,
            keep_secondary_ratio=0.08,
            max_components=4,
        )
        component_meta["after_smoothing"] = component_meta_after
    return mask, {
        "threshold": float(threshold),
        "raw_area_px": int(np.count_nonzero(raw > 0)),
        "processed_area_px": int(np.count_nonzero(mask > 0)),
        "component_filter": component_meta,
    }


def _crop_image_to_mask(image_bgr: np.ndarray, mask: Optional[np.ndarray], margin_ratio: float = 0.15) -> np.ndarray:
    if mask is None or np.asarray(mask).size == 0:
        return image_bgr
    roi = np.asarray(mask)
    if roi.ndim == 3:
        roi = roi[:, :, 0]
    if roi.shape[:2] != image_bgr.shape[:2]:
        roi = cv2.resize(roi.astype(np.uint8), (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    bbox = _mask_bbox(roi)
    if bbox is None:
        return image_bgr
    x1, y1, x2, y2 = bbox
    h, w = image_bgr.shape[:2]
    mx = int((x2 - x1) * margin_ratio)
    my = int((y2 - y1) * margin_ratio)
    x1 = max(0, x1 - mx)
    y1 = max(0, y1 - my)
    x2 = min(w, x2 + mx)
    y2 = min(h, y2 + my)
    if x2 <= x1 or y2 <= y1:
        return image_bgr
    return image_bgr[y1:y2, x1:x2]


class TorchNeuralAssist:
    """Optional PyTorch assist layer.

    The class never makes the clinical final decision by itself. It returns
    geometry, probabilities, confidence and uncertainty so the explainable CV
    pipeline can decide whether and how to use them.
    """

    def __init__(
        self,
        *,
        roi_model_path: Optional[str] = None,
        tissue_model_path: Optional[str] = None,
        wound_type_model_path: Optional[str] = None,
        device: Optional[str] = None,
        threshold: float = 0.5,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.threshold = float(threshold)
        self.roi_model_path = str(roi_model_path or "")
        self.tissue_model_path = str(tissue_model_path or "")
        self.wound_type_model_path = str(wound_type_model_path or "")
        self.roi_model: Optional[torch.nn.Module] = None
        self.tissue_model: Optional[torch.nn.Module] = None
        self.wound_type_model: Optional[torch.nn.Module] = None
        self.roi_config: Dict[str, Any] = {}
        self.tissue_config: Dict[str, Any] = {}
        self.wound_type_config: Dict[str, Any] = {}
        if self.roi_model_path:
            self.roi_model, self.roi_config = self._load_model(self.roi_model_path, default_task="roi")
        if self.tissue_model_path:
            self.tissue_model, self.tissue_config = self._load_model(self.tissue_model_path, default_task="tissue")
        if self.wound_type_model_path:
            self.wound_type_model, self.wound_type_config = self._load_wound_type_model(self.wound_type_model_path)

    @property
    def available(self) -> bool:
        return self.roi_model is not None or self.tissue_model is not None or self.wound_type_model is not None

    def _load_model(self, path: str, *, default_task: str) -> Tuple[torch.nn.Module, Dict[str, Any]]:
        ckpt = _load_checkpoint(path, self.device)
        config = dict(ckpt.get("config") or {})
        task = config.get("task", default_task)
        if task == "tissue":
            out_channels = int(config.get("num_classes", config.get("out_channels", len(TISSUE_CLASSES))))
            model_name = str(config.get("model", "tissue_proposal"))
        else:
            out_channels = int(config.get("out_channels", 1))
            model_name = str(config.get("model", "unet"))
        base = int(config.get("base", 32))
        model = build_model(model_name, out_channels=out_channels, base=base)
        model.load_state_dict(ckpt["state_dict"], strict=False)
        model.to(self.device).eval()
        return model, config

    def _load_wound_type_model(self, path: str) -> Tuple[torch.nn.Module, Dict[str, Any]]:
        ckpt = _load_checkpoint(path, self.device)
        config = dict(ckpt.get("config") or {})
        classes = list(config.get("classes") or WOUND_TYPE_CLASSES)
        out_channels = int(config.get("num_classes", len(classes)))
        base = int(config.get("base", 32))
        model_name = str(config.get("model", "wound_type_cnn"))
        model = build_model(model_name, out_channels=out_channels, base=base)
        model.load_state_dict(ckpt["state_dict"], strict=False)
        model.to(self.device).eval()
        config.setdefault("classes", classes)
        config.setdefault("task", "wound_type_classification")
        return model, config

    def predict_roi(self, image_bgr: np.ndarray) -> Optional[Dict[str, Any]]:
        if self.roi_model is None:
            return None
        h, w = image_bgr.shape[:2]
        size = int(self.roi_config.get("image_size", 256))
        x = _bgr_to_tensor(image_bgr, size, self.device)
        with torch.no_grad():
            logits = self.roi_model(x)
            prob_small = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
        prob = cv2.resize(prob_small, (w, h), interpolation=cv2.INTER_LINEAR)
        raw_mask = (prob >= self.threshold).astype(np.uint8) * 255
        mask, postprocess = _postprocess_roi_probability(
            prob,
            threshold=self.threshold,
            image_shape=(h, w),
        )
        confidence = float(prob[mask > 0].mean()) if np.any(mask > 0) else 0.0
        raw_confidence = float(prob[raw_mask > 0].mean()) if np.any(raw_mask > 0) else 0.0
        return {
            "mask": mask,
            "raw_mask": raw_mask,
            "probability": prob.astype(np.float32),
            "confidence_mean": confidence,
            "raw_confidence_mean": raw_confidence,
            "model_path": self.roi_model_path,
            "threshold": self.threshold,
            "postprocess": postprocess,
        }

    def predict_tissue(self, image_bgr: np.ndarray, wound_mask: Optional[np.ndarray] = None) -> Optional[Dict[str, Any]]:
        if self.tissue_model is None:
            return None
        h, w = image_bgr.shape[:2]
        size = int(self.tissue_config.get("image_size", 256))
        x = _bgr_to_tensor(image_bgr, size, self.device)
        with torch.no_grad():
            logits = self.tissue_model(x)
            probs_small = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
        probs = np.stack(
            [cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR) for p in probs_small],
            axis=-1,
        ).astype(np.float32)
        argmax = np.argmax(probs, axis=-1).astype(np.uint8)
        max_prob = np.max(probs, axis=-1)
        uncertainty = (1.0 - max_prob).astype(np.float32)
        if wound_mask is not None:
            outside = wound_mask <= 0
            argmax[outside] = 0
            uncertainty[outside] = 0.0
        overlay = draw_neural_overlay(image_bgr, argmax, uncertainty)
        return {
            "probability": probs,
            "argmax": argmax,
            "uncertainty": uncertainty,
            "overlay": overlay,
            "confidence_mean": float(max_prob[wound_mask > 0].mean()) if wound_mask is not None and np.any(wound_mask > 0) else float(max_prob.mean()),
            "uncertainty_mean": float(uncertainty[wound_mask > 0].mean()) if wound_mask is not None and np.any(wound_mask > 0) else float(uncertainty.mean()),
            "model_path": self.tissue_model_path,
        }

    def predict_wound_type(self, image_bgr: np.ndarray, wound_mask: Optional[np.ndarray] = None) -> Optional[Dict[str, Any]]:
        if self.wound_type_model is None:
            return None
        crop = _crop_image_to_mask(image_bgr, wound_mask)
        size = int(self.wound_type_config.get("image_size", 224))
        x = _bgr_to_tensor(crop, size, self.device)
        with torch.no_grad():
            logits = self.wound_type_model(x)
            probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.float32)
        classes = list(self.wound_type_config.get("classes") or WOUND_TYPE_CLASSES)
        if len(classes) < len(probs):
            classes = classes + [f"class_{i}" for i in range(len(classes), len(probs))]
        idx = int(np.argmax(probs))
        class_name = str(classes[idx])
        top_idx = np.argsort(probs)[-3:][::-1]
        top_3 = [
            {"class_name": str(classes[i]), "confidence": float(probs[i])}
            for i in top_idx
            if i < len(classes)
        ]
        confidence = float(probs[idx])
        min_conf = float(self.wound_type_config.get("min_confidence", 0.55))
        return {
            "class_name": class_name,
            "tipo_provavel_ferida": class_name,
            "confidence": confidence,
            "wound_type_confidence": confidence,
            "top_3_classes": top_3,
            "status": "baixa_confiança" if confidence < min_conf else "assistivo",
            "min_confidence": min_conf,
            "probabilities": {str(classes[i]): float(probs[i]) for i in range(min(len(classes), len(probs)))},
            "model_path": self.wound_type_model_path,
            "label_scope": "probable wound type only; not tissue labels",
            "warning": "Classificacao assistiva/experimental; nao constitui diagnostico automatico.",
        }

    def clinical_json_stub(self, *, mode: str, used_for_final_decision: bool = False) -> Dict[str, Any]:
        return {
            "neural_enabled": bool(self.available),
            "neural_mode": mode,
            "neural_model_path": self.tissue_model_path or self.roi_model_path,
            "wound_type_model_path": self.wound_type_model_path,
            "neural_used_for_final_decision": bool(used_for_final_decision),
            "domain_adaptation_used": bool((self.tissue_config or {}).get("domain_adaptation_used", False)),
            "pseudo_label_source": (self.tissue_config or {}).get("pseudo_label_source", ""),
            "warning_neural_experimental": CLINICAL_WARNING,
            "neural_notes": (
                "Camada neural experimental. Em modos roi_only/proposal ela apoia geometria, "
                "probabilidade e incerteza; a decisao tecidual principal continua por regras CV explicaveis."
            ),
        }


def save_prediction_bundle(output_dir: str | Path, stem: str, result: Dict[str, Any], *, prefix: str = "neural") -> Dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}
    if "mask" in result:
        p = output / f"{stem}_unet_roi_mask.png"
        cv2.imwrite(str(p), result["mask"])
        paths["unet_roi_mask"] = str(p)
    if "probability" in result:
        prob = result["probability"]
        p = output / f"{stem}_{prefix}_probability.npy"
        np.save(str(p), prob)
        paths[f"{prefix}_probability"] = str(p)
        if prob.ndim == 2:
            vis = np.clip(prob * 255, 0, 255).astype(np.uint8)
            pv = output / f"{stem}_{prefix}_probability.png"
            cv2.imwrite(str(pv), vis)
            paths[f"{prefix}_probability_png"] = str(pv)
    if "argmax" in result:
        p_map = output / f"{stem}_neural_tissue_map.png"
        cv2.imwrite(str(p_map), tissue_argmax_to_bgr(result["argmax"]))
        paths["neural_tissue_map"] = str(p_map)
        p = output / f"{stem}_neural_tissue_argmax.png"
        cv2.imwrite(str(p), tissue_argmax_to_bgr(result["argmax"]))
        paths["neural_tissue_argmax"] = str(p)
    if "uncertainty" in result:
        p = output / f"{stem}_neural_uncertainty.png"
        cv2.imwrite(str(p), np.clip(result["uncertainty"] * 255, 0, 255).astype(np.uint8))
        paths["neural_uncertainty"] = str(p)
    if "overlay" in result:
        p = output / f"{stem}_neural_overlay.png"
        cv2.imwrite(str(p), result["overlay"])
        paths["neural_overlay"] = str(p)
    return paths
