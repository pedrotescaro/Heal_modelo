from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from neural.data import (
    HEAL_TISSUE_BGR,
    WOUND_TISSUE_RGB,
    SegmentationPairDataset,
    TISSUE_CLASSES,
    color_mask_to_classes,
    find_matching_mask,
    list_images,
)
from neural.inference.runtime import TorchNeuralAssist


def dice_iou(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    ps = pred.sum()
    gs = gt.sum()
    union = np.logical_or(pred, gt).sum()
    return {
        "dice": float((2 * inter + 1.0) / (ps + gs + 1.0)),
        "iou": float((inter + 1.0) / (union + 1.0)),
    }


def area_stats(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    pred_area = int(np.count_nonzero(pred))
    gt_area = int(np.count_nonzero(gt))
    diff = pred_area - gt_area
    return {
        "gt_area_px": gt_area,
        "pred_area_px": pred_area,
        "area_diff_px": int(diff),
        "area_diff_pct": float(diff / max(gt_area, 1) * 100.0),
    }


def mask_components(mask: np.ndarray) -> Dict[str, Any]:
    binary = np.where(mask, 255, 0).astype(np.uint8)
    num, _labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = [int(stats[idx, cv2.CC_STAT_AREA]) for idx in range(1, num)]
    areas.sort(reverse=True)
    return {
        "component_count": int(max(0, num - 1)),
        "areas_px": areas,
        "largest_component_px": int(areas[0]) if areas else 0,
    }


def mask_centroid(mask: np.ndarray) -> Tuple[float | None, float | None]:
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None, None
    return float(xs.mean()), float(ys.mean())


def hole_area(mask: np.ndarray) -> int:
    binary = np.where(mask, 255, 0).astype(np.uint8)
    if not np.any(binary > 0):
        return 0
    h, w = binary.shape[:2]
    flood = binary.copy()
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    return int(np.count_nonzero(holes > 0))


def classify_roi_failure(gt: np.ndarray, pred: np.ndarray, row: Dict[str, Any]) -> Dict[str, Any]:
    gt_area = int(row.get("gt_area_px", np.count_nonzero(gt)) or 0)
    pred_area = int(row.get("pred_area_px", np.count_nonzero(pred)) or 0)
    image_diag = float(np.hypot(*gt.shape[:2]))
    gt_cx, gt_cy = mask_centroid(gt)
    pred_cx, pred_cy = mask_centroid(pred)
    centroid_distance = None
    centroid_distance_norm = None
    if gt_cx is not None and pred_cx is not None:
        centroid_distance = float(np.hypot(pred_cx - gt_cx, pred_cy - gt_cy))
        centroid_distance_norm = float(centroid_distance / max(image_diag, 1.0))

    intersection = np.logical_and(gt, pred)
    false_positive = np.logical_and(pred, ~gt)
    false_negative = np.logical_and(gt, ~pred)
    pred_components = mask_components(pred)
    gt_components = mask_components(gt)
    fp_components = mask_components(false_positive)
    pred_holes = hole_area(pred)
    gt_holes = hole_area(gt)
    fp_ratio = float(np.count_nonzero(false_positive) / max(pred_area, 1))
    fn_ratio = float(np.count_nonzero(false_negative) / max(gt_area, 1))
    area_ratio = float(pred_area / max(gt_area, 1)) if gt_area > 0 else (float("inf") if pred_area > 0 else 1.0)

    labels: List[str] = []
    if gt_area == 0:
        labels.append("GT vazio")
    if pred_area == 0:
        labels.append("predicao vazia")
    if gt_area > 0 and area_ratio >= 1.35:
        labels.append("predicao maior que GT")
    if gt_area > 0 and area_ratio <= 0.65:
        labels.append("predicao menor que GT")
    if centroid_distance_norm is not None and centroid_distance_norm >= 0.12 and np.any(intersection):
        labels.append("deslocamento espacial")
    if centroid_distance_norm is not None and centroid_distance_norm >= 0.18 and not np.any(intersection):
        labels.append("deslocamento espacial severo")
    if fp_ratio >= 0.35 and fp_components["component_count"] > 0:
        labels.append("ruido externo")
    if pred_holes > max(20, int(0.05 * max(pred_area, 1))):
        labels.append("buracos internos")
    if pred_components["component_count"] > max(2, gt_components["component_count"] + 1):
        labels.append("multiplos componentes")
    if fn_ratio >= 0.50 and pred_area > 0:
        labels.append("baixa cobertura do GT")
    if not labels:
        labels.append("falha mista/limite")

    return {
        "image": row.get("image", ""),
        "dice": float(row.get("dice", 0.0) or 0.0),
        "iou": float(row.get("iou", 0.0) or 0.0),
        "gt_area_px": gt_area,
        "pred_area_px": pred_area,
        "area_diff_pct": float(row.get("area_diff_pct", 0.0) or 0.0),
        "failure_labels": labels,
        "gt_empty": bool(gt_area == 0),
        "pred_empty": bool(pred_area == 0),
        "area_ratio_pred_gt": area_ratio if np.isfinite(area_ratio) else "inf",
        "centroid_distance_px": centroid_distance,
        "centroid_distance_norm": centroid_distance_norm,
        "false_positive_ratio_pred": fp_ratio,
        "false_negative_ratio_gt": fn_ratio,
        "pred_components": pred_components,
        "gt_components": gt_components,
        "false_positive_components": fp_components,
        "pred_hole_area_px": pred_holes,
        "gt_hole_area_px": gt_holes,
    }


def _fill_holes_bool(mask: np.ndarray) -> np.ndarray:
    binary = np.where(mask, 255, 0).astype(np.uint8)
    if not np.any(binary > 0):
        return mask.astype(bool)
    h, w = binary.shape[:2]
    flood = binary.copy()
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    return cv2.bitwise_or(binary, holes).astype(bool)


def _keep_components_bool(mask: np.ndarray, min_area_px: int, max_components: int = 4) -> np.ndarray:
    binary = np.where(mask, 255, 0).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    components = []
    for idx in range(1, num):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area >= min_area_px:
            components.append((idx, area))
    components.sort(key=lambda item: item[1], reverse=True)
    if not components and num > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        components = [(largest, int(stats[largest, cv2.CC_STAT_AREA]))]
    out = np.zeros_like(binary)
    for idx, _area in components[:max_components]:
        out[labels == idx] = 255
    return out.astype(bool)


def apply_roi_postprocess_config(prob: np.ndarray, config: Dict[str, Any]) -> np.ndarray:
    mask = np.asarray(prob, dtype=np.float32) >= float(config["threshold"])
    if int(config.get("close_kernel", 0)) > 0:
        k = int(config["close_kernel"])
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, kernel, iterations=1) > 0
    if bool(config.get("fill_holes", False)):
        mask = _fill_holes_bool(mask)
    if int(config.get("min_component_area_px", 0)) > 0:
        mask = _keep_components_bool(mask, int(config["min_component_area_px"]), int(config.get("max_components", 4)))
    if bool(config.get("smooth", False)) and np.any(mask):
        smooth = cv2.GaussianBlur(mask.astype(np.uint8) * 255, (5, 5), 0)
        mask = smooth >= 127
    return mask.astype(bool)


def read_roi_gt(mask_path: Path, shape: tuple[int, int], *, threshold: int = 0) -> np.ndarray:
    gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise ValueError(f"Cannot read ROI mask: {mask_path}")
    gt = cv2.resize(gt, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return gt > int(threshold)


def confusion_matrix(pred: np.ndarray, gt: np.ndarray, num_classes: int) -> np.ndarray:
    valid = gt != 255
    pred = pred[valid].astype(np.int64)
    gt = gt[valid].astype(np.int64)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for g, p in zip(gt.flat, pred.flat):
        if 0 <= g < num_classes and 0 <= p < num_classes:
            cm[g, p] += 1
    return cm


def expected_calibration_error(probs: np.ndarray, pred: np.ndarray, gt: np.ndarray, bins: int = 10) -> float:
    valid = gt != 255
    conf = probs.max(axis=-1)[valid]
    ok = (pred[valid] == gt[valid]).astype(np.float32)
    ece = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        hi = lo + 1.0 / bins
        m = (conf >= lo) & (conf < hi if hi < 1 else conf <= hi)
        if np.any(m):
            ece += float(m.mean()) * abs(float(ok[m].mean()) - float(conf[m].mean()))
    return float(ece)


def tissue_area_percentages(mask: np.ndarray) -> Dict[str, float]:
    valid_roi = (mask != 0) & (mask != 255)
    total = int(np.count_nonzero(valid_roi))
    out: Dict[str, float] = {}
    for cls, name in enumerate(TISSUE_CLASSES):
        if cls == 0:
            continue
        out[name] = float(np.count_nonzero(mask == cls) / max(total, 1) * 100.0)
    return out


def load_tissue_gt(mask_path: Path, source: str, shape: tuple[int, int]) -> np.ndarray:
    raw = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
    if raw is None:
        raise ValueError(f"Cannot read mask: {mask_path}")
    raw = cv2.resize(raw, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    if source == "heal_pseudo":
        return color_mask_to_classes(raw, HEAL_TISSUE_BGR, ignore_default=255)
    if source == "wound_tissue":
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        return color_mask_to_classes(rgb, WOUND_TISSUE_RGB, ignore_default=255)
    return cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.uint8)


def load_classic_prediction(path: Path, shape: tuple[int, int], *, task: str) -> np.ndarray | None:
    if not path.exists():
        return None
    if task == "roi":
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return None
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        return (mask > 0).astype(np.uint8)
    raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if raw is None:
        return None
    raw = cv2.resize(raw, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return color_mask_to_classes(raw, HEAL_TISSUE_BGR, ignore_default=255)


def mean_metric(rows: List[Dict], key: str) -> float:
    vals = [float(row[key]) for row in rows if key in row and row[key] is not None]
    return float(np.mean(vals)) if vals else 0.0


def _fit_cell(image: np.ndarray, size: int) -> np.ndarray:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h, w = image.shape[:2]
    scale = min(size / max(w, 1), size / max(h, 1))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    cell = np.full((size, size, 3), 36, dtype=np.uint8)
    y = (size - nh) // 2
    x = (size - nw) // 2
    cell[y:y + nh, x:x + nw] = resized
    return cell


def _label(cell: np.ndarray, text: str) -> np.ndarray:
    out = cell.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (24, 24, 24), -1)
    cv2.putText(out, text[:32], (7, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    return out


def _title_bar(width: int, lines: List[str]) -> np.ndarray:
    height = 28 * max(1, len(lines))
    bar = np.full((height, width, 3), 24, dtype=np.uint8)
    for idx, line in enumerate(lines):
        cv2.putText(bar, line[:150], (8, 20 + idx * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 235, 235), 1, cv2.LINE_AA)
    return bar


def _mask_bgr(mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    out = np.zeros((*mask.shape[:2], 3), dtype=np.uint8)
    out[mask > 0] = color
    return out


def _overlay_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    overlay = image.copy()
    color_img = np.zeros_like(image)
    color_img[mask > 0] = color
    blended = cv2.addWeighted(overlay, 0.68, color_img, 0.32, 0)
    overlay[mask > 0] = blended[mask > 0]
    contours, _ = cv2.findContours(np.where(mask > 0, 255, 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, color, 1, cv2.LINE_AA)
    return overlay


def _diff_bgr(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    out = np.zeros((*gt.shape[:2], 3), dtype=np.uint8)
    out[np.logical_and(gt, pred)] = (90, 220, 90)
    out[np.logical_and(gt, ~pred)] = (40, 40, 230)
    out[np.logical_and(~gt, pred)] = (230, 170, 50)
    return out


def save_roi_debug_panel(
    path: Path,
    *,
    image: np.ndarray,
    gt: np.ndarray,
    raw_pred: np.ndarray,
    post_pred: np.ndarray,
    row: Dict,
    cell_size: int = 210,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    overlay = image.copy()
    overlay = _overlay_mask(overlay, gt, (0, 180, 255))
    overlay = _overlay_mask(overlay, post_pred, (80, 255, 80))
    diff = _diff_bgr(gt, post_pred)
    tiles = [
        _label(_fit_cell(image, cell_size), "original"),
        _label(_fit_cell(_mask_bgr(gt, (0, 180, 255)), cell_size), "gt mask"),
        _label(_fit_cell(_mask_bgr(raw_pred, (255, 180, 70)), cell_size), f"raw pred d={row.get('raw_dice', 0):.3f}"),
        _label(_fit_cell(_mask_bgr(post_pred, (80, 255, 80)), cell_size), f"post pred d={row.get('dice', 0):.3f}"),
        _label(_fit_cell(diff, cell_size), "diff green/red/orange"),
        _label(_fit_cell(overlay, cell_size), f"overlay iou={row.get('iou', 0):.3f}"),
    ]
    panel = np.concatenate(tiles, axis=1)
    title = _title_bar(
        panel.shape[1],
        [
            (
                f"{row.get('image', '')} | Dice={float(row.get('dice', 0.0)):.4f} "
                f"IoU={float(row.get('iou', 0.0)):.4f} "
                f"GT={int(row.get('gt_area_px', 0) or 0)} "
                f"Pred={int(row.get('pred_area_px', 0) or 0)} "
                f"AreaErr={float(row.get('area_diff_pct', 0.0) or 0.0):.1f}%"
            ),
            "diff: green=TP, red=FN, orange=FP",
        ],
    )
    panel = np.concatenate([title, panel], axis=0)
    cv2.imwrite(str(path), panel)


def write_roi_csv(path: Path, rows: List[Dict]) -> None:
    fields = [
        "image",
        "dice",
        "iou",
        "raw_dice",
        "raw_iou",
        "gt_area_px",
        "raw_pred_area_px",
        "pred_area_px",
        "area_diff_px",
        "area_diff_pct",
        "gt_empty",
        "pred_empty",
        "confidence",
        "raw_confidence",
        "best_raw_threshold",
        "best_raw_threshold_dice",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _write_dict_csv(path: Path, rows: List[Dict[str, Any]], fields: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            safe_row = {}
            for field in fields:
                value = row.get(field, "")
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, ensure_ascii=True)
                safe_row[field] = value
            writer.writerow(safe_row)


def save_roi_error_analysis(
    roots: List[Path],
    rows: List[Dict[str, Any]],
    records_by_name: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    analysis_rows: List[Dict[str, Any]] = []
    label_counts: Dict[str, int] = {}
    for row in rows:
        record = records_by_name.get(str(row.get("image", "")))
        if record is None:
            continue
        entry = classify_roi_failure(record["gt"], record["post_pred"], row)
        for label in entry["failure_labels"]:
            label_counts[label] = label_counts.get(label, 0) + 1
        analysis_rows.append(entry)

    payload = {
        "selection": "20 worst ROI cases by Dice, prioritizing non-empty ground-truth masks",
        "n_cases": len(analysis_rows),
        "label_counts": dict(sorted(label_counts.items(), key=lambda item: (-item[1], item[0]))),
        "cases": analysis_rows,
    }
    csv_fields = [
        "image",
        "dice",
        "iou",
        "gt_area_px",
        "pred_area_px",
        "area_diff_pct",
        "failure_labels",
        "gt_empty",
        "pred_empty",
        "area_ratio_pred_gt",
        "centroid_distance_px",
        "centroid_distance_norm",
        "false_positive_ratio_pred",
        "false_negative_ratio_gt",
        "pred_components",
        "gt_components",
        "false_positive_components",
        "pred_hole_area_px",
        "gt_hole_area_px",
    ]
    written = {}
    for root in roots:
        root.mkdir(parents=True, exist_ok=True)
        json_path = root / "error_analysis_roi.json"
        csv_path = root / "error_analysis_roi.csv"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        _write_dict_csv(csv_path, analysis_rows, csv_fields)
        written[str(root)] = {"json": str(json_path), "csv": str(csv_path)}
    return {"paths": written, **payload}


def roi_postprocess_sweep(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]
    variants = [
        {
            "variant": "threshold_only",
            "close_kernel": 0,
            "fill_holes": False,
            "min_component_area_ratio": 0.0,
            "smooth": False,
        },
        {
            "variant": "fill_close",
            "close_kernel": 5,
            "fill_holes": True,
            "min_component_area_ratio": 0.0,
            "smooth": False,
        },
        {
            "variant": "components_fill_close",
            "close_kernel": 5,
            "fill_holes": True,
            "min_component_area_ratio": 0.0015,
            "smooth": False,
        },
        {
            "variant": "components_fill_close_smooth",
            "close_kernel": 7,
            "fill_holes": True,
            "min_component_area_ratio": 0.0015,
            "smooth": True,
        },
        {
            "variant": "components_only",
            "close_kernel": 0,
            "fill_holes": False,
            "min_component_area_ratio": 0.0015,
            "smooth": False,
        },
    ]
    sweep_rows: List[Dict[str, Any]] = []
    for threshold in thresholds:
        for variant in variants:
            metric_rows = []
            for record in records:
                gt = record["gt"]
                h, w = gt.shape[:2]
                min_area = 0
                if float(variant["min_component_area_ratio"]) > 0:
                    min_area = max(20, int(round(float(variant["min_component_area_ratio"]) * h * w)))
                config = {
                    "threshold": threshold,
                    "close_kernel": variant["close_kernel"],
                    "fill_holes": variant["fill_holes"],
                    "min_component_area_px": min_area,
                    "max_components": 4,
                    "smooth": variant["smooth"],
                }
                pred = apply_roi_postprocess_config(record["prob"], config)
                metrics = dice_iou(pred, gt)
                stats = area_stats(pred, gt)
                metric_rows.append({
                    **metrics,
                    **stats,
                    "gt_empty": bool(stats["gt_area_px"] == 0),
                    "pred_empty": bool(stats["pred_area_px"] == 0),
                })
            non_empty = [row for row in metric_rows if not row["gt_empty"]]
            abs_area_errors = [abs(float(row["area_diff_pct"])) for row in non_empty]
            sweep_rows.append({
                "variant": variant["variant"],
                "threshold": threshold,
                "close_kernel": variant["close_kernel"],
                "fill_holes": bool(variant["fill_holes"]),
                "min_component_area_ratio": float(variant["min_component_area_ratio"]),
                "smooth": bool(variant["smooth"]),
                "mean_dice": mean_metric(metric_rows, "dice"),
                "mean_iou": mean_metric(metric_rows, "iou"),
                "mean_non_empty_dice": mean_metric(non_empty, "dice"),
                "mean_non_empty_iou": mean_metric(non_empty, "iou"),
                "mean_non_empty_area_diff_pct": mean_metric(non_empty, "area_diff_pct"),
                "mean_abs_non_empty_area_diff_pct": float(np.mean(abs_area_errors)) if abs_area_errors else 0.0,
                "n_gt_empty": int(sum(1 for row in metric_rows if row["gt_empty"])),
                "n_pred_empty": int(sum(1 for row in metric_rows if row["pred_empty"])),
                "n_images": len(metric_rows),
            })
    return sorted(sweep_rows, key=lambda row: float(row["mean_non_empty_dice"]), reverse=True)


def save_roi_postprocess_sweep(roots: List[Path], records: List[Dict[str, Any]]) -> Dict[str, Any]:
    sweep_rows = roi_postprocess_sweep(records)
    fields = [
        "variant",
        "threshold",
        "close_kernel",
        "fill_holes",
        "min_component_area_ratio",
        "smooth",
        "mean_dice",
        "mean_iou",
        "mean_non_empty_dice",
        "mean_non_empty_iou",
        "mean_non_empty_area_diff_pct",
        "mean_abs_non_empty_area_diff_pct",
        "n_gt_empty",
        "n_pred_empty",
        "n_images",
    ]
    payload = {
        "selection_metric": "mean_non_empty_dice",
        "n_configs": len(sweep_rows),
        "best_config": sweep_rows[0] if sweep_rows else None,
        "configs": sweep_rows,
    }
    written = {}
    for root in roots:
        root.mkdir(parents=True, exist_ok=True)
        json_path = root / "postprocess_sweep_roi.json"
        csv_path = root / "postprocess_sweep_roi.csv"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        _write_dict_csv(csv_path, sweep_rows, fields)
        written[str(root)] = {"json": str(json_path), "csv": str(csv_path)}
    return {"paths": written, **payload}


def validate_roi_dataset(
    image_dir: str | Path,
    mask_dir: str | Path,
    *,
    image_size: int,
    mask_threshold: int,
) -> Dict[str, Any]:
    image_root = Path(image_dir)
    mask_root = Path(mask_dir)
    images = list_images(image_root)
    masks = list_images(mask_root)
    paired = []
    missing_masks = []
    for image_path in images:
        mask_path = find_matching_mask(image_path, mask_root)
        if mask_path is None:
            missing_masks.append(str(image_path))
        else:
            paired.append((image_path, mask_path))

    issues: List[Dict[str, Any]] = []
    area_ratios: List[float] = []
    resize_area_deltas: List[float] = []
    empty_masks = 0
    small_masks = 0
    non_binary_masks = 0
    dimension_mismatch = 0
    unreadable_images = 0
    unreadable_masks = 0
    for image_path, mask_path in paired:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            unreadable_images += 1
            issues.append({"image": str(image_path), "issue": "unreadable_image"})
            continue
        if mask is None:
            unreadable_masks += 1
            issues.append({"mask": str(mask_path), "issue": "unreadable_mask"})
            continue
        raw_unique = np.unique(mask)
        if not set(int(v) for v in raw_unique).issubset({0, 1, 255}):
            non_binary_masks += 1
            issues.append({
                "image": str(image_path),
                "mask": str(mask_path),
                "issue": "raw_mask_has_non_binary_values",
                "unique_count": int(len(raw_unique)),
                "unique_min": int(raw_unique.min()),
                "unique_max": int(raw_unique.max()),
            })
        if image.shape[:2] != mask.shape[:2]:
            dimension_mismatch += 1
            issues.append({
                "image": str(image_path),
                "mask": str(mask_path),
                "issue": "image_mask_dimension_mismatch",
                "image_shape": list(image.shape[:2]),
                "mask_shape": list(mask.shape[:2]),
            })
        binary = mask > int(mask_threshold)
        area = int(np.count_nonzero(binary))
        area_ratio = float(area / max(mask.shape[0] * mask.shape[1], 1))
        area_ratios.append(area_ratio)
        resized = cv2.resize(mask, (image_size, image_size), interpolation=cv2.INTER_NEAREST) > int(mask_threshold)
        resized_ratio = float(np.count_nonzero(resized) / max(image_size * image_size, 1))
        resize_area_deltas.append(float((resized_ratio - area_ratio) * 100.0))
        if area == 0:
            empty_masks += 1
            issues.append({"image": str(image_path), "mask": str(mask_path), "issue": "empty_mask"})
        elif area_ratio < 0.001:
            small_masks += 1
            issues.append({
                "image": str(image_path),
                "mask": str(mask_path),
                "issue": "very_small_mask",
                "area_px": area,
                "area_ratio": area_ratio,
            })

    ratios = np.asarray(area_ratios, dtype=np.float32)
    deltas = np.asarray(resize_area_deltas, dtype=np.float32)
    distribution = {
        "min": float(np.min(ratios)) if ratios.size else 0.0,
        "p05": float(np.percentile(ratios, 5)) if ratios.size else 0.0,
        "p25": float(np.percentile(ratios, 25)) if ratios.size else 0.0,
        "median": float(np.percentile(ratios, 50)) if ratios.size else 0.0,
        "p75": float(np.percentile(ratios, 75)) if ratios.size else 0.0,
        "p95": float(np.percentile(ratios, 95)) if ratios.size else 0.0,
        "max": float(np.max(ratios)) if ratios.size else 0.0,
    }
    return {
        "image_dir": str(image_root),
        "mask_dir": str(mask_root),
        "image_size_checked": int(image_size),
        "mask_threshold": int(mask_threshold),
        "n_images": len(images),
        "n_masks": len(masks),
        "n_pairs": len(paired),
        "n_missing_masks": len(missing_masks),
        "n_unreadable_images": unreadable_images,
        "n_unreadable_masks": unreadable_masks,
        "n_non_binary_masks_raw": non_binary_masks,
        "n_empty_masks": empty_masks,
        "n_very_small_masks": small_masks,
        "n_dimension_mismatches": dimension_mismatch,
        "area_ratio_distribution": distribution,
        "resize_nearest_area_delta_pct": {
            "mean": float(np.mean(deltas)) if deltas.size else 0.0,
            "max_abs": float(np.max(np.abs(deltas))) if deltas.size else 0.0,
        },
        "notes": [
            "Masks are binarized with mask > roi_mask_threshold for training/evaluation.",
            "Resize validation uses nearest-neighbor, matching the segmentation loader.",
            "Alignment cannot be clinically verified automatically; dimension mismatch and resize area drift are mechanical checks.",
        ],
        "missing_masks_sample": missing_masks[:50],
        "issues_sample": issues[:200],
    }


def save_dataset_validation_report(roots: List[Path], report: Dict[str, Any]) -> Dict[str, str]:
    paths = {}
    for root in roots:
        root.mkdir(parents=True, exist_ok=True)
        path = root / "dataset_validation_roi.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        paths[str(root)] = str(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HEAL+ experimental neural checkpoints.")
    parser.add_argument("--task", choices=["roi", "tissue"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--masks", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mask-format", default="generic", choices=["generic", "heal_pseudo", "wound_tissue"])
    parser.add_argument("--classic-output", default="", help="Optional HEAL+ classic output folder for classic vs neural comparison.")
    parser.add_argument("--roi-mask-threshold", type=int, default=0, help="Threshold for binary ROI ground-truth masks.")
    parser.add_argument("--debug-top-k", type=int, default=12, help="Number of best/worst ROI panels to save.")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    source = args.mask_format if args.task == "tissue" else "generic"
    ds = SegmentationPairDataset(args.images, args.masks, task=args.task, source=source, image_size=256, augment=False)
    assist = TorchNeuralAssist(
        roi_model_path=args.checkpoint if args.task == "roi" else None,
        tissue_model_path=args.checkpoint if args.task == "tissue" else None,
    )
    rows: List[Dict] = []
    cm_total = np.zeros((len(TISSUE_CLASSES), len(TISSUE_CLASSES)), dtype=np.int64)
    roi_debug_records: List[Dict] = []
    threshold_candidates = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    threshold_totals = {thr: [] for thr in threshold_candidates}
    inverted_dice_values: List[float] = []
    for item in ds.items:
        image_path, mask_path = item
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        if args.task == "roi":
            gt = read_roi_gt(mask_path, image.shape[:2], threshold=args.roi_mask_threshold)
            result = assist.predict_roi(image)
            pred = result["mask"] > 0
            raw_pred = np.asarray(result.get("raw_mask", result["mask"])) > 0
            raw_metrics = dice_iou(raw_pred, gt)
            post_metrics = dice_iou(pred, gt)
            stats = area_stats(pred, gt)
            best_thr = 0.0
            best_thr_dice = -1.0
            prob = np.asarray(result.get("probability"), dtype=np.float32)
            if prob.shape[:2] != gt.shape:
                prob = cv2.resize(prob, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
            for thr in threshold_candidates:
                thr_metrics = dice_iou(prob >= thr, gt)
                threshold_totals[thr].append(thr_metrics["dice"])
                if thr_metrics["dice"] > best_thr_dice:
                    best_thr = thr
                    best_thr_dice = thr_metrics["dice"]
            inverted_dice_values.append(dice_iou(pred, ~gt)["dice"])
            row = {
                "image": image_path.name,
                **post_metrics,
                "raw_dice": raw_metrics["dice"],
                "raw_iou": raw_metrics["iou"],
                "confidence": result["confidence_mean"],
                "raw_confidence": result.get("raw_confidence_mean", 0.0),
                "gt_area_px": stats["gt_area_px"],
                "raw_pred_area_px": int(np.count_nonzero(raw_pred)),
                "pred_area_px": stats["pred_area_px"],
                "area_diff_px": stats["area_diff_px"],
                "area_diff_pct": stats["area_diff_pct"],
                "gt_empty": bool(stats["gt_area_px"] == 0),
                "pred_empty": bool(stats["pred_area_px"] == 0),
                "best_raw_threshold": best_thr,
                "best_raw_threshold_dice": best_thr_dice,
                "postprocess": result.get("postprocess", {}),
            }
            if args.classic_output:
                classic_path = Path(args.classic_output) / f"{image_path.stem}_roi_mask.png"
                classic = load_classic_prediction(classic_path, gt.shape, task="roi")
                if classic is not None:
                    row["classic_vs_gt"] = dice_iou(classic > 0, gt)
                    row["classic_vs_neural"] = dice_iou(classic > 0, pred)
            roi_debug_records.append({
                "image_path": image_path,
                "image": image,
                "gt": gt,
                "prob": prob,
                "raw_pred": raw_pred,
                "post_pred": pred,
                "row": row,
            })
        else:
            resized_image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
            gt = load_tissue_gt(mask_path, source, (256, 256))
            result = assist.predict_tissue(resized_image, None)
            pred = cv2.resize(result["argmax"], (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
            probs = result["probability"]
            per_class = {}
            gt_pct = tissue_area_percentages(gt)
            pred_pct = tissue_area_percentages(pred)
            for cls, name in enumerate(TISSUE_CLASSES):
                metrics = dice_iou(pred == cls, gt == cls)
                if cls != 0:
                    metrics["gt_area_pct"] = gt_pct.get(name, 0.0)
                    metrics["pred_area_pct"] = pred_pct.get(name, 0.0)
                    metrics["area_pct_error"] = float(pred_pct.get(name, 0.0) - gt_pct.get(name, 0.0))
                per_class[name] = metrics
            cm = confusion_matrix(pred, gt, len(TISSUE_CLASSES))
            cm_total += cm
            row = {
                "image": image_path.name,
                "per_class": per_class,
                "ece": expected_calibration_error(probs, pred, gt),
                "confidence": result["confidence_mean"],
                "uncertainty": result["uncertainty_mean"],
            }
            if args.classic_output:
                classic_dir = Path(args.classic_output)
                classic_path = classic_dir / f"{image_path.stem}_classic_tissue_map.png"
                if not classic_path.exists():
                    classic_path = classic_dir / f"{image_path.stem}_tissue_map.png"
                classic = load_classic_prediction(classic_path, gt.shape, task="tissue")
                if classic is not None:
                    classic_per_class = {}
                    classic_pct = tissue_area_percentages(classic)
                    for cls, name in enumerate(TISSUE_CLASSES):
                        metrics = dice_iou(classic == cls, gt == cls)
                        if cls != 0:
                            metrics["gt_area_pct"] = gt_pct.get(name, 0.0)
                            metrics["classic_area_pct"] = classic_pct.get(name, 0.0)
                            metrics["area_pct_error"] = float(classic_pct.get(name, 0.0) - gt_pct.get(name, 0.0))
                        classic_per_class[name] = metrics
                    row["classic_vs_gt"] = classic_per_class
                    row["classic_vs_neural_confusion_matrix"] = confusion_matrix(pred, classic, len(TISSUE_CLASSES)).tolist()
        rows.append(row)
    if args.task == "roi":
        rows.sort(key=lambda row: float(row.get("dice", 0.0)), reverse=True)
        write_roi_csv(out / "roi_metrics.csv", rows)
        non_empty_rows = [row for row in rows if not row.get("gt_empty", False)]
        ranking = {
            "best": rows[: int(args.debug_top_k)],
            "best_non_empty": non_empty_rows[: int(args.debug_top_k)],
            "worst": list(reversed(rows[-int(args.debug_top_k):])) if rows else [],
        }
        with open(out / "roi_ranking.json", "w", encoding="utf-8") as f:
            json.dump(ranking, f, indent=2)
        debug_root = out / "eval_roi_debug"
        shared_debug_root = Path("outputs") / "eval_roi_debug"
        debug_roots = [debug_root]
        if shared_debug_root.resolve() != debug_root.resolve():
            debug_roots.append(shared_debug_root)
        by_name = {record["row"]["image"]: record for record in roi_debug_records}
        for group_name, group_rows in ranking.items():
            for rank, row in enumerate(group_rows, start=1):
                record = by_name.get(row["image"])
                if record is None:
                    continue
                for root in debug_roots:
                    save_roi_debug_panel(
                        root / group_name / f"{rank:02d}_{Path(row['image']).stem}_dice_{float(row.get('dice', 0.0)):.3f}.png",
                        image=record["image"],
                        gt=record["gt"],
                        raw_pred=record["raw_pred"],
                        post_pred=record["post_pred"],
                        row=row,
                    )
        worst20_rows = sorted(non_empty_rows or rows, key=lambda row: float(row.get("dice", 0.0)))[:20]
        for rank, row in enumerate(worst20_rows, start=1):
            record = by_name.get(row["image"])
            if record is None:
                continue
            for root in debug_roots:
                save_roi_debug_panel(
                    root / "worst20" / f"{rank:02d}_{Path(row['image']).stem}_dice_{float(row.get('dice', 0.0)):.3f}.png",
                    image=record["image"],
                    gt=record["gt"],
                    raw_pred=record["raw_pred"],
                    post_pred=record["post_pred"],
                    row=row,
                )
        error_analysis = save_roi_error_analysis(debug_roots, worst20_rows, by_name)
        postprocess_sweep = save_roi_postprocess_sweep(debug_roots, roi_debug_records)
        dataset_validation = validate_roi_dataset(
            args.images,
            args.masks,
            image_size=256,
            mask_threshold=args.roi_mask_threshold,
        )
        dataset_validation_paths = save_dataset_validation_report(debug_roots, dataset_validation)
        threshold_rows = [
            {"threshold": thr, "mean_raw_dice": float(np.mean(vals)) if vals else 0.0}
            for thr, vals in threshold_totals.items()
        ]
        with open(out / "roi_threshold_sweep.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["threshold", "mean_raw_dice"])
            writer.writeheader()
            writer.writerows(threshold_rows)
    summary = {
        "task": args.task,
        "n_images": len(rows),
        "mean_dice": mean_metric(rows, "dice") if args.task == "roi" else None,
        "mean_iou": mean_metric(rows, "iou") if args.task == "roi" else None,
        "classic_output_compared": bool(args.classic_output),
        "images": rows,
    }
    if args.task == "roi":
        non_empty_rows = [row for row in rows if not row.get("gt_empty", False)]
        best_threshold = max(
            threshold_candidates,
            key=lambda thr: float(np.mean(threshold_totals[thr])) if threshold_totals[thr] else -1.0,
        )
        summary["roi_debug"] = {
            "metrics_csv": str(out / "roi_metrics.csv"),
            "ranking_json": str(out / "roi_ranking.json"),
            "visual_dir": str(out / "eval_roi_debug"),
            "shared_visual_dir": str(Path("outputs") / "eval_roi_debug"),
            "threshold_sweep_csv": str(out / "roi_threshold_sweep.csv"),
            "error_analysis_json": str(debug_root / "error_analysis_roi.json"),
            "error_analysis_csv": str(debug_root / "error_analysis_roi.csv"),
            "shared_error_analysis_json": str(Path("outputs") / "eval_roi_debug" / "error_analysis_roi.json"),
            "shared_error_analysis_csv": str(Path("outputs") / "eval_roi_debug" / "error_analysis_roi.csv"),
            "postprocess_sweep_json": str(debug_root / "postprocess_sweep_roi.json"),
            "postprocess_sweep_csv": str(debug_root / "postprocess_sweep_roi.csv"),
            "shared_postprocess_sweep_json": str(Path("outputs") / "eval_roi_debug" / "postprocess_sweep_roi.json"),
            "shared_postprocess_sweep_csv": str(Path("outputs") / "eval_roi_debug" / "postprocess_sweep_roi.csv"),
            "dataset_validation_json": str(debug_root / "dataset_validation_roi.json"),
            "shared_dataset_validation_json": str(Path("outputs") / "eval_roi_debug" / "dataset_validation_roi.json"),
            "worst20_visual_dir": str(debug_root / "worst20"),
            "shared_worst20_visual_dir": str(Path("outputs") / "eval_roi_debug" / "worst20"),
            "worst20_error_label_counts": error_analysis["label_counts"],
            "best_postprocess_config": postprocess_sweep["best_config"],
            "dataset_validation_counts": {
                "n_images": dataset_validation["n_images"],
                "n_masks": dataset_validation["n_masks"],
                "n_pairs": dataset_validation["n_pairs"],
                "n_missing_masks": dataset_validation["n_missing_masks"],
                "n_non_binary_masks_raw": dataset_validation["n_non_binary_masks_raw"],
                "n_empty_masks": dataset_validation["n_empty_masks"],
                "n_very_small_masks": dataset_validation["n_very_small_masks"],
                "n_dimension_mismatches": dataset_validation["n_dimension_mismatches"],
            },
            "best_mean_raw_threshold": best_threshold,
            "best_mean_raw_threshold_dice": float(np.mean(threshold_totals[best_threshold])) if threshold_totals[best_threshold] else 0.0,
            "mean_inverted_gt_dice": float(np.mean(inverted_dice_values)) if inverted_dice_values else 0.0,
            "n_empty_gt_masks": int(sum(1 for row in rows if row.get("gt_empty", False))),
            "n_non_empty_gt_masks": int(len(non_empty_rows)),
            "mean_non_empty_dice": mean_metric(non_empty_rows, "dice"),
            "mean_non_empty_iou": mean_metric(non_empty_rows, "iou"),
            "mean_non_empty_area_diff_pct": mean_metric(non_empty_rows, "area_diff_pct"),
            "notes": [
                "gt_area_px is read from masks after nearest-neighbor resize",
                "raw_* metrics use the checkpoint probability threshold before morphology",
                "dice/iou use the post-processed ROI returned by runtime",
                "mean_non_empty_* excludes empty ground-truth masks, which otherwise can score Dice=1 when both masks are empty",
            ],
        }
    if args.task == "tissue":
        summary["classes"] = TISSUE_CLASSES
        summary["confusion_matrix"] = cm_total.tolist()
    with open(out / f"neural_eval_{args.task}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "images"}, indent=2))


if __name__ == "__main__":
    main()
