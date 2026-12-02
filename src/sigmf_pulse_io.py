"""
SigMF ve Açık Kaynak I/Q Darbe Veri Yükleyici / Dışa Aktarıcı
=============================================================
IEEE / GNU Radio / SigMF (Signal Metadata Format) standardında (.sigmf-meta + .sigmf-data)
karmaşık tabanbant (cf32_le) radar ve ADS-B Mode-S darbelerini okur ve yazar.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Tuple, Dict, Any, List
import numpy as np


def export_pulses_to_sigmf(
    output_stem: Path,
    pulses_iq: np.ndarray,
    labels: np.ndarray,
    emitter_names: List[str],
    fs_hz: float,
    center_freq_hz: float = 9.4e9,
    description: str = "Synthetic X-Band Radar Intra-Pulse SEI / UMOP Dataset",
) -> Tuple[Path, Path]:
    """
    Darbe dizisini [N_pulses, N_samples] tek bir ardışık cf32_le (.sigmf-data) akışı
    ve darbe etiketlerini içeren .sigmf-meta JSON dosyası olarak kaydeder.
    """
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    data_path = output_stem.with_suffix(".sigmf-data")
    meta_path = output_stem.with_suffix(".sigmf-meta")

    n_pulses, n_samples = pulses_iq.shape
    flat_iq = pulses_iq.astype(np.complex64).reshape(-1)
    flat_iq.tofile(data_path)

    annotations = []
    for idx in range(n_pulses):
        label_id = int(labels[idx])
        annotations.append(
            {
                "core:sample_start": idx * n_samples,
                "core:sample_count": n_samples,
                "core:label": emitter_names[label_id],
                "sei:emitter_index": label_id,
            }
        )

    meta: Dict[str, Any] = {
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": float(fs_hz),
            "core:version": "1.0.0",
            "core:description": description,
            "core:license": "MIT",
        },
        "captures": [
            {
                "core:sample_start": 0,
                "core:frequency": float(center_freq_hz),
            }
        ],
        "annotations": annotations,
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return data_path, meta_path


def load_pulses_from_sigmf(input_stem: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    SigMF (.sigmf-meta + .sigmf-data) veri setinden darbe pencerelerini ve emiter
    etiketlerini geri okur. Gerçek SDR / ADS-B / Açık Kaynak SigMF kayıtlarıyla uyumludur.
    """
    input_stem = Path(input_stem)
    data_path = input_stem.with_suffix(".sigmf-data")
    meta_path = input_stem.with_suffix(".sigmf-meta")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    raw_iq = np.fromfile(data_path, dtype=np.complex64)
    annotations = meta.get("annotations", [])
    if not annotations:
        raise ValueError(f"{meta_path} içinde darbe anotasyonu bulunamadı.")

    label_to_id: Dict[str, int] = {}
    pulses = []
    labels = []

    for ann in annotations:
        start = int(ann["core:sample_start"])
        count = int(ann["core:sample_count"])
        lbl_str = str(ann.get("core:label", "unknown"))
        if "sei:emitter_index" in ann:
            lbl_id = int(ann["sei:emitter_index"])
        else:
            if lbl_str not in label_to_id:
                label_to_id[lbl_str] = len(label_to_id)
            lbl_id = label_to_id[lbl_str]

        pulses.append(raw_iq[start : start + count])
        labels.append(lbl_id)

    min_len = min(len(p) for p in pulses)
    pulses_arr = np.stack([p[:min_len] for p in pulses], axis=0)
    return pulses_arr, np.array(labels, dtype=np.int64), meta
