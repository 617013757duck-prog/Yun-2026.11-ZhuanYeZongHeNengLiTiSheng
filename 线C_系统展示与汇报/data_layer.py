# -*- coding: utf-8 -*-
"""线C · 数据与推理适配层

前端只通过本模块访问模型与质量报告：
- 推理：线A A11 `inference_api`（predict_batch / predict_one / quality_report）
- 校验：线B B9 `data_quality_report.quality_report`
- 阈值：全部读取线A模型产物（告警 0.17 / 关注 0.08 / 严格 0.11），不在前端硬编码
"""
from __future__ import annotations

import importlib.util
import io
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "线A_模型训练"))

import inference_api as api  # noqa: E402

SAMPLE_PROCESSED = ROOT / "线B_数据处理与文档" / "演示交接" / "模型输入样例.csv"
SAMPLE_RAW = ROOT / "线B_数据处理与文档" / "fixtures" / "valid_raw.csv"
SAMPLE_LABELS = ROOT / "线B_数据处理与文档" / "演示交接" / "样例真实标签.csv"
PRESETS = BASE / "fixtures" / "single_presets.csv"
QUALITY_MODULE = ROOT / "线B_数据处理与文档" / "data_quality_report.py"

RISK_ORDER = ["高风险", "关注", "正常"]
RISK_BADGE = {"高风险": "b-high", "关注": "b-warn", "正常": "b-ok"}
RISK_COLOR = {"高风险": "#B91C1C", "关注": "#B45309", "正常": "#15803D"}


def bundle():
    return api.load()


def thresholds():
    b = bundle()
    return b.threshold, b.warn_threshold, b.strict_threshold


def read_bytes(payload: bytes) -> pd.DataFrame:
    return api.read_csv_bytes(payload)


def read_path(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def detect_mode(df: pd.DataFrame) -> str:
    """含全部 422 特征 → processed；否则走 raw（由质量报告给出 E01 明细）。"""
    if set(bundle().features).issubset({str(c) for c in df.columns}):
        return "processed"
    return "raw"


def quality_raw(df: pd.DataFrame) -> dict:
    spec = importlib.util.spec_from_file_location("b9_quality", QUALITY_MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.quality_report(df)


def quality_processed(df: pd.DataFrame) -> dict:
    rep = api.quality_report(df)
    return {
        "schema_version": "a11-basic",
        "mode": "processed",
        "rows": rep["rows"],
        "valid": True,
        "error_count": 0,
        "errors": [],
        "warnings": [],
        "missing_top": [{"column": m["column"], "count": 0,
                         "rate": float(m["missing_pct"]) / 100}
                        for m in rep["missing_top"]],
        "distribution": rep["distribution"],
        "extra_columns": [],
    }


def quality_report(df: pd.DataFrame, mode: str) -> dict:
    return quality_raw(df) if mode == "raw" else quality_processed(df)


def predict(df: pd.DataFrame, mode: str, threshold: float | None = None) -> pd.DataFrame:
    return api.predict_batch(df, threshold=threshold, mode=mode)


def recompute_risk(df: pd.DataFrame, threshold: float | None = None,
                   warn: float | None = None) -> pd.DataFrame:
    """阈值滑块只在已算分数上重算等级，不重新推理。"""
    b = bundle()
    th = float(threshold if threshold is not None else b.threshold)
    wn = float(warn if warn is not None else b.warn_threshold)
    score = df["fraud_score"].to_numpy(dtype=float)
    out = df.copy()
    out["risk_level"] = np.where(score >= th, "高风险",
                                 np.where(score >= wn, "关注", "正常"))
    out["decision"] = np.where(score >= th, "拦截",
                               np.where(score >= wn, "复核", "放行"))
    return out


def predict_one(record: dict) -> dict:
    return api.predict_one(record)


def top_reasons(row: pd.Series, mode: str) -> list:
    """单笔 Top3 贡献；raw 走 A11 的 predict_one，processed 用模型贡献值。"""
    b = bundle()
    if mode == "raw":
        try:
            rec = {k: row[k] for k in row.index}
            return api.predict_one(rec).get("top_reasons", [])
        except Exception:
            return []
    try:
        X = pd.DataFrame([{c: float(row[c]) for c in b.features}])
        contrib = b.fraud.predict(X, pred_contrib=True)[0][:-1]
    except Exception:
        return []
    order = np.argsort(-np.abs(contrib))[:3]
    return [{"feature": b.features[i],
             "value": float(X.iloc[0, i]),
             "contribution": round(float(contrib[i]), 4)} for i in order]


def raw_defaults() -> dict:
    """单笔表单默认原始记录：数值取 A 的 feature_spec 填充值，类别取映射键。"""
    b = bundle()
    mp = b.label_encoding
    fill = b.spec["fill_values"]
    defaults = {}
    for f in b.features:
        if f in mp:
            inv = {v: k for k, v in mp[f].items()}
            defaults[f] = inv.get(fill.get(f, 0), "Unknown")
        else:
            defaults[f] = fill.get(f, 0.0)
    return defaults


def category_choices(feature: str) -> list:
    return list(bundle().label_encoding.get(feature, {}).keys())


def load_presets() -> pd.DataFrame:
    if PRESETS.exists():
        return pd.read_csv(PRESETS, encoding="utf-8-sig")
    if SAMPLE_RAW.exists():
        return pd.read_csv(SAMPLE_RAW, encoding="utf-8-sig")
    return pd.DataFrame()


def export_bytes(df: pd.DataFrame, fmt: str = "csv"):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if fmt == "csv":
        return df.to_csv(index=False).encode("utf-8-sig"), "预测结果_%s.csv" % stamp
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="预测结果")
    return buf.getvalue(), "预测结果_%s.xlsx" % stamp


def row_key(row: pd.Series, idx: int) -> str:
    """告警处置状态的键：优先 TransactionID，否则用来源+行号。"""
    if "TransactionID" in row.index and pd.notna(row.get("TransactionID")):
        try:
            return "TID:%d" % int(float(row["TransactionID"]))
        except Exception:
            return "TID:%s" % row["TransactionID"]
    return "IDX:%s:%d" % (row.get("来源文件", "-"), idx)
