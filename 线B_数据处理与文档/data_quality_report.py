"""B9 原始上传质量检查，可独立调用，无模型加载或输入修改副作用。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def quality_report(df: pd.DataFrame, max_rows: int = 200000,
                   baseline: dict | None = None) -> dict:
    """row 为 CSV 逻辑记录号（表头占一行），最多保留 100 条错误明细。"""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df 必须是 DataFrame")
    rules = json.loads((HERE / "B7_数据质量规则.json").read_text(encoding="utf-8"))
    mapping = json.loads((ROOT / "数据集/processed/category_mapping.json").read_text(encoding="utf-8"))
    fields = json.loads((HERE / "EDA统计.json").read_text(encoding="utf-8"))["fields"]
    raw_columns = {r[0] for r in fields}
    text_columns = {r[0] for r in fields if r[3] == "文本"}
    baseline = baseline if baseline is not None else json.loads(
        (HERE / "quality_baseline.json").read_text(encoding="utf-8"))
    n = len(df)
    issues, counts = [], {}

    def add(code, column, mask=None, message=""):
        positions = [None] if mask is None else np.flatnonzero(np.asarray(mask)).tolist()
        counts[(code, column)] = counts.get((code, column), 0) + len(positions)
        for pos in positions[:max(0, 100 - len(issues))]:
            value = None if pos is None else str(df[column].iloc[pos])
            issues.append({"code": code, "row": None if pos is None else pos + 2,
                           "column": column, "error": message, "value": value})

    if not n:
        add("E04", None, message="上传文件没有数据行")
    if n > max_rows:
        add("E05", None, message=f"行数超过上限 {max_rows}")
    duplicates = df.columns[df.columns.duplicated()].tolist()
    for col in dict.fromkeys(duplicates):
        add("E02", str(col), message="重复列名")
    for col in rules["required"]:
        if col not in df:
            add("E01", col, message="缺少必填列")
    # 重复列会导致 df[col] 变成二维对象，返回可渲染的结构性失败报告。
    unique = df.loc[:, ~df.columns.duplicated()]
    missing = unique.isna().mean() if n else pd.Series(dtype=float)
    warnings = [{"code": "W01", "column": str(c), "message": "字段缺失率超过 50%",
                 "rate": float(v)} for c, v in missing.items() if v > rules["missing_rate"]]
    numeric = {}
    if not duplicates:
        for col in df.columns:
            if col not in raw_columns:
                continue
            s = df[col]
            if col not in text_columns:
                v = pd.to_numeric(s, errors="coerce")
                bad = s.notna() & (v.isna() | ~np.isfinite(v))
                add("E02", col, bad, "值必须为有限数值")
                numeric[col] = v.where(~bad)
            elif col in mapping["label_encoding"]:
                known = mapping["label_encoding"][col]
                add("E03", col, s.notna() & ~s.astype(str).isin(known), "未知类别")
        for col, limits in rules["ranges"].items():
            if col in numeric:
                v = numeric[col]
                bad = (v < limits["min"]) if limits["inclusive_min"] else (v <= limits["min"])
                if limits.get("max") is not None:
                    bad = bad | (v > limits["max"])
                add("E03", col, bad, "数值超出业务允许范围")
        if "ProductCD" in df:
            add("E03", "ProductCD", df.ProductCD.notna() &
                ~df.ProductCD.isin(rules["products"]), "产品代码须为 C/H/R/S/W")
        if "TransactionID" in df:
            ids = numeric["TransactionID"]
            add("E03", "TransactionID", ids.notna() & (ids % 1 != 0), "交易 ID 须为整数")
            repeated = ids.notna() & ids.duplicated(keep="first")
            if repeated.any():
                warnings.append({"code": "W02", "column": "TransactionID",
                                 "message": "重复交易 ID，入库前复核并去重",
                                 "count": int(repeated.sum())})
    drift = []
    for col, ref in baseline["numeric"].items():
        if col in numeric:
            mean = numeric[col].mean()
            if pd.notna(mean):
                delta = abs(float(mean) - ref["mean"])
                triggered = delta > rules["drift_sigma"] * ref["std"]
                drift.append({"column": col, "mean": float(mean), "baseline_mean": ref["mean"],
                              "baseline_std": ref["std"], "triggered": triggered})
                if triggered:
                    warnings.append({"code": "W03", "column": col,
                                     "message": "均值偏离基线超过 3 个标准差"})
    observed = unique["ProductCD"].value_counts() if "ProductCD" in unique else pd.Series(dtype=int)
    distribution = {c: {"count": int(observed.get(c, 0)),
                         "rate": float(observed.get(c, 0) / n) if n else 0.0,
                         "baseline_rate": baseline["product"][c]} for c in rules["products"]}
    invalid = [{"code": code, "column": col, "count": count}
               for (code, col), count in counts.items() if count]
    return {"schema_version": "1.0.0", "mode": "raw", "rows": n,
            "valid": not invalid, "error_count": sum(r["count"] for r in invalid),
            "errors": issues, "errors_truncated": sum(r["count"] for r in invalid) > len(issues),
            "invalid": invalid, "missing_top": [
                {"column": str(c), "count": int(unique[c].isna().sum()), "rate": float(v)}
                for c, v in missing.sort_values(ascending=False, kind="stable").head(10).items()],
            "absent_optional_columns": sorted(raw_columns - set(df.columns) - set(rules["required"])),
            "extra_columns": sorted(set(map(str, df.columns)) - raw_columns),
            "warnings": warnings, "distribution": distribution, "drift": drift,
            "baseline_id": baseline["id"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    for encoding in ("utf-8-sig", "gbk"):
        try:
            df = pd.read_csv(args.input, encoding=encoding)
            break
        except UnicodeDecodeError:
            if encoding == "gbk":
                raise ValueError("E06 无法识别文件编码")
    Path(args.output).write_text(json.dumps(quality_report(df), ensure_ascii=False,
                                          indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
