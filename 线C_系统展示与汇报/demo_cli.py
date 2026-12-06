# -*- coding: utf-8 -*-
"""
线C · 命令行自测脚本（不启动界面，验证 A11 接入是否正常）

  python demo_cli.py                    # 10 行预处理样例
  python demo_cli.py 某文件.csv          # 自动识别原始 / 预处理格式
  python demo_cli.py 某文件.csv --raw    # 强制按原始 8 列格式处理
"""
import argparse
from pathlib import Path

import pandas as pd

import data_layer as dl

SAMPLE = dl.SAMPLE_PROCESSED
LABELS = dl.SAMPLE_LABELS


def main():
    parser = argparse.ArgumentParser(description="线C 演示系统命令行自测")
    parser.add_argument("csv", nargs="?", default=str(SAMPLE),
                        help="交易 CSV（默认使用线B 的 10 行样例）")
    parser.add_argument("--raw", action="store_true", help="强制按原始格式处理")
    parser.add_argument("--show", type=int, default=10, help="打印前 N 行")
    args = parser.parse_args()

    bundle = dl.bundle()
    print("=" * 72)
    print("模型: LightGBM v2 欺诈二分类 + 产品五分类")
    print("特征: %d 列 | 告警阈值 %.2f | 关注阈值 %.2f | 严格阈值 %.2f"
          % (len(bundle.features), bundle.threshold,
             bundle.warn_threshold, bundle.strict_threshold))
    print("=" * 72)

    path = Path(args.csv)
    if not path.exists():
        print("[E00] 文件不存在: %s" % path)
        raise SystemExit(2)
    df = dl.read_path(path)
    mode = "raw" if args.raw else dl.detect_mode(df)
    quality = dl.quality_report(df, mode)
    if not quality.get("valid", True):
        print("[上传校验未通过] %s" % quality.get("error_count"))
        for err in (quality.get("errors") or [])[:8]:
            row = err.get("row")
            prefix = "第%s行 " % row if row else ""
            print("  %s %s%s: %s"
                  % (err.get("code"), prefix, err.get("column"), err.get("error")))
        raise SystemExit(2)

    try:
        result = dl.predict(df, mode=mode)
    except Exception as exc:
        code = getattr(exc, "code", "E00")
        print("[%s] %s" % (code, exc))
        raise SystemExit(2)

    score = result["fraud_score"]
    high = int((result["risk_level"] == "高风险").sum())
    warn = int((result["risk_level"] == "关注").sum())
    print("输入: %s（%s 模式，%d 行）" % (path, mode, len(df)))
    print("高风险 %d | 关注 %d | 正常 %d | 告警率 %.1f%% | 平均分数 %.4f"
          % (high, warn, len(df) - high - warn,
             100 * high / len(df), float(score.mean())))
    print("-" * 72)
    cols = [c for c in ["TransactionID", "TransactionAmt", "ProductCD",
                        "ProductCD_pred", "ProductCD_confidence",
                        "fraud_score", "risk_level", "decision"] if c in result.columns]
    with pd.option_context("display.width", 180, "display.max_columns", 20):
        print(result[cols].head(args.show).to_string(index=False))
    print("-" * 72)

    if path.resolve() == SAMPLE.resolve() and LABELS.exists():
        labels = pd.read_csv(LABELS)
        if len(labels) == len(result):
            same_product = (result["ProductCD_pred"].values
                            == labels["ProductCD"].values).mean()
            pred_alert = (result["risk_level"] == "高风险").astype(int).values
            same_fraud = (pred_alert == labels["isFraud"].values).mean()
            print("样例真实标签对照: 产品命中 %.0f%% | 欺诈判定一致 %.0f%%"
                  % (100 * same_product, 100 * same_fraud))

    out = Path("预测结果_%s.csv" % path.stem)
    result.to_csv(out, index=False, encoding="utf-8-sig")
    print("完整结果已保存: %s" % out.resolve())
    print("界面演示: 双击 启动演示.bat，或 uv run streamlit run streamlit_app.py")


if __name__ == "__main__":
    main()
