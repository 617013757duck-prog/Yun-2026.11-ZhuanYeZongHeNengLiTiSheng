# -*- coding: utf-8 -*-
"""线C · 银行交易风控助手（Streamlit 六页工作台）

页面：概览 / 批量检测 / 单笔录入 / 告警中心 / 模型说明 / 使用说明
推理：线A A11 inference_api（阈值来自模型产物，当前告警 0.17、关注 0.08）
校验：线B B9 data_quality_report（原始上传的 E01–E05 / W01–W03）
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import data_layer as dl
import ui

ROOT = dl.ROOT
FIG = ROOT / "线A_模型训练" / "figures"
MODEL_DIR = ROOT / "线A_模型训练" / "models"
B_DIR = ROOT / "线B_数据处理与文档"

st.set_page_config(page_title="银行交易风控助手", page_icon="🛡️", layout="wide")
ui.inject_css()

BUNDLE = dl.bundle()
TH, WARN, STRICT = BUNDLE.threshold, BUNDLE.warn_threshold, BUNDLE.strict_threshold


# ---------------------------------------------------------------- 通用
def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def money(v):
    try:
        return "{:,.2f}".format(float(v))
    except Exception:
        return "—"


def goto(page: str):
    """先记到中转键，下一次脚本开头再写 nav，避免修改已实例化的 radio。"""
    st.session_state["_goto"] = page
    st.rerun()


def safe_int(v, default=0):
    try:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return default
        return int(float(v))
    except Exception:
        return default


def safe_float(v, default=0.0):
    try:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return default
        return float(v)
    except Exception:
        return default


def fmt_pct(v):
    try:
        return "%.2f%%" % (100 * float(v))
    except Exception:
        return "—"


def show_quality(name: str, meta: dict):
    q = meta.get("quality") or {}
    valid = q.get("valid", True)
    st.markdown(
        '<div class="card-head"><div class="card-title">%s</div>'
        '<div>%s<span class="card-hint"> · %s 模式 · %s 行</span></div></div>'
        % (name, ui.badge("正常" if valid else "高风险", "校验通过" if valid else "存在阻断错误"),
           "原始" if meta.get("mode") == "raw" else "预处理", q.get("rows", "-")),
        unsafe_allow_html=True)
    if not valid:
        errors = pd.DataFrame(q.get("errors") or [])
        if not errors.empty:
            st.error("原始数据未通过校验，已跳过推理。共 %d 处错误。" % q.get("error_count", 0))
            st.dataframe(errors.head(20), use_container_width=True, hide_index=True)
        else:
            st.error("原始数据未通过校验，已跳过推理。")
        return
    cols = st.columns(4)
    cols[0].metric("有效行数", "%s" % q.get("rows", meta.get("rows", "-")))
    cols[1].metric("错误数", "%s" % q.get("error_count", 0))
    cols[2].metric("警告数", "%s" % len(q.get("warnings") or []))
    cols[3].metric("缺失列提示", "%s" % len(q.get("absent_optional_columns") or []))
    warnings = q.get("warnings") or []
    if warnings:
        st.warning("；".join("%s %s" % (w.get("code", ""), w.get("message", ""))
                             for w in warnings[:6]))
    missing = [m for m in (q.get("missing_top") or []) if m.get("rate", 0) > 0]
    if missing:
        st.caption("缺失率 Top10：" + "　".join(
            "%s %.1f%%" % (m["column"], 100 * m.get("rate", 0)) for m in missing))
    dist = q.get("distribution") or {}
    if dist:
        st.caption("产品分布：" + "　".join(
            "%s %d 笔（%.1f%%）" % (k, v.get("count", 0), 100 * v.get("rate", 0))
            for k, v in dist.items()))


def table_html(df: pd.DataFrame, page_df: pd.DataFrame, start: int) -> str:
    status = st.session_state.get("status", {})
    show_tid = "TransactionID" in df.columns and df["TransactionID"].notna().any()
    rows = []
    for i, (_, r) in enumerate(page_df.iterrows()):
        idx = start + i
        risk = r.get("risk_level", "正常")
        key = dl.row_key(r, idx)
        st_text = status.get(key, "待处理")
        st_cls = {"待处理": "b-muted", "已复核": "b-ok", "已拦截": "b-alert"}.get(st_text, "b-muted")
        tid = "<td>%s</td>" % r.get("TransactionID", "—") if show_tid else ""
        rows.append(
            '<tr class="%s"><td class="num">%d</td><td>%s</td>%s'
            '<td><span class="pchip">%s</span></td><td class="num">%.4f</td>'
            '<td class="num">%s</td><td class="num">%s</td><td>%s</td>'
            '<td>%s</td><td><span class="badge %s">%s</span></td></tr>' % (
                {"高风险": "high", "关注": "warn", "正常": ""}.get(risk, ""),
                idx + 1, r.get("来源文件", "—"), tid,
                r.get("ProductCD_pred", "—"), float(r.get("ProductCD_confidence", 0) or 0),
                money(r.get("TransactionAmt", None)), ui.score_cell(
                    float(r.get("fraud_score", 0)), TH, WARN),
                ui.badge(risk), r.get("decision", "—"), st_cls, st_text))
    th_tid = "<th>交易 ID</th>" if show_tid else ""
    return ('<div class="table-wrap"><table class="grid"><thead><tr>'
            '<th class="num">#</th><th>来源</th>%s<th>产品</th>'
            '<th class="num">置信度</th><th class="num">金额</th>'
            '<th class="num">欺诈分数</th><th>风险等级</th><th>处置</th><th>状态</th>'
            '</tr></thead><tbody>%s</tbody></table></div>' % (th_tid, "".join(rows)))


# ---------------------------------------------------------------- 概览
def page_overview():
    ui.page_head("银行交易风控助手",
                 "基于 IEEE-CIS 真实交易数据的分类与异常检测工作台",
                 "v2 正式模型 · 422 维特征 · 六页完整流程")
    metrics = load_json(MODEL_DIR / "metrics_fraud_final.json")["tuned_threshold"]
    prod = load_json(MODEL_DIR / "metrics_product_classifier_final.json")
    cols = st.columns(5, gap="small")
    cols[0].markdown(ui.kpi("欺诈 F1", "%.2f%%" % (100 * metrics["f1"]), "v2 · 阈值 0.17",
                            "target", ui.PRIMARY, "#EFF6FF"), unsafe_allow_html=True)
    cols[1].markdown(ui.kpi("误报率", "%.2f%%" % (100 * metrics["fpr"]), "测试集 118,108 笔",
                            "alert", ui.GREEN, "#F0FDF4"), unsafe_allow_html=True)
    cols[2].markdown(ui.kpi("产品分类", "%.2f%%" % (100 * prod["测试集"]["accuracy"]),
                            "Macro-F1 %.2f%%" % (100 * prod["测试集"]["f1_macro"]),
                            "pie", ui.PRIMARY, "#EFF6FF"), unsafe_allow_html=True)
    cols[3].markdown(ui.kpi("交易样本", "590,540", "欺诈 20,663 笔（3.50%）",
                            "activity", "#0E7490", "#ECFEFF"), unsafe_allow_html=True)
    cols[4].markdown(ui.kpi("输入特征", "422", "原始 434 列 → 清洗编码",
                            "upload", ui.AMBER, "#FFFBEB"), unsafe_allow_html=True)

    ui.section("项目说明", "目标、任务与输出")
    c1, c2 = st.columns([1.35, 1], gap="large")
    with c1:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">面向银行管理人员与风控人员</div>'
                '<div class="card-hint" style="line-height:1.9;margin-top:8px">'
                '银行每天产生海量交易数据，人工整理与风险筛查效率低、异常交易容易遗漏。<br>'
                '系统输入客户信息与交易流水，输出 <b>产品分类标签</b> 与 <b>异常交易告警</b>，'
                '用 F1 与误报率衡量效果，让风控人员专注处理真正可疑的案例。</div>',
                unsafe_allow_html=True)
            st.markdown("")
            st.markdown(
                '<div class="card-title">两类 AI 任务</div>'
                '<div class="card-hint" style="line-height:1.9;margin-top:6px">'
                '① 交易产品五分类（C / H / R / S / W）　'
                '② 欺诈交易二分类（isFraud）</div>', unsafe_allow_html=True)
    with c2:
        with st.container(border=True):
            st.markdown('<div class="card-title">快速开始</div>', unsafe_allow_html=True)
            st.caption("演示样例已就绪，可直接进入对应页面。")
            if st.button("→ 批量检测（10 行样例）", use_container_width=True):
                goto("批量检测")
            if st.button("→ 单笔录入", use_container_width=True):
                goto("单笔录入")
            if st.button("→ 告警中心", use_container_width=True):
                goto("告警中心")

    ui.section("系统能力", "六个页面覆盖从数据到处置的完整闭环")
    items = [
        ("概览", "项目说明、关键指标与快速入口"),
        ("批量检测", "原始/预处理 CSV 上传、质量校验、结果筛选与导出"),
        ("单笔录入", "分组表单录入，仪表盘 + Top3 判定原因"),
        ("告警中心", "等级筛选、明细下钻、处置标记与统计"),
        ("模型说明", "指标、选型、训练曲线、消融与可信性验证"),
        ("使用说明", "三步上手、错误码、字段说明与局限"),
    ]
    cols = st.columns(3, gap="small")
    for i, (name, desc) in enumerate(items):
        with cols[i % 3]:
            with st.container(border=True):
                st.markdown('<div class="card-title">%s</div>'
                            '<div class="card-hint" style="margin-top:4px;line-height:1.7">%s</div>'
                            % (name, desc), unsafe_allow_html=True)

    ui.section("版本与口径", "结题版本")
    st.info("正式模型：LightGBM v2（`lgbm_fraud_final.txt` / `lgbm_product_classifier_final.txt`）；"
            "告警阈值 0.17、关注线 0.08、严格线 0.11（备选）均由验证集推导并随模型产物携带。"
            "期中 v1 仅用于历史对照。")


# ---------------------------------------------------------------- 批量
def _process_files(payloads, forced_mode):
    results, files, errors = [], [], []
    for name, payload in payloads:
        try:
            df = dl.read_bytes(payload)
        except Exception as exc:
            errors.append("%s：读取失败（%s）" % (name, exc))
            continue
        mode = forced_mode if forced_mode != "自动识别" else dl.detect_mode(df)
        try:
            q = dl.quality_report(df, mode)
        except Exception as exc:
            errors.append("%s：质量校验失败（%s）" % (name, exc))
            continue
        files.append({"name": name, "mode": mode, "quality": q, "rows": len(df)})
        if q.get("valid", True) is False:
            continue
        try:
            res = dl.predict(df, mode=mode)
        except Exception as exc:
            errors.append("%s：推理失败（%s）" % (name, exc))
            continue
        res["来源文件"] = name
        results.append(res)
    if results:
        st.session_state["batch"] = {
            "df": pd.concat(results, ignore_index=True),
            "files": files,
            "errors": errors,
            "ts": datetime.now().strftime("%H:%M:%S"),
        }
    else:
        st.session_state["batch"] = {"df": pd.DataFrame(), "files": files,
                                     "errors": errors,
                                     "ts": datetime.now().strftime("%H:%M:%S")}


def page_batch():
    ui.page_head("批量检测", "上传原始或预处理格式的交易 CSV，自动完成分类与欺诈评分",
                 "上限 20 万行 / 文件 · 单批最多 5 个文件")
    with st.container(border=True):
        c1, c2 = st.columns([1.5, 1], gap="large")
        with c1:
            files = st.file_uploader("上传交易 CSV（可多选）", type=["csv"],
                                     accept_multiple_files=True)
            mode = st.selectbox("输入格式", ["自动识别", "原始格式", "预处理格式"])
        with c2:
            threshold = st.slider("告警阈值", 0.02, 0.50, float(TH), 0.01,
                                  help="默认取模型产物的验证集最优阈值；调整后只重算等级，不重新推理")
            st.caption("关注线固定为 %.2f；严格线（备选）%.2f（误报预算 ≤0.5%%）" % (WARN, STRICT))
        b1, b2, b3 = st.columns([1, 1, 1.2])
        run = b1.button("开始检测", type="primary", use_container_width=True)
        sample_p = b2.button("加载 10 行样例（预处理）", use_container_width=True)
        sample_r = b3.button("加载原始样例（8 列）", use_container_width=True)

    if sample_p:
        df = dl.read_path(dl.SAMPLE_PROCESSED)
        q = dl.quality_report(df, "processed")
        res = dl.predict(df, "processed")
        res["来源文件"] = "演示样例（预处理）"
        st.session_state["batch"] = {"df": res,
                                     "files": [{"name": "模型输入样例.csv", "mode": "processed",
                                                "quality": q, "rows": len(df)}],
                                     "errors": [], "ts": datetime.now().strftime("%H:%M:%S")}
        st.rerun()
    if sample_r:
        df = dl.read_path(dl.SAMPLE_RAW)
        q = dl.quality_report(df, "raw")
        res = dl.predict(df, "raw")
        res["来源文件"] = "演示样例（原始）"
        st.session_state["batch"] = {"df": res,
                                     "files": [{"name": "valid_raw.csv", "mode": "raw",
                                                "quality": q, "rows": len(df)}],
                                     "errors": [], "ts": datetime.now().strftime("%H:%M:%S")}
        st.rerun()
    if run and files:
        payloads = [(f.name, f.getvalue()) for f in files]
        _process_files(payloads, mode)
        st.rerun()
    elif run and not files:
        st.warning("请先选择 CSV 文件，或使用下方样例。")

    batch = st.session_state.get("batch")
    if not batch:
        with st.container(border=True):
            st.markdown('<div class="card-title">还没有检测结果</div>'
                        '<div class="card-hint" style="margin-top:6px;line-height:1.8">'
                        '上传 CSV 后点击「开始检测」，或直接加载内置样例。<br>'
                        '原始格式最少需要 TransactionID / TransactionAmt / TransactionDT / '
                        'ProductCD / card1 / card4 / card6 / addr1 八列。</div>',
                        unsafe_allow_html=True)
        return

    df = batch["df"]
    if df is None or df.empty:
        st.error("没有可用的检测结果。")
        for meta in batch.get("files", []):
            show_quality(meta["name"], meta)
        for msg in batch.get("errors", []):
            st.error(msg)
        return

    st.caption("检测完成于 %s ｜ 共 %d 笔 ｜ 本次阈值 %.2f"
               % (batch.get("ts", "-"), len(df), threshold))

    if batch.get("files"):
        with st.expander("数据质量报告", expanded=False):
            for meta in batch["files"]:
                show_quality(meta["name"], meta)
                st.divider()

    show = dl.recompute_risk(df, threshold=threshold, warn=WARN)
    ui.section("检测概览", "阈值调整后即时重算等级")
    counts = show["risk_level"].value_counts()
    cols = st.columns(6, gap="small")
    cards = [
        ("交易总数", len(show), "本次推理样本", "activity", ui.PRIMARY, "#EFF6FF"),
        ("高风险", int(counts.get("高风险", 0)), "分数 ≥ %.2f" % threshold,
         "alert", ui.RED, "#FEF2F2"),
        ("关注", int(counts.get("关注", 0)), "%.2f–%.2f" % (WARN, threshold),
         "eye", ui.AMBER, "#FFFBEB"),
        ("正常", int(counts.get("正常", 0)), "分数 < %.2f" % WARN,
         "target", ui.GREEN, "#F0FDF4"),
        ("告警率", "%.1f%%" % (100 * counts.get("高风险", 0) / len(show)),
         "高风险占比", "pie", ui.PRIMARY, "#EFF6FF"),
        ("平均分数", "%.4f" % show["fraud_score"].mean(), "模型输出均值",
         "upload", "#0E7490", "#ECFEFF"),
    ]
    for c, (label, value, sub, ic, fg, bg) in zip(cols, cards):
        c.markdown(ui.kpi(label, str(value), sub, ic, fg, bg), unsafe_allow_html=True)

    ui.section("结果筛选", "排序、筛选与分页在已算分数上进行")
    f1, f2, f3, f4 = st.columns([1.1, 1.1, 1.2, 1.1], gap="small")
    with f1:
        levels = st.multiselect("风险等级", dl.RISK_ORDER, default=dl.RISK_ORDER)
    with f2:
        score_range = st.slider("分数区间", 0.0, 1.0, (0.0, 1.0), 0.01)
    with f3:
        sort_by = st.selectbox("排序", ["分数从高到低", "分数从低到高", "金额从高到低", "按风险等级"])
    with f4:
        page_size = st.selectbox("每页", [50, 100, 500], index=1)

    s1, s2, s3 = st.columns([1.4, 1, 1], gap="small")
    with s1:
        keyword = st.text_input("搜索交易 ID", "")
    with s2:
        has_amt = "TransactionAmt" in show.columns
        amt_min = st.number_input("最低金额", value=0.0, min_value=0.0, step=10.0) if has_amt else 0.0
    with s3:
        amt_max = st.number_input("最高金额", value=0.0, min_value=0.0, step=1000.0,
                                  help="0 表示不限制") if has_amt else 0.0

    view = show[show["risk_level"].isin(levels)]
    view = view[(view["fraud_score"] >= score_range[0]) & (view["fraud_score"] <= score_range[1])]
    if keyword:
        ids = view["TransactionID"].astype(str) if "TransactionID" in view.columns else pd.Series(index=view.index)
        view = view[ids.str.contains(keyword, na=False)]
    if has_amt:
        amt = pd.to_numeric(view["TransactionAmt"], errors="coerce")
        view = view[amt >= amt_min]
        if amt_max > 0:
            view = view[amt <= amt_max]
    if sort_by == "分数从高到低":
        view = view.sort_values("fraud_score", ascending=False)
    elif sort_by == "分数从低到高":
        view = view.sort_values("fraud_score", ascending=True)
    elif sort_by == "金额从高到低" and has_amt:
        view = view.sort_values("TransactionAmt", ascending=False)
    else:
        view = view.assign(_rk=view["risk_level"].map({"高风险": 0, "关注": 1, "正常": 2})).sort_values("_rk")

    pages = max(1, int(np.ceil(len(view) / page_size)))
    pcol, _ = st.columns([1, 3])
    with pcol:
        page_no = st.number_input("页码", min_value=1, max_value=pages, value=1, step=1)
    start = (page_no - 1) * page_size
    page_df = view.iloc[start:start + page_size]
    st.markdown(table_html(df, page_df, start), unsafe_allow_html=True)
    st.caption("共 %d 条，第 %d/%d 页；当前页 %d 条。" % (len(view), page_no, pages, len(page_df)))

    with st.expander("单行明细与 Top3 判定原因", expanded=False):
        if len(page_df):
            choice = st.selectbox("选择行（当前页）", list(range(len(page_df))),
                                  format_func=lambda i: "第 %d 行 · %s · %s"
                                  % (start + i + 1, page_df.iloc[i].get("ProductCD_pred", "-"),
                                     page_df.iloc[i].get("risk_level", "-")))
            row = page_df.iloc[int(choice)]
            key_fields = [c for c in ["TransactionID", "TransactionAmt", "TransactionDT",
                                      "ProductCD", "card1", "card4", "card6", "addr1",
                                      "P_emaildomain", "DeviceType"] if c in row.index]
            info = pd.DataFrame({"字段": key_fields, "值": [row[c] for c in key_fields]})
            c1, c2 = st.columns([1, 1.2], gap="large")
            with c1:
                st.dataframe(info, use_container_width=True, hide_index=True)
            with c2:
                mode = batch["files"][0]["mode"] if batch.get("files") else "processed"
                reasons = dl.top_reasons(row, mode)
                if reasons:
                    st.markdown("**Top3 贡献特征**")
                    for r in reasons:
                        st.markdown(
                            '<div class="reason"><span>%s（值 %s）</span>'
                            '<b>%+.4f</b></div>'
                            % (r["feature"], ("%.4g" % r["value"]), r["contribution"]),
                            unsafe_allow_html=True)
                else:
                    st.caption("该行未返回贡献值（processed 模式或数据缺少原始字段）。")

    ui.section("导出", "保留原始列并在右侧追加结果列")
    export_df = view.drop(columns=[c for c in ["_rk"] if c in view.columns], errors="ignore").copy()
    status = st.session_state.get("status", {})
    export_df["处置状态"] = [status.get(dl.row_key(r, i), "待处理")
                          for i, (_, r) in enumerate(export_df.iterrows())]
    c1, c2 = st.columns([1, 1], gap="small")
    csv_bytes, csv_name = dl.export_bytes(export_df, "csv")
    c1.download_button("导出 CSV", data=csv_bytes, file_name=csv_name,
                       mime="text/csv", use_container_width=True)
    xlsx_bytes, xlsx_name = dl.export_bytes(export_df, "xlsx")
    c2.download_button("导出 Excel", data=xlsx_bytes, file_name=xlsx_name,
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       use_container_width=True)


# ---------------------------------------------------------------- 单笔
def page_single():
    ui.page_head("单笔录入", "按分组填写关键字段，实时给出产品类别与欺诈判定",
                 "默认值来自训练特征规格 · 阈值 %.2f" % TH)
    defaults = dl.raw_defaults()
    prod_opts = dl.category_choices("ProductCD")
    card4_opts = dl.category_choices("card4")
    card6_opts = dl.category_choices("card6")
    pmail_opts = dl.category_choices("P_emaildomain")
    rmail_opts = dl.category_choices("R_emaildomain")
    dev_opts = dl.category_choices("DeviceType")

    def pick(options, value):
        return value if value in options else options[0]

    base = {
        "s_amt": 100.0,
        "s_dt": 86400,
        "s_prod": pick(prod_opts, "W"),
        "s_card1": safe_int(defaults.get("card1"), 0),
        "s_card2": safe_int(defaults.get("card2"), 0),
        "s_card4": pick(card4_opts, "visa"),
        "s_card6": pick(card6_opts, "debit"),
        "s_addr1": safe_int(defaults.get("addr1"), 300),
        "s_addr2": safe_int(defaults.get("addr2"), 87),
        "s_dist1": safe_float(defaults.get("dist1"), 10.0),
        "s_pmail": pick(pmail_opts, "gmail.com"),
        "s_rmail": pick(rmail_opts, "Unknown"),
        "s_dev": pick(dev_opts, "desktop"),
    }
    for k, v in base.items():
        st.session_state.setdefault(k, v)
    st.session_state.setdefault("s_base", dict(defaults))

    presets = dl.load_presets()
    if not presets.empty:
        st.caption("快速试用：加载完整交易档案（含模型特征），可在表单中继续修改关键字段。")
        pcols = st.columns(min(3, len(presets)))
        fields = [("TransactionAmt", "s_amt", float), ("TransactionDT", "s_dt", int),
                  ("ProductCD", "s_prod", str), ("card1", "s_card1", int),
                  ("card2", "s_card2", int), ("card4", "s_card4", str),
                  ("card6", "s_card6", str), ("addr1", "s_addr1", int),
                  ("addr2", "s_addr2", int), ("dist1", "s_dist1", float),
                  ("P_emaildomain", "s_pmail", str), ("R_emaildomain", "s_rmail", str),
                  ("DeviceType", "s_dev", str)]
        for i, (_, row) in enumerate(presets.head(3).iterrows()):
            label = str(row.get("预设", "样例 %d" % (i + 1)))
            if pcols[i].button(label, use_container_width=True):
                base_rec = {}
                for col, val in row.items():
                    if col == "预设" or pd.isna(val):
                        continue
                    base_rec[col] = val.item() if hasattr(val, "item") else val
                st.session_state["s_base"] = base_rec
                for col, key, cast in fields:
                    if col in row.index and pd.notna(row[col]):
                        try:
                            st.session_state[key] = cast(row[col])
                        except Exception:
                            pass
                st.rerun()

    with st.form("single_form", clear_on_submit=False):
        st.markdown('<div class="card-title">交易信息</div>', unsafe_allow_html=True)
        a = st.columns(3)
        amt = a[0].number_input("交易金额（TransactionAmt）", min_value=0.0,
                                step=1.0, format="%.2f", key="s_amt")
        dt = a[1].number_input("交易时间偏移（TransactionDT）", min_value=0,
                               step=3600, key="s_dt")
        prod = a[2].selectbox("交易产品（ProductCD）", prod_opts, key="s_prod")

        st.markdown('<div class="card-title" style="margin-top:8px">卡片信息</div>',
                    unsafe_allow_html=True)
        b = st.columns(4)
        card1 = b[0].number_input("card1", min_value=0, step=1, key="s_card1")
        card2 = b[1].number_input("card2", min_value=0, step=1, key="s_card2")
        card4 = b[2].selectbox("card4", card4_opts, key="s_card4")
        card6 = b[3].selectbox("card6", card6_opts, key="s_card6")

        st.markdown('<div class="card-title" style="margin-top:8px">地址与邮箱</div>',
                    unsafe_allow_html=True)
        c = st.columns(5)
        addr1 = c[0].number_input("addr1", min_value=0, step=1, key="s_addr1")
        addr2 = c[1].number_input("addr2", min_value=0, step=1, key="s_addr2")
        dist1 = c[2].number_input("dist1", min_value=0.0, step=1.0, key="s_dist1")
        pmail = c[3].selectbox("P_emaildomain", pmail_opts, key="s_pmail")
        rmail = c[4].selectbox("R_emaildomain", rmail_opts, key="s_rmail")

        st.markdown('<div class="card-title" style="margin-top:8px">设备信息</div>',
                    unsafe_allow_html=True)
        dev = st.selectbox("DeviceType", dev_opts, key="s_dev")

        submitted = st.form_submit_button("开始判定", use_container_width=True)

    if submitted:
        if amt <= 0:
            st.error("交易金额必须大于 0。")
        else:
            record = dict(st.session_state.get("s_base") or defaults)
            record.update({"TransactionAmt": float(amt), "TransactionDT": int(dt),
                           "ProductCD": prod, "card1": int(card1), "card2": int(card2),
                           "card4": card4, "card6": card6, "addr1": int(addr1),
                           "addr2": int(addr2), "dist1": float(dist1),
                           "P_emaildomain": pmail, "R_emaildomain": rmail,
                           "DeviceType": dev})
            try:
                st.session_state["single"] = dl.predict_one(record)
            except Exception as exc:
                st.error("判定失败：%s" % exc)

    result = st.session_state.get("single")
    if result:
        ui.section("判定结果", "产品类别 + 欺诈分数 + 处置建议 + Top3 原因")
        with st.container(border=True):
            c1, c2, c3 = st.columns([1, 1, 1.3], gap="large")
            score = float(result["fraud_score"])
            risk = result["risk_level"]
            color = dl.RISK_COLOR.get(risk, ui.GREEN)
            with c1:
                st.markdown('<div class="gauge-flex">%s</div>'
                            % ui.gauge_svg(score, TH, color), unsafe_allow_html=True)
            with c2:
                st.markdown('<div class="card-title">交易分类</div>', unsafe_allow_html=True)
                st.markdown('<div style="font-size:34px;font-weight:700;color:#1D4ED8">%s</div>'
                            % result["product"], unsafe_allow_html=True)
                st.caption("产品置信度 %.4f" % result["product_confidence"])
                st.markdown("风险等级 %s ｜ 处置 %s"
                            % (ui.badge(risk), ui.badge(risk, result["decision"])),
                            unsafe_allow_html=True)
                st.caption("告警阈值 %.2f · 关注线 %.2f" % (TH, WARN))
            with c3:
                st.markdown('<div class="card-title">Top3 判定原因</div>', unsafe_allow_html=True)
                for r in result.get("top_reasons", []):
                    st.markdown('<div class="reason"><span>%s（值 %s）</span><b>%+.4f</b></div>'
                                % (r["feature"], ("%.4g" % r["value"]), r["contribution"]),
                                unsafe_allow_html=True)
                if not result.get("top_reasons"):
                    st.caption("未返回贡献值。")


# ---------------------------------------------------------------- 告警中心
def page_alerts():
    ui.page_head("告警中心", "筛选高风险告警、查看明细并完成处置标记与导出",
                 "数据源：批量检测结果或结果 CSV")
    batch = st.session_state.get("batch")
    df = None
    mode = "processed"
    if batch and batch.get("df") is not None and not batch["df"].empty:
        df = batch["df"].copy()
        mode = batch["files"][0]["mode"] if batch.get("files") else "processed"
        st.caption("使用本次批量检测结果：%d 笔（%s）" % (len(df), batch.get("ts", "-")))
    else:
        up = st.file_uploader("没有批量结果时，可上传此前导出的结果 CSV", type=["csv"])
        if up is not None:
            try:
                df = dl.read_bytes(up.getvalue())
            except Exception as exc:
                st.error("读取失败：%s" % exc)
        if df is None:
            with st.container(border=True):
                st.markdown('<div class="card-title">暂无告警数据</div>'
                            '<div class="card-hint" style="margin-top:6px;line-height:1.8">'
                            '先到「批量检测」运行一次检测，或上传带 risk_level / fraud_score 的结果 CSV。</div>',
                            unsafe_allow_html=True)
                if st.button("去批量检测"):
                    goto("批量检测")
            return

    if "fraud_score" not in df.columns or "risk_level" not in df.columns:
        st.error("结果文件缺少 fraud_score / risk_level 列，请重新导出。")
        return

    status = st.session_state.setdefault("status", {})
    ui.section("告警统计", "按等级与告警率汇总")
    counts = df["risk_level"].value_counts()
    cols = st.columns(5, gap="small")
    cards = [
        ("告警总数", int(counts.get("高风险", 0)), "分数 ≥ %.2f" % TH, "alert", ui.RED, "#FEF2F2"),
        ("关注", int(counts.get("关注", 0)), "待复核", "eye", ui.AMBER, "#FFFBEB"),
        ("正常", int(counts.get("正常", 0)), "可放行", "target", ui.GREEN, "#F0FDF4"),
        ("告警率", "%.1f%%" % (100 * counts.get("高风险", 0) / len(df)), "占全部交易", "pie", ui.PRIMARY, "#EFF6FF"),
        ("已处置", "%d" % sum(1 for v in status.values() if v in ("已复核", "已拦截")), "会话内标记", "shield", "#0E7490", "#ECFEFF"),
    ]
    for c, (label, value, sub, ic, fg, bg) in zip(cols, cards):
        c.markdown(ui.kpi(label, str(value), sub, ic, fg, bg), unsafe_allow_html=True)

    ui.section("告警筛选", "等级、分数与金额")
    f1, f2, f3 = st.columns([1.2, 1.2, 1.2], gap="small")
    with f1:
        levels = st.multiselect("风险等级", dl.RISK_ORDER, default=["高风险"], key="alert_levels")
    with f2:
        score_range = st.slider("分数区间", 0.0, 1.0, (float(TH), 1.0), 0.01, key="alert_scores")
    with f3:
        keyword = st.text_input("搜索交易 ID", "", key="alert_kw")

    view = df[df["risk_level"].isin(levels)]
    view = view[(view["fraud_score"] >= score_range[0]) & (view["fraud_score"] <= score_range[1])]
    if keyword and "TransactionID" in view.columns:
        view = view[view["TransactionID"].astype(str).str.contains(keyword, na=False)]
    view = view.sort_values("fraud_score", ascending=False).reset_index(drop=True)

    ui.section("Top10 高风险", "优先处理")
    rename = {"TransactionID": "交易 ID", "TransactionAmt": "金额",
              "ProductCD_pred": "产品", "fraud_score": "欺诈分数",
              "risk_level": "风险等级", "decision": "处置"}
    top = view.head(10)[[c for c in rename if c in view.columns]].rename(columns=rename)
    st.dataframe(top, use_container_width=True, hide_index=True)

    ui.section("告警列表", "选择行后可标记处置状态")
    st.markdown(table_html(df, view.head(200), 0), unsafe_allow_html=True)
    st.caption("共 %d 条，展示前 200 条；导出包含全部筛选结果。" % len(view))

    if len(view):
        pick = st.selectbox("选择告警行", list(range(min(len(view), 200))),
                            format_func=lambda i: "第 %d 行 · %s · 分数 %.4f · %s"
                            % (i + 1, view.iloc[i].get("TransactionID", "-"),
                               float(view.iloc[i].get("fraud_score", 0)),
                               view.iloc[i].get("risk_level", "-")))
        row = view.iloc[int(pick)]
        key = dl.row_key(row, int(pick))
        current = status.get(key, "待处理")
        c1, c2, c3, c4 = st.columns([1, 1, 1, 2], gap="small")
        if c1.button("标记已复核", use_container_width=True):
            status[key] = "已复核"
            st.rerun()
        if c2.button("标记已拦截", use_container_width=True):
            status[key] = "已拦截"
            st.rerun()
        if c3.button("重置", use_container_width=True):
            status.pop(key, None)
            st.rerun()
        c4.markdown("当前状态：%s" % current)

        with st.expander("查看该告警明细"):
            reasons = dl.top_reasons(row, mode)
            info_cols = [c for c in ["TransactionID", "TransactionAmt", "TransactionDT",
                                     "ProductCD", "card1", "card4", "card6", "addr1"]
                         if c in row.index]
            st.dataframe(pd.DataFrame({"字段": info_cols, "值": [row[c] for c in info_cols]}),
                         use_container_width=True, hide_index=True)
            if reasons:
                st.markdown("**Top3 贡献特征**")
                for r in reasons:
                    st.markdown('<div class="reason"><span>%s（值 %s）</span><b>%+.4f</b></div>'
                                % (r["feature"], ("%.4g" % r["value"]), r["contribution"]),
                                unsafe_allow_html=True)

    ui.section("导出处置结果", "附带处置状态")
    out = view.copy()
    out["处置状态"] = [status.get(dl.row_key(r, i), "待处理") for i, (_, r) in enumerate(out.iterrows())]
    c1, c2 = st.columns(2, gap="small")
    b1, n1 = dl.export_bytes(out, "csv")
    c1.download_button("导出 CSV", data=b1, file_name=n1, mime="text/csv", use_container_width=True)
    b2, n2 = dl.export_bytes(out, "xlsx")
    c2.download_button("导出 Excel", data=b2, file_name=n2,
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       use_container_width=True)


# ---------------------------------------------------------------- 模型说明
def page_model():
    ui.page_head("模型说明", "v2 正式模型的指标、选型、训练与可信性验证",
                 "演示口径：阈值 0.17 / 关注 0.08 / 严格 0.11")
    fm = load_json(MODEL_DIR / "metrics_fraud_final.json")
    pm = load_json(MODEL_DIR / "metrics_product_classifier_final.json")
    tuned = fm["tuned_threshold"]
    cols = st.columns(6, gap="small")
    cards = [
        ("Accuracy", "%.2f%%" % (100 * tuned["accuracy"]), "欺诈检测"),
        ("F1-score", "%.2f%%" % (100 * tuned["f1"]), "阈值 0.17"),
        ("误报率 FPR", "%.2f%%" % (100 * tuned["fpr"]), "测试集"),
        ("ROC-AUC", "%.4f" % tuned["roc_auc"], "排序能力"),
        ("PR-AUC", "%.4f" % tuned["pr_auc"], "不平衡场景"),
        ("产品分类", "%.2f%%" % (100 * pm["测试集"]["accuracy"]),
         "Macro-F1 %.2f%%" % (100 * pm["测试集"]["f1_macro"])),
    ]
    for c, (label, value, sub) in zip(cols, cards):
        c.markdown(ui.kpi(label, value, sub, "target", ui.PRIMARY, "#EFF6FF"),
                   unsafe_allow_html=True)

    ui.section("模型选型", "欺诈与产品任务的候选对比（12 万行子样本）")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        data = pd.DataFrame(load_json(MODEL_DIR / "model_selection_fraud.json")["results"])
        cols = ["模型", "Accuracy", "F1", "误报率FPR", "ROC-AUC"]
        st.markdown('<div class="card-title">异常交易检测</div>', unsafe_allow_html=True)
        st.dataframe(data[cols].round(4), use_container_width=True, hide_index=True)
    with c2:
        data = pd.DataFrame(load_json(MODEL_DIR / "model_selection_product.json")["results"])
        cols = ["模型", "Accuracy", "Macro-F1", "训练耗时s"]
        st.markdown('<div class="card-title">数据分类</div>', unsafe_allow_html=True)
        st.dataframe(data[cols].round(4), use_container_width=True, hide_index=True)

    ui.section("实验图表", "点击标签切换")
    tabs = st.tabs(["评估曲线", "训练与调参", "消融与可信性", "误报与捕获"])
    with tabs[0]:
        a, b = st.columns(2, gap="large")
        a.image(str(FIG / "final_roc_pr.png"), caption="v2 ROC / PR 曲线", use_container_width=True)
        b.image(str(FIG / "product_confusion_matrix_final.png"),
                caption="产品分类混淆矩阵（归一化）", use_container_width=True)
    with tabs[1]:
        a, b = st.columns(2, gap="large")
        a.image(str(FIG / "learning_curve.png"), caption="学习曲线", use_container_width=True)
        b.image(str(FIG / "hp_overview.png"), caption="超参数实验总览", use_container_width=True)
        a2, b2 = st.columns(2, gap="large")
        a2.image(str(FIG / "train_curve_loss.png"), caption="训练损失曲线", use_container_width=True)
        b2.image(str(FIG / "train_curve_f1.png"), caption="训练 F1 曲线", use_container_width=True)
    with tabs[2]:
        a, b = st.columns(2, gap="large")
        a.image(str(FIG / "ablation_comparison.png"), caption="消融实验", use_container_width=True)
        b.image(str(FIG / "time_split_compare_v2.png"), caption="时间切分外推对比", use_container_width=True)
        a2, b2 = st.columns(2, gap="large")
        a2.image(str(FIG / "calibration_reliability.png"),
                 caption="概率校准可靠性", use_container_width=True)
        b2.image(str(FIG / "subgroup_recall.png"), caption="子群体召回差异", use_container_width=True)
    with tabs[3]:
        a, b = st.columns(2, gap="large")
        a.image(str(FIG / "fp_error_analysis.png"), caption="误报归因", use_container_width=True)
        b.image(str(FIG / "topk_capture_curve.png"), caption="Top-K 捕获曲线", use_container_width=True)

    ui.section("阈值策略", "全部由验证集推导")
    th = fm.get("thresholds", {})
    st.markdown(
        "| 阈值 | 数值 | 用途 |\n| --- | --- | --- |\n"
        "| 告警线 | %.2f | 验证集 F1 最优 |\n"
        "| 关注线 | %.2f | 召回优先的复核线 |\n"
        "| 严格线（备选） | %.2f | 误报预算 ≤ 0.5%% |\n"
        % (th.get("alert", TH), th.get("warn", WARN), th.get("strict", STRICT)))
    st.caption(th.get("policy", ""))


# ---------------------------------------------------------------- 使用说明
def page_help():
    ui.page_head("使用说明", "三步上手、错误码与数据局限", "线C 交付 · v2")
    ui.section("三步上手", "从上传到导出")
    cols = st.columns(3, gap="large")
    steps = [
        ("1 · 准备数据", "原始交易 CSV 至少包含 8 个必填列；或直接使用预处理后的 422 列文件。"),
        ("2 · 运行检测", "在「批量检测」上传并点击开始；或到「单笔录入」填表单。"),
        ("3 · 处置导出", "在「告警中心」筛选高风险、标记处置状态并导出 CSV / Excel。"),
    ]
    for c, (title, desc) in zip(cols, steps):
        with c, st.container(border=True):
            st.markdown('<div class="card-title">%s</div>'
                        '<div class="card-hint" style="margin-top:6px;line-height:1.8">%s</div>'
                        % (title, desc), unsafe_allow_html=True)

    ui.section("错误码", "与线B B8 上传校验规范一致")
    errors = pd.DataFrame([
        ("E01", "缺少必填列", "缺少以下列：xxx，请检查表头"),
        ("E02", "类型错误", "某行某列不是数值"),
        ("E03", "取值越界", "金额、产品代码或类别不在允许范围"),
        ("E04", "空表", "文件为空，请上传至少 1 行数据"),
        ("E05", "行数超限", "超过 20 万行上限，请拆分后上传"),
        ("E06", "编码错误", "文件编码应为 UTF-8 或 GBK"),
        ("E07", "模型缺失", "模型文件缺失，请检查 models 目录"),
    ], columns=["错误码", "含义", "前端展示"])
    st.dataframe(errors, use_container_width=True, hide_index=True)

    ui.section("字段说明与样例", "引用线B交付物")
    c1, c2, c3 = st.columns(3, gap="small")
    if (B_DIR / "B3_字段说明表.xlsx").exists():
        c1.download_button("下载字段说明表（xlsx）",
                           data=(B_DIR / "B3_字段说明表.xlsx").read_bytes(),
                           file_name="B3_字段说明表.xlsx", use_container_width=True)
    if (B_DIR / "B4_数据清洗报告.pdf").exists():
        c2.download_button("下载数据清洗报告（pdf）",
                           data=(B_DIR / "B4_数据清洗报告.pdf").read_bytes(),
                           file_name="B4_数据清洗报告.pdf", use_container_width=True)
    if dl.SAMPLE_PROCESSED.exists():
        c3.download_button("下载 10 行预处理样例（csv）",
                           data=dl.SAMPLE_PROCESSED.read_bytes(),
                           file_name="模型输入样例.csv", use_container_width=True)

    ui.section("数据与模型局限", "如实说明")
    st.markdown(
        "- 身份表只覆盖 **24.42%** 的交易，缺失部分由模型按缺失值处理；\n"
        "- 匿名特征（V1–V339）不可直接业务解释，本系统用 Top3 贡献给出相对线索；\n"
        "- 随机留出集 F1 81.99%，但**按时间切分**外推、重校准阈值后 F1 约 53.62%（AUC 0.9002），已在模型说明页展示；\n"
        "- 原始格式上传必须包含 8 个必填列；表格上限 20 万行/文件，超过请拆分。")
    st.caption("如有问题，请先查看控制台错误码；模型文件缺失时启动脚本会给出提示。")


# ---------------------------------------------------------------- 入口
def main():
    if "_goto" in st.session_state:
        st.session_state["nav"] = st.session_state.pop("_goto")
    ui.topbar(TH)
    page = ui.nav(BUNDLE)
    if page == "概览":
        page_overview()
    elif page == "批量检测":
        page_batch()
    elif page == "单笔录入":
        page_single()
    elif page == "告警中心":
        page_alerts()
    elif page == "模型说明":
        page_model()
    elif page == "使用说明":
        page_help()
    ui.footer()


if __name__ == "__main__":
    main()
