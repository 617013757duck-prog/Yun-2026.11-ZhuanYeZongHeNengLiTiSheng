# -*- coding: utf-8 -*-
"""线C · 界面组件与样式（统一设计令牌，供六个页面复用）。"""
from __future__ import annotations

import math

import streamlit as st

INK = "#0F172A"
MUTED = "#64748B"
LINE = "#E2E8F0"
CANVAS = "#F4F6FA"
PRIMARY = "#1D4ED8"
RED = "#B91C1C"
AMBER = "#B45309"
GREEN = "#15803D"
PALETTE = ["#1D4ED8", "#0E7490", "#B45309", "#15803D", "#7C3AED"]

PAGES = ["概览", "批量检测", "单笔录入", "告警中心", "模型说明", "使用说明"]
PAGE_ICONS = {"概览": "◈", "批量检测": "▤", "单笔录入": "✎",
              "告警中心": "⚠", "模型说明": "◍", "使用说明": "?"}


def inject_css():
    st.markdown("""
<style>
:root {
  --ink:#0F172A; --muted:#64748B; --line:#E2E8F0; --canvas:#F4F6FA;
  --primary:#1D4ED8; --red:#B91C1C; --amber:#B45309; --green:#15803D;
}
html, body, .stApp, [class*="st-"] {
  font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
}
.stApp { background: var(--canvas); }
#MainMenu, footer, [data-testid="stToolbar"] { display: none; }
[data-testid="stHeader"] { background: transparent; height: 0; }
.block-container { max-width: 1240px; padding-top: 0.6rem; padding-bottom: 2.2rem; }

/* ---------- 顶栏 ---------- */
.topbar { display:flex; justify-content:space-between; align-items:center;
  padding:12px 4px 14px 4px; border-bottom:1px solid var(--line); margin-bottom:16px; }
.tb-left { display:flex; align-items:center; gap:11px; }
.mark { width:38px; height:38px; border-radius:11px;
  background:linear-gradient(135deg,#1D4ED8,#0E7490);
  display:flex; align-items:center; justify-content:center;
  box-shadow:0 4px 12px rgba(29,78,216,.25); }
.tb-name { font-size:14.5px; font-weight:700; color:var(--ink); line-height:1.25; }
.tb-sub { font-size:11px; color:var(--muted); margin-top:1px; }
.tb-right { display:flex; align-items:center; gap:8px; flex-wrap:wrap; justify-content:flex-end; }
.top-chip { font-size:11.5px; color:#334155; background:#fff; border:1px solid var(--line);
  padding:4px 10px; border-radius:7px; white-space:nowrap; }
.top-chip.live { color:#0E7490; border-color:#BAE6FD; background:#F0F9FF; font-weight:600; }
.top-chip.live::before { content:""; display:inline-block; width:6px; height:6px;
  border-radius:50%; background:#0E7490; margin-right:6px; vertical-align:middle; }

/* ---------- 页头 ---------- */
.page-head { display:flex; justify-content:space-between; align-items:flex-end; margin:4px 0 16px 0; }
.eyebrow { font-size:10.5px; letter-spacing:.16em; color:#94A3B8; font-weight:700; }
.page-head h1 { margin:6px 0 4px 0; font-size:25px; font-weight:700; color:var(--ink);
  letter-spacing:-.01em; }
.page-head p { margin:0; color:var(--muted); font-size:12.5px; }
.head-meta { color:#94A3B8; font-size:11.5px; }
.section { display:flex; align-items:center; gap:10px; margin: 24px 0 10px 0; }
.section .bar { width:4px; height:18px; background:var(--primary); border-radius:2px; }
.section .stitle { font-size:15px; font-weight:700; color:var(--ink); }
.section .ssub { font-size:11px; color:var(--muted); margin-top:1px; }

/* ---------- 卡片 ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background:#fff; border:1px solid var(--line); border-radius:14px;
  box-shadow:0 1px 2px rgba(15,23,42,.03), 0 10px 24px rgba(15,23,42,.04);
}
.card-head { display:flex; justify-content:space-between; align-items:center; margin-bottom:4px; }
.card-title { font-size:13px; font-weight:700; color:var(--ink); }
.card-hint { font-size:11px; color:#94A3B8; }

/* ---------- KPI ---------- */
.kpi { background:#fff; border:1px solid var(--line); border-radius:14px;
  padding:14px 15px 13px 15px; box-shadow:0 1px 2px rgba(15,23,42,.03); }
.kpi-top { display:flex; align-items:center; gap:8px; }
.kpi-icon { width:28px; height:28px; border-radius:8px; display:flex;
  align-items:center; justify-content:center; flex:0 0 28px; }
.kpi-label { font-size:11.5px; color:var(--muted); }
.kpi-value { font-size:24px; font-weight:700; color:var(--ink); margin:8px 0 1px 0;
  font-variant-numeric: tabular-nums; letter-spacing:-.02em; }
.kpi-sub { font-size:10.5px; color:#94A3B8; }

/* ---------- 表格 ---------- */
.table-wrap { overflow-x:auto; }
table.grid { width:100%; border-collapse:separate; border-spacing:0; font-size:12px; }
table.grid th { background:#F8FAFC; color:#475569; font-weight:600; font-size:11px;
  padding:9px 12px; text-align:left; border-bottom:1px solid var(--line);
  white-space:nowrap; position:sticky; top:0; }
table.grid th.num, table.grid td.num { text-align:right; font-variant-numeric: tabular-nums; }
table.grid td { padding:8px 12px; border-bottom:1px solid #F1F5F9; color:#1E293B; }
table.grid tbody tr:hover td { background:#F8FAFC; }
table.grid tr.high td { background:#FEF7F7; }
table.grid tr.warn td { background:#FFFAF2; }
table.grid tr.high:hover td { background:#FDEFEF; }
table.grid tr.warn:hover td { background:#FFF6E8; }
.dot { display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:7px; }
.badge { display:inline-block; padding:2px 8px; border-radius:6px; font-size:11px; font-weight:600; }
.b-high { background:#FEE2E2; color:#B91C1C; }
.b-warn { background:#FEF3C7; color:#B45309; }
.b-ok   { background:#DCFCE7; color:#15803D; }
.b-alert{ background:#B91C1C; color:#fff; }
.b-muted{ background:#F1F5F9; color:#64748B; }
.pchip { display:inline-block; min-width:24px; text-align:center; padding:1px 7px;
  border-radius:5px; background:#EEF2FF; color:#1D4ED8; font-weight:700; font-size:11.5px; }
.scorebar { display:inline-block; width:44px; height:4px; background:#EEF2F6;
  border-radius:2px; margin-left:8px; vertical-align:middle; overflow:hidden; }
.scorebar span { display:block; height:100%; border-radius:2px; }

/* ---------- 仪表盘 ---------- */
.gauge-flex { display:flex; align-items:center; justify-content:center; }
.gauge-meta { display:flex; justify-content:space-between; font-size:10.5px;
  color:#94A3B8; margin-top:-6px; }
.detail-foot { margin-top:10px; font-size:12px; color:#334155; }
.reason { display:flex; justify-content:space-between; padding:6px 0;
  border-bottom:1px solid #F1F5F9; font-size:12px; }
.reason b { color:var(--ink); font-variant-numeric: tabular-nums; }

/* ---------- 侧边栏 ---------- */
section[data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--line); }
section[data-testid="stSidebar"] .block-container { padding-top:1.1rem; }
.brand { display:flex; align-items:center; gap:10px; margin-bottom:14px; }
.brand-dot { width:34px; height:34px; border-radius:10px;
  background:linear-gradient(135deg,#0E2A47,#2E7789);
  display:flex; align-items:center; justify-content:center; color:#fff; font-size:16px; }
.brand-name { font-size:14px; font-weight:700; color:var(--ink); line-height:1.2; }
.brand-sub { font-size:10.5px; color:var(--muted); margin-top:2px; }
section[data-testid="stSidebar"] [role="radiogroup"] { gap:2px; }
section[data-testid="stSidebar"] [role="radiogroup"] label {
  padding:8px 10px; border-radius:8px; font-size:13px; color:#334155; cursor:pointer;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:#F1F5F9; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background:#EFF6FF; color:#1D4ED8; font-weight:600;
  box-shadow: inset 3px 0 0 #1D4ED8;
}
section[data-testid="stSidebar"] [role="radiogroup"] label > div > div:first-child {
  display:none;
}
.side-label { font-size:10.5px; font-weight:700; letter-spacing:.12em; color:#94A3B8;
  margin:14px 0 6px 0; }
.side-card { border:1px solid var(--line); border-radius:12px; padding:11px 12px; margin-bottom:8px; }
.model-row { display:flex; justify-content:space-between; align-items:center;
  font-size:11.5px; color:#334155; padding:3px 0; }
.model-row b { color:var(--ink); font-variant-numeric: tabular-nums; }
.tag { background:#EFF6FF; color:#1D4ED8; border-radius:5px; padding:1px 7px;
  font-size:10px; font-weight:700; }
.side-note { font-size:10.8px; color:var(--muted); line-height:1.65; }

/* ---------- 控件 ---------- */
div.stButton > button, div.stDownloadButton > button, div.stFormSubmitButton > button {
  border-radius:9px; border:1px solid #D8E0EA; background:#fff; color:#0F172A;
  font-weight:600; font-size:12.5px;
}
div.stButton > button:hover, div.stDownloadButton > button:hover,
div.stFormSubmitButton > button:hover { border-color:#1D4ED8; color:#1D4ED8; }
div.stFormSubmitButton > button { background:#1D4ED8; color:#fff; border-color:#1D4ED8; }
div.stFormSubmitButton > button:hover { background:#1E40AF; color:#fff; }
div[data-testid="stAlert"] { border-radius:10px; }
/* Streamlit 1.67 的 Material 图标字体在本机不可用时回退成文字，统一隐藏 */
[data-testid="stIconMaterial"] { display:none !important; }
[data-testid="stVerticalBlock"] { border-left:0 !important; }
[data-testid="stFileUploaderDropzone"] { background:#FAFBFC; border:1px dashed #CBD5E1;
  border-radius:10px; padding:14px 16px; }
[data-testid="stFileUploaderDropzoneInstructions"] { display:none; }
[data-testid="stFileUploaderDropzone"] button p { font-size:0; }
[data-testid="stFileUploaderDropzone"] button p::after {
  content:"选择 CSV 文件"; font-size:12.5px; color:#0F172A; font-weight:600; }
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChip"]) button[aria-label="Add files"] {
  display:none; }
[data-testid="stFileChip"] { background:#F1F5F9; border-radius:8px; }
div[data-baseweb="select"] > div { border-radius:9px; }
div[data-testid="stExpander"] details { border-radius:12px !important;
  border:1px solid var(--line) !important; background:#fff; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; }
.stTabs [data-baseweb="tab"] { border-radius:8px; padding:6px 12px; font-size:12.5px; }
</style>
""", unsafe_allow_html=True)


ICONS = {
    "activity": '<path d="M3 12h4l3-7 4 14 3-7h4"/>',
    "alert": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "eye": '<path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8S1 12 1 12z"/><circle cx="12" cy="12" r="3"/>',
    "pie": '<path d="M21.2 15.9A10 10 0 1 1 8 2.8"/><path d="M22 12A10 10 0 0 0 12 2v10z"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>',
    "shield": '<path d="M12 2 4 5v6c0 5 3.5 9.5 8 11 4.5-1.5 8-6 8-11V5l-8-3z"/><path d="m9 12 2 2 4-4"/>',
}


def icon(name, color, size=15):
    return ('<svg width="%d" height="%d" viewBox="0 0 24 24" fill="none" '
            'stroke="%s" stroke-width="1.9" stroke-linecap="round" '
            'stroke-linejoin="round">%s</svg>' % (size, size, color, ICONS[name]))


def topbar(threshold):
    st.markdown(
        '<div class="topbar"><div class="tb-left">'
        '<div class="mark"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
        'stroke="#fff" stroke-width="1.8" stroke-linejoin="round">'
        '<path d="M12 2 4 5v6c0 5 3.5 9.5 8 11 4.5-1.5 8-6 8-11V5l-8-3z"/>'
        '<path d="m9 12 2 2 4-4"/></svg></div>'
        '<div><div class="tb-name">银行交易风控助手</div>'
        '<div class="tb-sub">银行数据管理 · 结题演示</div></div></div>'
        '<div class="tb-right"><span class="top-chip">LightGBM v2 ×2</span>'
        '<span class="top-chip">告警阈值 %.2f</span>'
        '<span class="top-chip live">本地演示环境</span></div></div>' % threshold,
        unsafe_allow_html=True)


def page_head(title, desc, meta=""):
    st.markdown(
        '<div class="page-head"><div><div class="eyebrow">RISK MONITORING</div>'
        '<h1>%s</h1><p>%s</p></div><div class="head-meta">%s</div></div>'
        % (title, desc, meta), unsafe_allow_html=True)


def section(title, sub=""):
    st.markdown('<div class="section"><div class="bar"></div><div>'
                '<div class="stitle">%s</div><div class="ssub">%s</div></div></div>'
                % (title, sub), unsafe_allow_html=True)


def kpi(label, value, sub, icon_name, fg, bg):
    return ('<div class="kpi"><div class="kpi-top">'
            '<div class="kpi-icon" style="background:%s">%s</div>'
            '<div class="kpi-label">%s</div></div>'
            '<div class="kpi-value">%s</div><div class="kpi-sub">%s</div></div>'
            % (bg, icon(icon_name, fg), label, value, sub))


def badge(risk, label=None):
    cls = {"高风险": "b-high", "关注": "b-warn", "正常": "b-ok"}.get(risk, "b-muted")
    return '<span class="badge %s">%s</span>' % (cls, label or risk)


def score_cell(score, threshold, warn):
    color = RED if score >= threshold else (AMBER if score >= warn else GREEN)
    return ('<span class="num">%.4f</span>'
            '<span class="scorebar"><span style="width:%.0f%%;background:%s"></span></span>'
            % (score, min(score, 1.0) * 100, color))


def gauge_svg(score, threshold, color):
    r, cx, cy = 104, 130, 128
    length = math.pi * r
    dash = max(0.0, min(score, 1.0)) * length
    theta = math.pi * threshold
    tx1 = cx - (r - 13) * math.cos(theta)
    ty1 = cy - (r - 13) * math.sin(theta)
    tx2 = cx + 0.0 - (r + 13) * math.cos(theta)
    ty2 = cy - (r + 13) * math.sin(theta)
    return (
        '<svg width="270" height="160" viewBox="0 0 260 160">'
        '<path d="M26 128 A104 104 0 0 1 234 128" fill="none" stroke="#EEF2F6" '
        'stroke-width="16" stroke-linecap="round"/>'
        '<path d="M26 128 A104 104 0 0 1 234 128" fill="none" stroke="%s" '
        'stroke-width="16" stroke-linecap="round" stroke-dasharray="%.1f 999"/>'
        '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#0F172A" '
        'stroke-width="2" stroke-linecap="round"/>'
        '<text x="130" y="106" text-anchor="middle" font-size="34" font-weight="700" '
        'fill="%s" font-family="Segoe UI, Microsoft YaHei">%.4f</text>'
        '<text x="130" y="126" text-anchor="middle" font-size="10.5" fill="#94A3B8" '
        'font-family="Segoe UI, Microsoft YaHei">欺诈分数</text>'
        '<text x="22" y="150" font-size="10" fill="#94A3B8">0</text>'
        '<text x="238" y="150" text-anchor="end" font-size="10" fill="#94A3B8">1.0</text>'
        '<text x="130" y="150" text-anchor="middle" font-size="10" fill="#64748B">'
        '阈值 %.2f</text></svg>' % (color, dash, tx1, ty1, tx2, ty2, color, score, threshold))


def nav(bundle):
    with st.sidebar:
        st.markdown(
            '<div class="brand"><div class="brand-dot">🛡</div>'
            '<div><div class="brand-name">风控工作台</div>'
            '<div class="brand-sub">v2 模型 · 六页工作流</div></div></div>',
            unsafe_allow_html=True)
        page = st.radio("导航", PAGES, key="nav", label_visibility="collapsed")
        st.markdown('<div class="side-label">模型状态</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="side-card">'
            '<div class="model-row"><span>异常交易检测</span><span class="tag">LightGBM v2</span></div>'
            '<div class="model-row"><span>交易产品分类</span><span class="tag">LightGBM v2</span></div>'
            '<div class="model-row"><span>告警 / 关注</span><b>%.2f / %.2f</b></div>'
            '<div class="model-row"><span>输入特征</span><b>%d 列</b></div>'
            '</div>' % (bundle.threshold, bundle.warn_threshold, len(bundle.features)),
            unsafe_allow_html=True)
        st.markdown('<div class="side-label">支持格式</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="side-card"><div class="side-note">'
            '原始交易 CSV（8 个必填列）<br>或 422 列预处理 CSV<br>'
            '单文件 ≤ 20 万行 · UTF-8 / GBK</div></div>', unsafe_allow_html=True)
        st.caption("模型与预处理来自线A，校验与质量报告来自线B。")
    return page


def footer():
    st.markdown(
        '<div style="margin-top:28px;padding-top:14px;border-top:1px solid #E2E8F0;'
        'display:flex;justify-content:space-between;color:#94A3B8;font-size:10.5px;">'
        '<span>银行交易风控助手 · 线C 系统实现</span>'
        '<span>推理接口 A11 · 质量校验 B9 · 阈值来自模型产物</span></div>',
        unsafe_allow_html=True)
