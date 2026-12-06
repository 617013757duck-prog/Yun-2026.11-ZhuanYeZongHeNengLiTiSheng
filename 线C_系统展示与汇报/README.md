# 线C · 系统展示与汇报

对应任务：**C1 汇报 PPT、C2 演示系统、C3 告警展示、C4 讲稿、C6–C12 结题交付**。

> **演示地址：http://localhost:8501**（局域网：`http://本机IP:8501`）
> 双击 `启动演示.bat` 启动；也可双击 `打开演示网页.url`。

## 系统概览

「银行交易风控助手」是一个六页 Streamlit 工作台，覆盖从数据上传到告警处置的完整流程：

| 页面 | 功能 |
| --- | --- |
| 概览 | 项目说明、关键指标、快速入口 |
| 批量检测 | 原始/预处理 CSV 上传、多文件、质量报告、筛选排序分页、CSV/Excel 导出 |
| 单笔录入 | 分组表单、默认值、三档预设、仪表盘、Top3 判定原因 |
| 告警中心 | 等级/分数筛选、Top10、明细下钻、处置标记、导出 |
| 模型说明 | v2 指标、模型选型、训练/消融/校准/时间外推图表 |
| 使用说明 | 三步上手、E01–E07 错误码、字段与局限 |

## 目录结构

| 文件 | 说明 |
| --- | --- |
| `streamlit_app.py` | 六页应用主体 |
| `ui.py` | 设计令牌、CSS 与可复用组件 |
| `data_layer.py` | A11 推理接口与 B9 质量报告适配层（前端不直接读模型） |
| `demo_cli.py` | 命令行自测（原始/预处理自动识别） |
| `fixtures/single_presets.csv` | 正常/关注/高风险三档单笔预设 |
| `C3_告警展示设计.md` | 风险分级、展示规范、验收清单 |
| `C4_汇报讲稿.md` | 结题演示讲稿、操作脚本、Q&A |
| `C6_前端设计说明.md` | 信息架构、视觉规范、交互与状态设计 |
| `部署说明.md` | C11 部署、局域网访问、故障排查 |
| `requirements.txt` | 依赖清单 |
| `截图/` | 运行截图 |

结题 PPT 与讲稿位于项目根目录：`《专综》结题汇报-基于AI的银行数据管理.pptx`、`结题讲稿与演示脚本.md`。

## 运行方式

方式一（推荐）：双击 `启动演示.bat`。

方式二（`uv`）：

```powershell
uv run --no-project --with streamlit==1.67.0 --with pandas --with numpy --with lightgbm --with openpyxl `
  streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 8501
```

方式三（已有 Python 环境）：

```powershell
pip install -r requirements.txt
streamlit run streamlit_app.py
```

无界面自测：

```powershell
uv run --no-project --with pandas --with numpy --with lightgbm python demo_cli.py
```

## 输入格式

### 原始交易 CSV（最少 8 列）

`TransactionID, TransactionAmt, TransactionDT, ProductCD, card1, card4, card6, addr1`

- 其余特征缺失时由 A11 按训练集填充值补齐；
- 上传前经 B9 校验：E01 缺列、E02 类型、E03 越界、E04 空表、E05 超 20 万行；
- 类别值必须是训练映射中的取值（如 card4：visa / mastercard / discover / american express / Unknown）。

### 预处理 CSV

422 列模型特征，表头与 `inference_api.load().features` 一致；适合线A/线B 直接交接的数据。

两种格式都支持 UTF-8 / GBK，单文件上限 20 万行。

## 模型接口

| 任务 | 模型文件 | 输出 | 判定 |
| --- | --- | --- | --- |
| 异常交易检测 | `lgbm_fraud_final.txt` | 欺诈分数 0–1 | ≥0.17 高风险；0.08–0.17 关注；<0.08 正常 |
| 交易产品分类 | `lgbm_product_classifier_final.txt` | 5 类概率 | argmax → C / H / R / S / W |

- 阈值来自 `metrics_fraud_final.json` 的 `thresholds` 与 `tuned_threshold`，前端不硬编码。
- 推理统一走线A **A11** `inference_api`：`predict_batch` / `predict_one` / `quality_report`。
- 原始上传校验统一走线B **B9** `data_quality_report.quality_report`。

## 验收情况

- [x] 六页导航与完整流程（C6）
- [x] 原始/预处理上传、多文件、质量报告（C7）
- [x] 结果筛选、排序、分页、CSV/Excel 导出（C8）
- [x] 单笔录入：默认值、校验、仪表盘、Top3、三档预设（C9）
- [x] 告警中心：筛选、下钻、处置标记、导出（C10）
- [x] 依赖锁定、启动脚本、局域网访问说明（C11）
- [x] 结题 PPT、讲稿、演示脚本、Q&A（C12）
- [x] 10 行样例逐行输出产品与风险等级
- [x] 缺列/空表等错误码可复现

## 说明

- 样例与真实标签仅用于功能核对，不代表模型整体性能。
- 按时间切分外推、重校准阈值后 F1 约 53.62%（AUC 0.9002），与随机留出集的 81.99% 有差距，模型说明页已如实展示。
