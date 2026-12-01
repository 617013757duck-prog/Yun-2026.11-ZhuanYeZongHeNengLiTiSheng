# B9 质量报告与交接

实现为 [data_quality_report.py](data_quality_report.py)，固定契约为 [quality_report.schema.json](quality_report.schema.json)，版本 1.0.0，JSON Schema Draft 2020-12。只依赖 pandas、numpy，直接接收原始 DataFrame，不加载模型。

命令行从项目根目录运行 python 线B_数据处理与文档/data_quality_report.py --input 线B_数据处理与文档/fixtures/valid_raw.csv --output 质量报告.json。

页面中通过 importlib.util.spec_from_file_location 按文件路径加载该模块，执行 quality_report(df)，先显示报告，valid 为真后进入推理。执行 python 线B_数据处理与文档/test_data_quality_report.py 可运行回归检查，另需 jsonschema。例子见 [quality_report.example.json](quality_report.example.json)。

| 字段 | 含义 |
| --- | --- |
| schema_version / mode | 固定版本 1.0.0、raw 原始上传 |
| rows / valid | 原始总行数、是否无阻断错误 |
| error_count / invalid | 规则命中总次数及每错误码、每列汇总，不等同于坏行数 |
| errors / errors_truncated | 最多 100 条错误明细及是否截断 |
| missing_top | 已上传列缺失率 Top10，含缺失数和比例 |
| absent_optional_columns | 完全未提供的选填列，单独显示以免与已上传列混淆 |
| extra_columns | 不属于两张原表的额外列 |
| warnings | W01 缺失过半、W02 重复交易 ID、W03 均值漂移 |
| distribution | 五种产品的计数、当前占全部行数的比例、原始基线比例 |
| drift / baseline_id | 当前均值、基线均值、基线总体标准差、是否触发及基线标识 |

比例用 0–1 小数，前端格式化为百分比。产品缺失或非法时五类比例之和可能小于 1，界面保留这一差额。空表 missing_top 为空且 valid=false。输入不会被修改或去重。E06/E07 属于读取与模型加载错误，由 C/A 捕获；质量报告模块仅负责结构、字段和取值。

已交付 B6 四列完整字段说明、B7 可读规则与机器规则、B8 上传契约、B9 模块/schema/样例/测试、B10 结题数据章节。线 C 后续接入质量页面及 raw 入口，线 A 可接入 A12 输入监控。当前 C 的 processed 演示链路和 A 的五列最低要求与 B 的八列上传合同存在差异，详见 B8。
