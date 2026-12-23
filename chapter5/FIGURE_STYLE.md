# 第五章绘图规范（新对话先读这份）

更新：2026-12-06。样式代码在 `chapter5/plot_style.py`；每张图的具体决定和数值在根目录 `chapter5_decisions.md`。本文件只记可复用的规则和进度，与决定记录冲突时以日期较新的为准。

## 开始前

- **数据源（2026-12-06 用户确认）：只用 `Latest_Result/`。** 实验设定已改，所有实验都在重跑，新结果依次存入 `Latest_Result/experiments_N/`。`New_Result/` 和由它整理的 `outputs/NEW_trc_quarterly_research_data_20261103/` 都是旧设定的结果，不再使用。
- 新基准：信用额度 3000 万元，竞争价 10 元/15 分钟，口碑反馈阈值 85%（λ1=3，λ2=17），逐区域日初日末车数平衡，ADP 每个非末季度用一条车队价值曲线加下一季口碑项。
- 截至 2026-12-06 已有两个实验：
  - `experiments_1`：部署方式 × 口碑开关，场景 ID 为 ADP_ON / ADP_OFF / FIX_ON / FIX_OFF。12 季利润 8702.92 / 7640.39 / 5756.35 / 5168.92 万元，固定车队最优规模 469 / 364 辆。
  - `experiments_2`：三策略消融，GREEDY / ADP_CURVE / BASE。利润 2606.27 / 8347.25 / 8702.92 万元。
- 每个实验目录先读 `README.txt`（和 `summary_zh.md`），数据在 `tables/*.csv`。逐季表是 `02_quarterly_metrics.csv`；逐 OD 价格、服务量和车辆流在 `details/`。
- 新表的格式和旧长表不同：金额单位是元（画图时除以 1e6 得 million CNY），字段名不同（如 `actual_profit_yuan`、`service_rate` 为 0–1 的小数），场景 ID 也不同。`plot_style.py` 里的 `load_long`、`EXP_DIRS` 和 `SCEN` 的键仍按旧数据写，用新数据画图前要先改读数部分；样式函数（`setup_style`、`line_kw`、`legend_handles`、`save_fig`）可以直接沿用。
- 实验编号以 `Latest_Result` 为准，不一定和旧实验 1–5 一一对应（例如新 `experiments_2` 是消融实验，不是旧的 ADP 对贪心 × 口碑）。
- 每个脚本的流程：`setup_style()` → 读数据 → 画图 → `save_fig(fig, exp, name)`。输出 PDF、SVG 和 600 dpi PNG 到 `chapter5/figures/expN/`，并另存 `<name>_data.json` 供核对。
- 出图后先查看 PNG 的渲染效果（重叠、截断、图例位置），再复制到会话的 outputs 文件夹展示给用户。

## 版式

- 字体：Times 系衬线体，环境里没有 Times New Roman 时用 Liberation Serif；数学符号用 STIX。正文 8.5 号，面板标题 9 号，刻度 8 号。
- 坐标框四边都画，四边刻度朝内；只保留浅灰横向网格 `#E6E6E6`。
- 面板标题左对齐，写成 "(a) Cumulative net profit"；不加总标题。
- 图宽：双栏图 7.0–7.4 英寸，2×3 布局 10.5 英寸。量级不同的面板各用独立纵轴；纵轴上限要给图例留出空间。
- 季度横轴：刻度 1、3、5、7、9、12，范围 0.5–12.5，标签写 "Quarter"。

## 折线

- 线宽 1.0，标记大小 2.3，标记边宽 0.6。用户先后三次要求调细，不要再加粗。
- 最后一季不标数值。
- 零线、竞争价 10 元等参考线用灰色点线 `#8A8A8A`；"Competitor price" 写在线的上方、靠右。

## 柱状图

- 柱顶标数值：与正文、表格对照的主结果保留两位小数（如 134.76）；敏感性总图保留一位小数。
- 柱子不要深色边框，边框设为白色。
- 口碑关闭的柱子：浅色填充加白色斜线 `'///'`。图例色块的斜线颜色取自 edgecolor，所以这类图例条目要设 `edgecolor='white'`，否则图例里的斜线会变成深色，和柱子对不上。

## 配色

- 实验 1 的四个场景（`plot_style.SCEN`）：多阶段红 `#C44E4E`，固定车队蓝 `#346898`；口碑关闭用浅红 `#DC958F`、浅蓝 `#82A9CA`，配虚线和空心标记。
- 敏感性总图（实验 3、4、5 各一个面板）：黄 `#E0CFAB`、蓝 `#7F94B1`、绿 `#BCC9C2`，蓝色放中间。色值取自 Wang et al. (2026, TR-C 193) 的图 22。
- 单个实验内的参数扫描（如实验 3 的六个额度）：从浅到深的蓝色渐变 `#C6D5E5 #9CB8D4 #729BC3 #4A7EAF #2C619A #0D4580`，参数越大颜色越深。实验 3 曾试过黄色渐变，用户要求换回蓝色。

## 图例与用词

- 每条曲线单独列出完整名称，两列，放在图上方或最空的面板角落，不加边框：Multistage fleet, reputation on / Multistage fleet, reputation off / Fixed fleet, reputation on / Fixed fleet, reputation off（`legend_handles('full')`）。不要拆成"方法"和"口碑"两组，读者不易对应。
- 实验 1 的车队方法写 **Multistage fleet** 和 **Fixed fleet**（2026-12-08 由 Multi-stage 改为 Multistage fleet，与 Fixed fleet 对称），不写 ADP；口碑写 reputation on / off，不写 with reputation。标签定义在 `plot_style.SCEN` 和 `exp1_fig1_profit.py`（柱状图 Patch）、`exp1_figA1_price_heatmap.py`（面板标题）三处，改名要同步。表 1/表 2 的列名目前仍是 Multi-stage，用户此次只点名改图，未改表。
- 单位：金额 million CNY，价格 CNY/15 min，需求和服务量是每个代表日的请求数。
- 横轴用词：实验 3 写 "Initial capital budget (million CNY)"，取值 5–30；实验 4 写 "Competitor price (CNY/15 min)"；实验 5 写 "Reputation feedback threshold (%)"，面板标题 "Service quality standard sensitivity"。

## 选指标的做法

- 先列出候选指标和 Q1→Q12 的数值，由用户选定后再画。
- 所有曲线重叠、没有区分度的指标要换掉。例：实验 3 的满足率在 Q2–Q11 都是 100%，换成了潜在市场捕获率 Q/κ。
- 整体下降、不利于论述的指标不放逐季图，只在表里给末季值。例：实验 1 的平台份额。

## 表格

- 指标为行，场景为列，两级列头（Reputation on / off 之下各分 Multi-stage / Fixed fleet）；只放 12 季总量。
- 同时输出 Markdown、LaTeX（booktabs）和 CSV；表注写成脚本里的常量，和数字一起输出。

## 数据取舍（旧数据下的决定，换成新数据后需要重新确认）

- 旧实验 2（ADP 对贪心 × 口碑）暂不画，等新增实验结果后一起对比。
- 旧实验 3 不用 5000 万元组。
- 旧实验 4 中竞争价 10 元的点用 3000 万元基准场景，不用 5000 万元组。即敏感性图里基准点必须和主实验是同一次运行。

## 进度（2026-12-06）

实验 1 的五张图已用 `Latest_Result/experiments_1` 重画：`fig1_profit_and_capital`、`fig2_trajectories`、`fig3_demand`、`figA1_price_heatmap`、`figA2_fixed_search`。版式、配色、面板选择全部照搬旧图，只换数据和纵轴范围。新数值见 `chapter5_decisions.md` 的"新数据重画"一节。
- 热力图色标规则（2026-12-11）：少数格子远高于其余格子、共用色标让其他面板发淡时，做法是线性色标截顶（`extend='max'`），超限格涂最深色并用白字（5.5 pt）标整数百分比，不改用非线性或分面板归一。figA1 上限 25%。实验 4/5 价位热力图（`exp45_fig_price_heatmap.py`）目前仍是不截顶的线性色标。

- 表 1（`exp1_table1_annual.py`）已于 2026-12-06 换成新数据，并按用户要求扩成 22 行、分 Panel A/B/C 三栏，栏目标题单独占一行。输出 `tables/exp1/table1_totals.{md,tex,csv,json}`。
- 表 2（实验 2 消融，`exp2_table2_ablation.py`，2026-12-06 新建）：**三个策略为行、指标为列**，与表1 的方向相反，这是用户针对该表的指定。列分 12-quarter outcomes / Reputation at Q12 / Computation 三组。输出 `tables/exp2/table2_ablation.{md,tex,csv,json}`。
- 表格方向不是全章统一的：实验 1 的表1 为"指标为行、场景为列"（四个场景），实验 2 的表2 为"策略为行、指标为列"（三个策略）。新建表格前先问用户要哪个方向。
- 还没换数据的旧脚本：`exp1_figA3_unit_economics.py`（每车日经济性），仍在读 `New_Result`，跑之前要先改 `load_long` 为 `load_latest`。
- 表格分栏的实现：`PANELS` 常量列出三栏及各栏的行，Markdown 用 `| **栏名** | | | | |` 占一行，LaTeX 用 `\multicolumn{5}{l}{\textit{栏名}}` 加 `\addlinespace\midrule` 分隔，CSV 多一列 `panel`。LaTeX 的列标签里百分号要转义成 `\%`，否则整行被注释掉；负号写 `$-$`。
- 实验 3、4、5 的敏感性图已于 2026-12-11 用 `Latest_Result/experiments_3/4/5` 重画：`figures/exp345/fig_sensitivity_profit`（三面板柱状图）和 `figures/exp3/fig_exp3_trajectories`（2×3 逐季轨迹）。两个脚本都改为从 totals / quarterly 表读数，不再手写常量。实验 3 现在是 4–12 M 五档，不是旧的 5–30 M 六档。
- 利润类纵轴统一写 "Total profit (million CNY)"，季度利润写 "Quarterly profit"，不用 "net" 和 "Cumulative profit"（用户 2026-12-06、12-11 两次要求）。
- 数据读取：`plot_style.load_latest(exp, table)` 按表名后缀匹配 `Latest_Result/experiments_N/tables/*.csv`（如 `'quarterly_metrics'` 命中 `02_quarterly_metrics.csv`）；`capsule_paths(exp)` 从 `provenance/selected_policy_sources.json` 取四个场景的 12 份季度矩阵 `q01–q12.npz`，用来算潜在市场 κ 和价位分布。`load_long` 保留给未改的旧脚本。
- 矩阵口径：`od` 是平台需求、`potential_demand` 是 κ、`prices` 是报价网格；服务量要按 `arc_meta[:,1]==0`（service 弧）把 `flows` 累加到 (起点, 终点, 出发时刻)。已核验由矩阵重算的 D、Q、服务加权均价与 `02_quarterly_metrics.csv` 完全一致，价位分布与实验 2 的表 09 一致（BASE 即 ADP_ON 同一次运行）。
- 待用户手动删除的旧文件：`fig1_total_profit.*`、`fig3_demand_share.*`、`table1_annual_economics.*`、`table1_panel_b.json`。
