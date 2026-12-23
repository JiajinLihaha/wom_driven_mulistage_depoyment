实验 1　部署方式与口碑反馈

先读 summary_zh.md 或打开 paper_tables.xlsx。各组均统计 12 季实际净利润。动态车队的信用额度为 3,000 万元，固定车队的信用额度为 8,000 万元。

tables/03 是方法内、相同额度的口碑开关比较。tables/04 是跨方法比较，同时改变了额度、部署方法与定价前瞻。固定车队的冠军仅在取得完整轨迹的已测候选中比较，未解决与未测规模均见 tables/06。

figures 提供 PNG、SVG 和 PDF。在含 Matplotlib 的 Python 环境运行 python plot_experiment.py 可从本目录 tables 重绘。 Excel 工作簿是已核实结果的静态摘录，CSV 保留完整字段及精度。provenance/selected_policy_sources.json 提供相对于项目根目录的选中策略、季度轨迹与矩阵位置。全部候选的大矩阵保存在原批次。
