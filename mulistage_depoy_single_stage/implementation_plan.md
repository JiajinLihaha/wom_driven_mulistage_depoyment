# AV多阶段部署+动态定价 代码结构设计

基于数学模型文档，使用 **Python + Gurobi** 实现一个4阶段自动驾驶车队部署与动态定价优化模型。网络规模：30个区域、64个时段。

## 整体架构

```
mulistage depoy first version-nolinear/
├── AV多阶段部署+动态定价数学模型.md   # 数学模型文档（已有）
├── config.py                          # 参数配置
├── data_generator.py                  # 虚拟数据生成
├── network.py                         # 时空扩展网络(TSEN)构建
├── demand.py                          # 需求模型（MNL + Bass扩散 + WOM口碑）
├── model.py                           # Gurobi优化模型构建与求解
├── main.py                            # 主程序入口
└── data/
    └── dummy_data.json                # 虚拟外部数据文件
```

## 求解策略

由于 MNL 选择模型引入了非线性（`exp` 函数使得需求 $D$ 是价格 $p$ 的非线性函数），采用**迭代线性化**方法：

1. **初始化**：给定初始价格，通过 MNL 计算初始需求
2. **求解LP/MIP**：固定需求 $D$，用 Gurobi 求解网络流 + 定价的线性化问题
3. **更新需求**：用新的定价重新计算 MNL 选择概率，更新需求
4. **收敛检查**：若目标值变化小于阈值则停止，否则返回步骤2
5. **跨阶段顺序求解**：阶段 $Z=1 \to 4$ 依次求解，每阶段结果作为下一阶段的输入（WOM、Bass、车队规模）

## 各模块说明

---

### [NEW] [config.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage%20depoy%20first%20version-nolinear/config.py)

集中管理所有模型参数：
- 网络参数：区域数 $N=30$、时段数 $T=64$、阶段数 $Z=4$
- 成本参数：车辆移动成本 $c_a$、车队固定成本 $c_v$
- 行为参数：MNL 效用系数 $\beta_1, \beta_2$、尺度参数 $\delta$
- Bass 参数：创新系数 $p$、模仿系数 $q$
- WOM 参数：$\lambda_1, \lambda_2$
- 定价范围：$P_{\min}, P_{\max}$
- 外部投入：$E_{give}^Z$
- 初始车队：$F_1$
- 求解参数：收敛阈值、最大迭代次数

---

### [NEW] [data_generator.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage%20depoy%20first%20version-nolinear/data_generator.py)

生成虚拟输入数据：
- OD 间行程时间矩阵 $\tau_{i,j}$
- 竞品平台效用 $V^o_{i,j,t,Z}$（外生参数）
- 初始市场容量 $M_{i,j,t}$
- 初始用户渗透量 $UN_{i,j,t,1}$
- 将数据保存为 JSON 文件并提供加载接口

---

### [NEW] [network.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage%20depoy%20first%20version-nolinear/network.py)

构建时空扩展网络 (TSEN)：
- 定义节点：时空节点 $(i, t)$、虚拟源点 SOURCE、虚拟汇点 SINK
- 定义弧：
  - **服务弧** $\mathcal{E}^M$：从 $(i,t)$ 到 $(j, t+\tau_{i,j})$，有收益
  - **调度弧** $\mathcal{E}^R$：空驶重定位弧
  - **等待弧**：从 $(i,t)$ 到 $(i,t+1)$，车辆原地等待
  - **源弧** $e^{SC}$：从 SOURCE 到 $(i,1)$
  - **汇弧** $e^{SK}$：从 $(i,T)$ 到 SINK
- 提供节点的入弧/出弧查询接口

---

### [NEW] [demand.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage%20depoy%20first%20version-nolinear/demand.py)

实现三个子模型：
- **Bass 扩散**：根据公式(14)(15)计算各阶段用户渗透量 $UN_{i,j,t,Z}$
- **WOM 口碑**：根据公式(13)计算阶段口碑 $WOM_Z^a$
- **MNL 选择**：根据公式(10)(11)(12)计算选择概率和需求 $D_{i,j,t,Z}$

---

### [NEW] [model.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage%20depoy%20first%20version-nolinear/model.py)

Gurobi 优化模型构建：
- **决策变量**：弧流量 $x_e$（整数）、定价 $p_{i,j,t,Z}$（连续）
- **目标函数**：最大化阶段利润 $E_Z$（公式2）
- **约束**：
  - 源点流出约束（公式3）
  - 需求上界约束（公式6，$D$ 作为参数传入）
  - 流平衡约束（公式7）
  - 总量守恒约束（公式8）
  - 定价区间约束（公式9）
- **迭代求解**：固定需求→优化→更新需求→检查收敛
- **跨阶段逻辑**：运力扩张约束（公式4）、车队转移（公式5）

---

### [NEW] [main.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage%20depoy%20first%20version-nolinear/main.py)

主程序流程：
1. 加载参数与数据
2. 构建时空网络
3. 按阶段 $Z=1 \to 4$ 顺序执行：
   - 计算 Bass 扩散更新 $UN$
   - 计算 WOM 口碑
   - 迭代求解当前阶段模型
   - 记录阶段结果
4. 汇总输出总利润与各阶段决策

---

### [NEW] [data/dummy_data.json](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage%20depoy%20first%20version-nolinear/data/dummy_data.json)

虚拟数据文件，包含行程时间矩阵、市场容量、竞品效用等初始数据。

---

## 验证计划

### 自动化测试
- 运行 `python main.py` 检查代码能否无报错执行完成
- 验证各模块 import 无错误：`python -c "import config; import network; import demand; import model"`

### 手动验证
- 检查虚拟数据文件 `data/dummy_data.json` 是否正确生成
- 检查各模块的类和函数签名是否完整覆盖数学模型中的所有公式
