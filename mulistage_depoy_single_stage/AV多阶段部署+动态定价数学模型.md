### 1. 目标函数 (Objective Function)

该模型旨在最大化单个阶段内的运营利润：

$$
\max \quad \mathcal{J} = E_1 \tag{1}
$$

> **说明：** 目标为最大化单阶段净利润（此处以阶段 1 为例），即 $E_1$。

---

### 2. 时空网络运营约束 (TSEN Constraints)

此部分描述了底层自动驾驶车队的物理流向、收益计算及车队扩张限制：

$$
E_Z = \sum_{e \in \mathcal{E}_Z^M} (p_{i,j,t,Z} \cdot \tau_{i,j} \cdot x_e) - \sum_{e \in \mathcal{E}_Z^{M,R}} c_a \cdot x_e - c_v \cdot F_Z \quad \forall Z \tag{2}
$$

> **说明：** 计算阶段 $Z$ 的运营利润，由订单收入减去车辆移动成本（含调度）及车队固定持有成本组成。

$$
\sum_{i=1}^{N} x_{e_{i,1,Z}^{SC}} = F_Z, \quad \forall Z, i \in \mathcal{N} \tag{3}
$$

> **说明：** 阶段起始约束，要求时空网络源点流出的总车辆数等于该阶段部署的车队总规模 $F_Z$。

$$
B_Z = (B_{Z-1} - c_v \Delta F_{Z-1}) + E_{Z-1} + E_{give}^Z, \quad \forall Z \in \{2,3,4\}, \quad B_1 = E_{give}^1 \tag{4}
$$

> **说明：** 资金状态转移方程。$B_Z$ 表示第 $Z$ 阶段初的可用总资金：$(B_{Z-1} - c_v \Delta F_{Z-1})$ 为上一阶段的资金剩余，$E_{Z-1}$ 为上一阶段的运营盈利，$E_{give}^Z$ 为本阶段新增外部投资。初始条件 $B_1 = E_{give}^1$。

$$
\Delta F_Z \le \frac{B_Z}{c_v}, \quad \forall Z \in \{1,2,3,4\} \tag{5}
$$

> **说明：** 运力扩张约束，当前阶段新增部署车辆数 $\Delta F_Z$ 受限于当前阶段初的可用总资金 $B_Z$。由于 $\Delta F_Z$ 在变量定义域中已定义为正整数，求解器会自动处理整数约束。

$$
F_Z = F_{Z-1} + \Delta F_Z, \quad \forall Z \in \{1,2,3,4\}, \quad F_0 = 0 \tag{6}
$$

> **说明：** 车队规模状态转移方程对所有阶段统一适用；当 $Z=1$ 时自动退化为 $F_1 = F_0 + \Delta F_1$，且由初始条件 $F_0=0$ 给出第一阶段基准。

$$
x_{e_{i,j,t,Z}^M} \le D_{i,j,t,Z}, \quad \forall e \in \mathcal{E}_Z^M \tag{7}
$$

> **说明：** 需求覆盖约束，服务弧上的实际流量（接单量）不得超过平台在该时空点的预测需求量。

$$
\sum_{e \in \mathcal{E}_{i,j,Z}^{-}} x_e - \sum_{e \in \mathcal{E}_{i,j,Z}^{+}} x_e = 0, \quad \forall i \in \mathcal{N} , t \in \mathcal{T}, z \in \mathcal{Z} \tag{8}
$$

> **说明：** 时空流平衡约束，确保每个时空节点 $v$ 的车辆流入量与流出量相等。

$$
\sum_{i=1}^{N} x_{e_{i,1,Z}^{SC}} = \sum_{i=1}^{N} x_{e_{i,T,Z}^{SK}}, \quad \forall Z \tag{9}
$$

> **说明：** 总量守恒约束，确保阶段开始时投入的车辆与阶段结束时回收的车辆总数一致。

$$
P_{\min}^Z \le p_{i,j,t,Z} \le P_{\max}^Z, \quad \forall i, j, t, Z \tag{10}
$$

> **说明：** 定价区间约束，限制动态定价在合理的市场价格范围内波动。

---

### 3. 需求选择与口碑模型 (Discrete Choice & WOM)

此部分刻画了用户行为对定价和口碑的微观响应：

$$
V_{i,j,t,Z}^a = \beta_1 p_{i,j,t,Z} \cdot \tau_{i,j} + \beta_2 WOM_Z^a \tag{11}
$$

> **说明：** 本平台 AV 服务的确定性效用函数，由行程总价（单价$\times$时长）和平台口碑共同决定。

$$
P_{i,j,t,Z} = \frac{\exp(\delta V_{i,j,t,Z}^a)}{\exp(\delta V_{i,j,t,Z}^a) + \exp(\delta V_{i,j,t,Z}^o)} \tag{12}
$$

> **说明：** 采用 Multinomial Logit (MNL) 模型计算用户在竞争环境下的平台选择概率。

$$
D_{i,j,t,Z} = UN_{i,j,t,Z} \cdot P_{i,j,t,Z} \tag{13}
$$

> **说明：** 本平台实际潜在需求量，由该时空点使用 AV 的总用户群与选择概率相乘得出。

$$
WOM_Z^a = WOM_{Z-1}^a + \left[ \lambda_1 \sum_{e \in \mathcal{E}_{Z-1}^M} x_e - \lambda_2 \sum_{i,j,t} (D_{i,j,t,Z-1} - x_{e_{i,j,t,Z-1}^M}) \right], \quad \forall Z \in \{2,3,4\}, \quad WOM_1^a = 0 \tag{14}
$$

> **说明：** 口碑状态转移方程。$WOM_{Z-1}^a$ 为上一阶段继承的口碑基数，中括号内为上一阶段的口碑增量（由服务完成量的正反馈与未满足需求的负惩罚计算得出）。初始条件 $WOM_1^a = 0$。

---

### 4. 市场扩散模型 (Bass Diffusion)

此部分描述了 AV 技术在市场中的宏观渗透过程：

$$
\Delta UN_{i,j,t,Z} = \left( p + q \frac{UN_{i,j,t,Z-1}}{M_{i,j,t}} \right) (M_{i,j,t} - UN_{i,j,t,Z-1}) \tag{15}
$$

> **说明：** Bass 扩散方程，描述新用户增长受创新（$p$）和模仿（$q$）效应驱动。

$$
UN_{i,j,t,Z} = UN_{i,j,t,Z-1} + \Delta UN_{i,j,t,Z} \tag{16}
$$

> **说明：** 阶段间用户渗透总量的迭代公式。

---

### 5. 变量定义域 (Variable Domains)

$$
F_Z, x_e \in \mathbb{N}^+; \quad D_{i,j,t,Z} \ge 0; \quad p_{i,j,t,Z} \in \mathbb{R}^+ \tag{17}
$$

> **说明：** 决策变量的取值范围约束，确保车辆数、流量为正整数，定价和需求为非负实数。



##  **附1：效用变形**

这段代码是 **多项 Logit 模型 (Multinomial Logit Model, MNL)** 在只有**两个选项**（即“选择你的平台”和“选择其他/竞品”）时的简化数学实现。

这种写法非常巧妙地将复杂的公式转换成了标准的 **Sigmoid 激活函数**。

### 1. 标准 MNL 公式

通常，MNL 模型中选择某个平台 $a$ 的概率计算公式为： $$P_a = \frac{e^{\delta \cdot V_a}}{e^{\delta \cdot V_a} + e^{\delta \cdot V_o}}$$ 其中：

- $V_a$: 是你平台的效用（Utility）。
- $V_o$: 是竞品或外部选项（Outside option）的效用。
- $\delta$ (`DELTA`): 是比例参数（Scale parameter），用来调节用户对效用差异的敏感程度。

### 2. 数学推导（为什么变简单了）

为了计算方便，我们把分子分母同时除以 $e^{\delta \cdot V_a}$： $$P_a = \frac{\frac{e^{\delta \cdot V_a}}{e^{\delta \cdot V_a}}}{\frac{e^{\delta \cdot V_a}}{e^{\delta \cdot V_a}} + \frac{e^{\delta \cdot V_o}}{e^{\delta \cdot V_a}}}$$ $$P_a = \frac{1}{1 + e^{\delta \cdot V_o - \delta \cdot V_a}}$$ $$P_a = \frac{1}{1 + e^{-\delta(V_a - V_o)}}$$

这就是你在代码中看到的：

1. `diff = DELTA * (V_a - V_o)`：计算效用差。
2. `prob = 1.0 / (1.0 + np.exp(-diff))`：计算最终概率。

### 3. 为什这样写？（三个核心优点）

1. **数值稳定性（Numerical Stability）**： 直接计算 $e^{\delta \cdot V_a}$ 非常危险。如果 $V_a$ 的值很大（比如 1000），$e^{1000}$ 会导致计算机算力溢出（Overflow），得到 `inf`。 而使用 `1 / (1 + exp(-diff))` 的形式，当 `diff` 很大时，`exp(-diff)` 会趋近于 0，结果趋近于 1，不会溢出报错。
2. **计算效率**： 原本需要计算两次指数函数（$e^{V_a}$ 和 $e^{V_o}$），现在只需要计算一次（$e^{-diff}$），在处理大规模矩阵（如你的 $N \times N \times T$）时，速度更快。
3. **Sigmoid 形式的直观意义**： 这在机器学习中也叫 Logistic 函数。它保证了：
   - 如果 $V_a > V_o$，概率大于 0.5。
   - 如果 $V_a \gg V_o$，概率逼近 1。
   - 如果 $V_a = V_o$，概率恰好是 0.5。

### 总结

你这段代码是 **“二选一模型”的高端写法**。它不仅在数学上等价于经典的 MNL 模型，而且更健壮、运行更快，能完美模拟消费者在“你的平台”和“其他选项”之间的权衡。
