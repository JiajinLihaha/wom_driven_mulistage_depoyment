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
E_Z = \sum_{e \in \mathcal{E}_Z^M} (p_{i,j,t,Z} \cdot \tau_{i,j} \cdot x_e) - \sum_{e \in \mathcal{E}_Z^{R}} c_a \cdot x_e - c_{buy} \cdot F_Z +c_{sell} \cdot F_Z\quad \forall Z \tag{2}
$$

> **说明：** 计算阶段 $Z$ 的运营利润，由订单收入减去车辆移动成本（含调度）及车队固定持有成本组成。

$$
\sum_{i=1}^{N} x_{e_{i,1,Z}^{SC}} = F_Z, \quad \forall Z, i \in \mathcal{N} \tag{3}
$$

> **说明：** 阶段起始约束，要求时空网络源点流出的总车辆数等于该阶段部署的车队总规模 $F_Z$。

$$
B_Z = (B_{Z-1} - c_v \Delta F_{Z-1}) + E_{Z-1} + E_{give}^Z, \quad \forall Z \in \{2,3,4\}, \quad B_1 = E_{give}^1 \tag{4}
$$

> **说明：** ！！这里存在错误，车队成本重复减去了两次。
> 资金状态转移方程。$B_Z$ 表示第 $Z$ 阶段初的可用总资金：$(B_{Z-1} - c_v \Delta F_{Z-1})$ 为上一阶段的资金剩余，$E_{Z-1}$ 为上一阶段的运营盈利，$E_{give}^Z$ 为本阶段新增外部投资。初始条件 $B_1 = E_{give}^1$。

$$
c_vF_Z≤B_Z \quad|\quad \Delta F_Z \le \frac{B_Z}{c_v}, \quad \forall Z \in \{1,2,3,4\} \tag{5}
$$

> **说明：** ！！此外到底是一次性车队购入，还是按天计算车队成本。
> 运力扩张约束，当前阶段新增部署车辆数 $\Delta F_Z$ 受限于当前阶段初的可用总资金 $B_Z$。由于 $\Delta F_Z$ 在变量定义域中已定义为正整数，求解器会自动处理整数约束。

$$
ΔF_Z=F_Z−F_{Z−1} \quad | \quad F_Z = F_{Z-1} + \Delta F_Z, \quad \forall Z \in \{1,2,3,4\}, \quad F_0 = 0 \tag{6}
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
V_{i,j,t,Z}^a = \beta_1 p_{i,j,t,Z} \cdot \tau_{i,j} + \beta_2 WOM_Z^a  \tag{11}
$$

> **说明：** 本平台 AV 服务的确定性效用函数，由行程总价（单价$\times$时长）和平台口碑共同决定。

$$
P_{i,j,t,Z} = \exp(\delta V_{i,j,t,Z}^a) \tag{12}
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

这是个很好的问题。让我直接分析 $\Delta t = 1$ 的合理性问题。

## $\Delta t = 1$ 的问题分析

### 确定性Bass模型：问题不大

你当前的确定性离散化：

$$\Delta UN = \left(p + q\frac{UN}{M}\right)(M - UN) \cdot \underbrace{\Delta t}_{=1}$$

$\Delta t = 1$ 本身不是错误——它只意味着 $p = 0.03, q = 0.20$ **被视为"每阶段"（每90天）的系数**。只要参数校准和时间单位一致，确定性模型的结果不受影响。而且由于 Bass 模型天然有界（$UN \leq M$），不会出现数值发散。

### 随机Bass模型：**确实有问题**

当加入噪声后，$\Delta t$ 的大小直接影响精度和稳定性：

$$N_{t+1} = N_t + \text{drift} \cdot \Delta t + \sigma N_t \cdot \sqrt{\Delta t} \cdot \epsilon$$

**$\Delta t = 1$ 时的问题：**

| 问题                     | 说明                                                         |
| :----------------------- | :----------------------------------------------------------- |
| **Euler-Maruyama精度差** | 该格式的强收敛阶为 $O(\sqrt{\Delta t})$，$\Delta t = 1$ 时误差最大 |
| **噪声过大**             | $\sqrt{\Delta t} = 1$，意味着噪声项为 $\sigma N \cdot \epsilon$。若 $\sigma = 0.05$，一次扰动可达 $\pm 5%N$（实际 $2\sigma$ 范围可达 $\pm 10%$） |
| **频繁截断产生偏差**     | 大噪声使 $N$ 更容易越界到 $[0, M]$ 之外，`clip` 截断会系统性地偏移分布的均值 |
| **单步无法捕捉路径依赖** | SDE的路径性质很重要——一大步和多小步的结果分布是不同的        |

**直观理解**：把90天的随机波动浓缩成一次抽签，还是分成多次小波动逐步演化，在SDE中会得到不同的概率分布。

### 推荐做法：阶段内引入子步细分

每个阶段（90天）内部做 $K$ 个子步，令 $dt = 1/K$：

```
python





def compute_bass_diffusion(self, stage: int, n_substeps: int = 10) -> None:

    """带子步细分的随机Bass扩散"""

    dt = 1.0 / n_substeps

    sqrt_dt = np.sqrt(dt)

    

    UN_curr = self.UN.copy()

    

    for _ in range(n_substeps):

        with np.errstate(divide="ignore", invalid="ignore"):

            ratio = np.where(self.M > 0, UN_curr / self.M, 0.0)

        

        # 漂移项 × dt

        drift = (BASS_P + BASS_Q * ratio) * (self.M - UN_curr) * dt

        

        # 扩散项 × √dt（仅 σ > 0 时）

        if BASS_SIGMA > 0:

            noise = BASS_SIGMA * UN_curr * sqrt_dt * self.rng.standard_normal(UN_curr.shape)

        else:

            noise = 0.0

        

        UN_curr = np.clip(UN_curr + drift + noise, 0.0, self.M)

    

    self.UN = UN_curr
```

**关键点**：

- **漂移项**乘以 $dt = 1/K$（每子步只推进一小段）
- **噪声项**乘以 $\sqrt{dt} = 1/\sqrt{K}$（布朗运动的标准缩放）
- 总效果：$K$ 个子步的漂移加起来 = 原来的 $\Delta t = 1$ 漂移量；但噪声分布更精确
- 当 $\sigma = 0$ 时，$K$ 个子步的确定性漂移总和与单步结果几乎相同（仅有小的非线性离散误差），不影响原模型

> **$K$ 取多少？** 一般 $K = 10 \sim 20$ 就足够了。可以做收敛性验证：对比 $K = 10$ 和 $K = 50$ 的输出分布，若差异很小说明已收敛。计算开销可忽略（只是numpy数组运算，相比MILP求解几乎为零）。

是否需要我直接把这个子步细分方案实现到代码里？
