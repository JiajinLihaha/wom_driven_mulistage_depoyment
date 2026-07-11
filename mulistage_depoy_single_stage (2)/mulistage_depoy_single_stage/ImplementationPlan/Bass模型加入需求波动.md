# Luo et al. (2019) 随机Bass扩散模型分析与项目融入方案

## 1. 论文核心做法：给Bass模型加入几何布朗运动噪音

### 1.1 原始确定性Bass模型（DOI模型）

标准Bass扩散模型的ODE形式：

$$
\frac{dN(t)}{dt} = \left(a + b\frac{N(t)}{M(t)}\right)(M(t) - N(t))
$$

其中：
- $N(t)$：时刻 $t$ 的累计采纳者数量（对应项目中的 `UN`）
- $M(t)$：市场总容量
- $a$：创新系数（对应 `BASS_P`）
- $b$：模仿系数（对应 `BASS_Q`）

### 1.2 论文的随机化方法：几何布朗运动扩散项

论文**公式(1)**将确定性Bass模型扩展为**随机微分方程(SDE)**：

$$
dN(t) = \underbrace{\left(a + b\frac{N(t)}{M(t)}\right)(M(t) - N(t))}_{\text{漂移项(drift)}} \cdot dt + \underbrace{\sigma N(t)}_{\text{扩散项(diffusion)}} \cdot dB(t) \tag{1}
$$

其中：
- **漂移项（drift）**：与原始确定性Bass模型完全相同
- **扩散项（diffusion）**：$\sigma N(t) \cdot dB(t)$
  - $\sigma$：**常数波动率（constant volatility）**，控制噪声强度
  - $B(t)$：**标准布朗运动（Wiener过程）**，$dB(t) \sim \mathcal{N}(0, dt)$
  - $N(t)$：**与当前采纳量成比例的噪声幅度**（几何布朗运动特征）

> [!IMPORTANT]
> **关键设计选择**：噪声项是 $\sigma N(t) dB(t)$ 而非 $\sigma dB(t)$。这意味着：
> - 采纳量越大，绝对噪声越大（但相对波动率 $\sigma$ 恒定）
> - 采纳量为0时，噪声为0（新市场起步阶段是确定性的）
> - 这与金融中的几何布朗运动（GBM）思路一致
> - 论文指出：**随着时间跨度增长，不确定性会累积加剧**

### 1.3 论文中的数值离散化

对于离散时间步 $\Delta t$，Euler-Maruyama格式：

$$
N_{t+1} = N_t + \left(a + b\frac{N_t}{M_t}\right)(M_t - N_t) \cdot \Delta t + \sigma N_t \cdot \sqrt{\Delta t} \cdot \epsilon_t
$$

其中 $\epsilon_t \sim \mathcal{N}(0, 1)$ 为标准正态随机变量。

---

## 2. 你的项目现状分析

### 2.1 当前Bass扩散实现

在 [demand.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage_depoy_single_stage/demand.py#L38-L50) 中的 `compute_bass_diffusion` 方法：

```python
def compute_bass_diffusion(self, stage: int) -> None:
    UN_prev = self.UN.copy()
    ratio = np.where(self.M > 0, UN_prev / self.M, 0.0)
    delta_UN = (BASS_P + BASS_Q * ratio) * (self.M - UN_prev)  # 纯确定性
    delta_UN = np.maximum(delta_UN, 0.0)
    self.UN = np.minimum(UN_prev + delta_UN, self.M)
```

对应数学公式（[公式15-16](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage_depoy_single_stage/MathModel/纯数学公式.md#L57-L63)）：

$$
\Delta UN_{i,j,t,Z} = \left(p + q\frac{UN_{i,j,t,Z-1}}{M_{i,j,t}}\right)(M_{i,j,t} - UN_{i,j,t,Z-1})
$$

### 2.2 关键差异

| 特征 | 论文 Luo(2019) | 你的项目 |
|------|---------------|---------|
| Bass模型 | 连续时间SDE | 离散阶段差分 |
| 噪声 | $\sigma N(t) dB(t)$ | 无（确定性） |
| 时间步长 | 连续 $dt$ | 每阶段 $\Delta t = 1$（隐含） |
| 索引维度 | 标量 $N(t)$ | 三维矩阵 $UN_{i,j,t}$ |
| 求解框架 | 随机微分博弈 | MILP + ADP |

---

## 3. 融入方案

### 3.1 数学公式修改

将公式(15-16)修改为随机版本：

$$
\Delta UN_{i,j,t,Z} = \left(p + q\frac{UN_{i,j,t,Z-1}}{M_{i,j,t}}\right)(M_{i,j,t} - UN_{i,j,t,Z-1}) + \sigma \cdot UN_{i,j,t,Z-1} \cdot \epsilon_{i,j,t,Z} \tag{15'}
$$

$$
UN_{i,j,t,Z} = \text{clip}\left(UN_{i,j,t,Z-1} + \Delta UN_{i,j,t,Z},\; 0,\; M_{i,j,t}\right) \tag{16'}
$$

其中 $\epsilon_{i,j,t,Z} \sim \mathcal{N}(0, 1)$ 独立同分布。

> [!NOTE]
> **关于 $\Delta t$**：在你的项目中，每个阶段代表一个时间单位（`DAYS_PER_STAGE = 90` 天），Bass公式的 $\Delta t$ 已隐含为1。如果需要更精细的控制，可以引入显式的 $\Delta t$ 参数，令噪声项为 $\sigma \cdot UN \cdot \sqrt{\Delta t} \cdot \epsilon$。但鉴于当前阶段步长为1，$\sqrt{\Delta t} = 1$，所以直接用 $\sigma \cdot UN \cdot \epsilon$ 即可。

### 3.2 代码修改点

#### 修改1：[config.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage_depoy_single_stage/config.py) — 新增波动率参数

```python
# ==================== Bass 扩散参数 ====================
BASS_P = 0.03           # 创新系数 p
BASS_Q = 0.20           # 模仿系数 q
BASS_SIGMA = 0.05       # 扩散噪声波动率 σ（新增）
```

> [!TIP]
> $\sigma$ 的典型取值范围建议 0.01~0.15。Luo(2019)论文中使用的值可根据实际AV市场数据校准。$\sigma = 0$ 时退化回确定性模型，方便对比验证。

#### 修改2：[demand.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage_depoy_single_stage/demand.py) — `compute_bass_diffusion` 加入噪声

```python
from config import (
    N_REGIONS, T_PERIODS,
    BETA_1, BETA_2, DELTA,
    BASS_P, BASS_Q, BASS_SIGMA,  # 新增 BASS_SIGMA
    LAMBDA_1, LAMBDA_2,
)

class DemandModel:
    def __init__(self, data: dict, rng: np.random.Generator = None):
        # ... 现有代码 ...
        # 新增：随机数生成器（可控种子，便于复现）
        self.rng = rng if rng is not None else np.random.default_rng()

    def compute_bass_diffusion(self, stage: int) -> None:
        UN_prev = self.UN.copy()
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(self.M > 0, UN_prev / self.M, 0.0)
        
        # 漂移项（原有确定性部分）
        drift = (BASS_P + BASS_Q * ratio) * (self.M - UN_prev)
        
        # 扩散项（新增布朗运动噪声）
        if BASS_SIGMA > 0:
            noise = BASS_SIGMA * UN_prev * self.rng.standard_normal(UN_prev.shape)
        else:
            noise = 0.0
        
        delta_UN = drift + noise
        delta_UN = np.maximum(delta_UN, -UN_prev)  # 防止 UN 变负
        
        self.UN = np.clip(UN_prev + delta_UN, 0.0, self.M)
```

### 3.3 对ADP训练框架的影响

> [!WARNING]
> **这是最重要的设计决策**：加入随机性后，每次前向求解（forward pass）在相同决策下会产生不同的需求轨迹。这对ADP框架有本质影响。

#### 方案A：**样本平均近似（Sample Average Approximation, SAA）**

每次ADP迭代采一条随机轨迹（当前 `_forward_pass` 已是单轨迹），依靠多次迭代的随机采样来逐步逼近期望值。

- **优点**：改动最小，只需在 `DemandModel` 初始化时传入不同的 `rng` 种子
- **缺点**：收敛较慢，价值函数斜率会有波动
- **实现**：在 [adp_trainer.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage_depoy_single_stage/adp_trainer.py) 的 `_forward_pass` 中，每次迭代用新种子创建 `DemandModel`

```python
# adp_trainer.py _forward_pass 中修改
dm = DemandModel(
    {"tau": self.dm_template.tau, "M": self.dm_template.M},
    rng=np.random.default_rng()  # 每次迭代不同随机种子
)
```

#### 方案B：**多场景蒙特卡洛评估**

每次前向求解时，对同一决策模拟 $S$ 条随机需求轨迹，取平均利润作为目标。

- **优点**：更稳健的价值估计
- **缺点**：计算成本增加 $S$ 倍，每条轨迹需独立求解 MILP
- **适合**：最终评估阶段（`evaluate` 方法），用多场景验证策略鲁棒性

#### 方案C：**确定性等价 + 随机评估（推荐）**

- **训练阶段**：使用确定性Bass模型（$\sigma=0$）进行ADP训练，保持训练稳定性
- **评估阶段**：用多条随机轨迹（$\sigma>0$）评估训练得到的策略的鲁棒性
- **报告**：对比确定性 vs 随机场景下的利润分布

```python
# evaluate 方法中增加多场景评估
def evaluate_stochastic(self, n_scenarios=50):
    """多场景随机评估策略鲁棒性"""
    profits = []
    for s in range(n_scenarios):
        records = self._forward_pass(
            phase_config=..., use_vf=True, label=f"stoch_{s}",
            rng_seed=s  # 传入不同种子
        )
        if records:
            profits.append(self._compute_total_profit(records))
    
    print(f"随机评估 ({n_scenarios} 场景):")
    print(f"  均值利润: {np.mean(profits):.1f}")
    print(f"  标准差:   {np.std(profits):.1f}")
    print(f"  最小值:   {np.min(profits):.1f}")
    print(f"  最大值:   {np.max(profits):.1f}")
```

### 3.4 噪声维度选择

> [!IMPORTANT]
> **设计决策**：每个 $(i,j,t)$ OD对是否独立加噪？

| 方案 | 噪声结构 | 适用场景 |
|------|---------|---------|
| **独立噪声** | 每个 $\epsilon_{i,j,t,Z}$ 独立 | OD对间需求变化无关联 |
| **区域级噪声** | 共享 $\epsilon_{i,Z}$（按起点区域） | 同区域出发的需求趋势相关 |
| **全局噪声** | 共享 $\epsilon_Z$（单标量） | 宏观市场环境统一波动 |

**推荐**：从最简单的**全局噪声**开始：

$$
\Delta UN_{i,j,t,Z} = \text{drift}_{i,j,t,Z} + \sigma \cdot UN_{i,j,t,Z-1} \cdot \epsilon_Z
$$

所有 OD 对在同一阶段共享同一个随机冲击 $\epsilon_Z$，这更符合宏观市场不确定性（如政策变化、媒体报道等），也与论文中的标量 $N(t)$ 模型最接近。

---

## 4. 需要进一步确认的问题

1. **噪声粒度**：采用全局噪声（单标量 $\epsilon_Z$）还是OD独立噪声？
2. **训练策略**：选择方案A（随机训练）、方案C（确定性训练+随机评估）、还是其他？
3. **$\sigma$ 取值**：是否有参考数据来校准波动率？论文中 $\sigma$ 的典型取值是多少？
4. **是否需要对 $\sigma$ 做敏感性分析**（如 $\sigma \in \{0, 0.03, 0.05, 0.10, 0.15\}$）？

