"""
AV多阶段部署+动态定价模型 — 参数配置
=============================================
集中管理所有模型超参数，方便统一调参。
"""
###修改测试
import os
import math

# ==================== 网络参数 ====================
N_REGIONS = 10          # 区域数量 N
T_PERIODS = 64          # 每阶段时段数 T
N_STAGES = 12            # 阶段数量 Z（12 个季度，覆盖初期 3 年部署）

# ==================== 成本参数 ====================
C_A = 6               # 车辆单位时段移动成本 c_a（元/15分钟时段）
C_LEASE_BASE = 300.0      # 基础租金（新租的一天租金，元/辆/天）
LEASE_RENEWAL_RATE = 0.8  # 续租折扣率（续租日租金 = 基础日租金 × 0.8）
DAYS_PER_STAGE = 90.0     # 每阶段代表的运营天数（一个季度）
# ==================== 车队参数 ====================
# 各阶段/季度外部投入 E_give^Z（元）。本轮实验按要求将原投入整体增加一倍。
# 本轮全阶段 Rollout 实验：第1阶段投入1500万元，后续每阶段投入1000万元。
# 注：这是"每阶段固定注资"的旧融资口径，仅在 ADP_CREDIT_LIMIT 未设置
# （即下方信用额度模式关闭）时才会被使用，用于兼容旧脚本/旧实验结果。
E_GIVE = [15000000] + [10000000] * 11
MIN_INITIAL_FLEET = 1     # 首季度必须开始运营，至少部署1辆；后续季度仍可退租至0辆。

# ==================== 融资口径（信用额度模式，实验一新增）====================
# 总融资额度从第1阶段起可用；先支付季度租金，季末结算运营现金流。
# 不偿还本金，不恢复已提款额度；盈利现金用于后续季度减少新增借款。
# 当前实验不计贷款利息。保留零值兼容字段，以读取历史计息记录并核对资金账。
# 该额度从一开始就计入
# StageOptimizer 的 initial_budget（现金+剩余额度），因此从第一阶段起就能
# 撑大车队上限，而不是只在出现现金缺口时才被动兜底。
#
# 通过环境变量 ADP_CREDIT_LIMIT 设置总额度（单位：元）。未设置时为 None，
# ADPTrainer 会自动退回旧的 E_GIVE 固定注资机制，保证未传该参数的旧脚本
# 行为完全不变。run_fixed_fleet.py / 搜索脚本要求显式传入 --credit-limit，
# 不读取本环境变量（固定车队每次搜索的额度是显式实验设计的一部分）。
_adp_credit_limit_env = os.environ.get("ADP_CREDIT_LIMIT")
ADP_CREDIT_LIMIT = float(_adp_credit_limit_env) if _adp_credit_limit_env else None
LOAN_ANNUAL_INTEREST_RATE = 0.0    # 当前实验取消贷款利息
LOAN_PERIODS_PER_YEAR = 4         # 一个阶段为季度；不使用90/365日计息
LOAN_PERIOD_INTEREST_RATE = LOAN_ANNUAL_INTEREST_RATE / LOAN_PERIODS_PER_YEAR
FUNDING_TIMING_VERSION = "lease_upfront_no_interest_v1"
FINANCING_VERSION = FUNDING_TIMING_VERSION
PROFIT_REPORTING_VERSION = "undiscounted_stage_sum_v1"  # 总利润仅累加各季度实际利润

# ==================== 充电参数（现实 EV 口径）====================
# 后驱强制充电结构：每条行驶弧（服务/调度）走完，被网络结构强制紧跟一条
# 匹配充电弧，补回本弧耗电。能量守恒由网络结构保证（无全局能量池，杜绝跨车转移）。
# 补回长度 L 的行驶弧所需充电时段 D = ceil(ENERGY_PER_PERIOD·L / (CHARGE_POWER_KW·0.25))。
# 提高 CHARGE_POWER_KW → D 变小（充得更快）→ 翻台率上升，是翻台率主控参数。
ENERGY_PER_PERIOD = 1.55      # 行驶能耗 kWh/时段（15min，约合城市工况）
CHARGE_POWER_KW = 22.0       # 有效充电功率 kW（含桩共享/排队折算）—— 翻台率主控参数
ELECTRICITY_COST = 1.15       # 电价 元/kWh（充电现金成本，按行驶弧实际耗电计）
# ==================== 定价参数 ====================
P_MIN = 6.0             # 最低单价 P_min（元/时段）
P_MAX = 20.0            # 最高单价 P_max（元/时段）
K_PRICE_LEVELS = 15      # 价格离散化水平数 K


# ==================== MNL 行为参数 ====================
BETA_1 = -0.18           # 价格敏感系数 β₁（负值：价格↑ → 效用↓）
BETA_2 = 0.10           # 口碑敏感系数 β₂（本平台与竞争平台共用）
BETA_3 = -0.09             #行程时间系数 β₃
DELTA = 1             # Logit 尺度参数 δ
# 竞争平台价格 p^o（效用第一项）：由 run_parallel.py 按目标选择概率反解后经环境变量传入。
# 竞争平台效用 V^o = β₁·p^o·τ + β₂·WOM^o + β₃·τ（与本平台同构，不再是固定常数）。
P_O = float(os.environ.get("P_O", "10.0"))              # 竞争平台价格（默认取 P_MIN 与 P_MAX 中点）


# ==================== WOM 口碑参数（按潜在需求归一化）====================
# 新进程导入配置前设置；只接受明确的 0/1，避免拼写错误静默改变实验。
_wom_feedback_env = os.environ.get("ADP_WOM_FEEDBACK_ENABLED", "1")
if _wom_feedback_env not in ("0", "1"):
    raise ValueError("ADP_WOM_FEEDBACK_ENABLED 必须为字符串 0 或 1。")
WOM_FEEDBACK_ENABLED = _wom_feedback_env == "1"
MODEL_VARIANT = "wom_feedback_on_v1" if WOM_FEEDBACK_ENABLED else "wom_feedback_off_v1"

# 硬分箱和单曲线组使用同一市场、需求与融资规则。
VFA_VERSION = "shared_rollout_v5_stop_0p5pct_20261204"
VFA_VARIANT = os.environ.get("AEV_VFA_VARIANT")
if VFA_VARIANT not in ("single_no_linear", "indexed_no_linear", "single_demand", "indexed_full"):
    raise ValueError("AEV_VFA_VARIANT must identify one of the four VFA architectures")
if not WOM_FEEDBACK_ENABLED:
    raise ValueError("VFA ablation requires enabled market reputation feedback")
VFA_INDEXED = VFA_VARIANT in ("indexed_no_linear", "indexed_full")
VFA_LINEAR = VFA_VARIANT in ("single_demand", "indexed_full")


def wom_model_profile() -> dict:
    """独立于融资合同的服务反馈口碑模型标识。"""
    return {"wom_feedback_enabled": WOM_FEEDBACK_ENABLED, "model_variant": MODEL_VARIANT}


def validate_wom_model_profile(saved: dict, *, allow_legacy_on: bool = True) -> None:
    """拒绝跨口碑模式恢复；历史无标记结果只可能属于原开启模式。"""
    marker_keys = ("wom_feedback_enabled", "model_variant")
    if not any(key in saved for key in marker_keys):
        if allow_legacy_on and WOM_FEEDBACK_ENABLED:
            return
        raise ValueError("策略缺少口碑模型标识，不能恢复到当前WOM模式")
    if (type(saved.get("wom_feedback_enabled")) is not bool
            or any(saved.get(key) != value for key, value in wom_model_profile().items())):
        raise ValueError("策略WOM模式/model_variant与当前模型不同，禁止跨模式恢复")


def vfa_model_profile() -> dict:
    return {**wom_model_profile(), "vfa_variant": VFA_VARIANT, "vfa_version": VFA_VERSION}


def validate_vfa_model_profile(saved: dict) -> None:
    validate_wom_model_profile(saved, allow_legacy_on=False)
    if saved.get("vfa_version") != VFA_VERSION:
        raise ValueError("Saved VFA training version differs from VFA_VERSION")
    if saved.get("vfa_variant") != VFA_VARIANT:
        raise ValueError("Saved VFA architecture differs from AEV_VFA_VARIANT")


# 每阶段增量除以 κ_Z = ΣUN，但 WOM 的数值范围仍由 λ₁/λ₂ 决定，
# 因此当前 WOM 是“归一化口径的口碑得分”，不应解读为严格的 [0,1] 市场份额。
# 本平台需求量为正时，服务率超过 17/(3+17)=85% 才有正的运营反馈。
# 达到 85% 时运营反馈为零；历史口碑仍按其自然衰减率更新。
LAMBDA_1 = int(os.environ.get("AEV_LAMBDA_1", "3"))           # 正反馈系数 λ₁（服务完成量）
LAMBDA_2 = int(os.environ.get("AEV_LAMBDA_2", "17"))          # 负惩罚系数 λ₂（未满足需求）
# 竞争平台口碑奖励系数 λ^o（要求 < λ₁，竞争方为多平台聚合，单平台口碑增长应被稀释）
LAMBDA_O = 1         # 竞争平台口碑系数 λ^o（不是 LAMBDA_3）

# 口碑自然衰减率：每进入下一季度，只保留上一季度 (1-rho) 的历史口碑。
# 例如 0.10 表示每季度衰减 10%，避免 WOM 在长期运营中无界累积。
WOM_DECAY_RATE = 0.10

# ==================== 终端残值参数 ====================
TERMINAL_WOM_VALUE = 0.0   # 最后一个阶段每单位 WOM 的长期折算价值（归一化口径，按贪心轨迹末阶段利润量级标定）

# ==================== Bass 扩散参数 ====================
BASS_P = 0.02           # 创新系数 p
BASS_Q = 0.10           # 模仿系数 q


# ==================== 求解参数 ====================
MAX_ITER = 50           # 迭代线性化最大迭代次数
CONV_TOL = 1e-4         # 收敛阈值（目标值相对变化）
GUROBI_TIME_LIMIT = None  # 正式前向阶段的 MILP 不设时间上限
GUROBI_THREADS = int(os.environ.get("ADP_GUROBI_THREADS", "0"))  # 0 保留 Gurobi 自动线程设置


# 需求整数化近似约束精度：od_floor <= od <= od_floor + 1 - eps
FLOOR_EPSILON = 1e-3

# 贪心、正式前向和最终重评的相对 MIP Gap。
MIP_GAP = 0.005

# ==================== ADP（近似动态规划）参数 ====================
ADP_ENABLED = True           # 是否启用 ADP（False 则退回贪心模式）
GAMMA = 0.99                  # 仅用于价值函数/Rollout延续收益训练，不用于实验总利润
ALPHA_INIT = 0.5            # 初始学习率 α₀
ALPHA_DECAY = "harmonic"     # 学习率衰减策略："harmonic" (α₀/n) 或 "fixed"
N_ADP_ITER = 30              # ADP 外层训练总迭代次数
VF_WARMUP_ITERS = 0          # 兼容旧配置；当前更新始终回放本轮冻结策略，不关闭下游VF。

# ADP 计算停止：利润平台/下降的停止条件；不代表Bellman或价值函数收敛。
# 局部刷新需至少完成后续阶段的一轮轮转，平台计数还会被B校准重置。
ADP_CONVERGENCE_TOL = 0.005      # 相邻两轮 12 季实际总利润的绝对相对变化须小于 0.5%
ADP_CONVERGENCE_PATIENCE = 2     # 连续满足 2 轮，避免单轮偶然波动
ADP_MIN_ITER = 3                 # 至少训练 3 轮后才允许提前停止

VF_INIT_CONSERVATIVE = 1.0   # 初始斜率保守因子：LP 估计偏乐观，乘以此系数抑制前几轮过度扩张

# ==================== PWL 斜率负值门槛（稳健性保护）====================
# 以下门槛保留给旧Local差分诊断。当前完整Rollout训练保留原始负斜率，
# 记录采样质量与投影影响，不再按访问次数将真实负值强制改为0。
# 背景：允许车队 PWL 值函数出现负斜率本身有理论依据（现实中确实可能存在
# "继续扩大车队边际价值转负"的情况，比如资金紧张时过度扩张导致下阶段被迫
# 大幅退租）。但训练早期该段的观测次数太少（visit_counts 很低）时，单次
# rollout/MILP 样本的噪声很大，若不加保护地把负值原样写入 PWL 并交给
# PAVA 投影（_project_concave）向相邻段传播，容易被一次噪声样本污染一整
# 片区间，诱导 MILP 在决策阶段做出"骤降到0再重新爬升"的非物理振荡策略
# （2026-09-21 accelerate_test 分支 before/after 结果对比中实测到此现象）。
#
# 门槛：只有当该段的历史访问次数 >= 此值，才允许该段斜率取负；访问次数
# 不足时仍截断为 0（既不认为有额外正收益，也不认为出现负收益，保持中性），
# 等样本积累到一定程度、噪声被平均掉之后再放行负值。
VF_NEGATIVE_SLOPE_MIN_VISITS = 5

# WOM 边际价值放大系数（方案 B）：缩放 _get_wom_marginal_value 返回值，
# 放大"多投车攒口碑"在目标函数中的长期权重，激励强竞争场景前期扩张。

WOM_MARGINAL_SCALE = 1.0      ##########################

# 需求放大项是否乘 Logit 导数 dP/dWOM。
# False：关闭解析需求放大项；True：使用 DELTA * BETA_2 * P * (1-P)。
WOM_APPLY_LOGIT_DEMAND_LIFT = True

# ==================== 全阶段 Rollout 价值校准参数 ====================
# 对每个非终端阶段 z，固定若干候选 F_z，从阶段 z 向后滚动到末阶段，
# 以完整延续价值校准对应的 Family PWL。该机制不改变 MILP、网络、需求
# 或 WOM 方程，只改变价值函数的训练样本来源。
ROLLOUT_VF_BOOTSTRAP_ENABLED = True
ROLLOUT_BOOTSTRAP_STAGES = N_STAGES - 1

# 第一阶段战略网格；超出当次入场预算的候选会安全跳过。
# 首个点为首季度最小部署量，其余每50辆一个点，直到400辆。
ROLLOUT_STAGE0_FLEET_POINTS = [
    1, 50, 100, 150, 200, 250, 300, 350, 400
]

# 后续阶段的Rollout网格。阶段索引z对应VF[z]评价的决策阶段z。
# 各阶段按下方列表使用对应上限和步长；阶段0使用上面的独立战略网格。
ROLLOUT_STAGE_MAX_FLEET = [
    300, 600, 800, 1000, 1200, 1400,
    1600, 1800, 2000, 2200, 2400,
]
ROLLOUT_STAGE_STEPS = [
    20, 30, 40, 50, 60, 70,
    80, 90, 100, 100, 100,
]

ROLLOUT_TIME_LIMIT = None             # 固定候选车队及其后续回放 MILP 均不限时
ROLLOUT_MIP_GAP = 0.01                # 回放中每个阶段的相对 MIP Gap

# 保留旧配置字段方便追溯。当前训练只用完整Rollout残余延续价值的差分；
# Local/LP口径不一致，不能作为同一边际目标的加权观测。
ROLLOUT_SLOPE_WEIGHT = 1.0
LOCAL_SLOPE_WEIGHT = 0.0
LP_SLOPE_WEIGHT = 0.0

# 阶段A：greedy_init完成后，对VF[0]~VF[10]做一次纯贪心后续Rollout。
# 阶段B：第2轮训练后，按实际ADP轨迹和当前后续策略再校准一次。
# 随后每轮局部刷新首季度及一个轮转后续季度，各最多两个可行整数端点，
# 新口碑区间也由局部刷新建立目标，不再触发额外全网格B校准。
# A/B及局部刷新共用已有求解精度；同一batch始终冻结下游策略。
ROLLOUT_BOOTSTRAP_BLEND = 1.0

# ==================== 自适应断点参数 ====================
# 逐阶段断点范围（贪心初始化后自动计算）
TARGET_INIT_SEG_WIDTH = 30         # 目标初始段宽度（辆），由此自动算出段数
MIN_INIT_SEGMENTS = 5              # 最小初始分段数
FLEET_RANGE_MULTIPLIER = 2      # 贪心车队 × 此倍数 = 断点上限
MIN_FLEET_RANGE = 50               # 最小断点范围（防止初始阶段范围过小）
HARD_MAX_FLEET = 6000               # 绝对最大车队（动态扩展硬上限）
RANGE_EXTEND_TRIGGER = 0.9         # 操作点超过 F_max 的此比例时触发扩展
RANGE_EXTEND_SEGMENTS = 10          # 每次扩展追加的分段数；仅扩展当前命中的 WOM 区间

# 曲率自适应断点细化
ADAPTIVE_BP_SLOPE_THRESHOLD = 1000.0  # 相邻段斜率差阈值（绝对值）    ##################
ADAPTIVE_BP_MAX_SEGMENTS = 300      # 断点数上限
ADAPTIVE_BP_MIN_WIDTH = 5.0        # 最小段宽（防止过度细分）

# ==================== Family PWL VFA 参数 ====================
# WOM 分箱分割点已改为由 adp_trainer 依据贪心前向轨迹自动标定（方案A），
# 不再使用 config 静态值 N_WOM_BINS / WOM_BIN_EDGES_BY_STAGE。
#
# 分割点以贪心 wom_pre 为锚点、加性等距向上展开（对负/零/正口碑统一适用）：
#   step = max(|wom_pre| * WOM_BIN_STEP_FRAC, WOM_BIN_MIN_STEP)
#   edges = [wom_pre - 0.5*step, wom_pre + 0.5*step, wom_pre + 1.5*step, wom_pre + 2.5*step]
# 使 [w1, w2) 跨过 wom_pre（贪心轨迹落入 ω=1），w3/w4 向上给 ADP 口碑增长留空间。
WOM_BIN_STEP_FRAC = 1.2      # 分割点步长相对 |wom_pre| 的比例
WOM_BIN_MIN_STEP = 0.4       # 分割点最小步长（wom_pre≈0 时防止区间退化重叠）

# WOM 分箱边界连续化：在每个分箱边界左右设置线性混合带，
# 将相邻两套车队PWL按WOM位置加权，避免刚跨过边界时价值函数突跳。
# 半带宽 = 相邻WOM分割点间距 × WOM_BOUNDARY_BLEND_FRACTION；
# 0.25 表示边界左右各覆盖相邻间距的25%（完整过渡带宽为50%）。
WOM_BOUNDARY_INTERPOLATION_ENABLED = True
WOM_BOUNDARY_BLEND_FRACTION = 0.25

# ==================== 价值函数加速参数 ====================
# 仅保留历史配置键。所有箱从贪心完整回放的共享曲线起步。
VF_LAZY_BIN_INIT = False

# 旧Local有限差分诊断参数；当前Rollout局部刷新不使用此参数。
VF_PROBE_NEIGHBOR_SEGMENTS = 2

# 训练结束后插入的新断点没有后续样本可训练，因此默认关闭最终细化。
# 如需启用，应在细化后继续运行若干 ADP 迭代。
VF_ENABLE_FINAL_REFINEMENT = False

def stage_label(stage: int) -> str:
    """Return a readable label for a zero-based stage index."""
    if stage < 0 or stage >= N_STAGES:
        raise ValueError(f"stage index {stage} out of range 0..{N_STAGES - 1}")
    year = stage // 4 + 1
    quarter = stage % 4 + 1
    return f"第{year}年Q{quarter}"


def dump_config(output_dir: str, file_prefix: str = "") -> str:
    """将当前所有配置参数导出到 output_dir 下的 config.txt，便于事后追溯运行参数。

    自动抓取本模块中所有大写命名的模块级变量（即约定的配置项），
    避免新增参数后忘记同步。返回写入的文件路径。
    """
    import datetime

    os.makedirs(output_dir, exist_ok=True)
    filename = f"{file_prefix}_config.txt" if file_prefix else "config.txt"
    path = os.path.join(output_dir, filename)

    module_globals = globals()
    params = {
        name: value
        for name, value in module_globals.items()
        if name.isupper() and not name.startswith("_")
    }

    lines = [
        "=" * 60,
        "运行参数配置快照 (config snapshot)",
        f"生成时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"输出目录: {output_dir}",
        f"文件前缀: {file_prefix or '(无)'}",
        "=" * 60,
        "",
    ]
    for name in sorted(params):
        lines.append(f"{name} = {params[name]!r}")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return path


def validate_config() -> None:
    """Fail fast on invalid stage-dependent parameters."""
    if type(WOM_FEEDBACK_ENABLED) is not bool:
        raise ValueError("WOM_FEEDBACK_ENABLED 必须为bool。")
    if MODEL_VARIANT != ("wom_feedback_on_v1" if WOM_FEEDBACK_ENABLED else "wom_feedback_off_v1"):
        raise ValueError("MODEL_VARIANT 与 WOM_FEEDBACK_ENABLED 不一致。")
    if (not isinstance(GUROBI_THREADS, int) or isinstance(GUROBI_THREADS, bool)
            or GUROBI_THREADS < 0):
        raise ValueError("GUROBI_THREADS 必须为非负整数。")
    if not math.isfinite(LOAN_ANNUAL_INTEREST_RATE) or LOAN_ANNUAL_INTEREST_RATE < 0:
        raise ValueError("LOAN_ANNUAL_INTEREST_RATE 必须为有限非负数。")
    if (LOAN_PERIODS_PER_YEAR <= 0 or int(LOAN_PERIODS_PER_YEAR) != LOAN_PERIODS_PER_YEAR):
        raise ValueError("LOAN_PERIODS_PER_YEAR 必须为正整数。")
    if not math.isfinite(GAMMA) or not 0 < GAMMA <= 1:
        raise ValueError("GAMMA 必须满足 0 < GAMMA <= 1。")
    if N_STAGES <= 0:
        raise ValueError("N_STAGES 必须为正整数。")
    if DAYS_PER_STAGE <= 0:
        raise ValueError("DAYS_PER_STAGE 必须为正数。")
    if len(E_GIVE) != N_STAGES:
        raise ValueError(
            f"E_GIVE 长度必须等于 N_STAGES；当前 len(E_GIVE)={len(E_GIVE)}, "
            f"N_STAGES={N_STAGES}。"
        )
    if not 0.0 <= WOM_DECAY_RATE < 1.0:
        raise ValueError("WOM_DECAY_RATE 必须满足 0 <= rate < 1。")
    if not 0.0 < ADP_CONVERGENCE_TOL < 1.0:
        raise ValueError("ADP_CONVERGENCE_TOL 必须位于 (0, 1) 区间。")
    if ADP_CONVERGENCE_PATIENCE <= 0 or ADP_MIN_ITER <= 0:
        raise ValueError("ADP_CONVERGENCE_PATIENCE 和 ADP_MIN_ITER 必须为正整数。")
    if VF_PROBE_NEIGHBOR_SEGMENTS < 0:
        raise ValueError("VF_PROBE_NEIGHBOR_SEGMENTS 不能为负数。")
    if MIN_INITIAL_FLEET < 0 or int(MIN_INITIAL_FLEET) != MIN_INITIAL_FLEET:
        raise ValueError("MIN_INITIAL_FLEET 必须为非负整数。")
    if any(float(x) < 0 for x in ROLLOUT_STAGE0_FLEET_POINTS):
        raise ValueError("ROLLOUT_STAGE0_FLEET_POINTS 不能包含负数。")
    if (not ROLLOUT_STAGE0_FLEET_POINTS
            or ROLLOUT_STAGE0_FLEET_POINTS[0] != MIN_INITIAL_FLEET):
        raise ValueError("ROLLOUT_STAGE0_FLEET_POINTS 必须从 MIN_INITIAL_FLEET 开始。")
    if sorted(set(ROLLOUT_STAGE0_FLEET_POINTS)) != list(ROLLOUT_STAGE0_FLEET_POINTS):
        raise ValueError("ROLLOUT_STAGE0_FLEET_POINTS 必须严格递增且不能重复。")
    if not 0.0 <= ROLLOUT_BOOTSTRAP_BLEND <= 1.0:
        raise ValueError("ROLLOUT_BOOTSTRAP_BLEND 必须位于 [0,1]。")
    if len(ROLLOUT_STAGE_MAX_FLEET) != N_STAGES - 1:
        raise ValueError("ROLLOUT_STAGE_MAX_FLEET 长度必须等于 N_STAGES-1。")
    if len(ROLLOUT_STAGE_STEPS) != N_STAGES - 1:
        raise ValueError("ROLLOUT_STAGE_STEPS 长度必须等于 N_STAGES-1。")
    if any(float(x) <= 0 for x in ROLLOUT_STAGE_MAX_FLEET + ROLLOUT_STAGE_STEPS):
        raise ValueError("Rollout阶段范围和步长必须全部为正数。")
    if abs(ROLLOUT_SLOPE_WEIGHT + LOCAL_SLOPE_WEIGHT + LP_SLOPE_WEIGHT - 1.0) > 1e-9:
        raise ValueError("Rollout、Local、LP三层斜率权重之和必须等于1。")


validate_config()
