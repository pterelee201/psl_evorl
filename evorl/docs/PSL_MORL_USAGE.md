# PSL-MORL: Pareto Set Learning for Multi-Objective Reinforcement Learning

## 目录

- [概述](#概述)
- [理论基础](#理论基础)
- [架构设计](#架构设计)
- [核心组件详解](#核心组件详解)
  - [FiLM 调制网络](#1-film-调制网络-hypernetworkpy)
  - [偏好工具函数](#2-偏好工具函数)
  - [PSL-PPO Agent](#3-psl-ppo-agent-在线策略)
  - [PSL-SAC Agent](#4-psl-sac-agent-离线策略)
  - [PSL-PPO Workflow](#5-psl-ppo-workflow)
  - [PSL-SAC Workflow](#6-psl-sac-workflow)
- [配置说明](#配置说明)
- [快速上手](#快速上手)
- [API 参考](#api-参考)
- [扩展指南](#扩展指南)
- [常见问题](#常见问题)

---

## 概述

PSL-MORL 是 EvoRL 框架中用于多目标强化学习 (Multi-Objective RL, MORL) 的模块。它基于论文 [arXiv 2501.06773](https://arxiv.org/abs/2501.06773) 的 Pareto Set Learning 思想，通过 **FiLM (Feature-wise Linear Modulation)** 超网络将偏好向量 ω 注入策略/价值/Q 网络，使单个网络能够逼近整个 Pareto 前沿。

### 核心设计原则

**PSL 只控制偏好，loss 完全委托给 base RL 算法。**

这意味着：
- PSL 不实现自己的损失函数
- PSL 只做三件事：采样偏好 → FiLM 调制网络 → 标量化奖励
- 底层 RL 算法 (PPO/SAC/TD3) 的训练逻辑完全不变

### 支持的 Base Agent

| Base Agent | 类型 | Agent 类 | Workflow 类 | 配置文件 |
|-----------|------|---------|------------|---------|
| PPO | 在线策略 | `PSLPPOAgent` | `PSLPPOWorkflow` | `configs/agent/contrib/psl.yaml` |
| SAC | 离线策略 | `PSLSACAgent` | `PSLSACWorkflow` | `configs/agent/contrib/psl_sac.yaml` |

---

## 理论基础

### 多目标强化学习

在 MORL 中，环境返回向量奖励 **r** = (r₁, r₂, ..., rₖ)，其中 K 是目标数量。不同目标之间通常存在冲突，不存在单一最优策略，而是一个 **Pareto 最优策略集**。

### Pareto Set Learning

PSL 的核心思想是：用偏好向量 ω ∈ Δᴷ⁻¹ (单纯形) 参数化 Pareto 前沿上的每个策略，然后训练一个超网络 ϕ(ω) 来生成对应策略的参数：

```
ω → 超网络 ϕ → 策略参数 θ_ω → 策略 π_{θ_ω}
```

训练过程：
1. 采样偏好 ωₖ ~ p(ω)
2. 超网络生成策略参数 θₖ = ϕ(ωₖ)
3. 用 ωₖ 标量化奖励：r̃ = ωₖ · **r**
4. 用标量化奖励训练策略（标准 RL 更新）

### FiLM 调制

本实现采用 FiLM (Feature-wise Linear Modulation) 作为超网络机制，而非直接参数生成：

```
output = (1 + scale(ω)) * features + shift(ω)
```

FiLM 的优势：
- **参数高效**：不需要生成完整网络参数，只生成每层的 scale/shift
- **训练稳定**：调制操作是仿射变换，梯度流动良好
- **表达力强**：足以捕捉偏好对策略的影响

---

## 架构设计

### 整体数据流

```
┌─────────────────────────────────────────────────────────────┐
│                    PSL Workflow Step                         │
│                                                             │
│  1. 采样偏好 ω ~ Dir(1) 或 Uniform 或 Corner               │
│  2. 注入 ω 到 agent_state.extra_state.preference            │
│  3. Rollout: obs → FiLM-Policy(obs, ω) → action            │
│  4. 标量化: r̃ = ω · r  (如果 r 是向量)                     │
│  5. 标准 RL 更新 (PPO clip / SAC critic-actor-alpha)        │
│  6. 记录指标 (loss, preference, episode_return)             │
└─────────────────────────────────────────────────────────────┘
```

### FiLM 网络内部结构

```
偏好 ω (K维)
    │
    ▼
FiLM Generator (MLP: [256] → ReLU → conditioning vector)
    │
    ├──→ FiLM Layer 0: scale₀, shift₀ → hidden₀ = (1+scale₀)*dense₀(obs)+shift₀
    ├──→ FiLM Layer 1: scale₁, shift₁ → hidden₁ = (1+scale₁)*dense₁(hidden₀)+shift₁
    └──→ ... (每个隐藏层都有 FiLM 调制)
    │
    ▼
Output (action / value / Q-value)
```

### 偏好传递机制

偏好 ω 通过 `agent_state.extra_state.preference` 传递，不修改 Agent 接口签名：

```python
# Workflow 中注入偏好
agent_state = state.agent_state.replace(
    extra_state=PyTreeDict(preference=preference)
)

# Agent 中读取偏好
def _get_preference(self, agent_state):
    return agent_state.extra_state.preference
```

---

## 核心组件详解

### 1. FiLM 调制网络 (`hypernetwork.py`)

#### FiLMModulation

核心调制层，对特征施加仿射变换：

```python
class FiLMModulation(nn.Module):
    feature_dim: int

    @nn.compact
    def __call__(self, features, condition):
        scale = nn.Dense(self.feature_dim)(condition)
        shift = nn.Dense(self.feature_dim)(condition)
        return (1 + scale) * features + shift
```

**数学公式**：`output = (1 + scale(ω)) * features + shift(ω)`

- `1 + scale` 保证初始时（scale≈0）近似恒等映射，训练稳定
- `features` 是主网络某层的输出
- `condition` 是 FiLM Generator 的输出

#### PSLFiLMPolicyNetwork

FiLM 条件化策略网络，输入 `(obs, preference)` → `raw_actions`：

```python
policy_net = make_psl_policy_network(
    action_size=12,           # 连续动作: action_dim*2 (mean+log_std); 离散: n_actions
    hidden_layer_sizes=(256, 256),
    preference_dim=2,         # 目标数量 K
    film_hidden_sizes=(256,), # FiLM Generator 隐藏层
    activation_final=nn.tanh, # 连续动作用 tanh 限制输出范围
)
```

**网络结构**：
1. FiLM Generator: `ω → Dense(256) → ReLU → conditioning_vector`
2. 主网络: `obs → Dense(256) → FiLM → ReLU → Dense(256) → FiLM → Dense(action_size)`

#### PSLFiLMValueNetwork

FiLM 条件化价值网络，输入 `(obs, preference)` → `V_ω(s)`：

```python
value_net = make_psl_value_network(
    hidden_layer_sizes=(256, 256),
    preference_dim=2,
    film_hidden_sizes=(256,),
)
```

价值函数 V_ω(s) 估计在偏好 ω 下的标量化回报，因此也必须条件化于 ω。

#### PSLFiLMQNetwork

FiLM 条件化 Q 网络，输入 `(obs, action, preference)` → `Q_ω(s,a)`，支持 twin critics：

```python
q_net = make_psl_q_network(
    n_stack=2,                # twin critics (SAC/TD3)
    hidden_layer_sizes=(256, 256),
    preference_dim=2,
    film_hidden_sizes=(256,),
)
```

**Twin Critics 机制**：使用 `nn.vmap` 创建 K 个独立的 Q 网络（参数独立），但共享 FiLM Generator 的输出。输出形状为 `(batch, n_stack)`。

---

### 2. 偏好工具函数

#### sample_preference

从单纯形采样偏好向量：

```python
preference = sample_preference(
    key=jax.random.PRNGKey(42),
    num_objectives=2,
    method="uniform",     # "uniform" | "dirichlet" | "corner"
    temperature=1.0,      # 仅 dirichlet 方法使用
)
```

| 方法 | 描述 | 适用场景 |
|------|------|---------|
| `uniform` | 从 Dir(1,1,...,1) 采样 | 默认，均匀覆盖 Pareto 前沿 |
| `dirichlet` | 从 Dir(α,...,α) 采样，α=temperature | temperature<1 偏向角落，>1 偏向中心 |
| `corner` | 随机选择一个 one-hot 向量 | 专注训练极端偏好策略 |

#### scalarize_reward

将多目标奖励标量化：

```python
scalar_reward = scalarize_reward(
    rewards=jnp.array([1.0, 2.0]),  # shape: (..., K)
    preference=jnp.array([0.7, 0.3]), # shape: (K,)
    method="weighted_sum",           # "weighted_sum" | "chebyshev"
)
```

| 方法 | 公式 | 特点 |
|------|------|------|
| `weighted_sum` | r̃ = Σ ωᵢrᵢ | 线性，只能找到凸 Pareto 前沿 |
| `chebyshev` | r̃ = min(ωᵢrᵢ) | 非线性，能找到凹 Pareto 前沿 |

---

### 3. PSL-PPO Agent (在线策略)

`PSLPPOAgent` 完全镜像 `PPOAgent`，但使用 FiLM 条件化网络：

```python
agent = make_psl_ppo_agent(
    action_space=env.action_space,
    num_objectives=2,
    clip_epsilon=0.2,
    actor_hidden_layer_sizes=(256, 256),
    critic_hidden_layer_sizes=(256, 256),
    film_hidden_sizes=(256,),
    normalize_obs=True,
    normalize_gae=True,
)
```

#### 网络参数结构

```python
class PSLPPONetworkParams(PyTreeData):
    policy_params: Params   # FiLM-Policy 网络参数
    value_params: Params    # FiLM-Value 网络参数
```

#### AgentState 结构

```python
AgentState(
    params=PSLPPONetworkParams(...),
    obs_preprocessor_state=...,     # 观测归一化状态 (可选)
    extra_state=PyTreeDict(
        preference=jnp.array([0.5, 0.5]),  # 当前偏好向量
    ),
)
```

#### Loss 函数

标准 PPO loss，无任何 PSL 特有修改：

- **actor_loss**: PPO clip surrogate loss
- **critic_loss**: value function MSE
- **actor_entropy**: 策略熵正则
- **approx_kl**: 近似 KL 散度

---

### 4. PSL-SAC Agent (离线策略)

`PSLSACAgent` 完全镜像 `SACAgent`，但使用 FiLM 条件化网络：

```python
agent = make_psl_sac_agent(
    action_space=env.action_space,
    num_objectives=2,
    num_critics=2,            # twin critics
    critic_hidden_layer_sizes=(256, 256),
    actor_hidden_layer_sizes=(256, 256),
    film_hidden_sizes=(256,),
    init_alpha=1.0,           # 熵正则初始值
    discount=0.99,
)
```

#### 网络参数结构

```python
class PSLSACNetworkParams(PyTreeData):
    critic_params: Params          # FiLM-Q 网络参数
    target_critic_params: Params   # 目标 Q 网络参数
    actor_params: Params           # FiLM-Policy 网络参数
    log_alpha: Params              # 熵温度参数 (自适应)
```

#### AgentState 结构

```python
AgentState(
    params=PSLSACNetworkParams(...),
    obs_preprocessor_state=...,
    extra_state=PyTreeDict(
        preference=jnp.array([0.5, 0.5]),  # 当前偏好向量
        target_entropy=-action_dim,         # 目标熵
    ),
)
```

#### Loss 函数

标准 SAC loss，分为三个独立函数：

- **critic_loss**: TD3-style twin Q learning loss
- **actor_loss**: 策略梯度 + 熵正则
- **alpha_loss**: 自适应熵温度

---

### 5. PSL-PPO Workflow

`PSLPPOWorkflow` 继承 `OnPolicyWorkflow`，在标准 PPO 训练循环中插入 PSL 特有步骤：

#### Step 流程

```
1. 采样偏好 ω ~ p(ω)
2. 注入 ω 到 agent_state.extra_state.preference
3. Rollout: 使用 FiLM-Policy(obs, ω) 收集轨迹
4. 观测归一化更新
5. 标量化奖励: r̃ = ω · r (如果 r 是向量)
6. 计算 GAE (标准 PPO)
7. Minibatch PPO 更新 (标准 PPO)
8. 记录指标 (loss, preference, episode_return)
```

#### 训练指标

```python
class PSLTrainMetric(MetricBase):
    train_episode_return: chex.Array | None  # 训练回合回报
    loss: chex.Array                         # 总损失
    raw_loss_dict: LossDict                  # 详细损失分解
    preference: chax.Array                   # 当前偏好向量
```

---

### 6. PSL-SAC Workflow

`PSLSACWorkflow` 继承 `OffPolicyWorkflowTemplate`，在标准 SAC 训练循环中插入 PSL 特有步骤：

#### Step 流程

```
1. 采样偏好 ω ~ p(ω)
2. 注入 ω 到 agent_state.extra_state.preference
3. Rollout: 使用 FiLM-Actor(obs, ω) 收集经验
4. 标量化奖励: r̃ = ω · r (如果 r 是向量)
5. 存入 Replay Buffer
6. 从 Replay Buffer 采样
7. 更新 Critic (标准 SAC)
8. 更新 Actor (标准 SAC, 每 actor_update_interval 步)
9. 更新 Alpha (标准 SAC, 如果 adaptive_alpha)
10. 软更新目标网络
11. 记录指标
```

#### 训练指标

```python
class PSLSACTrainMetric(MetricBase):
    critic_loss: chex.Array       # Critic 损失
    actor_loss: chex.Array        # Actor 损失
    alpha_loss: chex.Array | None # Alpha 损失 (自适应时)
    raw_loss_dict: LossDict       # 详细损失分解
    preference: chex.Array        # 当前偏好向量
```

---

## 配置说明

### PSL-PPO 配置 (`configs/agent/contrib/psl.yaml`)

```yaml
workflow_cls: evorl.algorithms.contrib.psl.PSLPPOWorkflow

# === PSL 特有参数 ===
num_objectives: 2                    # 目标数量 K
preference_sampling: "uniform"       # 偏好采样方法: "uniform" | "dirichlet" | "corner"
scalarization_method: "weighted_sum" # 标量化方法: "weighted_sum" | "chebyshev"

# === 环境参数 ===
num_envs: 4                          # 并行环境数

# === 归一化 ===
normalize_obs: true                  # 观测归一化
normalize_gae: true                  # GAE 优势归一化

# === Rollout 参数 ===
rollout_length: 512                  # 每次 rollout 步数 (batch_size = 512*4 = 2048)
discount: 0.99                       # 折扣因子
gae_lambda: 0.95                     # GAE lambda
clip_epsilon: 0.2                    # PPO clip 参数
gae_horizon: 0                       # GAE horizon (0=无限)

# === Minibatch 参数 ===
minibatch_size: 256                  # Minibatch 大小
reuse_rollout_epochs: 4              # 每次 rollout 重复训练轮数

# === 训练参数 ===
total_timesteps: 1000000             # 总训练步数

# === 评估参数 ===
num_eval_envs: 16
eval_episodes: 16
eval_interval: 50                    # 每 50 次迭代评估一次

# === 损失权重 ===
loss_weights:
  actor_loss: 1.0
  critic_loss: 0.5
  actor_entropy: -0.01               # 负号 = 鼓励探索

# === 优化器 ===
optimizer:
  lr: 0.0003
  grad_clip_norm: 10.0

# === 网络架构 ===
agent_network:
  actor_hidden_layer_sizes: [256, 256]
  critic_hidden_layer_sizes: [256, 256]
  policy_obs_key: null               # 字典观测的 key (可选)
  value_obs_key: null

# === FiLM 超网络架构 ===
hypernet:
  film_hidden_sizes: [256]           # FiLM Generator 隐藏层
```

### PSL-SAC 配置 (`configs/agent/contrib/psl_sac.yaml`)

```yaml
workflow_cls: evorl.algorithms.contrib.psl.PSLSACWorkflow

# === PSL 特有参数 ===
num_objectives: 2
preference_sampling: "uniform"
scalarization_method: "weighted_sum"

# === 环境参数 ===
num_envs: 1
normalize_obs: false
rollout_length: 2
discount: 0.99
total_timesteps: 5000000
fold_iters: 8192

# === Off-policy 参数 ===
random_timesteps: 4096               # 随机探索步数
learning_start_timesteps: 4096       # 开始学习步数
batch_size: 256                      # 采样 batch 大小
replay_buffer_capacity: 1000000      # Replay Buffer 容量

# === SAC 特有参数 ===
tau: 0.005                           # 目标网络软更新系数
adaptive_alpha: false                # 自适应熵温度
alpha: 0.2                           # 固定熵温度
actor_update_interval: 2             # Actor 更新间隔
num_updates_per_iter: 1              # 每次迭代更新次数

# === 网络架构 ===
agent_network:
  num_critics: 2                     # Twin critics
  critic_hidden_layer_sizes: [256, 256]
  actor_hidden_layer_sizes: [256, 256]

# === FiLM 超网络架构 ===
hypernet:
  film_hidden_sizes: [256]
```

---

## 快速上手

### 基本训练

```bash
# PSL-PPO 训练
python scripts/train.py agent=contrib/psl env=brax/ant

# PSL-SAC 训练
python scripts/train.py agent=contrib/psl_sac env=brax/ant
```

### 自定义偏好参数

```bash
# 3 个目标，Dirichlet 采样
python scripts/train.py agent=contrib/psl env=brax/ant \
    num_objectives=3 \
    preference_sampling=dirichlet

# Chebyshev 标量化（适合凹 Pareto 前沿）
python scripts/train.py agent=contrib/psl env=brax/ant \
    scalarization_method=chebyshev
```

### 编程方式使用

#### 创建 PSL-PPO Agent

```python
import jax
import jax.numpy as jnp
from evorl.algorithms.contrib.psl import make_psl_ppo_agent
from evorl.envs import create_wrapped_brax_env
from evorl.types import PyTreeDict

# 创建环境
env = create_wrapped_brax_env("ant", parallel=4)

# 创建 PSL-PPO agent
agent = make_psl_ppo_agent(
    action_space=env.action_space,
    num_objectives=2,
    actor_hidden_layer_sizes=(256, 256),
    critic_hidden_layer_sizes=(256, 256),
    film_hidden_sizes=(256,),
    normalize_obs=True,
)

# 初始化
agent_state = agent.init(env.obs_space, env.action_space, jax.random.PRNGKey(42))

# 切换偏好，获取不同策略
agent_state_pref1 = agent_state.replace(
    extra_state=PyTreeDict(preference=jnp.array([0.9, 0.1]))
)
agent_state_pref2 = agent_state.replace(
    extra_state=PyTreeDict(preference=jnp.array([0.1, 0.9]))
)

# 不同偏好产生不同动作
obs = env.obs_space.sample(jax.random.PRNGKey(0))
from evorl.sample_batch import SampleBatch
sample_batch = SampleBatch(obs=obs)

actions1, _ = agent.evaluate_actions(agent_state_pref1, sample_batch, jax.random.PRNGKey(0))
actions2, _ = agent.evaluate_actions(agent_state_pref2, sample_batch, jax.random.PRNGKey(0))
# actions1 ≠ actions2
```

#### 创建 PSL-SAC Agent

```python
from evorl.algorithms.contrib.psl import make_psl_sac_agent

agent = make_psl_sac_agent(
    action_space=env.action_space,
    num_objectives=2,
    num_critics=2,
    critic_hidden_layer_sizes=(256, 256),
    actor_hidden_layer_sizes=(256, 256),
    film_hidden_sizes=(256,),
    init_alpha=1.0,
    discount=0.99,
)

agent_state = agent.init(env.obs_space, env.action_space, jax.random.PRNGKey(42))
```

#### 评估 Pareto 前沿

```python
import numpy as np

# 训练完成后，用不同偏好评估
n_preferences = 50
pareto_front = []

for i in range(n_preferences):
    # 在 2D 单纯形上均匀采样
    w = i / (n_preferences - 1)
    preference = jnp.array([w, 1 - w])

    agent_state_eval = agent_state.replace(
        extra_state=PyTreeDict(preference=preference)
    )

    # 评估该偏好下的策略
    eval_metrics, _ = evaluator.evaluate(agent_state_eval, key)
    pareto_front.append(eval_metrics.episode_returns)

# pareto_front 即为近似 Pareto 前沿
```

---

## API 参考

### 偏好工具

| 函数 | 签名 | 描述 |
|------|------|------|
| `sample_preference` | `(key, num_objectives, method, temperature) → Array` | 从单纯形采样偏好 |
| `scalarize_reward` | `(rewards, preference, method) → Array` | 标量化多目标奖励 |

### Agent 工厂函数

| 函数 | 描述 |
|------|------|
| `make_psl_ppo_agent(action_space, ...)` | 创建 PSL-PPO agent |
| `make_psl_sac_agent(action_space, ...)` | 创建 PSL-SAC agent |

### Agent 类

| 类 | Base | 描述 |
|----|------|------|
| `PSLPPOAgent` | `Agent` | PPO + FiLM 条件化 |
| `PSLSACAgent` | `Agent` | SAC + FiLM 条件化 |

### Workflow 类

| 类 | Base | 描述 |
|----|------|------|
| `PSLPPOWorkflow` | `OnPolicyWorkflow` | PSL-PPO 训练流程 |
| `PSLSACWorkflow` | `OffPolicyWorkflowTemplate` | PSL-SAC 训练流程 |
| `PSLWorkflow` | - | `PSLPPOWorkflow` 的别名 (向后兼容) |

### 网络工厂函数

| 函数 | 描述 |
|------|------|
| `make_psl_policy_network(action_size, ...)` | 创建 FiLM-Policy 网络 |
| `make_psl_value_network(...)` | 创建 FiLM-Value 网络 |
| `make_psl_q_network(n_stack, ...)` | 创建 FiLM-Q 网络 (SAC/TD3) |

### 网络类

| 类 | 输入 | 输出 | 描述 |
|----|------|------|------|
| `FiLMModulation` | (features, condition) | modulated features | FiLM 调制层 |
| `PSLFiLMPolicyNetwork` | (obs, preference) | raw_actions | FiLM 策略网络 |
| `PSLFiLMValueNetwork` | (obs, preference) | V(s) | FiLM 价值网络 |
| `PSLFiLMQNetwork` | (obs, action, preference) | Q(s,a) | FiLM Q 网络 |

---

## 扩展指南

### 添加新的 Base Agent (如 TD3)

1. **在 `hypernetwork.py` 中**：无需修改，`PSLFiLMQNetwork` 已支持 twin critics

2. **在 `psl.py` 中**：添加 `PSLTD3Agent` 和 `PSLTD3Workflow`

```python
class PSLTD3Agent(Agent):
    """PSL-TD3: 镜像 TD3Agent，使用 FiLM 条件化网络。"""

    critic_network: nn.Module   # PSLFiLMQNetwork
    actor_network: nn.Module    # PSLFiLMPolicyNetwork

    def critic_loss(self, agent_state, sample_batch, key):
        # 标准 TD3 critic loss (与 SAC 类似但无熵项)
        ...

    def actor_loss(self, agent_state, sample_batch, key):
        # 标准 TD3 actor loss (确定性策略梯度)
        ...

    def delayed_actor_loss(self, agent_state, sample_batch, key):
        # TD3 延迟策略更新
        ...
```

3. **添加配置文件** `configs/agent/contrib/psl_td3.yaml`

4. **注册**：确保 `workflow_cls` 指向新 Workflow

### 自定义偏好采样策略

```python
def custom_preference_sampling(key, num_objectives, **kwargs):
    """自定义偏好采样：例如偏好集中在某些区域。"""
    # 示例：在 Pareto 前沿的特定区域密集采样
    weights = jax.random.dirichlet(key, jnp.array([2.0, 0.5]))
    return weights
```

### 自定义标量化方法

```python
def custom_scalarize(rewards, preference, **kwargs):
    """自定义标量化：例如 augmented Chebyshev。"""
    rho = kwargs.get("rho", 0.01)
    return jnp.min(rewards * preference, axis=-1) + rho * jnp.sum(rewards * preference, axis=-1)
```

---

## 常见问题

### Q: PSL 与标准 RL 的主要区别是什么？

PSL 在标准 RL 基础上只增加了两个操作：
1. **偏好注入**：通过 FiLM 调制将偏好向量注入网络
2. **奖励标量化**：将向量奖励转换为标量

训练算法 (PPO/SAC) 的核心逻辑完全不变。

### Q: 如何选择偏好采样方法？

- **uniform**: 默认选择，均匀覆盖 Pareto 前沿
- **dirichlet** (temperature<1): 当需要更多极端偏好策略时
- **corner**: 当需要确保极端策略也被训练时

### Q: 如何选择标量化方法？

- **weighted_sum**: 凸 Pareto 前沿（最常见），线性组合
- **chebyshev**: 凹 Pareto 前沿，能找到非凸解，但可能引入次优解

### Q: FiLM 和直接参数生成有什么区别？

| 特性 | FiLM 调制 | 直接参数生成 |
|------|----------|------------|
| 参数量 | 少（只生成 scale/shift） | 多（生成完整网络参数） |
| 训练稳定性 | 高（仿射变换） | 低（大参数空间） |
| 表达力 | 中等 | 高 |
| 计算开销 | 小 | 大 |

对于大多数 MORL 任务，FiLM 已足够表达偏好对策略的影响。

### Q: 如何处理单目标环境？

PSL 完全兼容单目标环境。当 `num_objectives=1` 时，偏好向量退化为 `[1.0]`，标量化是恒等操作，FiLM 调制退化为标准网络。但建议直接使用标准 PPO/SAC。

### Q: 训练时每个 iteration 都换偏好，会不会导致训练不稳定？

这是 PSL 的核心设计选择。通过 FiLM 的平滑调制特性，不同偏好之间的策略是连续变化的，因此训练是稳定的。实践中，均匀采样的偏好分布效果最好。

### Q: 如何评估训练后的 Pareto 前沿？

训练完成后，用一组均匀分布的偏好向量评估策略：

```python
# 2 目标
preferences = [jnp.array([w, 1-w]) for w in np.linspace(0, 1, 50)]
# 3+ 目标
preferences = [sample_preference(key, K, "uniform") for key, _ in zip(keys, range(200))]
```

对每个偏好评估策略，收集各目标的回报，绘制散点图即为 Pareto 前沿。

### Q: Replay Buffer 中存储的奖励是向量还是标量？

在 PSL-SAC 中，rollout 收集的向量奖励会在存入 Replay Buffer **之前**被标量化。因此 Buffer 中存储的是标量奖励。这意味着 Buffer 中的数据与当前偏好绑定，偏好切换后旧数据仍然有效（因为标量化后的奖励与标准 RL 一致）。

### Q: 文件位置

| 文件 | 路径 |
|------|------|
| 算法实现 | `evorl/evorl/algorithms/contrib/psl.py` |
| FiLM 网络 | `evorl/evorl/networks/hypernetwork.py` |
| PPO 配置 | `evorl/configs/agent/contrib/psl.yaml` |
| SAC 配置 | `evorl/configs/agent/contrib/psl_sac.yaml` |
| 测试 | `evorl/tests/test_psl.py` |
