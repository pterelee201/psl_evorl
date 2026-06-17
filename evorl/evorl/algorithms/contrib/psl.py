"""Pareto Set Learning for Multi-Objective Reinforcement Learning (PSL-MORL).

Implements PSL as a lightweight wrapper that adds FiLM preference conditioning
to standard RL agents (PPO, SAC, TD3). PSL only controls preference:
  sample omega -> FiLM conditions policy/value/Q -> scalarize reward -> base RL loss

The key design principle: **PSL does NOT implement its own loss function**.
Each agent variant (PSLPPOAgent, PSLSACAgent) delegates loss computation to
the base algorithm's logic, but with FiLM-conditioned networks that accept
preference as an additional input.

Reference: arXiv 2501.06773
"""

import logging
import math
from functools import partial
from typing import Any

import chex
import flax.linen as nn
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import optax
from omegaconf import DictConfig

from evorl.agent import Agent, AgentState
from evorl.distributed import agent_gradient_update, psum, pmean
from evorl.distribution import get_categorical_dist, get_tanh_norm_dist
from evorl.envs import AutoresetMode, create_env, Space, Box, Discrete
from evorl.evaluators import Evaluator
from evorl.metrics import EvaluateMetric, MetricBase, metric_field
from evorl.networks import (
    make_psl_policy_network,
    make_psl_value_network,
    make_psl_q_network,
)
from evorl.replay_buffers import ReplayBuffer
from evorl.rollout import rollout
from evorl.sample_batch import SampleBatch
from evorl.types import (
    MISSING_REWARD,
    LossDict,
    Params,
    PolicyExtraInfo,
    PyTreeData,
    PyTreeDict,
    State,
    pytree_field,
)
from evorl.utils import running_statistics
from evorl.utils.jax_utils import tree_get, tree_stop_gradient, scan_and_mean
from evorl.utils.rl_toolkits import (
    average_episode_discount_return,
    compute_gae_with_horizon,
    flatten_rollout_trajectory,
    approximate_kl,
    soft_target_update,
)
from evorl.workflows import OnPolicyWorkflow
from evorl.recorders import add_prefix

from evorl.algorithms.offpolicy_utils import (
    OffPolicyWorkflowTemplate,
    clean_trajectory,
    skip_replay_buffer_state,
)

logger = logging.getLogger(__name__)


# ============================================================
# Preference utilities (shared by all PSL agents/workflows)
# ============================================================


def sample_preference(
    key: chex.PRNGKey,
    num_objectives: int,
    method: str = "uniform",
    temperature: float = 1.0,
) -> jax.Array:
    """Sample a preference vector from the simplex.

    Args:
        key: JAX PRNGKey.
        num_objectives: Number of objectives.
        method: Sampling method - "uniform", "dirichlet", or "corner".
        temperature: Temperature for Dirichlet distribution.

    Returns:
        Preference vector of shape (num_objectives,) that sums to 1.
    """
    if method == "uniform":
        preference = jax.random.dirichlet(key, jnp.ones(num_objectives))
    elif method == "dirichlet":
        preference = jax.random.dirichlet(
            key, jnp.ones(num_objectives) * temperature
        )
    elif method == "corner":
        idx = jax.random.randint(key, (), 0, num_objectives)
        preference = jnp.eye(num_objectives)[idx]
    else:
        raise ValueError(f"Unknown preference sampling method: {method}")
    return preference


def scalarize_reward(
    rewards: jax.Array,
    preference: jax.Array,
    method: str = "weighted_sum",
) -> jax.Array:
    """Scalarize multi-objective rewards using preference vector.

    Args:
        rewards: Multi-objective rewards, shape (..., num_objectives).
        preference: Preference vector, shape (num_objectives,).
        method: Scalarization method - "weighted_sum" or "chebyshev".

    Returns:
        Scalarized rewards, shape (...).
    """
    if method == "weighted_sum":
        return jnp.sum(rewards * preference, axis=-1)
    elif method == "chebyshev":
        return jnp.min(rewards * preference, axis=-1)
    else:
        raise ValueError(f"Unknown scalarization method: {method}")


# ============================================================
# PSL-PPO Agent (on-policy)
# ============================================================


class PSLPPONetworkParams(PyTreeData):
    """Network params for PSL-PPO agent."""

    policy_params: Params
    value_params: Params


class PSLPPOAgent(Agent):
    """PSL agent wrapping PPO with FiLM-conditioned networks.

    This agent mirrors PPOAgent exactly, but uses FiLM-conditioned policy
    and value networks that accept preference omega as additional input.
    The loss function is standard PPO (clip + value + entropy) - PSL only
    adds preference conditioning.

    The preference is stored in ``agent_state.extra_state.preference`` and
    set by the workflow before each rollout/loss call.
    """

    continuous_action: bool
    policy_network: nn.Module
    value_network: nn.Module
    obs_preprocessor: Any = pytree_field(default=None, static=True)

    num_objectives: int = 2
    clip_epsilon: float = 0.2
    normalize_gae: bool = True

    @property
    def normalize_obs(self):
        return self.obs_preprocessor is not None

    def _get_preference(self, agent_state: AgentState) -> jax.Array:
        return agent_state.extra_state.preference

    def init(
        self, obs_space: Space, action_space: Space, key: chex.PRNGKey
    ) -> AgentState:
        policy_key, value_key = jax.random.split(key, 2)

        dummy_obs = jtu.tree_map(lambda x: x[None, ...], obs_space.sample(key))
        dummy_preference = jnp.ones(self.num_objectives) / self.num_objectives

        policy_params = self.policy_network.init(policy_key, dummy_obs, dummy_preference)
        value_params = self.value_network.init(value_key, dummy_obs, dummy_preference)

        params_state = PSLPPONetworkParams(
            policy_params=policy_params, value_params=value_params
        )

        if self.normalize_obs:
            obs_preprocessor_state = running_statistics.init_state(
                tree_get(dummy_obs, 0)
            )
        else:
            obs_preprocessor_state = None

        return AgentState(
            params=params_state,
            obs_preprocessor_state=obs_preprocessor_state,
            extra_state=PyTreeDict(preference=dummy_preference),
        )

    def compute_actions(
        self, agent_state: AgentState, sample_batch: SampleBatch, key: chex.PRNGKey
    ) -> tuple[Any, PolicyExtraInfo]:
        obs = sample_batch.obs
        if self.normalize_obs:
            obs = self.obs_preprocessor(obs, agent_state.obs_preprocessor_state)

        preference = self._get_preference(agent_state)
        raw_actions = self.policy_network.apply(
            agent_state.params.policy_params, obs, preference
        )

        if self.continuous_action:
            actions_dist = get_tanh_norm_dist(*jnp.split(raw_actions, 2, axis=-1))
        else:
            actions_dist = get_categorical_dist(raw_actions)

        actions = actions_dist.sample(seed=key)
        policy_extras = PyTreeDict(logp=actions_dist.log_prob(actions))

        return actions, policy_extras

    def evaluate_actions(
        self, agent_state: AgentState, sample_batch: SampleBatch, key: chex.PRNGKey
    ) -> tuple[Any, PolicyExtraInfo]:
        obs = sample_batch.obs
        if self.normalize_obs:
            obs = self.obs_preprocessor(obs, agent_state.obs_preprocessor_state)

        preference = self._get_preference(agent_state)
        raw_actions = self.policy_network.apply(
            agent_state.params.policy_params, obs, preference
        )

        if self.continuous_action:
            actions_dist = get_tanh_norm_dist(*jnp.split(raw_actions, 2, axis=-1))
        else:
            actions_dist = get_categorical_dist(raw_actions)

        actions = actions_dist.mode()
        return actions, PyTreeDict()

    def loss(
        self, agent_state: AgentState, sample_batch: SampleBatch, key: chex.PRNGKey
    ) -> LossDict:
        """Standard PPO loss with FiLM-conditioned networks."""
        obs = sample_batch.obs
        if self.normalize_obs:
            obs = self.obs_preprocessor(obs, agent_state.obs_preprocessor_state)

        preference = self._get_preference(agent_state)
        mask = jnp.logical_not(sample_batch.extras.env_extras.autoreset)

        # Critic
        vs = self.value_network.apply(
            agent_state.params.value_params, obs, preference
        )
        v_targets = sample_batch.extras.v_targets
        critic_loss = optax.squared_error(vs, v_targets).mean(where=mask)

        # Actor
        raw_actions = self.policy_network.apply(
            agent_state.params.policy_params, obs, preference
        )

        if self.continuous_action:
            actions_dist = get_tanh_norm_dist(*jnp.split(raw_actions, 2, axis=-1))
        else:
            actions_dist = get_categorical_dist(raw_actions)

        actions_logp = actions_dist.log_prob(sample_batch.actions)
        behavior_actions_logp = sample_batch.extras.policy_extras.logp

        advantages = sample_batch.extras.advantages
        if self.normalize_gae:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        logrho = actions_logp - behavior_actions_logp
        rho = jnp.exp(logrho)

        policy_sorrogate_loss1 = rho * advantages
        policy_sorrogate_loss2 = (
            jnp.clip(rho, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
        )
        actor_loss = -jnp.minimum(
            policy_sorrogate_loss1, policy_sorrogate_loss2
        ).mean(where=mask)

        if self.continuous_action:
            actor_entropy = actions_dist.entropy(seed=key).mean(where=mask)
        else:
            actor_entropy = actions_dist.entropy().mean(where=mask)

        approx_kl = approximate_kl(logrho)

        return PyTreeDict(
            actor_loss=actor_loss,
            critic_loss=critic_loss,
            actor_entropy=actor_entropy,
            approx_kl=approx_kl,
        )

    def compute_values(
        self, agent_state: AgentState, sample_batch: SampleBatch
    ) -> chex.Array:
        obs = sample_batch.obs
        if self.normalize_obs:
            obs = self.obs_preprocessor(obs, agent_state.obs_preprocessor_state)

        preference = self._get_preference(agent_state)
        return self.value_network.apply(
            agent_state.params.value_params, obs, preference
        )


def make_psl_ppo_agent(
    action_space: Space,
    num_objectives: int = 2,
    clip_epsilon: float = 0.2,
    actor_hidden_layer_sizes: tuple[int, ...] = (256, 256),
    critic_hidden_layer_sizes: tuple[int, ...] = (256, 256),
    film_hidden_sizes: tuple[int, ...] = (256,),
    normalize_obs: bool = False,
    normalize_gae: bool = False,
    policy_obs_key: str = "",
    value_obs_key: str = "",
) -> PSLPPOAgent:
    """Create a PSL-PPO agent with FiLM-conditioned networks."""
    if isinstance(action_space, Box):
        action_size = action_space.shape[0] * 2
        continuous_action = True
    elif isinstance(action_space, Discrete):
        action_size = action_space.n
        continuous_action = False
    else:
        raise NotImplementedError(f"Unsupported action space: {action_space}")

    policy_network = make_psl_policy_network(
        action_size=action_size,
        hidden_layer_sizes=actor_hidden_layer_sizes,
        preference_dim=num_objectives,
        film_hidden_sizes=film_hidden_sizes,
        activation_final=nn.tanh if continuous_action else None,
        obs_key=policy_obs_key,
    )

    value_network = make_psl_value_network(
        hidden_layer_sizes=critic_hidden_layer_sizes,
        preference_dim=num_objectives,
        film_hidden_sizes=film_hidden_sizes,
        obs_key=value_obs_key,
    )

    if normalize_obs:
        obs_preprocessor = running_statistics.normalize
    else:
        obs_preprocessor = None

    return PSLPPOAgent(
        continuous_action=continuous_action,
        policy_network=policy_network,
        value_network=value_network,
        obs_preprocessor=obs_preprocessor,
        num_objectives=num_objectives,
        clip_epsilon=clip_epsilon,
        normalize_gae=normalize_gae,
    )


# ============================================================
# PSL-SAC Agent (off-policy)
# ============================================================


class PSLSACNetworkParams(PyTreeData):
    """Network params for PSL-SAC agent."""

    critic_params: Params
    target_critic_params: Params
    actor_params: Params
    log_alpha: Params


class PSLSACAgent(Agent):
    """PSL agent wrapping SAC with FiLM-conditioned networks.

    This agent mirrors SACAgent exactly, but uses FiLM-conditioned actor
    and critic networks that accept preference omega as additional input.
    The loss functions (critic_loss, actor_loss, alpha_loss) are standard
    SAC - PSL only adds preference conditioning.
    """

    critic_network: nn.Module
    actor_network: nn.Module
    obs_preprocessor: Any = pytree_field(default=None, static=True)

    init_alpha: float = 1.0
    discount: float = 0.99
    num_objectives: int = 2

    @property
    def normalize_obs(self):
        return self.obs_preprocessor is not None

    def _get_preference(self, agent_state: AgentState) -> jax.Array:
        return agent_state.extra_state.preference

    def init(
        self, obs_space: Space, action_space: Space, key: chex.PRNGKey
    ) -> AgentState:
        key, critic_key, actor_key = jax.random.split(key, num=3)

        dummy_obs = jtu.tree_map(lambda x: x[None, ...], obs_space.sample(key))
        dummy_action = action_space.sample(key)[None, ...]
        dummy_preference = jnp.ones(self.num_objectives) / self.num_objectives

        critic_params = self.critic_network.init(
            critic_key, dummy_obs, dummy_action, dummy_preference
        )
        target_critic_params = critic_params

        actor_params = self.actor_network.init(
            actor_key, dummy_obs, dummy_preference
        )

        log_alpha = jnp.log(jnp.float32(self.init_alpha))

        params_state = PSLSACNetworkParams(
            critic_params=critic_params,
            target_critic_params=target_critic_params,
            actor_params=actor_params,
            log_alpha=log_alpha,
        )

        if self.normalize_obs:
            obs_preprocessor_state = running_statistics.init_state(
                tree_get(dummy_obs, 0)
            )
        else:
            obs_preprocessor_state = None

        target_entropy = -jnp.prod(jnp.array(action_space.shape, dtype=jnp.float32))

        return AgentState(
            params=params_state,
            obs_preprocessor_state=obs_preprocessor_state,
            extra_state=PyTreeDict(
                preference=dummy_preference,
                target_entropy=target_entropy,
            ),
        )

    def compute_actions(
        self, agent_state: AgentState, sample_batch: SampleBatch, key: chex.PRNGKey
    ) -> tuple[Any, PolicyExtraInfo]:
        obs = sample_batch.obs
        if self.normalize_obs:
            obs = self.obs_preprocessor(obs, agent_state.obs_preprocessor_state)

        preference = self._get_preference(agent_state)
        raw_actions = self.actor_network.apply(
            agent_state.params.actor_params, obs, preference
        )
        actions_dist = get_tanh_norm_dist(*jnp.split(raw_actions, 2, axis=-1))
        actions = actions_dist.sample(seed=key)
        return actions, PyTreeDict()

    def evaluate_actions(
        self, agent_state: AgentState, sample_batch: SampleBatch, key: chex.PRNGKey
    ) -> tuple[Any, PolicyExtraInfo]:
        obs = sample_batch.obs
        if self.normalize_obs:
            obs = self.obs_preprocessor(obs, agent_state.obs_preprocessor_state)

        preference = self._get_preference(agent_state)
        raw_actions = self.actor_network.apply(
            agent_state.params.actor_params, obs, preference
        )
        actions_dist = get_tanh_norm_dist(*jnp.split(raw_actions, 2, axis=-1))
        actions = actions_dist.mode()
        return actions, PyTreeDict()

    def alpha_loss(
        self, agent_state: AgentState, sample_batch: SampleBatch, key: chex.PRNGKey
    ) -> LossDict:
        """Standard SAC alpha loss with FiLM-conditioned actor."""
        obs = sample_batch.obs
        if self.normalize_obs:
            obs = self.obs_preprocessor(obs, agent_state.obs_preprocessor_state)

        preference = self._get_preference(agent_state)
        raw_actions = self.actor_network.apply(
            agent_state.params.actor_params, obs, preference
        )
        actions_dist = get_tanh_norm_dist(*jnp.split(raw_actions, 2, axis=-1))
        actions = actions_dist.sample(seed=key)
        actions_logp = actions_dist.log_prob(actions)

        target_entropy = agent_state.extra_state.target_entropy
        alpha = jnp.exp(agent_state.params.log_alpha)
        alpha_loss = jnp.mean(
            -alpha * jax.lax.stop_gradient(actions_logp + target_entropy)
        )

        return PyTreeDict(
            alpha_loss=alpha_loss, log_alpha=agent_state.params.log_alpha, alpha=alpha
        )

    def actor_loss(
        self, agent_state: AgentState, sample_batch: SampleBatch, key: chex.PRNGKey
    ) -> LossDict:
        """Standard SAC actor loss with FiLM-conditioned networks."""
        actor_key, entropy_key = jax.random.split(key, 2)
        obs = sample_batch.obs
        if self.normalize_obs:
            obs = self.obs_preprocessor(obs, agent_state.obs_preprocessor_state)

        preference = self._get_preference(agent_state)
        alpha = jnp.exp(agent_state.params.log_alpha)

        raw_actions = self.actor_network.apply(
            agent_state.params.actor_params, obs, preference
        )
        actions_dist = get_tanh_norm_dist(*jnp.split(raw_actions, 2, axis=-1))
        actions = actions_dist.sample(seed=actor_key)
        actions_logp = actions_dist.log_prob(actions)

        qs = self.critic_network.apply(
            agent_state.params.critic_params, obs, actions, preference
        )
        qs_min = jnp.min(qs, axis=-1)
        actor_loss = jnp.mean(alpha * actions_logp - qs_min)
        entropy = actions_dist.entropy(seed=entropy_key).mean()

        return PyTreeDict(actor_loss=actor_loss, entropy=entropy)

    def critic_loss(
        self, agent_state: AgentState, sample_batch: SampleBatch, key: chex.PRNGKey
    ) -> LossDict:
        """Standard SAC critic loss with FiLM-conditioned networks."""
        obs = sample_batch.obs
        next_obs = sample_batch.extras.env_extras.ori_obs
        if self.normalize_obs:
            obs = self.obs_preprocessor(obs, agent_state.obs_preprocessor_state)
            next_obs = self.obs_preprocessor(
                next_obs, agent_state.obs_preprocessor_state
            )

        preference = self._get_preference(agent_state)
        discounts = self.discount * (1 - sample_batch.extras.env_extras.termination)
        alpha = jnp.exp(agent_state.params.log_alpha)

        qs = self.critic_network.apply(
            agent_state.params.critic_params, obs, sample_batch.actions, preference
        )

        next_raw_actions = self.actor_network.apply(
            agent_state.params.actor_params, next_obs, preference
        )
        next_actions_dist = get_tanh_norm_dist(
            *jnp.split(next_raw_actions, 2, axis=-1)
        )
        next_actions = next_actions_dist.sample(seed=key)
        next_actions_logp = next_actions_dist.log_prob(next_actions)

        next_qs = self.critic_network.apply(
            agent_state.params.target_critic_params,
            next_obs,
            next_actions,
            preference,
        )
        qs_target = sample_batch.rewards + discounts * (
            jnp.min(next_qs, axis=-1) - alpha * next_actions_logp
        )
        qs_target = jnp.broadcast_to(qs_target[..., None], (*qs_target.shape, 2))

        q_loss = optax.squared_error(qs, qs_target).sum(-1).mean()
        return PyTreeDict(critic_loss=q_loss)


def make_psl_sac_agent(
    action_space: Space,
    num_objectives: int = 2,
    num_critics: int = 2,
    critic_hidden_layer_sizes: tuple[int, ...] = (256, 256),
    actor_hidden_layer_sizes: tuple[int, ...] = (256, 256),
    film_hidden_sizes: tuple[int, ...] = (256,),
    init_alpha: float = 1.0,
    discount: float = 0.99,
    normalize_obs: bool = False,
    policy_obs_key: str = "",
    value_obs_key: str = "",
) -> PSLSACAgent:
    """Create a PSL-SAC agent with FiLM-conditioned networks."""
    if isinstance(action_space, Box):
        action_size = action_space.shape[0] * 2
    else:
        raise NotImplementedError("PSL-SAC only supports continuous action spaces")

    actor_network = make_psl_policy_network(
        action_size=action_size,
        hidden_layer_sizes=actor_hidden_layer_sizes,
        preference_dim=num_objectives,
        film_hidden_sizes=film_hidden_sizes,
        activation_final=nn.tanh,
        obs_key=policy_obs_key,
    )

    critic_network = make_psl_q_network(
        n_stack=num_critics,
        hidden_layer_sizes=critic_hidden_layer_sizes,
        preference_dim=num_objectives,
        film_hidden_sizes=film_hidden_sizes,
        obs_key=value_obs_key,
    )

    if normalize_obs:
        obs_preprocessor = running_statistics.normalize
    else:
        obs_preprocessor = None

    return PSLSACAgent(
        critic_network=critic_network,
        actor_network=actor_network,
        obs_preprocessor=obs_preprocessor,
        init_alpha=init_alpha,
        discount=discount,
        num_objectives=num_objectives,
    )


# ============================================================
# PSL-PPO Workflow (on-policy)
# ============================================================


class PSLTrainMetric(MetricBase):
    """Training metrics for PSL workflow, extends TrainMetric with preference."""

    train_episode_return: chex.Array | None = None
    loss: chex.Array = jnp.zeros(())
    raw_loss_dict: LossDict = metric_field(default_factory=PyTreeDict, reduce_fn=psum)
    preference: chex.Array = jnp.zeros((2,))
    mo_episode_returns: chex.Array | None = None  # [num_objectives] per-objective returns


class PSLSACTrainMetric(MetricBase):
    """Training metrics for PSL-SAC workflow."""

    critic_loss: chex.Array
    actor_loss: chex.Array
    alpha_loss: chex.Array | None = None
    raw_loss_dict: LossDict = metric_field(default_factory=PyTreeDict, reduce_fn=pmean)
    preference: chex.Array = jnp.zeros((2,))


class PSLEvaluateMetric(MetricBase):
    """Evaluation metrics for PSL workflow with multi-objective support.

    Attributes:
        episode_returns: Scalarized episode return (for backward compatibility).
        episode_lengths: Mean episode length.
        mo_returns: Per-objective mean returns, shape [num_objectives]. None for single-objective.
        preference: Current preference vector, shape [num_objectives]. None for single-objective.
    """

    episode_returns: chex.Array = metric_field(reduce_fn=pmean)
    episode_lengths: chex.Array = metric_field(reduce_fn=pmean)
    mo_returns: chex.Array | None = None
    preference: chex.Array | None = None


class PSLPPOWorkflow(OnPolicyWorkflow):
    """PSL-PPO Workflow: preference sampling + reward scalarization + PPO training.

    PSL only adds two things on top of standard PPO:
    1. Per-iteration preference sampling and injection
    2. Reward scalarization for multi-objective environments
    The training loop (GAE, PPO clip, minibatch update) is unchanged.
    """

    @classmethod
    def name(cls):
        return "PSL-PPO"

    @classmethod
    def _rescale_config(cls, config: DictConfig) -> None:
        num_devices = jax.device_count()

        if config.num_envs % num_devices != 0:
            logger.warning(
                f"num_envs({config.num_envs}) cannot be divided by num_devices({num_devices}), "
                f"rescale num_envs to {config.num_envs // num_devices}"
            )
        if config.num_eval_envs % num_devices != 0:
            logger.warning(
                f"num_eval_envs({config.num_eval_envs}) cannot be divided by num_devices({num_devices}), "
                f"rescale num_eval_envs to {config.num_eval_envs // num_devices}"
            )
        if config.minibatch_size % num_devices != 0:
            logger.warning(
                f"minibatch_size({config.minibatch_size}) cannot be divided by num_devices({num_devices}), "
                f"rescale minibatch_size to {config.minibatch_size // num_devices}"
            )

        config.num_envs = config.num_envs // num_devices
        config.num_eval_envs = config.num_eval_envs // num_devices
        config.minibatch_size = config.minibatch_size // num_devices

    @classmethod
    def _build_from_config(cls, config: DictConfig):
        max_episode_steps = config.env.max_episode_steps

        env = create_env(
            config.env,
            episode_length=max_episode_steps,
            parallel=config.num_envs,
            autoreset_mode=AutoresetMode.ENVPOOL,
        )

        agent = make_psl_ppo_agent(
            action_space=env.action_space,
            num_objectives=config.num_objectives,
            clip_epsilon=config.clip_epsilon,
            actor_hidden_layer_sizes=config.agent_network.actor_hidden_layer_sizes,
            critic_hidden_layer_sizes=config.agent_network.critic_hidden_layer_sizes,
            film_hidden_sizes=config.hypernet.film_hidden_sizes,
            normalize_obs=config.normalize_obs,
            normalize_gae=config.normalize_gae,
            policy_obs_key=config.agent_network.policy_obs_key or "",
            value_obs_key=config.agent_network.value_obs_key or "",
        )

        if (
            config.optimizer.grad_clip_norm is not None
            and config.optimizer.grad_clip_norm > 0
        ):
            optimizer = optax.chain(
                optax.clip_by_global_norm(config.optimizer.grad_clip_norm),
                optax.adam(config.optimizer.lr),
            )
        else:
            optimizer = optax.adam(config.optimizer.lr)

        eval_env = create_env(
            config.env,
            episode_length=max_episode_steps,
            parallel=config.num_eval_envs,
            autoreset_mode=AutoresetMode.DISABLED,
        )

        one_step_rollout_steps = config.num_envs * config.rollout_length
        if one_step_rollout_steps % config.minibatch_size != 0:
            logger.warning(
                f"minibatch_size ({config.minibatch_size}) cannot divide num_envs*rollout_length"
            )

        evaluator = Evaluator(
            env=eval_env,
            action_fn=agent.evaluate_actions,
            max_episode_steps=max_episode_steps,
        )

        return cls(env, agent, optimizer, evaluator, config)

    def step(self, state: State) -> tuple[MetricBase, State]:
        key, rollout_key, learn_key, pref_key = jax.random.split(state.key, num=4)

        # ---- PSL: Sample preference ----
        preference = sample_preference(
            pref_key,
            self.config.num_objectives,
            method=self.config.preference_sampling,
        )

        # PSL: Inject preference into agent_state
        agent_state = state.agent_state.replace(
            extra_state=PyTreeDict(preference=preference)
        )

        # ---- Rollout (standard PPO) ----
        trajectory, env_state = rollout(
            self.env.step,
            self.agent.compute_actions,
            state.env_state,
            agent_state,
            rollout_key,
            rollout_length=self.config.rollout_length,
            env_extra_fields=("autoreset", "episode_return", "termination"),
        )

        # ---- Obs normalization ----
        if agent_state.obs_preprocessor_state is not None:
            agent_state = agent_state.replace(
                obs_preprocessor_state=running_statistics.update(
                    agent_state.obs_preprocessor_state,
                    trajectory.obs,
                    dp_axis_name=self.dp_axis_name,
                )
            )

        train_episode_return = average_episode_discount_return(
            trajectory.extras.env_extras.episode_return,
            trajectory.dones,
            dp_axis_name=self.dp_axis_name,
        )

        # ---- PSL: Compute per-objective episode returns if MO ----
        mo_episode_returns = None
        rewards = trajectory.rewards
        is_mo = rewards.ndim > 1 and rewards.shape[-1] == self.config.num_objectives

        if is_mo:
            # episode_return is [T, B, num_objectives], compute per-objective average
            mo_episode_returns = train_episode_return  # [num_objectives]

        # ---- PSL: Scalarize rewards if multi-objective ----
        if is_mo:
            rewards = scalarize_reward(
                rewards, preference, self.config.scalarization_method
            )
            trajectory = trajectory.replace(rewards=rewards)

        # ---- GAE (standard PPO) ----
        _obs = jtu.tree_map(
            lambda obs, next_obs: jnp.concatenate([obs, next_obs[-1:]], axis=0),
            trajectory.obs,
            trajectory.next_obs,
        )
        vs = self.agent.compute_values(agent_state, SampleBatch(obs=_obs))

        v_targets, advantages = compute_gae_with_horizon(
            rewards=trajectory.rewards,
            values=vs,
            dones=trajectory.dones,
            terminations=trajectory.extras.env_extras.termination,
            gae_horizon=self.config.gae_horizon,
            gae_lambda=self.config.gae_lambda,
            discount=self.config.discount,
        )

        trajectory.extras.v_targets = jax.lax.stop_gradient(v_targets)
        trajectory.extras.advantages = jax.lax.stop_gradient(advantages)
        trajectory = tree_stop_gradient(flatten_rollout_trajectory(trajectory))

        # ---- PPO update (standard) ----
        def loss_fn(agent_state, sample_batch, key):
            loss_dict = self.agent.loss(agent_state, sample_batch, key)
            loss_weights = self.config.loss_weights
            loss = jnp.zeros(())
            for loss_key in loss_weights.keys():
                loss += loss_weights[loss_key] * loss_dict[loss_key]
            return loss, loss_dict

        update_fn = agent_gradient_update(
            loss_fn, self.optimizer, dp_axis_name=self.dp_axis_name, has_aux=True
        )

        num_minibatches = (
            self.config.rollout_length
            * self.config.num_envs
            // self.config.minibatch_size
        )

        def _get_shuffled_minibatch(perm_key, x):
            x = x[jax.random.permutation(perm_key, x.shape[0])][
                : num_minibatches * self.config.minibatch_size
            ]
            return x.reshape(
                num_minibatches, self.config.minibatch_size, *x.shape[1:]
            )

        def minibatch_step(carry, trajectory):
            opt_state, agent_state, key = carry
            key, learn_key = jax.random.split(key)

            (loss, loss_dict), agent_state, opt_state = update_fn(
                opt_state, agent_state, trajectory, learn_key
            )
            return (opt_state, agent_state, key), (loss, loss_dict)

        def epoch_step(carry, _):
            opt_state, agent_state, key = carry
            perm_key, learn_key = jax.random.split(key, num=2)

            (opt_state, agent_state, key), (loss, loss_dict) = scan_and_mean(
                minibatch_step,
                (opt_state, agent_state, learn_key),
                jtu.tree_map(partial(_get_shuffled_minibatch, perm_key), trajectory),
                length=num_minibatches,
            )
            return (opt_state, agent_state, key), (loss, loss_dict)

        (opt_state, agent_state, _), (loss, loss_dict) = scan_and_mean(
            epoch_step,
            (state.opt_state, agent_state, learn_key),
            None,
            length=self.config.reuse_rollout_epochs,
        )

        # ---- Metrics ----
        sampled_timesteps = psum(
            jnp.uint32(self.config.rollout_length * self.config.num_envs),
            axis_name=self.dp_axis_name,
        )
        sampled_epsiodes = psum(
            trajectory.dones.sum().astype(jnp.uint32), axis_name=self.dp_axis_name
        )

        workflow_metrics = state.metrics.replace(
            sampled_timesteps=state.metrics.sampled_timesteps + sampled_timesteps,
            sampled_episodes=state.metrics.sampled_episodes + sampled_epsiodes,
            iterations=state.metrics.iterations + 1,
        ).all_reduce(dp_axis_name=self.dp_axis_name)

        train_metrics = PSLTrainMetric(
            train_episode_return=train_episode_return,
            loss=loss,
            raw_loss_dict=loss_dict,
            preference=preference,
            mo_episode_returns=mo_episode_returns,
        ).all_reduce(dp_axis_name=self.dp_axis_name)

        return train_metrics, state.replace(
            key=key,
            metrics=workflow_metrics,
            agent_state=agent_state,
            env_state=env_state,
            opt_state=opt_state,
        )

    def evaluate(self, state: State) -> tuple[MetricBase, State]:
        """Evaluate with preference-conditioned policy.

        For MO environments, returns per-objective episode returns as a vector
        (shape: [num_objectives]) so that each objective can be tracked
        separately in wandb. Also records the scalarized return.

        For single-objective environments, returns a scalar as usual.
        """
        key, eval_key = jax.random.split(state.key, num=2)

        raw_eval_metrics = self.evaluator.evaluate(
            state.agent_state, eval_key, num_episodes=self.config.eval_episodes
        )

        episode_returns = raw_eval_metrics.episode_returns
        # Handle MO: episode_returns shape is [num_episodes, num_objectives]
        if episode_returns.ndim > 1 and episode_returns.shape[-1] == self.config.num_objectives:
            # Per-objective mean returns: shape [num_objectives]
            mo_returns = episode_returns.mean(axis=0)

            # Scalarized return for reference
            preference = state.agent_state.extra_state.preference
            scalarized_return = jnp.sum(mo_returns * preference)

            eval_metrics = PSLEvaluateMetric(
                episode_returns=scalarized_return,
                episode_lengths=raw_eval_metrics.episode_lengths.mean(),
                mo_returns=mo_returns,
                preference=preference,
            ).all_reduce(dp_axis_name=self.dp_axis_name)
        else:
            eval_metrics = PSLEvaluateMetric(
                episode_returns=episode_returns.mean(),
                episode_lengths=raw_eval_metrics.episode_lengths.mean(),
            ).all_reduce(dp_axis_name=self.dp_axis_name)

        state = state.replace(key=key)
        return eval_metrics, state

    def learn(self, state: State) -> State:
        one_step_timesteps = self.config.rollout_length * self.config.num_envs
        num_iters = math.ceil(self.config.total_timesteps / one_step_timesteps)

        start_iteration = state.metrics.iterations

        for i in range(start_iteration, num_iters):
            train_metrics, state = self.step(state)
            workflow_metrics = state.metrics

            iters = i + 1

            self.recorder.write(workflow_metrics.to_local_dict(), iters)
            train_metric_data = train_metrics.to_local_dict()
            ep_return = train_metrics.train_episode_return
            if ep_return is not None and jnp.all(ep_return == MISSING_REWARD):
                train_metric_data["train_episode_return"] = None
            self.recorder.write(train_metric_data, iters)

            if iters % self.config.eval_interval == 0 or iters == num_iters:
                eval_metrics, state = self.evaluate(state)
                eval_data = add_prefix(eval_metrics.to_local_dict(), "eval")

                # Log per-objective returns separately for wandb tracking
                mo_returns = eval_metrics.mo_returns
                if mo_returns is not None:
                    mo_returns_np = np.array(mo_returns)
                    for obj_idx in range(len(mo_returns_np)):
                        eval_data[f"eval/obj_{obj_idx}_return"] = float(mo_returns_np[obj_idx])
                    preference_np = np.array(eval_metrics.preference)
                    for obj_idx in range(len(preference_np)):
                        eval_data[f"eval/preference_{obj_idx}"] = float(preference_np[obj_idx])
                    # Remove the array entries (already expanded into per-objective keys)
                    eval_data.pop("eval/mo_returns", None)
                    eval_data.pop("eval/preference", None)

                self.recorder.write(eval_data, iters)

            self.checkpoint_manager.save(
                iters,
                state,
                force=iters == num_iters,
            )

        return state


# ============================================================
# PSL-SAC Workflow (off-policy)
# ============================================================


class PSLSACWorkflow(OffPolicyWorkflowTemplate):
    """PSL-SAC Workflow: preference sampling + reward scalarization + SAC training.

    PSL only adds two things on top of standard SAC:
    1. Per-iteration preference sampling and injection
    2. Reward scalarization for multi-objective environments
    The training loop (critic/actor/alpha update, target update) is unchanged.
    """

    @classmethod
    def name(cls):
        return "PSL-SAC"

    @classmethod
    def _rescale_config(cls, config: DictConfig) -> None:
        num_devices = jax.device_count()

        if config.num_envs % num_devices != 0:
            logger.warning(
                f"num_envs({config.num_envs}) cannot be divided by num_devices({num_devices}), "
                f"rescale num_envs to {config.num_envs // num_devices}"
            )
        if config.num_eval_envs % num_devices != 0:
            logger.warning(
                f"num_eval_envs({config.num_eval_envs}) cannot be divided by num_devices({num_devices}), "
                f"rescale num_eval_envs to {config.num_eval_envs // num_devices}"
            )
        if config.replay_buffer_capacity % num_devices != 0:
            logger.warning(
                f"replay_buffer_capacity({config.replay_buffer_capacity}) cannot be divided by num_devices({num_devices}), "
                f"rescale replay_buffer_capacity to {config.replay_buffer_capacity // num_devices}"
            )
        if config.random_timesteps % num_devices != 0:
            logger.warning(
                f"random_timesteps({config.random_timesteps}) cannot be divided by num_devices({num_devices}), "
                f"rescale random_timesteps to {config.random_timesteps // num_devices}"
            )
        if config.learning_start_timesteps % num_devices != 0:
            logger.warning(
                f"learning_start_timesteps({config.learning_start_timesteps}) cannot be divided by num_devices({num_devices}), "
                f"rescale learning_start_timesteps to {config.learning_start_timesteps // num_devices}"
            )

        config.num_envs = config.num_envs // num_devices
        config.num_eval_envs = config.num_eval_envs // num_devices
        config.replay_buffer_capacity = config.replay_buffer_capacity // num_devices
        config.random_timesteps = config.random_timesteps // num_devices
        config.learning_start_timesteps = config.learning_start_timesteps // num_devices

    @classmethod
    def _build_from_config(cls, config: DictConfig):
        env = create_env(
            config.env,
            episode_length=config.env.max_episode_steps,
            parallel=config.num_envs,
            autoreset_mode=AutoresetMode.NORMAL,
            record_ori_obs=True,
        )

        agent = make_psl_sac_agent(
            action_space=env.action_space,
            num_objectives=config.num_objectives,
            num_critics=config.agent_network.num_critics,
            critic_hidden_layer_sizes=config.agent_network.critic_hidden_layer_sizes,
            actor_hidden_layer_sizes=config.agent_network.actor_hidden_layer_sizes,
            film_hidden_sizes=config.hypernet.film_hidden_sizes,
            init_alpha=config.alpha,
            discount=config.discount,
            normalize_obs=config.normalize_obs,
            policy_obs_key=config.agent_network.policy_obs_key or "",
            value_obs_key=config.agent_network.value_obs_key or "",
        )

        if (
            config.optimizer.grad_clip_norm is not None
            and config.optimizer.grad_clip_norm > 0
        ):
            optimizer = optax.chain(
                optax.clip_by_global_norm(config.optimizer.grad_clip_norm),
                optax.adam(config.optimizer.lr),
            )
        else:
            optimizer = optax.adam(config.optimizer.lr)

        replay_buffer = ReplayBuffer(
            capacity=config.replay_buffer_capacity,
            min_sample_timesteps=max(
                config.batch_size, config.learning_start_timesteps
            ),
            sample_batch_size=config.batch_size,
        )

        eval_env = create_env(
            config.env,
            episode_length=config.env.max_episode_steps,
            parallel=config.num_eval_envs,
            autoreset_mode=AutoresetMode.DISABLED,
        )

        evaluator = Evaluator(
            env=eval_env,
            action_fn=agent.evaluate_actions,
            max_episode_steps=config.env.max_episode_steps,
        )

        return cls(
            env,
            agent,
            optimizer,
            evaluator,
            replay_buffer,
            config,
        )

    def _setup_agent_and_optimizer(
        self, key: chex.PRNGKey
    ) -> tuple[AgentState, chex.ArrayTree]:
        agent_state = self.agent.init(self.env.obs_space, self.env.action_space, key)
        opt_state = PyTreeDict(
            dict(
                actor=self.optimizer.init(agent_state.params.actor_params),
                critic=self.optimizer.init(agent_state.params.critic_params),
            )
        )
        if self.config.adaptive_alpha:
            opt_state = opt_state.replace(
                alpha=self.optimizer.init(agent_state.params.log_alpha)
            )

        return agent_state, opt_state

    def step(self, state: State) -> tuple[MetricBase, State]:
        key, rollout_key, learn_key, pref_key = jax.random.split(state.key, num=4)

        # ---- PSL: Sample preference ----
        preference = sample_preference(
            pref_key,
            self.config.num_objectives,
            method=self.config.preference_sampling,
        )

        # PSL: Inject preference into agent_state
        agent_state = state.agent_state.replace(
            extra_state=PyTreeDict(
                preference=preference,
                target_entropy=state.agent_state.extra_state.target_entropy,
            )
        )

        # ---- Rollout (standard SAC) ----
        trajectory, env_state = rollout(
            env_fn=self.env.step,
            action_fn=self.agent.compute_actions,
            env_state=state.env_state,
            agent_state=agent_state,
            key=rollout_key,
            rollout_length=self.config.rollout_length,
            env_extra_fields=("ori_obs", "termination"),
        )

        trajectory_dones = trajectory.dones

        # ---- PSL: Scalarize rewards if multi-objective ----
        rewards = trajectory.rewards
        if rewards.ndim > 1 and rewards.shape[-1] == self.config.num_objectives:
            rewards = scalarize_reward(
                rewards, preference, self.config.scalarization_method
            )
            trajectory = trajectory.replace(rewards=rewards)

        trajectory = clean_trajectory(trajectory)
        trajectory = flatten_rollout_trajectory(trajectory)
        trajectory = tree_stop_gradient(trajectory)

        if agent_state.obs_preprocessor_state is not None:
            agent_state = agent_state.replace(
                obs_preprocessor_state=running_statistics.update(
                    agent_state.obs_preprocessor_state,
                    trajectory.obs,
                    dp_axis_name=self.dp_axis_name,
                )
            )

        replay_buffer_state = self.replay_buffer.add(
            state.replay_buffer_state, trajectory
        )

        # ---- SAC update (standard, but with FiLM networks) ----
        def critic_loss_fn(agent_state, sample_batch, key):
            loss_dict = self.agent.critic_loss(agent_state, sample_batch, key)
            loss = loss_dict.critic_loss
            return loss, loss_dict

        def actor_loss_fn(agent_state, sample_batch, key):
            loss_dict = self.agent.actor_loss(agent_state, sample_batch, key)
            loss = loss_dict.actor_loss
            return loss, loss_dict

        def alpha_loss_fn(agent_state, sample_batch, key):
            loss_dict = self.agent.alpha_loss(agent_state, sample_batch, key)
            loss = loss_dict.alpha_loss
            return loss, loss_dict

        critic_update_fn = agent_gradient_update(
            critic_loss_fn,
            self.optimizer,
            dp_axis_name=self.dp_axis_name,
            has_aux=True,
            attach_fn=lambda agent_state, critic_params: agent_state.replace(
                params=agent_state.params.replace(critic_params=critic_params)
            ),
            detach_fn=lambda agent_state: agent_state.params.critic_params,
        )

        actor_update_fn = agent_gradient_update(
            actor_loss_fn,
            self.optimizer,
            dp_axis_name=self.dp_axis_name,
            has_aux=True,
            attach_fn=lambda agent_state, actor_params: agent_state.replace(
                params=agent_state.params.replace(actor_params=actor_params)
            ),
            detach_fn=lambda agent_state: agent_state.params.actor_params,
        )

        alpha_update_fn = agent_gradient_update(
            alpha_loss_fn,
            self.optimizer,
            dp_axis_name=self.dp_axis_name,
            has_aux=True,
            attach_fn=lambda agent_state, log_alpha: agent_state.replace(
                params=agent_state.params.replace(log_alpha=log_alpha)
            ),
            detach_fn=lambda agent_state: agent_state.params.log_alpha,
        )

        def _sample_and_update_fn(carry, unused_t):
            key, agent_state, opt_state = carry

            critic_opt_state = opt_state.critic
            actor_opt_state = opt_state.actor

            key, critic_key, actor_key, alpha_key, rb_key = jax.random.split(
                key, num=5
            )

            if self.config.actor_update_interval - 1 > 0:

                def _sample_and_update_critic_fn(carry, unused_t):
                    key, agent_state, critic_opt_state = carry

                    key, rb_key, critic_key = jax.random.split(key, num=3)
                    sample_batch = self.replay_buffer.sample(
                        replay_buffer_state, rb_key
                    )

                    (critic_loss, critic_loss_dict), agent_state, critic_opt_state = (
                        critic_update_fn(
                            critic_opt_state, agent_state, sample_batch, critic_key
                        )
                    )

                    return (key, agent_state, critic_opt_state), None

                key, critic_multiple_update_key = jax.random.split(key)

                (_, agent_state, critic_opt_state), _ = jax.lax.scan(
                    _sample_and_update_critic_fn,
                    (critic_multiple_update_key, agent_state, critic_opt_state),
                    (),
                    length=self.config.actor_update_interval - 1,
                )

            sample_batch = self.replay_buffer.sample(replay_buffer_state, rb_key)

            (critic_loss, critic_loss_dict), agent_state, critic_opt_state = (
                critic_update_fn(
                    critic_opt_state, agent_state, sample_batch, critic_key
                )
            )

            (actor_loss, actor_loss_dict), agent_state, actor_opt_state = (
                actor_update_fn(actor_opt_state, agent_state, sample_batch, actor_key)
            )

            opt_state = opt_state.replace(
                actor=actor_opt_state, critic=critic_opt_state
            )

            if self.config.adaptive_alpha:
                alpha_opt_state = opt_state.alpha
                (alpha_loss, alpha_loss_dict), agent_state, alpha_opt_state = (
                    alpha_update_fn(
                        alpha_opt_state, agent_state, sample_batch, alpha_key
                    )
                )
                opt_state = opt_state.replace(alpha=alpha_opt_state)

                alpha_loss_dict = alpha_loss_dict.replace(
                    log_alpha=agent_state.params.log_alpha,
                    alpha=jnp.exp(agent_state.params.log_alpha),
                )

                res = (
                    critic_loss,
                    actor_loss,
                    alpha_loss,
                    critic_loss_dict,
                    actor_loss_dict,
                    alpha_loss_dict,
                )
            else:
                res = (critic_loss, actor_loss, critic_loss_dict, actor_loss_dict)

            target_critic_params = soft_target_update(
                agent_state.params.target_critic_params,
                agent_state.params.critic_params,
                self.config.tau,
            )
            agent_state = agent_state.replace(
                params=agent_state.params.replace(
                    target_critic_params=target_critic_params
                )
            )

            return (key, agent_state, opt_state), res

        if self.config.adaptive_alpha:
            (
                (_, agent_state, opt_state),
                (
                    critic_loss,
                    actor_loss,
                    alpha_loss,
                    critic_loss_dict,
                    actor_loss_dict,
                    alpha_loss_dict,
                ),
            ) = scan_and_mean(
                _sample_and_update_fn,
                (learn_key, agent_state, state.opt_state),
                (),
                length=self.config.num_updates_per_iter,
            )
            train_metrics = PSLSACTrainMetric(
                actor_loss=actor_loss,
                critic_loss=critic_loss,
                alpha_loss=alpha_loss,
                raw_loss_dict=PyTreeDict(
                    {**critic_loss_dict, **actor_loss_dict, **alpha_loss_dict}
                ),
                preference=preference,
            ).all_reduce(dp_axis_name=self.dp_axis_name)
        else:
            (
                (_, agent_state, opt_state),
                (
                    critic_loss,
                    actor_loss,
                    critic_loss_dict,
                    actor_loss_dict,
                ),
            ) = scan_and_mean(
                _sample_and_update_fn,
                (learn_key, agent_state, state.opt_state),
                (),
                length=self.config.num_updates_per_iter,
            )
            train_metrics = PSLSACTrainMetric(
                actor_loss=actor_loss,
                critic_loss=critic_loss,
                raw_loss_dict=PyTreeDict({**critic_loss_dict, **actor_loss_dict}),
                preference=preference,
            ).all_reduce(dp_axis_name=self.dp_axis_name)

        sampled_timesteps = psum(
            jnp.uint32(self.config.rollout_length * self.config.num_envs),
            axis_name=self.dp_axis_name,
        )

        sampled_epsiodes = psum(
            trajectory_dones.sum().astype(jnp.uint32), axis_name=self.dp_axis_name
        )

        workflow_metrics = state.metrics.replace(
            sampled_timesteps=state.metrics.sampled_timesteps + sampled_timesteps,
            sampled_episodes=state.metrics.sampled_episodes + sampled_epsiodes,
            iterations=state.metrics.iterations + 1,
        ).all_reduce(dp_axis_name=self.dp_axis_name)

        return train_metrics, state.replace(
            key=key,
            metrics=workflow_metrics,
            agent_state=agent_state,
            env_state=env_state,
            replay_buffer_state=replay_buffer_state,
            opt_state=opt_state,
        )

    def evaluate(self, state: State) -> tuple[MetricBase, State]:
        """Evaluate with preference-conditioned policy.

        For MO environments, returns per-objective episode returns as a vector
        so that each objective can be tracked separately in wandb.
        """
        key, eval_key = jax.random.split(state.key, num=2)

        raw_eval_metrics = self.evaluator.evaluate(
            state.agent_state, eval_key, num_episodes=self.config.eval_episodes
        )

        episode_returns = raw_eval_metrics.episode_returns
        if episode_returns.ndim > 1 and episode_returns.shape[-1] == self.config.num_objectives:
            mo_returns = episode_returns.mean(axis=0)
            preference = state.agent_state.extra_state.preference
            scalarized_return = jnp.sum(mo_returns * preference)

            eval_metrics = PSLEvaluateMetric(
                episode_returns=scalarized_return,
                episode_lengths=raw_eval_metrics.episode_lengths.mean(),
                mo_returns=mo_returns,
                preference=preference,
            ).all_reduce(dp_axis_name=self.dp_axis_name)
        else:
            eval_metrics = PSLEvaluateMetric(
                episode_returns=episode_returns.mean(),
                episode_lengths=raw_eval_metrics.episode_lengths.mean(),
            ).all_reduce(dp_axis_name=self.dp_axis_name)

        state = state.replace(key=key)
        return eval_metrics, state

    def learn(self, state: State) -> State:
        """SAC training loop with MO-aware eval logging."""
        num_devices = jax.device_count()
        one_step_timesteps = self.config.rollout_length * self.config.num_envs
        sampled_timesteps = state.metrics.sampled_timesteps.tolist()
        num_iters = math.ceil(
            (self.config.total_timesteps - sampled_timesteps)
            / (one_step_timesteps * self.config.fold_iters * num_devices)
        )
        start_iteration = state.metrics.iterations.tolist()
        final_iteration = num_iters + start_iteration

        for i in range(num_iters):
            train_metrics, state = self._multi_steps(state)
            workflow_metrics = state.metrics

            iterations = state.metrics.iterations.tolist()
            self.recorder.write(train_metrics.to_local_dict(), iterations)
            self.recorder.write(workflow_metrics.to_local_dict(), iterations)

            if (
                iterations % self.config.eval_interval == 0
                or iterations == final_iteration
            ):
                eval_metrics, state = self.evaluate(state)
                eval_data = add_prefix(eval_metrics.to_local_dict(), "eval")

                # Log per-objective returns separately for wandb tracking
                mo_returns = eval_metrics.mo_returns
                if mo_returns is not None:
                    mo_returns_np = np.array(mo_returns)
                    for obj_idx in range(len(mo_returns_np)):
                        eval_data[f"eval/obj_{obj_idx}_return"] = float(mo_returns_np[obj_idx])
                    preference_np = np.array(eval_metrics.preference)
                    for obj_idx in range(len(preference_np)):
                        eval_data[f"eval/preference_{obj_idx}"] = float(preference_np[obj_idx])
                    # Remove the array entries (already expanded into per-objective keys)
                    eval_data.pop("eval/mo_returns", None)
                    eval_data.pop("eval/preference", None)

                self.recorder.write(eval_data, iterations)

            saved_state = state
            if not self.config.save_replay_buffer:
                saved_state = skip_replay_buffer_state(saved_state)
            self.checkpoint_manager.save(
                iterations, saved_state, force=iterations == final_iteration
            )

        return state


# ============================================================
# Backward compatibility: PSLWorkflow = PSLPPOWorkflow
# ============================================================

# PSLWorkflow defaults to PPO for backward compatibility
PSLWorkflow = PSLPPOWorkflow
