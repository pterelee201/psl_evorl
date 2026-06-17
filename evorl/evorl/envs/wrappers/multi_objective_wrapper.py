"""Multi-Objective Reward Wrappers for EvoRL.

Provides wrappers that decompose scalar Brax rewards into multi-objective
vector rewards, and optionally scalarize them using preference vectors.

All wrappers are fully JAX jit/vmap compatible.
"""

from collections.abc import Callable
from typing import Any, Sequence

import chex
import jax
import jax.numpy as jnp
import jax.tree_util as jtu

from evorl.types import Action

from ..env import Env, EnvState
from .wrapper import Wrapper


class MultiObjectiveWrapper(Wrapper):
    """Decompose Brax scalar reward into multi-objective vector reward.

    Reads reward components from ``state.info.metrics`` (populated by
    BraxAdapter) and assembles them into a vector reward of shape
    ``(num_objectives,)`` based on the ``objectives`` configuration.

    Example objectives for Brax Ant::

        objectives = {
            "forward": ["reward_forward"],
            "energy": ["reward_ctrl", "reward_contact"],
        }

    This produces a 2D vector reward where:
    - objective 0 = reward_forward (forward progress)
    - objective 1 = reward_ctrl + reward_contact (energy cost, negative)

    Args:
        env: The wrapped environment (must have metrics in info).
        objectives: Dict mapping objective names to lists of metric keys.
            Each metric key must exist in ``state.info.metrics``.
    """

    def __init__(self, env: Env, objectives: dict[str, list[str]]):
        super().__init__(env)
        self.objectives = objectives
        self.num_objectives = len(objectives)
        # Pre-compute flat list of (obj_idx, metric_key) for efficient extraction
        self._objective_keys = []
        for obj_name, keys in objectives.items():
            for key in keys:
                self._objective_keys.append((obj_name, key))

    def _extract_vector_reward(self, info: Any) -> jax.Array:
        """Extract multi-objective vector reward from info.metrics."""
        metrics = info.metrics
        rewards = []
        for obj_name, keys in self.objectives.items():
            obj_reward = jnp.zeros(())
            for key in keys:
                obj_reward = obj_reward + metrics[key]
            rewards.append(obj_reward)
        return jnp.stack(rewards, axis=-1)

    def reset(self, key: chex.PRNGKey) -> EnvState:
        state = self.env.reset(key)
        # Store original scalar reward and replace with vector
        info = state.info.replace(ori_reward=state.reward)
        vector_reward = self._extract_vector_reward(info)
        return state.replace(reward=vector_reward, info=info)

    def step(self, state: EnvState, action: Action) -> EnvState:
        state = self.env.step(state, action)
        # Store original scalar reward and replace with vector
        info = state.info.replace(ori_reward=state.reward)
        vector_reward = self._extract_vector_reward(info)
        return state.replace(reward=vector_reward, info=info)


class PreferenceScalarizationWrapper(Wrapper):
    """Scalarize multi-objective vector reward using a preference vector.

    This wrapper converts vector rewards back to scalar rewards using
    weighted sum: ``scalar_reward = sum(reward * preference)``.

    It can be used with a static preference or a dynamic preference
    provided by a callable (e.g., from PSL workflow).

    Args:
        env: The wrapped environment (must produce vector rewards).
        preference: Static preference vector, shape ``(num_objectives,)``.
        preference_fn: Callable that returns the current preference vector.
            If provided, overrides static preference. Called as
            ``preference_fn() -> jax.Array``.
    """

    def __init__(
        self,
        env: Env,
        preference: jax.Array | None = None,
        preference_fn: Callable[[], jax.Array] | None = None,
    ):
        super().__init__(env)
        if preference is None and preference_fn is None:
            raise ValueError(
                "Either preference or preference_fn must be provided"
            )
        self._preference = preference
        self._preference_fn = preference_fn

    def _get_preference(self) -> jax.Array:
        if self._preference_fn is not None:
            return self._preference_fn()
        return self._preference

    def reset(self, key: chex.PRNGKey) -> EnvState:
        state = self.env.reset(key)
        preference = self._get_preference()
        # Store vector reward and scalarize
        info = state.info.replace(mo_reward=state.reward)
        scalar_reward = jnp.sum(state.reward * preference, axis=-1)
        return state.replace(reward=scalar_reward, info=info)

    def step(self, state: EnvState, action: Action) -> EnvState:
        state = self.env.step(state, action)
        preference = self._get_preference()
        # Store vector reward and scalarize
        info = state.info.replace(mo_reward=state.reward)
        scalar_reward = jnp.sum(state.reward * preference, axis=-1)
        return state.replace(reward=scalar_reward, info=info)
