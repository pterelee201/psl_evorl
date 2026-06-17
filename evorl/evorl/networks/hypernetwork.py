"""FiLM-conditioned networks for Pareto Set Learning (PSL-MORL).

Implements Feature-wise Linear Modulation (FiLM) networks that condition
policy, value, and Q-networks on preference vectors, following the PSL paradigm
where a hypernetwork generates layer-wise scale/shift parameters from omega.
"""

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from flax import linen as nn

from .linear import ActivationFn, make_mlp, make_vmap_mlp


class FiLMModulation(nn.Module):
    """FiLM (Feature-wise Linear Modulation) layer.

    Generates scale and shift from a conditioning vector and applies:
        output = (1 + scale) * input + shift

    Attributes:
        feature_dim: Dimension of the features to modulate.
    """

    feature_dim: int

    @nn.compact
    def __call__(self, features: jax.Array, condition: jax.Array) -> jax.Array:
        scale = nn.Dense(self.feature_dim, name="scale")(condition)
        shift = nn.Dense(self.feature_dim, name="shift")(condition)
        return (1 + scale) * features + shift


class PSLFiLMPolicyNetwork(nn.Module):
    """Policy network with FiLM conditioning from preference vector.

    This network takes (obs, preference) as input. The preference vector
    is processed through a FiLM generator to produce per-layer modulation
    parameters, enabling the same network to produce different policies
    for different preference vectors (i.e., different trade-offs on the
    Pareto front).

    Attributes:
        action_size: Dimension of the action output.
        hidden_layer_sizes: Hidden layer sizes for the main network.
        preference_dim: Dimension of the preference vector.
        film_hidden_sizes: Hidden sizes for the FiLM generator network.
        activation: Activation function for hidden layers.
        activation_final: Activation for the output layer (e.g. tanh).
        obs_key: Optional key for dict observations.
    """

    action_size: int
    hidden_layer_sizes: Sequence[int] = (256, 256)
    preference_dim: int = 2
    film_hidden_sizes: Sequence[int] = (256,)
    activation: ActivationFn = nn.relu
    activation_final: ActivationFn | None = None
    obs_key: str = ""

    @nn.compact
    def __call__(self, obs: jax.Array, preference: jax.Array) -> jax.Array:
        if self.obs_key:
            obs = obs[self.obs_key]

        # FiLM generator: preference -> conditioning vector
        film_hidden = preference
        for i, size in enumerate(self.film_hidden_sizes):
            film_hidden = nn.Dense(size, name=f"film_hidden_{i}")(film_hidden)
            film_hidden = self.activation(film_hidden)

        # Main network with FiLM conditioning at each hidden layer
        hidden = obs
        for i, hidden_size in enumerate(self.hidden_layer_sizes):
            hidden = nn.Dense(hidden_size, name=f"hidden_{i}")(hidden)
            hidden = FiLMModulation(hidden_size, name=f"film_{i}")(hidden, film_hidden)

            if i != len(self.hidden_layer_sizes) - 1:
                hidden = self.activation(hidden)
            elif self.activation_final is not None:
                hidden = self.activation_final(hidden)

        return nn.Dense(self.action_size, name="output")(hidden)


class PSLFiLMValueNetwork(nn.Module):
    """Value network with FiLM conditioning from preference vector.

    The value function V_omega(s) estimates the scalarized return under
    preference omega, so it must also be conditioned on omega.

    Attributes:
        hidden_layer_sizes: Hidden layer sizes for the main network.
        preference_dim: Dimension of the preference vector.
        film_hidden_sizes: Hidden sizes for the FiLM generator network.
        activation: Activation function for hidden layers.
        obs_key: Optional key for dict observations.
    """

    hidden_layer_sizes: Sequence[int] = (256, 256)
    preference_dim: int = 2
    film_hidden_sizes: Sequence[int] = (256,)
    activation: ActivationFn = nn.relu
    obs_key: str = ""

    @nn.compact
    def __call__(self, obs: jax.Array, preference: jax.Array) -> jax.Array:
        if self.obs_key:
            obs = obs[self.obs_key]

        # FiLM generator
        film_hidden = preference
        for i, size in enumerate(self.film_hidden_sizes):
            film_hidden = nn.Dense(size, name=f"film_hidden_{i}")(film_hidden)
            film_hidden = self.activation(film_hidden)

        # Main network with FiLM conditioning
        hidden = obs
        for i, hidden_size in enumerate(self.hidden_layer_sizes):
            hidden = nn.Dense(hidden_size, name=f"hidden_{i}")(hidden)
            hidden = FiLMModulation(hidden_size, name=f"film_{i}")(hidden, film_hidden)

            if i != len(self.hidden_layer_sizes) - 1:
                hidden = self.activation(hidden)

        return nn.Dense(1, name="output")(hidden).squeeze(-1)


class PSLFiLMQNetwork(nn.Module):
    """Q-network with FiLM conditioning from preference vector.

    The Q-function Q_omega(s, a) estimates the scalarized return under
    preference omega, so it must also be conditioned on omega. Supports
    twin critics (n_stack > 1) for SAC/TD3.

    Attributes:
        n_stack: Number of stacked Q-networks (twin critics).
        hidden_layer_sizes: Hidden layer sizes for the main network.
        preference_dim: Dimension of the preference vector.
        film_hidden_sizes: Hidden sizes for the FiLM generator network.
        activation: Activation function for hidden layers.
        obs_key: Optional key for dict observations.
    """

    n_stack: int = 2
    hidden_layer_sizes: Sequence[int] = (256, 256)
    preference_dim: int = 2
    film_hidden_sizes: Sequence[int] = (256,)
    activation: ActivationFn = nn.relu
    obs_key: str = ""

    @nn.compact
    def __call__(
        self, obs: jax.Array, actions: jax.Array, preference: jax.Array
    ) -> jax.Array:
        if self.obs_key:
            obs = obs[self.obs_key]

        hidden = jnp.concatenate([obs, actions], axis=-1)

        # FiLM generator
        film_hidden = preference
        for i, size in enumerate(self.film_hidden_sizes):
            film_hidden = nn.Dense(size, name=f"film_hidden_{i}")(film_hidden)
            film_hidden = self.activation(film_hidden)

        if self.n_stack == 1:
            qs = self._single_q(hidden, film_hidden)
        else:
            # Broadcast hidden and film_hidden across n_stack critics
            hidden = jnp.broadcast_to(hidden, (self.n_stack,) + hidden.shape)
            film_hidden = jnp.broadcast_to(
                film_hidden, (self.n_stack,) + film_hidden.shape
            )
            qs = nn.vmap(
                self._SingleQ,
                out_axes=-2,
                variable_axes={"params": 0},
                split_rngs={"params": True},
            )(
                hidden_layer_sizes=self.hidden_layer_sizes,
                activation=self.activation,
            )(hidden, film_hidden)

        return qs.squeeze(-1)

    class _SingleQ(nn.Module):
        hidden_layer_sizes: Sequence[int]
        activation: ActivationFn

        @nn.compact
        def __call__(self, hidden: jax.Array, film_hidden: jax.Array) -> jax.Array:
            for i, hidden_size in enumerate(self.hidden_layer_sizes):
                hidden = nn.Dense(hidden_size, name=f"hidden_{i}")(hidden)
                hidden = FiLMModulation(hidden_size, name=f"film_{i}")(hidden, film_hidden)
                if i != len(self.hidden_layer_sizes) - 1:
                    hidden = self.activation(hidden)
            return nn.Dense(1, name="output")(hidden)

    def _single_q(self, hidden: jax.Array, film_hidden: jax.Array) -> jax.Array:
        for i, hidden_size in enumerate(self.hidden_layer_sizes):
            hidden = nn.Dense(hidden_size, name=f"hidden_{i}")(hidden)
            hidden = FiLMModulation(hidden_size, name=f"film_{i}")(hidden, film_hidden)
            if i != len(self.hidden_layer_sizes) - 1:
                hidden = self.activation(hidden)
        return nn.Dense(1, name="output")(hidden).squeeze(-1)


# ============================================================
# Factory functions
# ============================================================


def make_psl_policy_network(
    action_size: int,
    hidden_layer_sizes: Sequence[int] = (256, 256),
    preference_dim: int = 2,
    film_hidden_sizes: Sequence[int] = (256,),
    activation: ActivationFn = nn.relu,
    activation_final: ActivationFn | None = None,
    obs_key: str = "",
) -> PSLFiLMPolicyNetwork:
    """Create a FiLM-conditioned policy network for PSL."""
    return PSLFiLMPolicyNetwork(
        action_size=action_size,
        hidden_layer_sizes=tuple(hidden_layer_sizes),
        preference_dim=preference_dim,
        film_hidden_sizes=tuple(film_hidden_sizes),
        activation=activation,
        activation_final=activation_final,
        obs_key=obs_key,
    )


def make_psl_value_network(
    hidden_layer_sizes: Sequence[int] = (256, 256),
    preference_dim: int = 2,
    film_hidden_sizes: Sequence[int] = (256,),
    activation: ActivationFn = nn.relu,
    obs_key: str = "",
) -> PSLFiLMValueNetwork:
    """Create a FiLM-conditioned value network for PSL."""
    return PSLFiLMValueNetwork(
        hidden_layer_sizes=tuple(hidden_layer_sizes),
        preference_dim=preference_dim,
        film_hidden_sizes=tuple(film_hidden_sizes),
        activation=activation,
        obs_key=obs_key,
    )


def make_psl_q_network(
    n_stack: int = 2,
    hidden_layer_sizes: Sequence[int] = (256, 256),
    preference_dim: int = 2,
    film_hidden_sizes: Sequence[int] = (256,),
    activation: ActivationFn = nn.relu,
    obs_key: str = "",
) -> PSLFiLMQNetwork:
    """Create a FiLM-conditioned Q-network for PSL (SAC/TD3).

    Args:
        n_stack: Number of stacked Q-networks (twin critics).
        hidden_layer_sizes: Hidden layer sizes.
        preference_dim: Dimension of the preference vector.
        film_hidden_sizes: Hidden sizes for FiLM generator.
        activation: Activation function.
        obs_key: Optional key for dict observations.

    Returns:
        PSLFiLMQNetwork instance.
    """
    return PSLFiLMQNetwork(
        n_stack=n_stack,
        hidden_layer_sizes=tuple(hidden_layer_sizes),
        preference_dim=preference_dim,
        film_hidden_sizes=tuple(film_hidden_sizes),
        activation=activation,
        obs_key=obs_key,
    )
