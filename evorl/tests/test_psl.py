"""Tests for PSL-MORL implementation (Path B: Wrapper mode)."""

import jax
import jax.numpy as jnp

from evorl.algorithms.contrib.psl import (
    PSLPPOAgent,
    PSLSACAgent,
    PSLPPOWorkflow,
    PSLSACWorkflow,
    make_psl_ppo_agent,
    make_psl_sac_agent,
    sample_preference,
    scalarize_reward,
)
from evorl.networks import (
    FiLMModulation,
    PSLFiLMPolicyNetwork,
    PSLFiLMValueNetwork,
    PSLFiLMQNetwork,
    make_psl_policy_network,
    make_psl_value_network,
    make_psl_q_network,
)
from evorl.envs import create_wrapped_brax_env, Box
from evorl.sample_batch import SampleBatch
from evorl.types import PyTreeDict


# ---- Unit tests ----


def test_film_modulation():
    """Test FiLM modulation layer."""
    key = jax.random.PRNGKey(42)
    film = FiLMModulation(feature_dim=8)

    features = jnp.ones((2, 8))
    condition = jnp.ones((2, 16))

    params = film.init(key, features, condition)
    output = film.apply(params, features, condition)

    assert output.shape == (2, 8)
    assert not jnp.allclose(output, features)


def test_psl_policy_network():
    """Test FiLM-conditioned policy network."""
    key = jax.random.PRNGKey(42)
    policy_net = make_psl_policy_network(
        action_size=12,
        hidden_layer_sizes=(64, 64),
        preference_dim=2,
        film_hidden_sizes=(32,),
    )

    obs = jnp.ones((4, 17))
    preference = jnp.array([0.7, 0.3])

    params = policy_net.init(key, obs, preference)
    output = policy_net.apply(params, obs, preference)

    assert output.shape == (4, 12)


def test_psl_value_network():
    """Test FiLM-conditioned value network."""
    key = jax.random.PRNGKey(42)
    value_net = make_psl_value_network(
        hidden_layer_sizes=(64, 64),
        preference_dim=2,
        film_hidden_sizes=(32,),
    )

    obs = jnp.ones((4, 17))
    preference = jnp.array([0.7, 0.3])

    params = value_net.init(key, obs, preference)
    output = value_net.apply(params, obs, preference)

    assert output.shape == (4,)


def test_psl_q_network():
    """Test FiLM-conditioned Q-network (twin critics)."""
    key = jax.random.PRNGKey(42)
    q_net = make_psl_q_network(
        n_stack=2,
        hidden_layer_sizes=(64, 64),
        preference_dim=2,
        film_hidden_sizes=(32,),
    )

    obs = jnp.ones((4, 17))
    actions = jnp.ones((4, 8))
    preference = jnp.array([0.7, 0.3])

    params = q_net.init(key, obs, actions, preference)
    output = q_net.apply(params, obs, actions, preference)

    # Twin critics: shape (4, 2)
    assert output.shape == (4, 2)


def test_sample_preference():
    """Test preference sampling methods."""
    key = jax.random.PRNGKey(42)
    num_objectives = 3

    pref = sample_preference(key, num_objectives, method="uniform")
    assert pref.shape == (num_objectives,)
    assert jnp.allclose(pref.sum(), 1.0, atol=1e-5)

    pref = sample_preference(key, num_objectives, method="dirichlet", temperature=0.5)
    assert pref.shape == (num_objectives,)
    assert jnp.allclose(pref.sum(), 1.0, atol=1e-5)

    pref = sample_preference(key, num_objectives, method="corner")
    assert pref.shape == (num_objectives,)
    assert jnp.sum(pref == 1.0) == 1


def test_scalarize_reward():
    """Test reward scalarization."""
    rewards = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    preference = jnp.array([0.7, 0.3])

    ws = scalarize_reward(rewards, preference, method="weighted_sum")
    expected = jnp.array([1.3, 3.3, 5.3])
    assert jnp.allclose(ws, expected)

    ch = scalarize_reward(rewards, preference, method="chebyshev")
    expected_ch = jnp.array([0.6, 1.2, 1.8])
    assert jnp.allclose(ch, expected_ch)


# ---- PSL-PPO Agent tests ----


def test_psl_ppo_agent():
    """Test PSL-PPO agent init and action computation."""
    env = create_wrapped_brax_env("ant", parallel=4)

    agent = make_psl_ppo_agent(
        action_space=env.action_space,
        num_objectives=2,
        actor_hidden_layer_sizes=(64, 64),
        critic_hidden_layer_sizes=(64, 64),
        film_hidden_sizes=(32,),
    )

    agent_state = agent.init(env.obs_space, env.action_space, jax.random.PRNGKey(42))
    assert agent_state.extra_state.preference is not None

    hash(agent)

    dummy_obs = env.obs_space.sample(jax.random.PRNGKey(0))
    sample_batch = SampleBatch(obs=dummy_obs)
    actions, extras = agent.compute_actions(
        agent_state, sample_batch, jax.random.PRNGKey(1)
    )
    assert actions.shape == env.action_space.shape

    actions, _ = agent.evaluate_actions(
        agent_state, sample_batch, jax.random.PRNGKey(2)
    )
    assert actions.shape == env.action_space.shape

    vs = agent.compute_values(agent_state, SampleBatch(obs=dummy_obs))
    assert vs.shape == ()  # scalar value for single obs


def test_psl_ppo_preference_switch():
    """Test that different preferences produce different actions (PPO)."""
    env = create_wrapped_brax_env("ant", parallel=4)

    agent = make_psl_ppo_agent(
        action_space=env.action_space,
        num_objectives=2,
        actor_hidden_layer_sizes=(64, 64),
        critic_hidden_layer_sizes=(64, 64),
        film_hidden_sizes=(32,),
    )

    agent_state = agent.init(env.obs_space, env.action_space, jax.random.PRNGKey(42))
    dummy_obs = env.obs_space.sample(jax.random.PRNGKey(0))
    sample_batch = SampleBatch(obs=dummy_obs)

    state1 = agent_state.replace(
        extra_state=PyTreeDict(preference=jnp.array([0.9, 0.1]))
    )
    actions1, _ = agent.evaluate_actions(state1, sample_batch, jax.random.PRNGKey(0))

    state2 = agent_state.replace(
        extra_state=PyTreeDict(preference=jnp.array([0.1, 0.9]))
    )
    actions2, _ = agent.evaluate_actions(state2, sample_batch, jax.random.PRNGKey(0))

    assert not jnp.allclose(actions1, actions2)


# ---- PSL-SAC Agent tests ----


def test_psl_sac_agent():
    """Test PSL-SAC agent init and action computation."""
    env = create_wrapped_brax_env("ant", parallel=4)

    agent = make_psl_sac_agent(
        action_space=env.action_space,
        num_objectives=2,
        num_critics=2,
        critic_hidden_layer_sizes=(64, 64),
        actor_hidden_layer_sizes=(64, 64),
        film_hidden_sizes=(32,),
    )

    agent_state = agent.init(env.obs_space, env.action_space, jax.random.PRNGKey(42))
    assert agent_state.extra_state.preference is not None
    assert agent_state.extra_state.target_entropy is not None

    hash(agent)

    dummy_obs = env.obs_space.sample(jax.random.PRNGKey(0))
    sample_batch = SampleBatch(obs=dummy_obs)
    actions, extras = agent.compute_actions(
        agent_state, sample_batch, jax.random.PRNGKey(1)
    )
    assert actions.shape == env.action_space.shape

    actions, _ = agent.evaluate_actions(
        agent_state, sample_batch, jax.random.PRNGKey(2)
    )
    assert actions.shape == env.action_space.shape


def test_psl_sac_preference_switch():
    """Test that different preferences produce different actions (SAC)."""
    env = create_wrapped_brax_env("ant", parallel=4)

    agent = make_psl_sac_agent(
        action_space=env.action_space,
        num_objectives=2,
        num_critics=2,
        critic_hidden_layer_sizes=(64, 64),
        actor_hidden_layer_sizes=(64, 64),
        film_hidden_sizes=(32,),
    )

    agent_state = agent.init(env.obs_space, env.action_space, jax.random.PRNGKey(42))
    dummy_obs = env.obs_space.sample(jax.random.PRNGKey(0))
    sample_batch = SampleBatch(obs=dummy_obs)

    state1 = agent_state.replace(
        extra_state=PyTreeDict(
            preference=jnp.array([0.9, 0.1]),
            target_entropy=agent_state.extra_state.target_entropy,
        )
    )
    actions1, _ = agent.evaluate_actions(state1, sample_batch, jax.random.PRNGKey(0))

    state2 = agent_state.replace(
        extra_state=PyTreeDict(
            preference=jnp.array([0.1, 0.9]),
            target_entropy=agent_state.extra_state.target_entropy,
        )
    )
    actions2, _ = agent.evaluate_actions(state2, sample_batch, jax.random.PRNGKey(0))

    assert not jnp.allclose(actions1, actions2)


def test_psl_sac_losses():
    """Test PSL-SAC agent loss computation."""
    env = create_wrapped_brax_env("ant", parallel=4)

    agent = make_psl_sac_agent(
        action_space=env.action_space,
        num_objectives=2,
        num_critics=2,
        critic_hidden_layer_sizes=(64, 64),
        actor_hidden_layer_sizes=(64, 64),
        film_hidden_sizes=(32,),
    )

    agent_state = agent.init(env.obs_space, env.action_space, jax.random.PRNGKey(42))

    # Create properly shaped test data with batch dimension
    batch_size = 4
    dummy_obs = jnp.ones((batch_size,) + env.obs_space.shape)
    dummy_action = jnp.ones((batch_size,) + env.action_space.shape)
    sample_batch = SampleBatch(
        obs=dummy_obs,
        actions=dummy_action,
        rewards=jnp.zeros((batch_size,)),
        extras=PyTreeDict(
            policy_extras=PyTreeDict(),
            env_extras=PyTreeDict(
                ori_obs=dummy_obs,
                termination=jnp.zeros((batch_size,)),
            ),
        ),
    )

    # Test individual loss functions
    critic_loss = agent.critic_loss(agent_state, sample_batch, jax.random.PRNGKey(3))
    assert "critic_loss" in critic_loss

    actor_loss = agent.actor_loss(agent_state, sample_batch, jax.random.PRNGKey(4))
    assert "actor_loss" in actor_loss

    alpha_loss = agent.alpha_loss(agent_state, sample_batch, jax.random.PRNGKey(5))
    assert "alpha_loss" in alpha_loss


# ---- Multi-Objective Environment tests ----


def test_mo_wrapper():
    """Test MultiObjectiveWrapper with Brax Ant."""
    from evorl.envs.wrappers.multi_objective_wrapper import MultiObjectiveWrapper

    env = create_wrapped_brax_env(
        "ant",
        episode_length=100,
        parallel=4,
        multi_objective=True,
        objectives={"forward": ["reward_forward"], "energy": ["reward_ctrl", "reward_contact"]},
    )

    state = env.reset(jax.random.PRNGKey(0))
    assert state.reward.shape == (4, 2), f"Expected (4, 2), got {state.reward.shape}"
    assert state.info.ori_reward.shape == (4,), f"Expected (4,), got {state.info.ori_reward.shape}"
    assert state.info.episode_return.shape == (4, 2)

    actions = jax.random.uniform(jax.random.PRNGKey(1), (4, 8), minval=-1, maxval=1)
    state2 = env.step(state, actions)
    assert state2.reward.shape == (4, 2)
    assert state2.info.episode_return.shape == (4, 2)


def test_mo_brax_env():
    """Test MO Brax env with default objectives."""
    env = create_wrapped_brax_env(
        "ant",
        episode_length=100,
        parallel=4,
        multi_objective=True,
    )
    state = env.reset(jax.random.PRNGKey(0))
    assert state.reward.shape == (4, 2)


def test_psl_mo_rollout():
    """Test PSL-PPO agent with MO env: rollout + scalarization."""
    from evorl.rollout import rollout
    from evorl.utils.rl_toolkits import average_episode_discount_return

    env = create_wrapped_brax_env(
        "ant",
        episode_length=100,
        parallel=4,
        multi_objective=True,
        objectives={"forward": ["reward_forward"], "energy": ["reward_ctrl", "reward_contact"]},
    )

    agent = make_psl_ppo_agent(
        action_space=env.action_space,
        num_objectives=2,
        normalize_obs=True,
    )

    agent_state = agent.init(env.obs_space, env.action_space, jax.random.PRNGKey(0))

    # Inject preference
    preference = sample_preference(jax.random.PRNGKey(1), 2, method="uniform")
    agent_state = agent_state.replace(
        extra_state=agent_state.extra_state.replace(preference=preference)
    )

    env_state = env.reset(jax.random.PRNGKey(2))

    trajectory, env_state = rollout(
        env.step, agent.compute_actions, env_state, agent_state,
        jax.random.PRNGKey(3), rollout_length=10,
        env_extra_fields=("autoreset", "episode_return", "termination"),
    )

    # Verify MO rewards
    assert trajectory.rewards.shape == (10, 4, 2)

    # Scalarize
    scalarized = scalarize_reward(trajectory.rewards, preference, "weighted_sum")
    assert scalarized.shape == (10, 4)

    # Verify scalarization
    expected = jnp.sum(trajectory.rewards[0, 0] * preference)
    assert jnp.isclose(scalarized[0, 0], expected)

    # Test MO episode returns
    mo_returns = average_episode_discount_return(
        trajectory.extras.env_extras.episode_return,
        trajectory.dones,
    )
    assert mo_returns.shape == (2,), f"Expected (2,), got {mo_returns.shape}"


if __name__ == "__main__":
    test_film_modulation()
    test_psl_policy_network()
    test_psl_value_network()
    test_psl_q_network()
    test_sample_preference()
    test_scalarize_reward()
    test_psl_ppo_agent()
    test_psl_ppo_preference_switch()
    test_psl_sac_agent()
    test_psl_sac_preference_switch()
    test_psl_sac_losses()
    test_mo_wrapper()
    test_mo_brax_env()
    test_psl_mo_rollout()
    print("All unit tests passed!")
