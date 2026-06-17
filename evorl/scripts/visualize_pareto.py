"""Visualize Pareto Front for PSL-MORL trained models.

This script loads a trained PSL checkpoint, evaluates the agent with
different preference vectors, and plots the resulting Pareto front.

Usage:
    # After training with checkpoint enabled:
    python scripts/train.py agent=contrib/psl env=brax/mo_ant checkpoint.enable=true

    # Visualize Pareto front:
    python scripts/visualize_pareto.py \
        --checkpoint_path outputs/train/<timestamp>/checkpoints/<step>/default \
        --agent contrib/psl \
        --env brax/mo_ant \
        --num_preferences 20

    # Visualize with custom preferences and save figure:
    python scripts/visualize_pareto.py \
        --checkpoint_path outputs/train/<timestamp>/checkpoints/<step>/default \
        --agent contrib/psl \
        --env brax/mo_ant \
        --num_preferences 50 \
        --save_path pareto_front.png

    # Also render a Brax rollout video for a specific preference:
    python scripts/visualize_pareto.py \
        --checkpoint_path outputs/train/<timestamp>/checkpoints/<step>/default \
        --agent contrib/psl \
        --env brax/mo_ant \
        --render_preference 0.8,0.2 \
        --render_video_path ant_pref08.mp4
"""

import argparse
import os
import sys

import hydra
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

# Ensure the project root is in the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evorl.utils.orbax_utils import load
from evorl.envs import create_env, AutoresetMode
from evorl.sample_batch import SampleBatch
from evorl.types import PyTreeDict
from evorl.algorithms.contrib.psl import sample_preference


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize PSL Pareto Front")
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to the checkpoint directory (e.g., outputs/train/.../checkpoints/100/default)",
    )
    parser.add_argument(
        "--agent",
        type=str,
        required=True,
        help="Agent config name (e.g., contrib/psl, contrib/psl_sac)",
    )
    parser.add_argument(
        "--env",
        type=str,
        required=True,
        help="Environment config name (e.g., brax/mo_ant, brax/mo_halfcheetah)",
    )
    parser.add_argument(
        "--num_preferences",
        type=int,
        default=20,
        help="Number of preference vectors to evaluate (default: 20)",
    )
    parser.add_argument(
        "--num_eval_episodes",
        type=int,
        default=8,
        help="Number of episodes per preference for evaluation (default: 8)",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default=None,
        help="Path to save the Pareto front figure (e.g., pareto.png)",
    )
    parser.add_argument(
        "--render_preference",
        type=str,
        default=None,
        help="Preference for rendering a rollout video, comma-separated (e.g., '0.8,0.2')",
    )
    parser.add_argument(
        "--render_video_path",
        type=str,
        default=None,
        help="Path to save the rendered video (e.g., ant.mp4). Requires mediapy.",
    )
    return parser.parse_args()


def load_workflow_and_state(checkpoint_path, agent, env):
    """Load workflow and restore state from checkpoint."""
    with hydra.initialize(
        version_base=None,
        config_path="../configs",
        job_name="visualize_pareto",
    ):
        config = hydra.compose(
            config_name="config",
            overrides=[f"agent={agent}", f"env={env}"],
        )

    print("Config:")
    print(OmegaConf.to_yaml(config, resolve=True))

    workflow_cls = hydra.utils.get_class(config.workflow_cls)
    workflow_cls = type(workflow_cls.__name__, (workflow_cls,), {})

    workflow = workflow_cls.build_from_config(config, enable_jit=False)

    state = workflow.init(jax.random.PRNGKey(config.seed))
    state = load(checkpoint_path, state)

    return workflow, state, config


def generate_preferences(num_preferences, num_objectives):
    """Generate uniformly spaced preference vectors on the simplex.

    For 2 objectives: linearly interpolate from [1,0] to [0,1].
    For 3+ objectives: sample uniformly from the simplex.
    """
    if num_objectives == 2:
        weights = np.linspace(0, 1, num_preferences)
        preferences = [jnp.array([w, 1 - w]) for w in weights]
    else:
        key = jax.random.PRNGKey(42)
        preferences = []
        for i in range(num_preferences):
            key, subkey = jax.random.split(key)
            pref = sample_preference(subkey, num_objectives, method="uniform")
            preferences.append(pref)
    return preferences


def evaluate_preference(workflow, state, preference, num_episodes):
    """Evaluate the agent with a specific preference vector.

    Returns per-objective episode returns.
    """
    agent_state = state.agent_state.replace(
        extra_state=PyTreeDict(preference=preference)
    )
    state = state.replace(agent_state=agent_state)

    key = jax.random.PRNGKey(0)
    eval_metrics, _ = workflow.evaluate(state)

    # For MO envs, eval_metrics.episode_returns is the scalarized mean
    # We need per-objective returns, so we do a custom evaluation
    env = workflow.evaluator.env
    action_fn = workflow.agent.evaluate_actions

    # Run evaluation episodes manually to get per-objective returns
    all_returns = []
    num_envs = 1  # single env for clean per-episode returns
    key = jax.random.PRNGKey(42)

    for ep in range(num_episodes):
        key, env_key, action_key = jax.random.split(key, 3)
        env_state = env.reset(env_key)

        episode_rewards = []
        done = False
        step = 0

        while not done and step < env.max_episode_steps if hasattr(env, 'max_episode_steps') else step < 1000:
            key, action_key = jax.random.split(key)
            sample_batch = SampleBatch(obs=env_state.obs)
            action, _ = action_fn(agent_state, sample_batch, action_key)
            env_state = env.step(env_state, action)

            # Accumulate rewards (handle both scalar and vector)
            reward = np.array(env_state.reward)
            if env_state.done[0] if hasattr(env_state.done, '__len__') else env_state.done:
                done = True

            episode_rewards.append(reward)
            step += 1

        # Sum rewards across steps for each objective
        episode_returns = np.sum(episode_rewards, axis=0)
        all_returns.append(episode_returns)

    return np.array(all_returns)  # shape: (num_episodes, num_objectives)


def evaluate_preference_fast(workflow, state, preference):
    """Fast evaluation using the workflow's evaluator.

    Returns scalarized episode return (for quick comparison).
    """
    agent_state = state.agent_state.replace(
        extra_state=PyTreeDict(preference=preference)
    )
    state = state.replace(agent_state=agent_state)

    eval_metrics, _ = workflow.evaluate(state)
    return float(eval_metrics.episode_returns)


def plot_pareto_front(pareto_data, objective_names, save_path=None):
    """Plot the Pareto front."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    num_objectives = pareto_data.shape[1]

    if num_objectives == 2:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        # Plot individual episode returns as scatter
        for i, returns in enumerate(pareto_data):
            ax.scatter(returns[0], returns[1], alpha=0.3, s=20, color="steelblue")

        # Plot mean returns per preference
        ax.set_xlabel(objective_names[0] if objective_names else "Objective 1")
        ax.set_ylabel(objective_names[1] if objective_names else "Objective 2")
        ax.set_title("Pareto Front (PSL-MORL)")
        ax.grid(True, alpha=0.3)

    elif num_objectives == 3:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")
        for i, returns in enumerate(pareto_data):
            ax.scatter(returns[0], returns[1], returns[2], alpha=0.3, s=20, color="steelblue")

        ax.set_xlabel(objective_names[0] if objective_names else "Objective 1")
        ax.set_ylabel(objective_names[1] if objective_names else "Objective 2")
        ax.set_zlabel(objective_names[2] if objective_names else "Objective 3")
        ax.set_title("Pareto Front (PSL-MORL)")
    else:
        # Pairwise scatter plots
        fig, axes = plt.subplots(1, num_objectives - 1, figsize=(5 * (num_objectives - 1), 5))
        if num_objectives == 2:
            axes = [axes]
        for idx in range(num_objectives - 1):
            ax = axes[idx]
            for returns in pareto_data:
                ax.scatter(returns[idx], returns[idx + 1], alpha=0.3, s=20, color="steelblue")
            ax.set_xlabel(objective_names[idx] if objective_names else f"Objective {idx + 1}")
            ax.set_ylabel(objective_names[idx + 1] if objective_names else f"Objective {idx + 2}")
            ax.grid(True, alpha=0.3)
        fig.suptitle("Pareto Front (PSL-MORL)")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Pareto front figure saved to: {save_path}")
    else:
        plt.savefig("pareto_front.png", dpi=150, bbox_inches="tight")
        print("Pareto front figure saved to: pareto_front.png")

    plt.close()


def render_rollout(workflow, state, preference, video_path):
    """Render a Brax rollout video for a given preference."""
    try:
        import mediapy
    except ImportError:
        print("mediapy not installed. Install with: pip install mediapy")
        return

    agent_state = state.agent_state.replace(
        extra_state=PyTreeDict(preference=preference)
    )

    # Create a single-env for rendering
    config = workflow.config
    env = create_env(
        config.env,
        episode_length=config.env.max_episode_steps,
        parallel=1,
        autoreset_mode=AutoresetMode.DISABLED,
    )

    action_fn = workflow.agent.evaluate_actions
    key = jax.random.PRNGKey(0)
    key, env_key = jax.random.split(key)
    env_state = env.reset(env_key)

    # Get the unwrapped Brax env for rendering
    braxenv = env.unwrapped.unwrapped
    dt = braxenv.dt
    fps = 1.0 / dt

    # Collect rollout pipeline states
    from evorl.utils.jax_utils import tree_get

    if config.env.env_type == "brax":
        retrieve_fn = lambda s: s.env_state.pipeline_state
    else:
        print("Rendering only supported for Brax environments")
        return

    rollout = [tree_get(retrieve_fn(env_state), 0)]
    episode_return = 0.0

    for step in range(config.env.max_episode_steps):
        key, action_key = jax.random.split(key)
        sample_batch = SampleBatch(obs=env_state.obs)
        action, _ = action_fn(agent_state, sample_batch, action_key)
        env_state = env.step(env_state, action)
        rollout.append(tree_get(retrieve_fn(env_state), 0))

        reward = np.array(env_state.reward)
        episode_return += float(reward.sum()) if reward.ndim > 0 else float(reward)

        if env_state.done[0] if hasattr(env_state.done, '__len__') else env_state.done:
            break

    print(f"Rollout length: {len(rollout) - 1} steps, episode return: {episode_return:.2f}")
    print(f"Preference: {np.array(preference)}")

    # Render
    images = braxenv.render(rollout, camera="track", width=640, height=480)
    mediapy.write_video(video_path, images, fps=fps)
    print(f"Video saved to: {video_path}")


def main():
    args = parse_args()

    print("=" * 60)
    print("PSL-MORL Pareto Front Visualization")
    print("=" * 60)

    # Load workflow and checkpoint
    print(f"\nLoading checkpoint from: {args.checkpoint_path}")
    workflow, state, config = load_workflow_and_state(
        args.checkpoint_path, args.agent, args.env
    )

    num_objectives = config.num_objectives
    print(f"Number of objectives: {num_objectives}")

    # Get objective names from env config
    objective_names = []
    if hasattr(config.env, "objectives") and config.env.objectives is not None:
        objective_names = list(config.env.objectives.keys())
    else:
        objective_names = [f"Objective {i+1}" for i in range(num_objectives)]
    print(f"Objective names: {objective_names}")

    # Generate preference vectors
    preferences = generate_preferences(args.num_preferences, num_objectives)
    print(f"\nEvaluating {len(preferences)} preference vectors...")

    # Evaluate each preference
    all_pareto_points = []
    for i, pref in enumerate(preferences):
        pref_array = np.array(pref)
        print(f"  [{i+1}/{len(preferences)}] ω = {pref_array}", end="")

        # Fast evaluation using workflow's evaluator
        scalar_return = evaluate_preference_fast(workflow, state, pref)
        print(f"  scalarized return = {scalar_return:.4f}")

        all_pareto_points.append({
            "preference": pref_array,
            "scalar_return": scalar_return,
        })

    # Now do detailed per-objective evaluation with fewer episodes
    print(f"\nDetailed per-objective evaluation (5 episodes per preference)...")
    detailed_points = []
    for i, pref in enumerate(preferences):
        pref_array = np.array(pref)
        print(f"  [{i+1}/{len(preferences)}] ω = {pref_array}", end="")

        # Create eval env for per-objective returns
        eval_env = create_env(
            config.env,
            episode_length=config.env.max_episode_steps,
            parallel=1,
            autoreset_mode=AutoresetMode.DISABLED,
        )

        agent_state = state.agent_state.replace(
            extra_state=PyTreeDict(preference=pref)
        )
        action_fn = workflow.agent.evaluate_actions

        key = jax.random.PRNGKey(i)
        ep_returns_list = []

        for ep in range(min(5, args.num_eval_episodes)):
            key, env_key = jax.random.split(key)
            env_state = eval_env.reset(env_key)

            episode_rewards = []
            for step in range(config.env.max_episode_steps):
                key, action_key = jax.random.split(key)
                sample_batch = SampleBatch(obs=env_state.obs)
                action, _ = action_fn(agent_state, sample_batch, action_key)
                env_state = eval_env.step(env_state, action)

                reward = np.array(env_state.reward)
                episode_rewards.append(reward)

                done = env_state.done
                if hasattr(done, '__len__'):
                    done = done[0]
                if done:
                    break

            ep_returns = np.sum(episode_rewards, axis=0)
            ep_returns_list.append(ep_returns)

        mean_returns = np.mean(ep_returns_list, axis=0)
        print(f"  returns = {mean_returns}")
        detailed_points.append(mean_returns)

    pareto_data = np.array(detailed_points)  # (num_preferences, num_objectives)

    # Print summary
    print("\n" + "=" * 60)
    print("Pareto Front Summary")
    print("=" * 60)
    print(f"{'Preference':<30} {'Returns':<40}")
    print("-" * 70)
    for i, (pref, returns) in enumerate(zip(preferences, detailed_points)):
        pref_str = str(np.array(pref).round(3))
        returns_str = str(returns.round(3))
        print(f"{pref_str:<30} {returns_str:<40}")

    # Plot
    plot_pareto_front(pareto_data, objective_names, args.save_path)

    # Optional: render rollout video
    if args.render_preference is not None:
        pref_values = [float(x) for x in args.render_preference.split(",")]
        preference = jnp.array(pref_values)
        # Normalize to sum to 1
        preference = preference / preference.sum()

        video_path = args.render_video_path or "rollout.mp4"
        print(f"\nRendering rollout with preference {np.array(preference)}...")
        render_rollout(workflow, state, preference, video_path)

    workflow.close()
    print("\nDone!")


if __name__ == "__main__":
    main()
