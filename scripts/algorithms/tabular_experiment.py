import json
import os
import multiprocessing as mp
import time
import traceback
from pathlib import Path
from typing import Dict, List, Tuple

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import _bootstrap  # noqa: F401 - enables direct execution from the checkout
from cleaning_robots_gym import VacuumCleaningEnv


def _build_policy_transition_and_reward(
    env: VacuumCleaningEnv,
    states: List,
    state_index: Dict,
    policy: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    n_states = len(states)
    transition = np.zeros((n_states, n_states), dtype=np.float64)
    rewards = np.zeros(n_states, dtype=np.float64)

    for state_idx, state in enumerate(states):
        action_name = env.ACTIONS[int(policy[state_idx])]
        for prob, next_state, reward in env._get_transition_distribution(state, action_name):
            next_idx = state_index[next_state]
            transition[state_idx, next_idx] += prob
            rewards[state_idx] += prob * reward

    return transition, rewards


def _solve_discounted_policy_value(
    env: VacuumCleaningEnv,
    states: List,
    state_index: Dict,
    policy: np.ndarray,
    discount_factor: float,
) -> np.ndarray:
    transition, rewards = _build_policy_transition_and_reward(env, states, state_index, policy)
    identity = np.eye(len(states), dtype=np.float64)
    return np.linalg.solve(identity - discount_factor * transition, rewards)


def _solve_average_policy_value(
    env: VacuumCleaningEnv,
    states: List,
    state_index: Dict,
    policy: np.ndarray,
    reference_state_idx: int = 0,
) -> Tuple[float, np.ndarray]:
    # Exact average-reward policy evaluation via the gain-bias system
    # h + g 1 = r_pi + P_pi h, with h(reference_state) = 0.
    transition, rewards = _build_policy_transition_and_reward(env, states, state_index, policy)
    n_states = len(states)
    system = np.zeros((n_states + 1, n_states + 1), dtype=np.float64)
    rhs = np.zeros(n_states + 1, dtype=np.float64)

    system[:n_states, :n_states] = np.eye(n_states, dtype=np.float64) - transition
    system[:n_states, n_states] = 1.0
    system[n_states, reference_state_idx] = 1.0
    rhs[:n_states] = rewards

    solution = np.linalg.solve(system, rhs)
    bias = solution[:n_states]
    bias = bias - bias[reference_state_idx]
    gain = float(solution[n_states])
    return gain, bias


def _initial_state_distribution(env: VacuumCleaningEnv, states: List, state_index: Dict) -> np.ndarray:
    distribution = np.zeros(len(states), dtype=np.float64)
    battery_prob = 1.0 / float(env.battery_capacity + 1)
    obstacle_prob = 1.0 / float(len(env.possible_obstacle_sets))
    dirt_level_probs = np.asarray(env.initial_dirt_probs, dtype=np.float64)

    for obstacles in env.possible_obstacle_sets:
        obstacle_set = set(obstacles)
        variable_cells = [
            cell for cell in env.cells if cell != env.dock_pos and cell not in obstacle_set
        ]
        variable_cell_indices = [env.cell_to_idx[cell] for cell in variable_cells]
        for battery in range(env.battery_capacity + 1):
            for dirt_levels in np.ndindex(*(4 for _ in variable_cells)):
                dirt = [0] * len(env.cells)
                probability = battery_prob * obstacle_prob

                for idx, level in zip(variable_cell_indices, dirt_levels):
                    dirt[idx] = int(level)
                    probability *= dirt_level_probs[level]

                state = env._make_state(env.dock_pos, battery, tuple(dirt), obstacles)
                distribution[state_index[state]] += probability

    return distribution


def _expected_action_reward_and_bias(
    env: VacuumCleaningEnv,
    state_index: Dict,
    state,
    action_name: str,
    bias: np.ndarray,
) -> float:
    value = 0.0
    for prob, next_state, reward in env._get_transition_distribution(state, action_name):
        next_idx = state_index[next_state]
        value += prob * (reward + bias[next_idx])
    return value


class TabularQLearning:
    def __init__(self, env: gym.Env, learning_rate: float = 0.1, 
                 discount_factor: float = 0.95, epsilon: float = 0.1):
        self.env = env
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.q_table = {}
    
    def _state_key(self, obs):
        return tuple(obs.astype(int))
    
    def get_action(self, obs: np.ndarray, training: bool = True) -> int:
        state_key = self._state_key(obs)
        
        if training and np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.env.action_space.n)
        
        return int(np.argmax(self.q_table[state_key]))
    
    def update(self, obs: np.ndarray, action: int, reward: float, 
               next_obs: np.ndarray, terminated: bool):
        state_key = self._state_key(obs)
        next_state_key = self._state_key(next_obs)
        
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.env.action_space.n)
        if next_state_key not in self.q_table:
            self.q_table[next_state_key] = np.zeros(self.env.action_space.n)
        
        max_next_q = 0 if terminated else np.max(self.q_table[next_state_key])
        td_target = reward + self.gamma * max_next_q
        td_error = td_target - self.q_table[state_key][action]
        
        self.q_table[state_key][action] += self.lr * td_error
    
    def train(self, num_episodes: int = 500, steps_per_episode: int = 100) -> Dict:
        rewards_per_episode = []
        steps_per_episode_list = []
        
        for episode in range(num_episodes):
            obs, _ = self.env.reset()
            episode_reward = 0
            step = 0
            
            while step < steps_per_episode:
                action = self.get_action(obs, training=True)
                next_obs, reward, terminated, truncated, _ = self.env.step(action)
                
                self.update(obs, action, reward, next_obs, terminated or truncated)
                
                episode_reward += reward
                obs = next_obs
                step += 1
                
                if terminated:
                    break
            
            rewards_per_episode.append(episode_reward)
            steps_per_episode_list.append(step)
            
            if (episode + 1) % 50 == 0:
                avg_reward = np.mean(rewards_per_episode[-50:])
                print(
                    f"Q-Learning Episode {episode + 1}/{num_episodes}, "
                    f"Avg Undiscounted Episode Reward: {avg_reward:.2f}"
                )
        
        return {
            "name": "Q-Learning",
            "rewards": rewards_per_episode,
            "steps": steps_per_episode_list,
        }


class AverageRewardQLearning:
    def __init__(self, env: gym.Env, learning_rate: float = 0.1,
                 gain_learning_rate: float = 0.01, epsilon: float = 0.1):
        self.env = env
        self.lr = learning_rate
        self.gain_lr = gain_learning_rate
        self.epsilon = epsilon
        self.q_table = {}
        self.gain_estimate = 0.0
        self.gain_history: List[float] = []

    def _state_key(self, obs):
        return tuple(obs.astype(int))

    def get_action(self, obs: np.ndarray, training: bool = True) -> int:
        state_key = self._state_key(obs)

        if training and np.random.random() < self.epsilon:
            return self.env.action_space.sample()

        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.env.action_space.n)

        return int(np.argmax(self.q_table[state_key]))

    def update(self, obs: np.ndarray, action: int, reward: float,
               next_obs: np.ndarray, terminated: bool):
        state_key = self._state_key(obs)
        next_state_key = self._state_key(next_obs)

        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.env.action_space.n)
        if next_state_key not in self.q_table:
            self.q_table[next_state_key] = np.zeros(self.env.action_space.n)

        max_next_q = 0.0 if terminated else float(np.max(self.q_table[next_state_key]))
        td_error = (
            float(reward)
            + max_next_q
            - self.gain_estimate
            - float(self.q_table[state_key][action])
        )

        self.q_table[state_key][action] += self.lr * td_error
        self.gain_estimate += self.gain_lr * td_error

    def train(self, num_episodes: int = 500, steps_per_episode: int = 100) -> Dict:
        rewards_per_episode = []
        steps_per_episode_list = []

        for episode in range(num_episodes):
            obs, _ = self.env.reset()
            episode_reward = 0.0
            step = 0

            while step < steps_per_episode:
                action = self.get_action(obs, training=True)
                next_obs, reward, terminated, truncated, _ = self.env.step(action)

                self.update(obs, action, reward, next_obs, terminated or truncated)

                episode_reward += float(reward)
                obs = next_obs
                step += 1

                if terminated or truncated:
                    break

            rewards_per_episode.append(episode_reward)
            steps_per_episode_list.append(step)
            self.gain_history.append(float(self.gain_estimate))

            if (episode + 1) % 50 == 0:
                avg_reward = np.mean(rewards_per_episode[-50:])
                avg_gain = np.mean(self.gain_history[-50:]) if self.gain_history else self.gain_estimate
                print(
                    f"Average-Reward Q-Learning Episode {episode + 1}/{num_episodes}, "
                    f"Avg Undiscounted Episode Reward: {avg_reward:.2f}, "
                    f"Estimated Gain: {avg_gain:.4f}"
                )

        return {
            "name": "Q-Learning (Average Reward)",
            "rewards": rewards_per_episode,
            "steps": steps_per_episode_list,
            "gain_estimates": self.gain_history,
            "final_gain_estimate": float(self.gain_estimate),
        }


class TabularValueIteration:
    def __init__(self, env: VacuumCleaningEnv, discount_factor: float = 0.95,
                 max_iterations: int = 100, convergence_threshold: float = 1e-6):
        self.env = env
        self.gamma = discount_factor
        self.max_iterations = max_iterations
        self.threshold = convergence_threshold
        
        # Enumerate all states
        self.states = self.env.enumerate_all_states()
        self.state_index = {s: i for i, s in enumerate(self.states)}
        
        # V and policy tables
        self.V = np.zeros(len(self.states))
        self.policy = np.zeros(len(self.states), dtype=int)
    
    def value_iteration(self) -> List[float]:
        convergence_values = []
        
        for iteration in range(self.max_iterations):
            delta = 0.0
            previous_values = self.V.copy()
            next_values = previous_values.copy()
            
            for state_idx, state in enumerate(self.states):
                if state.is_failure:
                    next_values[state_idx] = 0.0
                    continue
                
                best_q = -np.inf
                
                for action_name in self.env.ACTIONS:
                    q_val = self._compute_q_value(state, action_name, values=previous_values)
                    if q_val > best_q:
                        best_q = q_val
                
                next_values[state_idx] = best_q
                delta = max(delta, abs(previous_values[state_idx] - best_q))

            self.V = next_values
            
            convergence_values.append(delta)
            
            if (iteration + 1) % 10 == 0:
                print(f"Value Iteration {iteration + 1}/{self.max_iterations}, Delta: {delta:.6f}")
            
            if delta < self.threshold:
                print(f"Converged at iteration {iteration + 1}")
                break

        self.policy = self._extract_greedy_policy(self.V)
        
        return convergence_values
    
    def _compute_q_value(self, state, action: str, values: np.ndarray | None = None) -> float:
        dist = self.env._get_transition_distribution(state, action)
        q_val = 0.0
        values = self.V if values is None else values
        
        for prob, next_state, reward in dist:
            next_idx = self.state_index[next_state]
            q_val += prob * (reward + self.gamma * values[next_idx])
        
        return q_val

    def _extract_greedy_policy(self, values: np.ndarray) -> np.ndarray:
        greedy_policy = np.zeros(len(self.states), dtype=int)

        for state_idx, state in enumerate(self.states):
            if state.is_failure:
                continue

            best_q = -np.inf
            best_action = 0
            for action_idx, action_name in enumerate(self.env.ACTIONS):
                q_val = self._compute_q_value(state, action_name, values=values)
                if q_val > best_q:
                    best_q = q_val
                    best_action = action_idx
            greedy_policy[state_idx] = best_action

        return greedy_policy

    def evaluate_policy_exact(self) -> Dict:
        exact_values = _solve_discounted_policy_value(
            self.env,
            self.states,
            self.state_index,
            self.policy,
            self.gamma,
        )
        initial_distribution = _initial_state_distribution(self.env, self.states, self.state_index)
        exact_discounted_return = float(initial_distribution @ exact_values)

        return {
            "exact_discounted_return": exact_discounted_return,
            "exact_value_function_linf": float(np.max(np.abs(exact_values))),
        }
    
    def evaluate_policy(self, num_episodes: int = 50, 
                       steps_per_episode: int = 100) -> Dict:
        rewards_per_episode = []
        
        for episode in range(num_episodes):
            obs, _ = self.env.reset()
            episode_reward = 0
            step = 0
            
            while step < steps_per_episode:
                # Use learned policy
                state_info = self._get_current_state()
                state_idx = self.state_index.get(state_info, 0)
                action = int(self.policy[state_idx])
                
                obs, reward, terminated, truncated, _ = self.env.step(action)
                episode_reward += reward
                step += 1
                
                if terminated:
                    break
            
            rewards_per_episode.append(episode_reward)
        
        return {
            "name": "Value Iteration",
            "rewards": rewards_per_episode,
            "mean_reward": float(np.mean(rewards_per_episode)),
            "std_reward": float(np.std(rewards_per_episode)),
        }
    
    def _get_current_state(self):
        if hasattr(self.env, '_current_state'):
            return self.env._current_state
        return self.states[0]


def _serialize_results(results: Dict) -> Dict:
    serialized = {}
    for algo_name, algo_results in results.items():
        serialized[algo_name] = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in algo_results.items()
        }
    return serialized


def _result_filename(prefix: str, algo_name: str) -> str:
    slug = (
        algo_name.lower()
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
        .replace("/", "_")
        .replace(" ", "_")
    )
    while "__" in slug:
        slug = slug.replace("__", "_")
    return f"{prefix}_{slug}_results.json"


def _evaluate_q_learning(agent, env_id: str,
                         num_episodes: int = 50, steps_per_episode: int = 100) -> Dict:
    env_eval = gym.make(env_id)
    try:
        test_rewards = []
        for _ in range(num_episodes):
            obs, _ = env_eval.reset()
            episode_reward = 0
            for _ in range(steps_per_episode):
                state_key = tuple(np.round(obs).astype(int))
                if state_key in agent.q_table:
                    action = int(np.argmax(agent.q_table[state_key]))
                else:
                    action = env_eval.action_space.sample()

                obs, reward, terminated, truncated, _ = env_eval.step(action)
                episode_reward += reward
                if terminated or truncated:
                    break
            test_rewards.append(episode_reward)

        return {
            "test_rewards": test_rewards,
            "test_mean": float(np.mean(test_rewards)),
            "test_std": float(np.std(test_rewards)),
        }
    finally:
        env_eval.close()


def _run_q_learning_experiment(env_id: str, num_episodes: int = 500,
                               steps_per_episode: int = 100) -> Dict:
    env = gym.make(env_id)
    try:
        ql_agent = TabularQLearning(env, learning_rate=0.1, discount_factor=0.95, epsilon=0.1)
        start_time = time.perf_counter()
        train_results = ql_agent.train(num_episodes=num_episodes, steps_per_episode=steps_per_episode)
        runtime_seconds = time.perf_counter() - start_time
        eval_results = _evaluate_q_learning(ql_agent, env_id, num_episodes=50, steps_per_episode=steps_per_episode)
        train_results.update(eval_results)
        train_results["runtime_seconds"] = {"total": runtime_seconds}
        train_results["episodes"] = num_episodes
        return train_results
    finally:
        env.close()


def _run_average_q_learning_experiment(env_id: str, num_episodes: int = 500,
                                       steps_per_episode: int = 100) -> Dict:
    env = gym.make(env_id)
    try:
        ql_agent = AverageRewardQLearning(
            env,
            learning_rate=0.1,
            gain_learning_rate=0.01,
            epsilon=0.1,
        )
        start_time = time.perf_counter()
        train_results = ql_agent.train(num_episodes=num_episodes, steps_per_episode=steps_per_episode)
        runtime_seconds = time.perf_counter() - start_time
        eval_results = _evaluate_q_learning(ql_agent, env_id, num_episodes=50, steps_per_episode=steps_per_episode)
        train_results.update(eval_results)
        train_results["runtime_seconds"] = {"total": runtime_seconds}
        train_results["episodes"] = num_episodes
        return train_results
    finally:
        env.close()


def _run_value_iteration_experiment(env_id: str, max_iterations: int = 100,
                                    eval_episodes: int = 50,
                                    steps_per_episode: int = 100) -> Dict:
    env = gym.make(env_id)
    try:
        vi = TabularValueIteration(env, discount_factor=0.95, max_iterations=max_iterations)
        start_time = time.perf_counter()
        convergence = vi.value_iteration()
        runtime_seconds = time.perf_counter() - start_time
        eval_results = vi.evaluate_policy(num_episodes=eval_episodes, steps_per_episode=steps_per_episode)
        eval_results.update(vi.evaluate_policy_exact())
        eval_results["convergence"] = convergence
        eval_results["runtime_seconds"] = {"total": runtime_seconds}
        eval_results["iterations"] = len(convergence)
        return eval_results
    finally:
        env.close()


def _run_policy_iteration_experiment(env_id: str, max_iterations: int = 100,
                                     eval_episodes: int = 50,
                                     steps_per_episode: int = 100) -> Dict:
    env = gym.make(env_id)
    try:
        pi = TabularPolicyIteration(env, discount_factor=0.95, max_iterations=max_iterations)
        start_time = time.perf_counter()
        convergence = pi.policy_iteration()
        runtime_seconds = time.perf_counter() - start_time
        eval_results = pi.evaluate_policy(num_episodes=eval_episodes, steps_per_episode=steps_per_episode)
        eval_results.update(pi.evaluate_policy_exact())
        eval_results["convergence"] = convergence
        eval_results["runtime_seconds"] = {"total": runtime_seconds}
        eval_results["iterations"] = len(convergence)
        return eval_results
    finally:
        env.close()


def _run_average_value_iteration_experiment(env_id: str, max_iterations: int = 100,
                                            eval_episodes: int = 50,
                                            steps_per_episode: int = 100) -> Dict:
    env = gym.make(env_id)
    try:
        vi = AverageRewardValueIteration(env, max_iterations=max_iterations)
        start_time = time.perf_counter()
        convergence = vi.value_iteration()
        runtime_seconds = time.perf_counter() - start_time
        eval_results = vi.evaluate_policy(num_episodes=eval_episodes, steps_per_episode=steps_per_episode)
        eval_results.update(vi.evaluate_policy_exact())
        eval_results["convergence"] = convergence
        eval_results["runtime_seconds"] = {"total": runtime_seconds}
        eval_results["iterations"] = len(convergence)
        return eval_results
    finally:
        env.close()


def _run_average_policy_iteration_experiment(env_id: str, max_iterations: int = 100,
                                             eval_episodes: int = 50,
                                             steps_per_episode: int = 100) -> Dict:
    env = gym.make(env_id)
    try:
        pi = AverageRewardPolicyIteration(env, max_iterations=max_iterations)
        start_time = time.perf_counter()
        convergence = pi.policy_iteration()
        runtime_seconds = time.perf_counter() - start_time
        eval_results = pi.evaluate_policy(num_episodes=eval_episodes, steps_per_episode=steps_per_episode)
        eval_results.update(pi.evaluate_policy_exact())
        eval_results["convergence"] = convergence
        eval_results["runtime_seconds"] = {"total": runtime_seconds}
        eval_results["iterations"] = len(convergence)
        return eval_results
    finally:
        env.close()


def run_planning_criteria_comparison(
    env_id: str,
    max_iterations: int = 100,
    eval_episodes: int = 50,
    steps_per_episode: int = 100,
) -> Dict:
    results = {
        "Value Iteration (Discounted)": _run_value_iteration_experiment(
            env_id,
            max_iterations=max_iterations,
            eval_episodes=eval_episodes,
            steps_per_episode=steps_per_episode,
        ),
        "Value Iteration (Average Reward)": _run_average_value_iteration_experiment(
            env_id,
            max_iterations=max_iterations,
            eval_episodes=eval_episodes,
            steps_per_episode=steps_per_episode,
        ),
        "Policy Iteration (Discounted)": _run_policy_iteration_experiment(
            env_id,
            max_iterations=max_iterations,
            eval_episodes=eval_episodes,
            steps_per_episode=steps_per_episode,
        ),
        "Policy Iteration (Average Reward)": _run_average_policy_iteration_experiment(
            env_id,
            max_iterations=max_iterations,
            eval_episodes=eval_episodes,
            steps_per_episode=steps_per_episode,
        ),
    }
    return _serialize_results(results)


def run_q_learning_criteria_comparison(
    env_id: str,
    num_episodes: int = 500,
    steps_per_episode: int = 100,
) -> Dict:
    results = {
        "Q-Learning (Discounted)": _run_q_learning_experiment(
            env_id,
            num_episodes=num_episodes,
            steps_per_episode=steps_per_episode,
        ),
        "Q-Learning (Average Reward)": _run_average_q_learning_experiment(
            env_id,
            num_episodes=num_episodes,
            steps_per_episode=steps_per_episode,
        ),
    }
    return _serialize_results(results)


def _timeout_worker(result_queue, func_name: str, args: tuple, kwargs: dict):
    try:
        func = globals()[func_name]
        result_queue.put(("ok", func(*args, **kwargs)))
    except Exception:
        result_queue.put(("error", traceback.format_exc()))


def _run_with_timeout(func_name: str, args: tuple, kwargs: dict, timeout_seconds: float) -> Dict:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    proc = ctx.Process(target=_timeout_worker, args=(result_queue, func_name, args, kwargs))
    proc.start()
    proc.join(timeout_seconds)

    if proc.is_alive():
        proc.terminate()
        proc.join()
        return {
            "timed_out": True,
            "timeout_seconds": timeout_seconds,
            "runtime_seconds": {"total": timeout_seconds},
        }

    if not result_queue.empty():
        status, payload = result_queue.get()
        if status == "ok":
            return payload
        raise RuntimeError(payload)

    return {
        "timed_out": True,
        "timeout_seconds": timeout_seconds,
        "runtime_seconds": {"total": timeout_seconds},
    }


class TabularPolicyIteration:
    def __init__(self, env: VacuumCleaningEnv, discount_factor: float = 0.95,
                 max_iterations: int = 100, convergence_threshold: float = 1e-6):
        self.env = env
        self.gamma = discount_factor
        self.max_iterations = max_iterations
        self.threshold = convergence_threshold
        
        # Enumerate all states
        self.states = self.env.enumerate_all_states()
        self.state_index = {s: i for i, s in enumerate(self.states)}
        
        # V and policy tables
        self.V = np.zeros(len(self.states))
        self.policy = np.zeros(len(self.states), dtype=int)
    
    def policy_iteration(self) -> List[float]:
        convergence_values = []
        
        for iteration in range(self.max_iterations):
            eval_delta = self._policy_evaluation()
            policy_stable = self._policy_improvement()
            
            convergence_values.append(eval_delta)
            
            if (iteration + 1) % 10 == 0:
                print(f"Policy Iteration {iteration + 1}/{self.max_iterations}, "
                      f"Stable: {policy_stable}, Eval Delta: {eval_delta:.6f}")
            
            if policy_stable:
                print(f"Policy converged at iteration {iteration + 1}")
                break
        
        return convergence_values
    
    def _policy_evaluation(self) -> float:
        previous_values = self.V.copy()
        self.V = _solve_discounted_policy_value(
            self.env,
            self.states,
            self.state_index,
            self.policy,
            self.gamma,
        )
        return float(np.max(np.abs(self.V - previous_values)))
    
    def _policy_improvement(self) -> bool:
        policy_stable = True
        
        for state_idx, state in enumerate(self.states):
            if state.is_failure:
                continue
            
            old_action = self.policy[state_idx]
            
            best_q = -np.inf
            best_action = 0
            
            for action_idx, action_name in enumerate(self.env.ACTIONS):
                q_val = self._compute_q_value(state, action_name)
                
                if q_val > best_q:
                    best_q = q_val
                    best_action = action_idx
            
            self.policy[state_idx] = best_action
            
            if old_action != best_action:
                policy_stable = False
        
        return policy_stable
    
    def _compute_q_value(self, state, action: str) -> float:
        dist = self.env._get_transition_distribution(state, action)
        q_val = 0.0
        
        for prob, next_state, reward in dist:
            next_idx = self.state_index[next_state]
            q_val += prob * (reward + self.gamma * self.V[next_idx])
        
        return q_val

    def evaluate_policy_exact(self) -> Dict:
        initial_distribution = _initial_state_distribution(self.env, self.states, self.state_index)
        exact_discounted_return = float(initial_distribution @ self.V)
        return {
            "exact_discounted_return": exact_discounted_return,
            "exact_value_function_linf": float(np.max(np.abs(self.V))),
        }
    
    def evaluate_policy(self, num_episodes: int = 50,
                       steps_per_episode: int = 100) -> Dict:
        rewards_per_episode = []
        
        for episode in range(num_episodes):
            obs, _ = self.env.reset()
            episode_reward = 0
            step = 0
            
            while step < steps_per_episode:
                state_info = self._get_current_state()
                state_idx = self.state_index.get(state_info, 0)
                action = int(self.policy[state_idx])
                
                obs, reward, terminated, truncated, _ = self.env.step(action)
                episode_reward += reward
                step += 1
                
                if terminated:
                    break
            
            rewards_per_episode.append(episode_reward)
        
        return {
            "name": "Policy Iteration",
            "rewards": rewards_per_episode,
            "mean_reward": float(np.mean(rewards_per_episode)),
            "std_reward": float(np.std(rewards_per_episode)),
        }
    
    def _get_current_state(self):
        if hasattr(self.env, '_current_state'):
            return self.env._current_state
        return self.states[0]


class AverageRewardValueIteration:
    def __init__(self, env: VacuumCleaningEnv, max_iterations: int = 100,
                 convergence_threshold: float = 1e-6):
        self.env = env
        self.max_iterations = max_iterations
        self.threshold = convergence_threshold

        self.states = self.env.enumerate_all_states()
        self.state_index = {s: i for i, s in enumerate(self.states)}
        self.reference_state_idx = 0

        self.bias = np.zeros(len(self.states), dtype=np.float64)
        self.policy = np.zeros(len(self.states), dtype=int)
        self.gain = 0.0

    def value_iteration(self) -> List[float]:
        convergence_values = []

        for iteration in range(self.max_iterations):
            previous_bias = self.bias.copy()
            raw_values = np.zeros(len(self.states), dtype=np.float64)

            for state_idx, state in enumerate(self.states):
                if state.is_failure:
                    raw_values[state_idx] = 0.0
                    continue

                best_value = -np.inf
                for action_name in self.env.ACTIONS:
                    # This is the paper's average-reward Bellman update for the bias
                    # function, written in relative-value form.
                    candidate = _expected_action_reward_and_bias(
                        self.env,
                        self.state_index,
                        state,
                        action_name,
                        previous_bias,
                    )
                    if candidate > best_value:
                        best_value = candidate
                raw_values[state_idx] = best_value

            self.gain = float(raw_values[self.reference_state_idx])
            next_bias = raw_values - self.gain
            next_bias -= next_bias[self.reference_state_idx]
            diff = next_bias - previous_bias
            span_delta = float(np.max(diff) - np.min(diff))
            self.bias = next_bias

            convergence_values.append(span_delta)

            if (iteration + 1) % 10 == 0:
                print(
                    f"Average Value Iteration {iteration + 1}/{self.max_iterations}, "
                    f"Span Delta: {span_delta:.6f}"
                )

            if span_delta < self.threshold:
                print(f"Average Value Iteration converged at iteration {iteration + 1}")
                break

        self.policy = self._extract_greedy_policy(self.bias)
        self.gain, self.bias = _solve_average_policy_value(
            self.env,
            self.states,
            self.state_index,
            self.policy,
            reference_state_idx=self.reference_state_idx,
        )
        return convergence_values

    def _extract_greedy_policy(self, bias: np.ndarray) -> np.ndarray:
        greedy_policy = np.zeros(len(self.states), dtype=int)

        for state_idx, state in enumerate(self.states):
            if state.is_failure:
                continue

            best_value = -np.inf
            best_action = 0
            for action_idx, action_name in enumerate(self.env.ACTIONS):
                candidate = _expected_action_reward_and_bias(
                    self.env,
                    self.state_index,
                    state,
                    action_name,
                    bias,
                )
                if candidate > best_value:
                    best_value = candidate
                    best_action = action_idx
            greedy_policy[state_idx] = best_action

        return greedy_policy

    def evaluate_policy_exact(self) -> Dict:
        return {
            "exact_average_reward": float(self.gain),
            "exact_bias_linf": float(np.max(np.abs(self.bias))),
        }

    def evaluate_policy(self, num_episodes: int = 50,
                       steps_per_episode: int = 100) -> Dict:
        rewards_per_episode = []

        for _ in range(num_episodes):
            obs, _ = self.env.reset()
            episode_reward = 0.0
            step = 0

            while step < steps_per_episode:
                state_info = self._get_current_state()
                state_idx = self.state_index.get(state_info, 0)
                action = int(self.policy[state_idx])

                obs, reward, terminated, truncated, _ = self.env.step(action)
                episode_reward += reward
                step += 1

                if terminated or truncated:
                    break

            rewards_per_episode.append(episode_reward)

        return {
            "name": "Average Reward Value Iteration",
            "rewards": rewards_per_episode,
            "mean_reward": float(np.mean(rewards_per_episode)),
            "std_reward": float(np.std(rewards_per_episode)),
        }

    def _get_current_state(self):
        if hasattr(self.env, '_current_state'):
            return self.env._current_state
        return self.states[0]


class AverageRewardPolicyIteration:
    def __init__(self, env: VacuumCleaningEnv, max_iterations: int = 100,
                 convergence_threshold: float = 1e-6):
        self.env = env
        self.max_iterations = max_iterations
        self.threshold = convergence_threshold

        self.states = self.env.enumerate_all_states()
        self.state_index = {s: i for i, s in enumerate(self.states)}
        self.reference_state_idx = 0

        self.bias = np.zeros(len(self.states), dtype=np.float64)
        self.policy = np.zeros(len(self.states), dtype=int)
        self.gain = 0.0

    def policy_iteration(self) -> List[float]:
        convergence_values = []

        for iteration in range(self.max_iterations):
            eval_delta = self._policy_evaluation()
            policy_stable = self._policy_improvement()
            convergence_values.append(eval_delta)

            if (iteration + 1) % 10 == 0:
                print(
                    f"Average Policy Iteration {iteration + 1}/{self.max_iterations}, "
                    f"Stable: {policy_stable}, Eval Delta: {eval_delta:.6f}"
                )

            if policy_stable:
                print(f"Average Policy Iteration converged at iteration {iteration + 1}")
                break

        return convergence_values

    def _policy_evaluation(self) -> float:
        previous_bias = self.bias.copy()
        self.gain, self.bias = _solve_average_policy_value(
            self.env,
            self.states,
            self.state_index,
            self.policy,
            reference_state_idx=self.reference_state_idx,
        )
        diff = self.bias - previous_bias
        return float(np.max(diff) - np.min(diff))

    def _policy_improvement(self) -> bool:
        policy_stable = True

        for state_idx, state in enumerate(self.states):
            if state.is_failure:
                continue

            old_action = self.policy[state_idx]
            best_value = -np.inf
            best_action = 0

            for action_idx, action_name in enumerate(self.env.ACTIONS):
                candidate = _expected_action_reward_and_bias(
                    self.env,
                    self.state_index,
                    state,
                    action_name,
                    self.bias,
                )
                if candidate > best_value:
                    best_value = candidate
                    best_action = action_idx

            self.policy[state_idx] = best_action
            if old_action != best_action:
                policy_stable = False

        return policy_stable

    def evaluate_policy_exact(self) -> Dict:
        return {
            "exact_average_reward": float(self.gain),
            "exact_bias_linf": float(np.max(np.abs(self.bias))),
        }

    def evaluate_policy(self, num_episodes: int = 50,
                       steps_per_episode: int = 100) -> Dict:
        rewards_per_episode = []

        for _ in range(num_episodes):
            obs, _ = self.env.reset()
            episode_reward = 0.0
            step = 0

            while step < steps_per_episode:
                state_info = self._get_current_state()
                state_idx = self.state_index.get(state_info, 0)
                action = int(self.policy[state_idx])

                obs, reward, terminated, truncated, _ = self.env.step(action)
                episode_reward += reward
                step += 1

                if terminated or truncated:
                    break

            rewards_per_episode.append(episode_reward)

        return {
            "name": "Average Reward Policy Iteration",
            "rewards": rewards_per_episode,
            "mean_reward": float(np.mean(rewards_per_episode)),
            "std_reward": float(np.std(rewards_per_episode)),
        }

    def _get_current_state(self):
        if hasattr(self.env, '_current_state'):
            return self.env._current_state
        return self.states[0]


def generate_learning_curves(results: Dict, output_dir: Path, prefix: str, title: str):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Vacuum Cleaning Robot Environment - Learning Curves ({title})", 
                 fontsize=16, fontweight="bold")
    
    # Q-Learning training
    ax = axes[0, 0]
    ql_rewards = results.get("Q-Learning", {}).get("rewards", [])
    if ql_rewards:
        episodes = range(1, len(ql_rewards) + 1)
        window = 20
        smoothed = np.convolve(ql_rewards, np.ones(window)/window, mode='valid')
        ax.plot(episodes[window-1:], smoothed, linewidth=2, color='#1f77b4')
        ax.fill_between(episodes[window-1:], smoothed, alpha=0.3, color='#1f77b4')
        ax.set_xlabel("Episode", fontsize=11)
        ax.set_ylabel("Reward (moving avg)", fontsize=11)
        ax.set_title("Q-Learning Training (500 episodes)", fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3)
    
    # Value Iteration convergence
    ax = axes[0, 1]
    vi_convergence = results.get("Value Iteration", {}).get("convergence", [])
    if vi_convergence:
        iterations = range(1, len(vi_convergence) + 1)
        ax.semilogy(iterations, vi_convergence, linewidth=2, marker='o', 
                   color='#ff7f0e', markersize=5)
        ax.set_xlabel("Iteration", fontsize=11)
        ax.set_ylabel("Max Value Delta (log scale)", fontsize=11)
        ax.set_title("Value Iteration Convergence", fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3, which='both')
    
    # Policy Iteration convergence
    ax = axes[1, 0]
    pi_convergence = results.get("Policy Iteration", {}).get("convergence", [])
    if pi_convergence:
        iterations = range(1, len(pi_convergence) + 1)
        ax.semilogy(iterations, pi_convergence, linewidth=2, marker='s',
                   color='#2ca02c', markersize=5)
        ax.set_xlabel("Iteration", fontsize=11)
        ax.set_ylabel("Policy Stability Metric (log scale)", fontsize=11)
        ax.set_title("Policy Iteration Convergence", fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3, which='both')
    
    # Performance comparison
    ax = axes[1, 1]
    ql_test = results.get("Q-Learning", {}).get("test_rewards", [])
    vi_test = results.get("Value Iteration", {}).get("rewards", [])
    pi_test = results.get("Policy Iteration", {}).get("rewards", [])
    
    algorithms = []
    means = []
    stds = []
    colors = []
    
    if ql_test:
        algorithms.append("Q-Learning")
        means.append(np.mean(ql_test))
        stds.append(np.std(ql_test))
        colors.append('#1f77b4')
    
    if vi_test:
        algorithms.append("Value Iteration")
        means.append(np.mean(vi_test))
        stds.append(np.std(vi_test))
        colors.append('#ff7f0e')
    
    if pi_test:
        algorithms.append("Policy Iteration")
        means.append(np.mean(pi_test))
        stds.append(np.std(pi_test))
        colors.append('#2ca02c')
    
    x_pos = np.arange(len(algorithms))
    bars = ax.bar(x_pos, means, yerr=stds, capsize=10, color=colors, 
                  alpha=0.7, edgecolor='black', linewidth=1.5)
    
    ax.set_ylabel("Mean Test Reward", fontsize=11)
    ax.set_title("Test Performance Comparison (50 episodes)", fontsize=12, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(algorithms, fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    for i, (mean, std) in enumerate(zip(means, stds)):
        ax.text(i, mean + std + 2, f"{mean:.1f}", ha='center', va='bottom', 
               fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_learning_curves.png", dpi=150, bbox_inches='tight')
    print(f"[OK] Saved learning curves image")
    plt.close()


def _save_classic_results_snapshot(results: Dict, output_dir: Path, prefix: str) -> None:
    results_serializable = _serialize_results(results)

    combined_results_file = output_dir / f"{prefix}_experiment_results.json"
    with open(combined_results_file, "w") as f:
        json.dump(results_serializable, f, indent=2)

    for algo_name, algo_results in results_serializable.items():
        with open(output_dir / _result_filename(prefix, algo_name), "w") as f:
            json.dump({algo_name: algo_results}, f, indent=2)


def _format_runtime(runtime_seconds: Dict) -> str:
    if not runtime_seconds:
        return "N/A"
    total = runtime_seconds.get("total")
    if total is None:
        return "N/A"
    return f"{float(total):.2f}s"


def _run_version(version_label: str, env_id: str, output_dir: Path,
                 timeout_seconds: float | None = None) -> Dict:
    print("=" * 60)
    print(f"Running classic RL suite on {version_label} ({env_id})")
    print("=" * 60)

    env = gym.make(env_id)
    try:
        print(f"Environment initialized with {len(env.enumerate_all_states())} states")
        print(f"Action space: {env.action_space.n} actions\n")
    finally:
        env.close()

    results = {}

    print("Training Q-Learning Agent")
    ql_results = _run_q_learning_experiment(env_id, num_episodes=500, steps_per_episode=100)
    results["Q-Learning"] = ql_results
    print("Q-Learning Runtime:")
    print(f"  Total: {ql_results['runtime_seconds']['total']:.2f}s\n")
    print("Q-Learning Test Performance:")
    print(f"  Mean Reward: {ql_results['test_mean']:.2f}")
    print(f"  Std Reward: {ql_results['test_std']:.2f}\n")
    _save_classic_results_snapshot(results, output_dir, version_label)

    print("Running Value Iteration")
    if timeout_seconds is None:
        vi_results = _run_value_iteration_experiment(env_id, max_iterations=100)
    else:
        vi_results = _run_with_timeout(
            "_run_value_iteration_experiment",
            args=(env_id,),
            kwargs={"max_iterations": 100},
            timeout_seconds=timeout_seconds,
        )
    results["Value Iteration"] = vi_results
    _save_classic_results_snapshot(results, output_dir, version_label)
    if vi_results.get("timed_out"):
        print(f"Value Iteration interrupted after {vi_results['timeout_seconds']:.0f}s timeout.\n")
    else:
        print("Value Iteration Performance:")
        print(f"  Mean Reward: {vi_results['mean_reward']:.2f}")
        print(f"  Std Reward: {vi_results['std_reward']:.2f}")
        print(f"  Exact Discounted Return: {vi_results['exact_discounted_return']:.2f}")
        print("Value Iteration Runtime:")
        print(f"  Total: {vi_results['runtime_seconds']['total']:.2f}s\n")

    print("Running Policy Iteration")
    if timeout_seconds is None:
        pi_results = _run_policy_iteration_experiment(env_id, max_iterations=100)
    else:
        pi_results = _run_with_timeout(
            "_run_policy_iteration_experiment",
            args=(env_id,),
            kwargs={"max_iterations": 100},
            timeout_seconds=timeout_seconds,
        )
    results["Policy Iteration"] = pi_results
    _save_classic_results_snapshot(results, output_dir, version_label)
    if pi_results.get("timed_out"):
        print(f"Policy Iteration interrupted after {pi_results['timeout_seconds']:.0f}s timeout.\n")
    else:
        print("Policy Iteration Performance:")
        print(f"  Mean Reward: {pi_results['mean_reward']:.2f}")
        print(f"  Std Reward: {pi_results['std_reward']:.2f}")
        print(f"  Exact Discounted Return: {pi_results['exact_discounted_return']:.2f}")
        print("Policy Iteration Runtime:")
        print(f"  Total: {pi_results['runtime_seconds']['total']:.2f}s\n")

    return _serialize_results(results)


def main():
    output_dir = Path(__file__).resolve().parents[1] / "logs"
    output_dir.mkdir(exist_ok=True)
    comparison_results = {}

    comparison_results["v0"] = _run_version("v0", "CleaningRobots-v0", output_dir)

    print("=" * 60)
    print(f"Results saved to {output_dir}")
    print("=" * 60)

    print("\n[Generating visualizations...]")
    generate_learning_curves(comparison_results["v0"], output_dir, "v0", "CleaningRobots-v0")

    report_file = Path("report.md")
    print("\n" + "="*60)
    print("ALL EXPERIMENTS COMPLETE!")
    print("="*60)
    print(f"\nOutput files:")
    print(f"  - {output_dir / 'v0_experiment_results.json'}")
    print(f"  - {output_dir / 'v0_q_learning_results.json'}")
    print(f"  - {output_dir / 'v0_value_iteration_results.json'}")
    print(f"  - {output_dir / 'v0_policy_iteration_results.json'}")
    print(f"  - {output_dir / 'v0_learning_curves.png'}")
    print(f"  - {report_file} (manual edits)")

    return comparison_results


if __name__ == "__main__":
    main()
