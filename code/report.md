# Vacuum Cleaning Robot Comparison Report

## Environment v1 - Classic RL (Q-Learning, VI, PI)

State space: 70,401 states.

| Algorithm | Mean Reward | Std Dev | Exact Discounted Return | Runtime (s) | Episodes/Iterations |
|-----------|-------------|---------|--------------------------|-------------|---------------------|
| Q-Learning | -681.51 | 144.28 | N/A | 0.62 | 500 episodes |
| Value Iteration | -237.96 | 24.05 | -50.78 | 25.89 | 100 iterations |
| Policy Iteration | -236.28 | 26.55 | -44.97 | 339.09 | 100 iterations |

On v1, model-based planning clearly outperforms tabular Q-learning in reward. Policy Iteration gives the best mean reward and exact discounted return among the completed tabular methods, while Q-learning remains the fastest method by a wide margin.

## Environment v2 - Classic RL Status

The tabular v2 baseline was not completed in the currently available logs. The state space expands to 1,576,961 states, which is large enough that exact tabular planning is not practical within the benchmark window. Because of that, this report does not present numeric v2 results for Q-learning, VI, or PI.

## Environment v2 - Deep RL (DQN, REINFORCE, TRPO, PPO, A2C)

| Algorithm | Mean Reward | Std Dev | Runtime (s) | Episodes/Iterations |
|-----------|-------------|---------|-------------|---------------------|
| DQN | -529.33 | 23.01 | 129.85 | 5000 episodes |
| REINFORCE with Baseline | -528.37 | 20.76 | 87.52 | 5000 episodes |
| TRPO | -539.76 | 22.51 | 34.86 | 2000 episodes |
| PPO | -558.86 | 6.04 | 55.25 | 5000 episodes |
| A2C | -562.50 | 3.76 | 50.52 | 5000 episodes |

Among the completed v2 methods, REINFORCE with a baseline gives the best reward/runtime balance, while PPO and A2C land slightly below DQN/TRPO in mean reward but run faster than DQN.

## Full Comparison Table (completed runs)

| Algorithm | Env | Mean Reward | Std Dev | Runtime (s) | Run Length | Notes |
|-----------|-----|-------------|---------|-------------|------------|-------|
| Q-Learning | v1 | -681.51 | 144.28 | 0.62 | 500 episodes | Fast but weak on reward |
| Value Iteration | v1 | -237.96 | 24.05 | 25.89 | 100 iterations | Best exact discounted planning result on v1 |
| Policy Iteration | v1 | -236.28 | 26.55 | 339.09 | 100 iterations | Best v1 reward overall, much slower than VI |
| DQN | v2 | -529.33 | 23.01 | 129.85 | 5000 episodes | Strong v2 deep baseline |
| REINFORCE with Baseline | v2 | -528.37 | 20.76 | 87.52 | 5000 episodes | Best reward/runtime balance on v2 |
| TRPO | v2 | -539.76 | 22.51 | 34.86 | 2000 episodes | Fastest deep method, slightly weaker reward |
| PPO | v2 | -558.86 | 6.04 | 55.25 | 5000 episodes | Multi-seed avg (3 seeds) |
| A2C | v2 | -562.50 | 3.76 | 50.52 | 5000 episodes | Multi-seed avg (3 seeds) |

## Analysis

The jump from v1 to v2 increases the explicit state space from 70,401 to 1,576,961 states, so the planning burden changes dramatically.

On v1, Value Iteration and Policy Iteration are the strongest performers in terms of reward, and both beat Q-learning by a large margin. The trade-off is runtime: Q-learning is much cheaper to run, while Policy Iteration is the slowest of the three. The exact discounted return values also show the same ordering, with Policy Iteration slightly ahead of Value Iteration.

For v2, the completed results are only available for the deep RL methods. They remain tractable on the larger environment, and REINFORCE with a baseline gives the best balance between reward and runtime in the available runs.

Recommended choice:
- If I want the best overall reward on v1, I would pick Policy Iteration or Value Iteration.
- If I care most about runtime on v1, I would pick Q-learning.
- If I need a practical method for v2, I would use REINFORCE with a baseline.

In short, the report shows a clean progression: exact planning wins on the smaller environment, while deep RL is the practical option once the environment scales up.
