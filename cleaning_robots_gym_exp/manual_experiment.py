from paper_baseline import PaperCleaningEnv


def main():
    env = PaperCleaningEnv({
        "p_move": 1.0,
        "dirt_increment_mean": 0.0,
    })
    obs, info = env.reset(dirt={(1, 2): 1.0, (2, 2): 0.5}, battery=20.0)
    print("Initial state:", info["state"])
    print("Initial observation:", obs)

    # Change this list one action at a time while learning the transition.
    actions = ["E", "Clean", "Clean", "Clean", "Clean", "Clean"]
    for action in actions:
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"\nmap after {action}:\n{env.render_ascii()}")
        print(f"action={action:7s} reward={reward:7.2f} state={info['state']} move={info['move_case']}")
        print("reward breakdown:", info["reward_breakdown"])


if __name__ == "__main__":
    main()
