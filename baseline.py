import copy
import os
import random
import time

from env import Game2048Env


def get_best_action_monte_carlo(game_core, searches_per_move=40, search_depth=10):
    best_action = None
    best_avg_score = float("-inf")

    for first_action in range(4):
        probe_game = copy.deepcopy(game_core)
        moved, _, _ = probe_game.step(first_action)
        if not moved:
            continue

        total_score = 0.0
        valid_rollouts = 0

        for _ in range(searches_per_move):
            sim_game = copy.deepcopy(game_core)
            moved, reward, is_over = sim_game.step(first_action)
            if not moved:
                continue

            rollout_score = reward
            for _depth in range(search_depth):
                if is_over:
                    break
                action = random.randint(0, 3)
                _, step_reward, is_over = sim_game.step(action)
                rollout_score += step_reward

            total_score += rollout_score
            valid_rollouts += 1

        if valid_rollouts == 0:
            continue

        avg_score = total_score / valid_rollouts
        if avg_score > best_avg_score:
            best_avg_score = avg_score
            best_action = first_action

    if best_action is None:
        return random.randint(0, 3)
    return best_action


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def evaluate_baseline():
    env = Game2048Env()
    env.reset()
    done = False
    step_count = 0

    action_names = {0: "Up", 1: "Right", 2: "Down", 3: "Left"}

    clear_screen()
    print("Monte Carlo baseline started")
    env.render()
    time.sleep(0.5)

    while not done:
        action = get_best_action_monte_carlo(env.game, searches_per_move=40, search_depth=15)
        _, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        step_count += 1

        clear_screen()
        print(f"Step: {step_count} | Action: {action_names[action]}")
        env.render()

    print(f"Final score: {env.game._score}, survived steps: {step_count}")


if __name__ == "__main__":
    evaluate_baseline()

