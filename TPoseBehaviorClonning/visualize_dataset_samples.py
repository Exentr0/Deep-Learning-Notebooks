import random
import time
import numpy as np
import torch
import pygame
from push_t_lab.pusht_envi.pusht_env import PushTEnv, convert_5d_to_6d, convert_6d_to_5d

# Configuration
DATASET_PATH = "pusht_cchi_v7_replay.zarr"
N_SAMPLES = 10
STEP_DELAY_SEC = 0.06
PATCH_LENGTH = 16
STRIDE = 1
RENDER_ACTION = True


def user_pressed_quit(events):
    """Check if user wants to quit."""
    for e in events:
        if e.type == pygame.QUIT:
            return True
        if e.type == pygame.KEYDOWN and e.key == pygame.K_q:
            return True
    return False


def to_numpy(x):
    """Convert tensor to numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def ensure_action_shape(actions):
    """Ensure actions have correct shape (T, 2)."""
    actions = np.asarray(actions)
    if actions.ndim == 1:
        actions = actions.reshape(-1, 1)
    if actions.ndim == 2 and actions.shape[1] >= 2:
        return actions[:, :2]
    if actions.ndim == 2 and actions.shape[1] == 1:
        return np.concatenate([actions, actions], axis=1)
    return actions


def replay_patch(env, states_6d, actions):
    """
    Replay a patch of states and actions in the environment.

    Args:
        env: PushT environment (uses 6D state)
        states_6d: Array of shape (T, 6) - 6D state representation
        actions: Array of shape (T, action_dim) - actions to execute
    """
    states_6d = np.asarray(states_6d)
    actions = ensure_action_shape(actions)

    # Reset and set initial state
    env.reset()
    env._set_state(states_6d[0])
    env.render_action = RENDER_ACTION

    done = False
    cum_reward = 0.0

    for i, action in enumerate(actions):
        events = pygame.event.get()
        if user_pressed_quit(events):
            return True, cum_reward

        # Step environment
        obs, reward, done, info = env.step(action)
        cum_reward += float(reward)

        # Render
        try:
            env.render(mode="human")
        except pygame.error:
            pass

        time.sleep(STEP_DELAY_SEC)

        if done:
            break

    return False, cum_reward


def main():
    pygame.init()
    pygame.display.set_mode((512, 512))
    pygame.display.set_caption("PushT Dataset Visualization")

    # Import dataset (adjust import as needed)
    try:
        from push_t_lab.pusht_dataset import PushTZarrDataset
    except ImportError:
        print("Error: Could not import PushTZarrDataset")
        print("Make sure push_t_lab is in your PYTHONPATH or install it")
        return

    print("Loading dataset...")
    ds = PushTZarrDataset(DATASET_PATH, patch_length=PATCH_LENGTH, stride=STRIDE, pad_short_episodes=True)
    print(f"Dataset loaded: {len(ds)} patches, {ds.num_episodes} episodes")
    print(f"State dimension: {ds.state_dim}, Action dimension: {ds.action_dim}")

    if len(ds) == 0:
        print("Dataset is empty. Exiting.")
        return

    # Select random samples
    sample_indices = random.sample(range(len(ds)), min(N_SAMPLES, len(ds)))

    # Create environment
    env = PushTEnv(render_size=96, render_action=RENDER_ACTION)

    try:
        for i, idx in enumerate(sample_indices):
            print(f"\nSample {i + 1}/{len(sample_indices)} (index {idx})")
            sample = ds[idx]

            # Extract data
            states = to_numpy(sample['states'])
            actions = to_numpy(sample['actions'])
            mask = sample.get('mask', None)

            # Apply mask if present
            if mask is not None:
                mask = to_numpy(mask).astype(bool)
                states = states[mask]
                actions = actions[mask]

            if states.shape[0] == 0:
                print("Empty sample, skipping.")
                continue

            print(f"States shape: {states.shape}, Actions shape: {actions.shape}")

            # Check state representation
            if states.shape[-1] == 5:
                print("Converting 5D states to 6D for visualization...")
                states = convert_5d_to_6d(states)
            elif states.shape[-1] == 6:
                print("States already in 6D format.")
            else:
                print(f"Warning: Unexpected state dimension {states.shape[-1]}")

            # Verify sin² + cos² ≈ 1
            if states.shape[-1] == 6:
                sin_cos_norms = np.linalg.norm(states[:, 4:], axis=1)
                avg_norm = np.mean(sin_cos_norms)
                print(f"sin²+cos² norm: min={sin_cos_norms.min():.6f}, "
                      f"max={sin_cos_norms.max():.6f}, avg={avg_norm:.6f}")

            # Display first state in both formats
            print(f"First state (6D): {states[0]}")
            if states.shape[-1] == 6:
                state_5d = convert_6d_to_5d(states[0])
                print(f"First state (5D): {state_5d}")

            # Replay the sample
            quit_early, cum_reward = replay_patch(env, states, actions)
            if quit_early:
                print("User quit early.")
                break
            print(f"Cumulative reward: {cum_reward:.4f}")

            # Wait for user input
            print("\nPress any key for next sample, 'Q' to quit...")
            waiting = True
            while waiting:
                ev = pygame.event.wait()
                if ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_q:
                        waiting = False
                        raise KeyboardInterrupt()
                    else:
                        waiting = False
                if ev.type == pygame.QUIT:
                    raise KeyboardInterrupt()

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        env.close()
        pygame.quit()
        print("Cleanup complete.")


if __name__ == "__main__":
    main()