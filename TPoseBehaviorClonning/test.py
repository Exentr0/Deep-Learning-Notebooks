import torch
import numpy as np
import cv2
import pygame
from model import DiffusionModel, DiffusionPolicy
from train import predict_action_sequence
from push_t_lab.pusht_envi.pusht_env import PushTEnv, convert_6d_to_5d

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ACTION_SEQUENCE_LENGTH = 16
RENDER_DELAY_MS = 10


class ObservationWindow:
    def __init__(self, window_name="Observation", window_size=512):
        self.window_name = window_name
        self.window_size = window_size
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.window_size, self.window_size)

    def display(self, img):
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        scaled = cv2.resize(img_bgr, (self.window_size, self.window_size), interpolation=cv2.INTER_NEAREST)
        cv2.imshow(self.window_name, scaled)
        cv2.waitKey(1)

    def close(self):
        cv2.destroyWindow(self.window_name)


def load_policy_from_checkpoint(checkpoint_path, device, action_seq_len=ACTION_SEQUENCE_LENGTH):
    """
    Build model (must match training architecture) and load checkpoint robustly.
    If loading strictly fails, fall back to non-strict load and print diagnostics.
    """
    model = DiffusionModel(
        action_dim=2,
        action_sequence_length=action_seq_len,
        hidden_dim=512,
        num_layers=12,
        num_heads=8,
        cond_dim=512,
    )
    policy = DiffusionPolicy(model, num_timesteps=50).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt

    try:
        policy.load_state_dict(state_dict)
    except RuntimeError as e:
        print("Strict load failed:", e)
        print("Attempting non-strict load (this will skip unmatched keys).")
        policy.load_state_dict(state_dict, strict=False)

        # Diagnostic: show a few missing/unexpected keys if possible
        try:
            saved_keys = set(state_dict.keys())
            model_keys = set(policy.state_dict().keys())
            miss = sorted(list(model_keys - saved_keys))
            extra = sorted(list(saved_keys - model_keys))
            print(f"  Keys in model not in checkpoint (sample 10): {miss[:10]}")
            print(f"  Keys in checkpoint not in model (sample 10): {extra[:10]}")
        except Exception:
            pass

    policy.eval()
    return policy


def evaluate_policy(
        checkpoint_path,
        action_seq_len=ACTION_SEQUENCE_LENGTH,
        num_episodes=5,
        max_steps=200,
        show_obs_window=True,
        render_size=512,
        replan_every=3
):
    print(f"Loading checkpoint: {checkpoint_path}")
    policy = load_policy_from_checkpoint(checkpoint_path, DEVICE, action_seq_len=action_seq_len)

    total_params, model_params = policy.get_parameter_count()
    print(f"Model parameters: {total_params:,}")
    print(f"Replan every: {replan_every} steps")

    env = PushTEnv(render_size=render_size)
    obs_window = ObservationWindow() if show_obs_window else None

    results = []

    for ep in range(1, num_episodes + 1):
        # Reseed env to guarantee a fresh random episode each run
        env.seed(None)
        obs = env.reset()

        cumulative_reward = 0.0
        finished = False
        step = 0
        action_seq = None
        action_idx = 0

        while not finished and step < max_steps:
            # Replan if needed
            if step % replan_every == 0 or (action_seq is None or action_idx >= len(action_seq)):
                with torch.no_grad():
                    action_seq = predict_action_sequence(policy, obs, action_seq_len)
                action_idx = 0

            action = action_seq[action_idx]
            action_idx += 1

            obs, reward, finished, info = env.step(action)
            cumulative_reward += reward

            # Render human view
            frame = env.render(mode="human")
            if obs_window is not None:
                obs_window.display(frame)

            pygame.time.wait(RENDER_DELAY_MS)
            step += 1

        print(f"Episode {ep}: Steps={step}, Reward={cumulative_reward:.3f}, Success={finished}")
        results.append({'steps': step, 'reward': cumulative_reward, 'success': finished})

    env.close()
    if obs_window is not None:
        obs_window.close()

    # Summary
    success_rate = sum(r['success'] for r in results) / len(results)
    avg_steps = np.mean([r['steps'] for r in results])
    avg_reward = np.mean([r['reward'] for r in results])

    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY:")
    print(f"Success Rate: {success_rate:.2%}")
    print(f"Average Steps: {avg_steps:.1f}")
    print(f"Average Reward: {avg_reward:.3f}")
    print("=" * 50)

    return results


if __name__ == "__main__":
    results = evaluate_policy(
        checkpoint_path="diffusion_policy_epoch250.pth",
        action_seq_len=ACTION_SEQUENCE_LENGTH,
        num_episodes=100,
        max_steps=300,
        show_obs_window=False,
        render_size=512,
        replan_every=12
    )
