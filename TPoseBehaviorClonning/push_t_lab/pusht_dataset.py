from typing import Dict, List, Tuple
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
import zarr


class PushTZarrDataset(Dataset):
    """
    Zarr-backed dataset that returns states with continuous orientation representation.
    Canonical state format returned: [x, y, block_x, block_y, sin(angle), cos(angle)]
    This avoids discontinuities at 0/2π boundaries.
    Accepts on-disk formats:
      - 5D: [x, y, block_x, block_y, angle] - will be converted to sin/cos
      - 6D: [x, y, block_x, block_y, sin(angle), cos(angle)] - used as-is
    """

    def __init__(
            self,
            dataset_path: str,
            patch_length: int = 8,
            stride: int = 1,
            pad_short_episodes: bool = False,
            pad_value: float = 0.0,
    ):
        self.dataset_path = Path(dataset_path)
        self.patch_length = patch_length
        self.stride = stride
        self.pad_short_episodes = pad_short_episodes
        self.pad_value = pad_value

        # Load Zarr
        self.zarr_root = zarr.open(str(self.dataset_path), mode='r')
        self.data = self.zarr_root['data']
        self.meta = self.zarr_root['meta']

        # episode boundaries
        self.episode_ends = self.meta['episode_ends'][:]
        self.episode_starts = self._compute_episode_starts(self.episode_ends)

        # original state dimension stored on disk
        self._orig_state_dim = int(self.data['state'].shape[1])

        # Precompute all patches: tuples (episode_idx, episode_local_start, abs_start, ep_len, padded)
        self.patches = self._precompute_patches()

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        epi_idx, ep_local_start, abs_start, ep_len, padded = self.patches[index]
        T = self.patch_length

        abs_end = abs_start + min(T, ep_len - ep_local_start)
        states_np = self.data['state'][abs_start:abs_end].astype(np.float32)  # (available, orig_state_dim)
        actions_np = self.data['action'][abs_start:abs_end].astype(np.float32)
        available = states_np.shape[0]

        # --- Convert stored representation to canonical 6D: [x, y, block_x, block_y, sin(angle), cos(angle)]
        if self._orig_state_dim == 5:
            # 5D format: [x, y, block_x, block_y, angle]
            # Convert angle to sin/cos representation
            angles = states_np[:, 4].astype(np.float64)
            sin_angle = np.sin(angles).astype(np.float32)
            cos_angle = np.cos(angles).astype(np.float32)

            # Stack to create 6D state
            states_conv = np.column_stack([
                states_np[:, :4],  # x, y, block_x, block_y
                sin_angle,
                cos_angle
            ])

        elif self._orig_state_dim == 6:
            # 6D format: [x, y, block_x, block_y, sin(angle), cos(angle)]
            # Use as-is, but ensure sin² + cos² ≈ 1
            states_conv = states_np[:, :6].astype(np.float32)

            # Optional: normalize sin/cos to ensure unit magnitude
            # This helps with numerical stability
            sin_cos = states_conv[:, 4:]
            norms = np.linalg.norm(sin_cos, axis=1, keepdims=True)
            # Avoid division by zero
            norms = np.where(norms < 1e-8, 1.0, norms)
            states_conv[:, 4:] = sin_cos / norms
        else:
            raise ValueError(
                f"Unexpected stored state dim: {self._orig_state_dim}. Expect 5 or 6."
            )

        # Note: We no longer need to unwrap angles since sin/cos representation
        # is inherently continuous across the circle

        # Prepare pad arrays with correct state dimension
        pad_state_dim = self.state_dim  # Now 6
        states_pad = np.full((T, pad_state_dim), fill_value=self.pad_value, dtype=np.float32)

        # Normalize actions to 2D
        if actions_np.ndim == 1:
            actions_np = actions_np.reshape(-1, 1)
        actions_pad = np.zeros((T, self.action_dim), dtype=np.float32)
        mask = np.zeros((T,), dtype=np.float32)

        # Fill available data
        if available > 0:
            states_pad[:available] = states_conv
            actions_pad[:available] = actions_np
            mask[:available] = 1.0

            # If there are remaining steps, repeat last state (masked-out)
            if available < T:
                states_pad[available:] = states_conv[-1]
                actions_pad[available:] = 0.0
                mask[available:] = 0.0

        return {
            'states': torch.from_numpy(states_pad).float(),
            'actions': torch.from_numpy(actions_pad).float(),
            'mask': torch.from_numpy(mask).float(),
            'episode_index': epi_idx,
            'start_index': abs_start,
        }

    def _compute_episode_starts(self, episode_ends: np.ndarray) -> List[int]:
        starts = []
        prev = 0
        for end in episode_ends:
            starts.append(int(prev))
            prev = int(end)
        return starts

    def _precompute_patches(self) -> List[Tuple[int, int, int, int, bool]]:
        patches = []
        for epi, (ep_start, ep_end) in enumerate(zip(self.episode_starts, self.episode_ends)):
            ep_len = int(ep_end - ep_start)
            if ep_len <= 0:
                continue
            if ep_len >= self.patch_length:
                local_starts = range(0, ep_len - self.patch_length + 1, self.stride)
                for ls in local_starts:
                    patches.append((epi, ls, ep_start + ls, ep_len, False))
            elif self.pad_short_episodes:
                patches.append((epi, 0, ep_start, ep_len, True))
        return patches

    @property
    def state_dim(self) -> int:
        # We now always return 6 dims: x, y, block_x, block_y, sin(angle), cos(angle)
        return 6

    @property
    def action_dim(self) -> int:
        ashape = self.data['action'].shape
        if len(ashape) == 1:
            return 1
        return int(ashape[1])

    @property
    def num_episodes(self) -> int:
        return len(self.episode_ends)

    def get_angle_from_state(self, state: np.ndarray) -> float:
        """
        Helper method to extract angle from sin/cos representation.
        Returns angle in range [0, 2π)
        """
        if state.shape[-1] != 6:
            raise ValueError(f"Expected state dimension 6, got {state.shape[-1]}")

        sin_val = state[..., 4]
        cos_val = state[..., 5]

        # Use arctan2 for correct quadrant
        angle = np.arctan2(sin_val, cos_val)
        # Convert to [0, 2π)
        angle = np.mod(angle, 2 * np.pi)

        return angle

if __name__ == "__main__":
    # Example usage
    dataset_path = "../pusht_cchi_v7_replay.zarr"

    ds = PushTZarrDataset(
        dataset_path,
        patch_length=16,
        stride=4,
        pad_short_episodes=True
    )

    print("Dataset loaded successfully!")
    print("Num episodes:", ds.num_episodes)
    print("Total patches:", len(ds))
    print("State dim:", ds.state_dim, "Action dim:", ds.action_dim)

    # Get a sample
    sample = ds[0]
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            print(f"{k}: shape={tuple(v.shape)}, dtype={v.dtype}")
            if k == 'states':
                print(f"  First state: {v[0]}")
                print(f"  sin² + cos² for first state: {v[0, 4] ** 2 + v[0, 5] ** 2:.6f}")
        else:
            print(f"{k}: {v}")