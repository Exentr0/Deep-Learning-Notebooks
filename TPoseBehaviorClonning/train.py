import numpy as np
import torch
from torch.utils.data import DataLoader
import random
from model import DiffusionModel, DiffusionPolicy


def collate_batch(batch):
    states = torch.stack([b["states"] for b in batch], dim=0)
    actions = torch.stack([b["actions"] for b in batch], dim=0)
    masks = None
    if "mask" in batch[0]:
        masks = torch.stack([b["mask"] for b in batch], dim=0)
    return {"states": states, "actions": actions, "mask": masks}


def build_start_state_condition(batch):
    states = batch["states"]
    mask = batch.get("mask", None)
    if mask is None:
        return states[:, 0, :]
    if mask.dtype == torch.bool:
        m_int = mask.long()
    else:
        m_int = mask.to(torch.int64)
    first_idxs = m_int.argmax(dim=1)
    return states[torch.arange(states.shape[0]), first_idxs]


def train_simple(
        dataset,
        patch_length=16,
        batch_size=64,
        epochs=10,
        lr=2e-4,
        device=None,
        save_path="diffusion_policy.pth",
        checkpoint_path=None,  # Optional: resume from checkpoint
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Training on device: {device}")
    print(f"Dataset size: {len(dataset)} patches")
    print(f"State dimension: {dataset.state_dim}")
    print(f"Action dimension: {dataset.action_dim}")
    print(f"Patch length: {patch_length}")
    print(f"Batch size: {batch_size}")
    print(f"Epochs: {epochs}")
    print(f"Learning rate: {lr}")
    print("-" * 50)

    dl = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_batch)

    model = DiffusionModel(
        action_dim=dataset.action_dim,
        action_sequence_length=patch_length,
        hidden_dim=512,
        num_layers=12,
        num_heads=8,
        cond_dim=512,
    )
    policy = DiffusionPolicy(model, num_timesteps=50).to(device)

    # Load checkpoint if provided
    start_epoch = 0
    if checkpoint_path is not None:
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            policy.load_state_dict(checkpoint['model_state_dict'])
            start_epoch = checkpoint.get('epoch', 0)
            print(f"Resuming from checkpoint: {checkpoint_path} (epoch {start_epoch})")
        except Exception as e:
            print(f"Could not load checkpoint: {e}")
            print("Starting training from scratch...")

    # Count parameters
    total_params, model_params = policy.get_parameter_count()
    print(f"Total parameters: {total_params:,}")
    print(f"Model parameters: {model_params:,}")

    opt = torch.optim.AdamW(policy.parameters(), lr=lr)

    # Training loop
    for epoch in range(start_epoch, epochs):
        policy.train()
        epoch_loss = 0.0
        n = 0

        for batch in dl:
            states = batch["states"].to(device)
            actions = batch["actions"].to(device)
            mask = batch.get("mask", None)
            if mask is not None:
                mask = mask.to(device)

            cond_state = build_start_state_condition(batch).to(device)

            # Normalize actions from [0, 512] to [-1, 1]
            actions_norm = 2.0 * (actions / 512.0) - 1.0

            loss = policy(cond_state, action_sequence=actions_norm, mask=mask)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

            epoch_loss += loss.item()
            n += 1

        avg_loss = epoch_loss / max(1, n)
        print(f"Epoch {epoch + 1}/{epochs} — Loss: {avg_loss:.6f}")

        # Save checkpoint every 50 epochs
        if (epoch + 1) % 50 == 0:
            checkpoint_save_path = save_path.replace('.pth', f'_epoch{epoch+1}.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': policy.state_dict(),
                'optimizer_state_dict': opt.state_dict(),
                'loss': avg_loss,
            }, checkpoint_save_path)
            print(f"  Checkpoint saved: {checkpoint_save_path}")

    # Save final model
    torch.save({
        'epoch': epochs,
        'model_state_dict': policy.state_dict(),
        'optimizer_state_dict': opt.state_dict(),
        'loss': avg_loss,
    }, save_path)
    print(f"\nTraining complete!")
    print(f"Final model saved to {save_path}")
    return policy


@torch.no_grad()
def predict_action_sequence(policy, state, action_seq_len=None, device=None):
    if device is None:
        device = next(policy.parameters()).device

    if isinstance(state, np.ndarray):
        state = torch.tensor(state, dtype=torch.float32)

    state = state.to(device).unsqueeze(0)
    samples = policy(state)
    samples = (samples + 1.0) * 512.0 / 2.0
    return samples.squeeze(0).cpu().numpy()


if __name__ == "__main__":
    # Import dataset here to avoid circular imports
    try:
        from push_t_lab.pusht_dataset import PushTZarrDataset
    except ImportError:
        print("Error: Could not import PushTZarrDataset")
        exit(1)

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    # Configuration
    DATASET_PATH = "pusht_cchi_v7_replay.zarr"
    PATCH_LENGTH = 16
    BATCH_SIZE = 32
    EPOCHS = 250
    LEARNING_RATE = 2e-4
    SAVE_PATH = "diffusion_policy.pth"
    CHECKPOINT_PATH = None
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    print("Loading dataset...")
    try:
        dataset = PushTZarrDataset(
            DATASET_PATH,
            patch_length=PATCH_LENGTH,
            stride=1,
            pad_short_episodes=True
        )
        print(f"Dataset loaded successfully!")
        print(f"  Number of patches: {len(dataset)}")
        print(f"  State dimension: {dataset.state_dim}")
        print(f"  Action dimension: {dataset.action_dim}")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        exit(1)

    policy = train_simple(
        dataset=dataset,
        patch_length=PATCH_LENGTH,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        lr=LEARNING_RATE,
        device=DEVICE,
        save_path=SAVE_PATH,
        checkpoint_path=CHECKPOINT_PATH
    )

    print(f"Model saved to: {SAVE_PATH}")
