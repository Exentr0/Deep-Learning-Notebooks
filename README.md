# Deep Learning Projects Portfolio
## 1. PushT Solution — Diffusion Policy Behavior Cloning
- Solution to PushT problem using Diffusion Policy Behavior Cloning
- State representation: T-pose position + orientation (rotation encoded as continuous representation using sin/cos) and end-effector position.
- Actions: end-effector positions.
- Denoising sequences: the model denoises full sequences of actions (action-sequences) rather than single actions.
- Architecture: Diffusion with Transformer — each action is represented as a token. Within each Transformer block, diffusion is conditioned via AdaptiveLayerNorm: the timestep sinusoidal embeding and state are projected via small MLPs, then added and the result is used to modulate AdaptiveLayerNorm.
- Performance: **92% success rate** over 100 evaluation episodes.

![Untitled design (1)](https://github.com/user-attachments/assets/aa863d57-373b-4522-8218-94084745f5ac)

## 2. 2D & 3D Pose Estimation from RGB With ICP Refinement
- Developed a deep learning–based 2D/3D pose estimation pipeline.
- Implemented models predicting 2D positions and rotations in 2D/3D.
- Used continuous rotation representations (cos/sin for 2D, rotation matrices + SVDO orthogonalization for 3D).
- Integrated ICP refinement for improved 3D pose alignment.
- Included dataset preprocessing, normalization, augmentation, and evaluation with visualized results.
<img width="1452" height="1210" alt="image" src="https://github.com/user-attachments/assets/53cb510c-fcb1-4d25-a46f-fcb39db38b4b" />


---

## 3. VAE Image Generation With Perceptual Loss
- Built a VAE for high-quality image generation with a 3-dimensional latent space.
- Added perceptual loss using VGG16 features for improved reconstruction fidelity.
- Implemented full training, augmentation, reconstruction, and visualization pipeline.
- Generated 10,000+ synthetic images through latent sampling.
- Evaluated model performance using IDF / Inception Score.
<img width="1470" height="594" alt="image" src="https://github.com/user-attachments/assets/1ff336b1-ffcb-4fe5-90ac-2b9d7b0a41e9" />
<img width="1470" height="594" alt="image" src="https://github.com/user-attachments/assets/fed1eeca-a37b-4916-9b86-44513a7b07f3" />


---

## 4. PS4 Controller Segmentation — UNet & YOLOv8
- Developed an object segmentation pipeline using a custom Roboflow-labeled dataset.
- Trained a UNet model for pixel-level semantic segmentation.
- Trained YOLOv8 for instance segmentation and mask extraction.
<img width="1479" height="511" alt="image" src="https://github.com/user-attachments/assets/0f362032-3521-40e7-9f12-15308542b406" />
<img width="1479" height="511" alt="image" src="https://github.com/user-attachments/assets/c2297496-943e-487c-ac81-a559bcb122ca" />
