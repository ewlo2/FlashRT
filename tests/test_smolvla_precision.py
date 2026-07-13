"""End-to-end precision test: FlashRT SmolVLA vs PyTorch reference.

Run: cd /home/edmund/FlashRT && python tests/test_smolvla_precision.py
Requires: FlashRT built, smolvla_base checkpoint, RLT project in PYTHONPATH
"""

import sys
import time
import numpy as np
import torch

# Add RLT project to path for PyTorch reference
sys.path.insert(0, "/home/edmund/smollvla_rltoken")

CHECKPOINT = "smolvla_base"
DEVICE = "cuda"
TOL_COS_ACTIONS = 0.995    # denoising loop: 10 accumulation steps, BF16
TOL_COS_HIDDEN = 0.998     # encoder only: simpler path
NUM_WARMUP = 5
NUM_BENCH = 50


def _cosine(a, b):
    """Cosine similarity between two numpy arrays."""
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_pytorch_reference():
    """Get reference output from PyTorch SmolVLA."""
    from rlt.smolvla_compat import load_smolvla_policy
    from rlt.rl_token import SmolVLAPrefixExtractor
    from rlt.envs import MockManipEnv

    policy = load_smolvla_policy(CHECKPOINT, device=DEVICE)
    extractor = SmolVLAPrefixExtractor(policy)

    env = MockManipEnv(action_dim=6, max_episode_steps=60, seed=42)
    obs = env.reset()
    batch = env.obs_to_batch([obs], DEVICE)

    with torch.no_grad():
        feats = extractor.extract(batch)
        z_ref = feats["z"].cpu().numpy()
        ref_chunk = extractor.sample_reference_chunk(feats, num_steps=10)
        actions_ref = ref_chunk[:, :, :6].cpu().numpy()

    # Get numpy images for FlashRT
    images = []
    for key in env.camera_keys:
        img_tensor = batch[key][0].cpu()  # (3, H, W) in [-1, 1]
        images.append(img_tensor.permute(1, 2, 0).numpy())

    return images, obs["state"].numpy(), z_ref, actions_ref, "reach the target"


def test_flashrt_inference(images, state_np, prompt):
    """Run FlashRT SmolVLA inference."""
    import flash_rt
    model = flash_rt.load_model(
        CHECKPOINT, config="smolvla", framework="torch", num_views=3
    )
    out = model.predict(images=images, prompt=prompt, state=state_np)
    return out["z"], out["actions"]


def test_latency(model, images, state_np, prompt):
    """Benchmark FlashRT inference latency."""
    for _ in range(NUM_WARMUP):
        model.predict(images=images, prompt=prompt, state=state_np)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(NUM_BENCH):
        model.predict(images=images, prompt=prompt, state=state_np)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    latency_ms = (elapsed / NUM_BENCH) * 1000
    hz = 1000 / latency_ms
    return latency_ms, hz


def main():
    print("=== SmolVLA FlashRT Precision Test ===")

    # 1. Get PyTorch reference
    print("\n[1/3] Running PyTorch reference...")
    images, state_np, z_ref, actions_ref, prompt = test_pytorch_reference()
    print(f"  z_ref shape: {z_ref.shape}")
    print(f"  actions_ref shape: {actions_ref.shape}")

    # 2. Run FlashRT inference
    print("\n[2/3] Running FlashRT inference...")
    import flash_rt
    model = flash_rt.load_model(
        CHECKPOINT, config="smolvla", framework="torch", num_views=3
    )
    z_frt, actions_frt = test_flashrt_inference(images, state_np, prompt)
    print(f"  z_frt shape: {z_frt.shape}")
    print(f"  actions_frt shape: {actions_frt.shape}")

    # 3. Compare
    print("\n[3/3] Comparing...")
    cos_z = _cosine(z_ref, z_frt)
    cos_actions = _cosine(actions_ref, actions_frt)
    print(f"  Hidden states cosine: {cos_z:.6f}  (threshold: {TOL_COS_HIDDEN})")
    print(f"  Action chunk cosine:  {cos_actions:.6f}  (threshold: {TOL_COS_ACTIONS})")

    assert cos_z >= TOL_COS_HIDDEN, \
        f"Hidden states cosine too low: {cos_z:.6f} < {TOL_COS_HIDDEN}"
    assert cos_actions >= TOL_COS_ACTIONS, \
        f"Action chunk cosine too low: {cos_actions:.6f} < {TOL_COS_ACTIONS}"

    # 4. Benchmark
    latency_ms, hz = test_latency(model, images, state_np, prompt)
    print(f"\n  Latency: {latency_ms:.1f} ms  ({hz:.0f} Hz)")

    print("\nAll precision checks PASSED.")


if __name__ == "__main__":
    main()
