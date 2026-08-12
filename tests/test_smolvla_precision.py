"""End-to-end precision test: FlashRT SmolVLA vs PyTorch reference.

Run: cd /home/edmund/FlashRT && python tests/test_smolvla_precision.py
Requires: FlashRT built, smolvla_base checkpoint, RLT project in PYTHONPATH
"""

import os
import pathlib
import sys
import time
import types
import numpy as np
import torch

# The reference loads the checkpoint + SmolVLM2 tokenizer from the local HF
# cache; it must never fall back to (or stall on) the network.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# Add RLT project to path for PyTorch reference
sys.path.insert(0, "/home/edmund/Desktop/lerobot/worktrees/lerobot-jack/smollvla_rltoken")
# lerobot package (src layout) — the RLT reference imports
# ``lerobot.policies.smolvla.modeling_smolvla``. The smollvla_rltoken
# worktree's CLAUDE.md pins this to the realtime-vla-v2 checkout.
sys.path.insert(0, "/home/edmund/Desktop/lerobot/worktrees/lerobot-jack/realtime-vla-v2/src")


def _install_lerobot_policy_shims():
    """Keep ``lerobot.policies.__init__`` from importing the modeling_* code.

    The realtime-vla-v2 checkout eagerly imports ``modeling_*`` for five
    policy packages (groot, multi_task_dit, pi0, pi0_fast, pi05) at package
    import. GROOT's ``GR00TN15Config`` then crashes under Python 3.12 with
    ``TypeError: non-default argument 'backbone_cfg' follows default
    argument`` (CPython < 3.13 rejects ``field(init=False)`` following a
    defaulted base-class field; the user's RLT env is Python 3.13).
    The reference path only needs the ``smolvla`` package, so substitute a
    config-only parent (real directory, real ``configuration_*`` module)
    that never executes the heavy subpackage ``__init__`` files.
    """
    lerobot_src = "/home/edmund/Desktop/lerobot/worktrees/lerobot-jack/realtime-vla-v2/src"
    for sub in ("groot", "multi_task_dit", "pi0", "pi0_fast", "pi05"):
        pkg = f"lerobot.policies.{sub}"
        fake = types.ModuleType(pkg)
        fake.__path__ = [f"{lerobot_src}/lerobot/policies/{sub}"]
        fake.__package__ = pkg
        sys.modules[pkg] = fake


_install_lerobot_policy_shims()

CHECKPOINT = os.environ.get(
    "SMOLVLA_CHECKPOINT",
    os.path.expanduser(
        "~/.cache/huggingface/hub/models--lerobot--smolvla_base/snapshots/"
        "c83c3163b8ca9b7e67c509fffd9121e66cb96205"),
)
# LeRobot normalization domain — must match the domain the frontend picks
# (default: first in sorted order = "so100" for smolvla_base).
DOMAIN = os.environ.get("SMOLVLA_DOMAIN", "so100")
DEVICE = "cuda"
# Both sides draw the initial noise from the global CUDA RNG as
# (1, chunk, max_action_dim) row-major; the same seed ⇒ the same noise.
NOISE_SEED = 0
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
    # MockManipEnv ships camera1/2/3 keys, but the checkpoint's own
    # config.json declares observation.images.{front,left,right} — derive
    # the names from the policy config so any checkpoint works.
    env.camera_keys = tuple(policy.config.image_features)
    obs = env.reset()
    batch = env.obs_to_batch([obs], DEVICE)

    with torch.no_grad():
        feats = extractor.extract(batch)
        z_ref = feats["z"].cpu().numpy()
        # FlashRT compacts the prefix to valid rows only (lang tokens are
        # not padded); the reference keeps 48 lang slots (4 real + 44 pad
        # embeddings, inert under the mask). Compare row-aligned: the
        # n_content content rows, then the state row.
        n_content = int(feats["prefix_pad_masks"].sum()) - 1
        state_idx = feats["z"].shape[1] - 1
        # Seed right before the noise draw so the reference's
        # torch.normal((1, 50, 32)) matches FlashRT's staged noise.
        torch.manual_seed(NOISE_SEED)
        torch.cuda.manual_seed(NOISE_SEED)
        ref_chunk = extractor.sample_reference_chunk(feats, num_steps=10)
        actions_ref = ref_chunk[:, :, :6].cpu().numpy()

    # The reference returns NORMALIZED actions (raw x_t); the FlashRT
    # frontend denormalizes with the checkpoint's MEAN_STD stats. Bring
    # the reference into the same data space before comparing.
    from flash_rt.core.utils.actions import unnormalize_actions_mean_std
    from flash_rt.core.utils.norm_stats import load_smolvla_norm_stats
    stats = load_smolvla_norm_stats(pathlib.Path(CHECKPOINT), domain=DOMAIN)
    actions_ref = unnormalize_actions_mean_std(
        actions_ref, stats["actions"]["mean"], stats["actions"]["std"])

    # Get numpy images for FlashRT
    images = []
    for key in env.camera_keys:
        img_tensor = batch[key][0].cpu()  # (3, H, W) in [-1, 1]
        images.append(img_tensor.permute(1, 2, 0).numpy())

    return (images, obs["state"].numpy(), z_ref, actions_ref,
            "reach the target", n_content, state_idx)


def test_flashrt_inference(images, state_np, prompt):
    """Run FlashRT SmolVLA inference."""
    import flash_rt
    model = flash_rt.load_model(
        CHECKPOINT, config="smolvla", framework="torch", num_views=3
    )
    # Seed right before predict: the frontend draws its noise from the
    # global CUDA RNG inside predict() (same shape as the reference's
    # sample_noise), so the same seed ⇒ the same noise.
    torch.manual_seed(NOISE_SEED)
    torch.cuda.manual_seed(NOISE_SEED)
    actions_frt = model.predict(images=images, prompt=prompt, state=state_np)
    # VLAModel.predict returns the actions array directly; z comes from the
    # pipeline's staged buffer (same tensor predict() wrote).
    z_frt = model._pipe._z_out.detach().cpu().numpy()
    return z_frt, actions_frt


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
    (images, state_np, z_ref, actions_ref, prompt,
     n_content, state_idx) = test_pytorch_reference()
    print(f"  z_ref shape: {z_ref.shape}")
    print(f"  actions_ref shape: {actions_ref.shape}")
    print(f"  row alignment: {n_content} content rows + state row "
          f"(ref[{state_idx}] <-> frt[{n_content}])")

    # 2. Run FlashRT inference
    print("\n[2/3] Running FlashRT inference...")
    import flash_rt
    model = flash_rt.load_model(
        CHECKPOINT, config="smolvla", framework="torch", num_views=3
    )
    z_frt, actions_frt = test_flashrt_inference(images, state_np, prompt)
    print(f"  z_frt shape: {z_frt.shape}")
    print(f"  actions_frt shape: {actions_frt.shape}")

    # 3. Compare — z row-aligned: content rows 0..n_content-1, then the
    # state row (ref at state_idx, frt compacted at n_content). The 44
    # ref pad rows hold real pad-token embeddings with no FlashRT
    # counterpart, so a raw ravel comparison would be dominated by them.
    z_ref_aligned = np.concatenate(
        [z_ref[0, :n_content], z_ref[0, state_idx:state_idx + 1]], axis=0)
    # The frontend places the state row at the same fixed index as the
    # reference (S_PREFIX - 1 = 240), compacting content into rows 0..195.
    z_frt_aligned = np.concatenate(
        [z_frt[0, :n_content], z_frt[0, state_idx:state_idx + 1]], axis=0)
    print("\n[3/3] Comparing...")
    cos_z = _cosine(z_ref_aligned, z_frt_aligned)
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
