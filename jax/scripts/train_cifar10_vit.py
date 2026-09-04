#!/usr/bin/env python3
"""Train a small Vision Transformer on CIFAR-10 with JAX and Flax NNX."""

from __future__ import annotations

import argparse
import math
import pickle
import subprocess
import tarfile
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from flax import nnx

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA_DIR = ROOT / "data"
DEFAULT_CHECKPOINT_DIR = ROOT / "models" / "cifar10-vit"
DEFAULT_CIFAR_DRIVE_ID = "1qF7DiPo-iaGbAG-LG4oZ_t39kNgf48wG"
CIFAR_ARCHIVE = DATA_DIR / "cifar-10-python.tar.gz"
CIFAR_DIR = DATA_DIR / "cifar-10-batches-py"


def download_dataset(drive_id: str) -> None:
    if CIFAR_DIR.is_dir():
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not CIFAR_ARCHIVE.exists():
        print(f"Downloading CIFAR-10 from Google Drive file {drive_id}...")
        subprocess.run(
            ["gdown", f"https://drive.google.com/uc?id={drive_id}", "-O", str(CIFAR_ARCHIVE)],
            check=True,
        )
    print("Extracting CIFAR-10...")
    with tarfile.open(CIFAR_ARCHIVE, "r:gz") as archive:
        archive.extractall(DATA_DIR, filter="data")


def read_batch(path: Path):
    with path.open("rb") as stream:
        batch = pickle.load(stream, encoding="bytes")
    images = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.asarray(batch[b"labels"], dtype=np.int32)
    return images.astype(np.float32) / 255.0, labels


def load_cifar10(drive_id: str = DEFAULT_CIFAR_DRIVE_ID):
    download_dataset(drive_id)
    train_parts = [read_batch(CIFAR_DIR / f"data_batch_{i}") for i in range(1, 6)]
    train_images = np.concatenate([part[0] for part in train_parts])
    train_labels = np.concatenate([part[1] for part in train_parts])
    test_images, test_labels = read_batch(CIFAR_DIR / "test_batch")
    return train_images, train_labels, test_images, test_labels


def batches(images, labels, batch_size: int, *, shuffle: bool, seed: int, augment: bool = False):
    indices = np.arange(len(images))
    rng = np.random.default_rng(seed)
    if shuffle:
        rng.shuffle(indices)
    for start in range(0, len(indices), batch_size):
        selected = indices[start : start + batch_size]
        batch_images = images[selected]
        if augment:
            batch_images = augment_batch(batch_images, rng)
        yield jnp.asarray(batch_images), jnp.asarray(labels[selected])


def augment_batch(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply random crop with 4-pixel reflection padding and random horizontal flip."""
    batch_size, h, w, c = images.shape
    padded = np.pad(images, ((0, 0), (4, 4), (4, 4), (0, 0)), mode="reflect")
    crop_ys = rng.integers(0, 9, size=batch_size)
    crop_xs = rng.integers(0, 9, size=batch_size)
    flips = rng.random(size=batch_size) > 0.5

    augmented = np.empty_like(images)
    for i in range(batch_size):
        cy, cx = crop_ys[i], crop_xs[i]
        cropped = padded[i, cy : cy + h, cx : cx + w, :]
        if flips[i]:
            cropped = cropped[:, ::-1, :]
        augmented[i] = cropped
    return augmented


class TransformerBlock(nnx.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_dim: int,
        rngs: nnx.Rngs,
        dropout_rate: float = 0.1,
    ):
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.norm1 = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.qkv = nnx.Linear(embed_dim, 3 * embed_dim, rngs=rngs)
        self.attn_dropout = nnx.Dropout(dropout_rate, rngs=rngs)
        self.projection = nnx.Linear(embed_dim, embed_dim, rngs=rngs)
        self.proj_dropout = nnx.Dropout(dropout_rate, rngs=rngs)
        self.norm2 = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.mlp1 = nnx.Linear(embed_dim, mlp_dim, rngs=rngs)
        self.mlp2 = nnx.Linear(mlp_dim, embed_dim, rngs=rngs)
        self.mlp_dropout = nnx.Dropout(dropout_rate, rngs=rngs)

    def __call__(self, tokens: jax.Array, *, deterministic: bool = True) -> jax.Array:
        residual = tokens
        x = self.norm1(tokens)
        batch_size, token_count, _ = x.shape
        qkv = self.qkv(x).reshape(batch_size, token_count, 3, self.num_heads, self.head_dim)
        qkv = qkv.transpose(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]
        attention = jax.nn.softmax(
            jnp.einsum("bhqd,bhkd->bhqk", query, key) / math.sqrt(self.head_dim), axis=-1
        )
        attention = self.attn_dropout(attention, deterministic=deterministic)
        attended = jnp.einsum("bhqk,bhkd->bhqd", attention, value)
        attended = attended.transpose(0, 2, 1, 3).reshape(batch_size, token_count, -1)
        tokens = residual + self.proj_dropout(self.projection(attended), deterministic=deterministic)

        residual = tokens
        x = self.norm2(tokens)
        x = nnx.gelu(self.mlp1(x))
        x = self.mlp_dropout(x, deterministic=deterministic)
        x = self.mlp2(x)
        x = self.mlp_dropout(x, deterministic=deterministic)
        return residual + x


class VisionTransformer(nnx.Module):
    def __init__(
        self,
        rngs: nnx.Rngs,
        image_size: int = 32,
        patch_size: int = 4,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        mlp_dim: int = 256,
        dropout_rate: float = 0.1,
        num_classes: int = 10,
    ):
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        patches_per_side = image_size // patch_size
        num_patches = patches_per_side * patches_per_side
        self.patch_embedding = nnx.Conv(
            3,
            embed_dim,
            kernel_size=(patch_size, patch_size),
            strides=(patch_size, patch_size),
            padding="VALID",
            rngs=rngs,
        )
        self.class_token = nnx.Param(jnp.zeros((1, 1, embed_dim)))
        self.position_embedding = nnx.Param(
            jax.random.normal(rngs.params(), (1, num_patches + 1, embed_dim)) * 0.02
        )
        self.pos_dropout = nnx.Dropout(dropout_rate, rngs=rngs)
        self.blocks = nnx.List([
            TransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim,
                rngs=rngs,
                dropout_rate=dropout_rate,
            )
            for _ in range(num_layers)
        ])
        self.norm = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.classifier = nnx.Linear(embed_dim, num_classes, rngs=rngs)

    def __call__(self, images: jax.Array, *, deterministic: bool = True) -> jax.Array:
        patches = self.patch_embedding(images)
        tokens = patches.reshape(patches.shape[0], -1, patches.shape[-1])
        class_token = jnp.broadcast_to(self.class_token[...], (images.shape[0], 1, tokens.shape[-1]))
        tokens = jnp.concatenate([class_token, tokens], axis=1) + self.position_embedding[...]
        tokens = self.pos_dropout(tokens, deterministic=deterministic)
        for block in self.blocks:
            tokens = block(tokens, deterministic=deterministic)
        return self.classifier(self.norm(tokens[:, 0]))


def loss_and_logits(model, images, labels, deterministic: bool = True, label_smoothing: float = 0.1):
    logits = model(images, deterministic=deterministic)
    one_hot = jax.nn.one_hot(labels, num_classes=10)
    smoothed_targets = optax.smooth_labels(one_hot, alpha=label_smoothing)
    loss = optax.softmax_cross_entropy(logits, smoothed_targets).mean()
    return loss, logits


@nnx.jit
def train_step(model, optimizer, metrics, images, labels, label_smoothing: float = 0.1):
    grad_fn = nnx.value_and_grad(loss_and_logits, has_aux=True)
    (loss, logits), grads = grad_fn(model, images, labels, False, label_smoothing)
    optimizer.update(model, grads)
    metrics.loss.update(values=loss)
    metrics.accuracy.update(logits=logits, labels=labels)


@nnx.jit
def eval_step(model, metrics, images, labels):
    loss, logits = loss_and_logits(model, images, labels, True, 0.0)
    metrics.loss.update(values=loss)
    metrics.accuracy.update(logits=logits, labels=labels)


def evaluate(model, images, labels, batch_size):
    metrics = nnx.MultiMetric(loss=nnx.metrics.Average(), accuracy=nnx.metrics.Accuracy())
    for images_batch, labels_batch in batches(
        images, labels, batch_size, shuffle=False, seed=0, augment=False
    ):
        eval_step(model, metrics, images_batch, labels_batch)
    return metrics.compute()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--mlp-dim", type=int, default=256)
    parser.add_argument("--no-augment", action="store_true", help="Disable training data augmentation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--drive-id", default=DEFAULT_CIFAR_DRIVE_ID, help="Google Drive file ID for the CIFAR-10 archive")
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    # `colab exec --file` runs inside a Jupyter kernel and adds its own
    # launcher arguments; ignore those while preserving normal CLI options.
    args, _ = parser.parse_known_args()
    if args.log_file is None:
        args.log_file = args.checkpoint_dir / "trainlog.txt"

    train_images, train_labels, test_images, test_labels = load_cifar10(args.drive_id)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    with args.log_file.open("a", encoding="utf-8") as log_file:
        def log(message: str) -> None:
            print(message)
            log_file.write(message + "\n")
            log_file.flush()

        log(f"train={len(train_images):,}, test={len(test_images):,}, device={jax.devices()[0]}")
        model = VisionTransformer(
            rngs=nnx.Rngs(args.seed),
            embed_dim=args.embed_dim,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            mlp_dim=args.mlp_dim,
            dropout_rate=args.dropout,
        )

        steps_per_epoch = math.ceil(len(train_images) / args.batch_size)
        total_steps = args.epochs * steps_per_epoch
        warmup_steps = args.warmup_epochs * steps_per_epoch
        lr_schedule = optax.warmup_cosine_decay_schedule(
            init_value=1e-6,
            peak_value=args.learning_rate,
            warmup_steps=warmup_steps,
            decay_steps=total_steps,
            end_value=1e-6,
        )
        tx = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adamw(learning_rate=lr_schedule, weight_decay=args.weight_decay),
        )
        optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

        manager = ocp.CheckpointManager(
            args.checkpoint_dir,
            options=ocp.CheckpointManagerOptions(max_to_keep=3, create=True),
        )
        start_epoch = 0
        if args.resume and manager.latest_step() is not None:
            step = manager.latest_step()
            restored = manager.restore(step, args=ocp.args.StandardRestore(nnx.state(model)))
            nnx.update(model, restored)
            start_epoch = int(step) + 1
            log(f"resumed from epoch {start_epoch}")

        augment = not args.no_augment
        for epoch in range(start_epoch, args.epochs):
            started = time.perf_counter()
            metrics = nnx.MultiMetric(loss=nnx.metrics.Average(), accuracy=nnx.metrics.Accuracy())
            batch_count = 0
            for images, labels in batches(
                train_images,
                train_labels,
                args.batch_size,
                shuffle=True,
                seed=args.seed + epoch,
                augment=augment,
            ):
                train_step(model, optimizer, metrics, images, labels, label_smoothing=args.label_smoothing)
                batch_count += 1
            train_result = metrics.compute()
            train_seconds = time.perf_counter() - started
            test_result = evaluate(model, test_images, test_labels, args.batch_size)
            log(
                f"epoch {epoch + 1}/{args.epochs} "
                f"train_loss={float(train_result['loss']):.4f} "
                f"train_acc={float(train_result['accuracy']):.4f} "
                f"test_loss={float(test_result['loss']):.4f} "
                f"test_acc={float(test_result['accuracy']):.4f} "
                f"train_time={train_seconds:.2f}s "
                f"samples_per_sec={len(train_images) / train_seconds:.1f} "
                f"avg_batch_time={train_seconds / batch_count * 1000:.1f}ms"
            )
            manager.save(epoch, args=ocp.args.StandardSave(nnx.state(model)))
            manager.wait_until_finished()
            log(f"checkpoint saved: {args.checkpoint_dir} (epoch {epoch + 1})")

        manager.close()
        log(f"training complete; latest checkpoint: {args.checkpoint_dir}")


if __name__ == "__main__":
    main()
