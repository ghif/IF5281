#!/usr/bin/env python3
"""Train a small Vision Transformer on CIFAR-10 with JAX and Flax NNX."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp
from flax import nnx

from train_cifar10_cnn import batches, load_cifar10


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT_DIR = ROOT / "models" / "cifar10-vit"


class TransformerBlock(nnx.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int, rngs: nnx.Rngs):
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.norm1 = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.qkv = nnx.Linear(embed_dim, 3 * embed_dim, rngs=rngs)
        self.projection = nnx.Linear(embed_dim, embed_dim, rngs=rngs)
        self.norm2 = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.mlp1 = nnx.Linear(embed_dim, mlp_dim, rngs=rngs)
        self.mlp2 = nnx.Linear(mlp_dim, embed_dim, rngs=rngs)

    def __call__(self, tokens: jax.Array) -> jax.Array:
        residual = tokens
        x = self.norm1(tokens)
        batch_size, token_count, _ = x.shape
        qkv = self.qkv(x).reshape(batch_size, token_count, 3, self.num_heads, self.head_dim)
        qkv = qkv.transpose(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]
        attention = jax.nn.softmax(
            jnp.einsum("bhqd,bhkd->bhqk", query, key) / math.sqrt(self.head_dim), axis=-1
        )
        attended = jnp.einsum("bhqk,bhkd->bhqd", attention, value)
        attended = attended.transpose(0, 2, 1, 3).reshape(batch_size, token_count, -1)
        tokens = residual + self.projection(attended)

        residual = tokens
        x = self.norm2(tokens)
        x = nnx.gelu(self.mlp1(x))
        return residual + self.mlp2(x)


class VisionTransformer(nnx.Module):
    def __init__(
        self,
        rngs: nnx.Rngs,
        image_size: int = 32,
        patch_size: int = 4,
        embed_dim: int = 128,
        num_heads: int = 4,
        mlp_dim: int = 256,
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
        self.block1 = TransformerBlock(embed_dim, num_heads, mlp_dim, rngs)
        self.block2 = TransformerBlock(embed_dim, num_heads, mlp_dim, rngs)
        self.norm = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.classifier = nnx.Linear(embed_dim, num_classes, rngs=rngs)

    def __call__(self, images: jax.Array) -> jax.Array:
        patches = self.patch_embedding(images)
        tokens = patches.reshape(patches.shape[0], -1, patches.shape[-1])
        class_token = jnp.broadcast_to(self.class_token[...], (images.shape[0], 1, tokens.shape[-1]))
        tokens = jnp.concatenate([class_token, tokens], axis=1) + self.position_embedding[...]
        tokens = self.block1(tokens)
        tokens = self.block2(tokens)
        return self.classifier(self.norm(tokens[:, 0]))


def loss_and_logits(model, images, labels):
    logits = model(images)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()
    return loss, logits


@nnx.jit
def train_step(model, optimizer, metrics, images, labels):
    (loss, logits), grads = nnx.value_and_grad(loss_and_logits, has_aux=True)(model, images, labels)
    optimizer.update(model, grads)
    metrics.loss.update(values=loss)
    metrics.accuracy.update(logits=logits, labels=labels)


@nnx.jit
def eval_step(model, metrics, images, labels):
    loss, logits = loss_and_logits(model, images, labels)
    metrics.loss.update(values=loss)
    metrics.accuracy.update(logits=logits, labels=labels)


def evaluate(model, images, labels, batch_size):
    metrics = nnx.MultiMetric(loss=nnx.metrics.Average(), accuracy=nnx.metrics.Accuracy())
    for images_batch, labels_batch in batches(images, labels, batch_size, shuffle=False, seed=0):
        eval_step(model, metrics, images_batch, labels_batch)
    return metrics.compute()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.log_file is None:
        args.log_file = args.checkpoint_dir / "trainlog.txt"

    train_images, train_labels, test_images, test_labels = load_cifar10()
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    with args.log_file.open("a", encoding="utf-8") as log_file:
        def log(message: str) -> None:
            print(message)
            log_file.write(message + "\n")
            log_file.flush()

        log(f"train={len(train_images):,}, test={len(test_images):,}, device={jax.devices()[0]}")
        model = VisionTransformer(rngs=nnx.Rngs(args.seed))
        optimizer = nnx.Optimizer(model, optax.adam(args.learning_rate), wrt=nnx.Param)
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

        for epoch in range(start_epoch, args.epochs):
            started = time.perf_counter()
            metrics = nnx.MultiMetric(loss=nnx.metrics.Average(), accuracy=nnx.metrics.Accuracy())
            batch_count = 0
            for images, labels in batches(
                train_images, train_labels, args.batch_size, shuffle=True, seed=args.seed + epoch
            ):
                train_step(model, optimizer, metrics, images, labels)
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
