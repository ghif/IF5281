#!/usr/bin/env python3
"""Train a small MNIST classifier with JAX, Flax NNX, Optax, and Orbax.

The script intentionally keeps the data pipeline and training loop visible for
learning. It uses the IDX files in ../data and saves resumable checkpoints in
../models/mnist-nnx.
"""

from __future__ import annotations

import argparse
import gzip
import struct
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from flax import nnx


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_CHECKPOINT_DIR = ROOT / "models" / "mnist-nnx"


class MLP(nnx.Module):
    def __init__(self, rngs: nnx.Rngs, hidden_size: int = 256):
        self.linear1 = nnx.Linear(28 * 28, hidden_size, rngs=rngs)
        self.linear2 = nnx.Linear(hidden_size, 10, rngs=rngs)

    def __call__(self, images: jax.Array) -> jax.Array:
        x = images.reshape(images.shape[0], -1)
        x = nnx.relu(self.linear1(x))
        return self.linear2(x)


def read_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        magic, count, rows, columns = struct.unpack(">IIII", stream.read(16))
        if magic != 2051:
            raise ValueError(f"{path} is not an IDX image file")
        data = np.frombuffer(stream.read(), dtype=np.uint8)
    return data.reshape(count, rows, columns, 1).astype(np.float32) / 255.0


def read_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        magic, count = struct.unpack(">II", stream.read(8))
        if magic != 2049:
            raise ValueError(f"{path} is not an IDX label file")
        return np.frombuffer(stream.read(), dtype=np.uint8)[:count].astype(np.int32)


def batches(images: np.ndarray, labels: np.ndarray, size: int, *, shuffle: bool, seed: int):
    indices = np.arange(len(images))
    if shuffle:
        np.random.default_rng(seed).shuffle(indices)
    for start in range(0, len(indices), size):
        batch = indices[start : start + size]
        yield jnp.asarray(images[batch]), jnp.asarray(labels[batch])


def loss_and_logits(model: MLP, images: jax.Array, labels: jax.Array):
    logits = model(images)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()
    return loss, logits


@nnx.jit
def train_step(model, optimizer, metrics, images, labels):
    (loss, logits), grads = nnx.value_and_grad(loss_and_logits, has_aux=True)(
        model, images, labels
    )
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
    for x, y in batches(images, labels, batch_size, shuffle=False, seed=0):
        eval_step(model, metrics, x, y)
    return metrics.compute()


def make_checkpoint_manager(path: Path) -> ocp.CheckpointManager:
    return ocp.CheckpointManager(
        path,
        options=ocp.CheckpointManagerOptions(max_to_keep=3, create=True),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument("--resume", action="store_true", help="resume from the latest checkpoint")
    args = parser.parse_args()
    if args.log_file is None:
        args.log_file = args.checkpoint_dir / "trainlog.txt"

    train_images = read_images(args.data_dir / "train-images-idx3-ubyte.gz")
    train_labels = read_labels(args.data_dir / "train-labels-idx1-ubyte.gz")
    test_images = read_images(args.data_dir / "t10k-images-idx3-ubyte.gz")
    test_labels = read_labels(args.data_dir / "t10k-labels-idx1-ubyte.gz")
    args.log_file.parent.mkdir(parents=True, exist_ok=True)

    with args.log_file.open("a", encoding="utf-8") as log_file:
        def log(message: str) -> None:
            print(message)
            log_file.write(message + "\n")
            log_file.flush()

        log(f"train={len(train_images):,}, test={len(test_images):,}, device={jax.devices()[0]}")
        log(f"log_file={args.log_file}")

        model = MLP(rngs=nnx.Rngs(args.seed))
        optimizer = nnx.Optimizer(model, optax.adam(args.learning_rate), wrt=nnx.Param)
        manager = make_checkpoint_manager(args.checkpoint_dir)
        start_epoch = 0

        if args.resume and manager.latest_step() is not None:
            step = manager.latest_step()
            state = nnx.state(model)
            restored = manager.restore(step, args=ocp.args.StandardRestore(state))
            nnx.update(model, restored)
            start_epoch = int(step) + 1
            log(f"resumed from epoch {step + 1}")

        for epoch in range(start_epoch, args.epochs):
            epoch_start = time.perf_counter()
            metrics = nnx.MultiMetric(loss=nnx.metrics.Average(), accuracy=nnx.metrics.Accuracy())
            batch_count = 0
            for x, y in batches(train_images, train_labels, args.batch_size, shuffle=True, seed=args.seed + epoch):
                train_step(model, optimizer, metrics, x, y)
                batch_count += 1
            train_result = metrics.compute()
            # Converting the metrics to Python numbers synchronizes JAX work.
            train_loss = float(train_result["loss"])
            train_accuracy = float(train_result["accuracy"])
            train_seconds = time.perf_counter() - epoch_start
            test_start = time.perf_counter()
            test_result = evaluate(model, test_images, test_labels, args.batch_size)
            test_seconds = time.perf_counter() - test_start
            epoch_seconds = time.perf_counter() - epoch_start
            train_samples_per_second = len(train_images) / train_seconds
            train_batches_per_second = batch_count / train_seconds
            average_batch_ms = train_seconds / batch_count * 1000
            log(
                f"epoch {epoch + 1}/{args.epochs} "
                f"train_loss={train_loss:.4f} "
                f"train_acc={train_accuracy:.4f} "
                f"test_loss={float(test_result['loss']):.4f} "
                f"test_acc={float(test_result['accuracy']):.4f} "
                f"train_time={train_seconds:.2f}s "
                f"test_time={test_seconds:.2f}s "
                f"epoch_time={epoch_seconds:.2f}s "
                f"samples_per_sec={train_samples_per_second:.1f} "
                f"batches_per_sec={train_batches_per_second:.2f} "
                f"avg_batch_time={average_batch_ms:.1f}ms"
            )

            manager.save(
                epoch,
                args=ocp.args.StandardSave(nnx.state(model)),
            )
            manager.wait_until_finished()
            log(f"checkpoint saved: {args.checkpoint_dir} (epoch {epoch + 1})")

        manager.close()
        log(f"training complete; latest checkpoint: {args.checkpoint_dir}")


if __name__ == "__main__":
    main()
