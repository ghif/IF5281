#!/usr/bin/env python3
"""Train a small CIFAR-10 convolutional classifier with JAX and Flax NNX."""

from __future__ import annotations

import argparse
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


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEFAULT_CHECKPOINT_DIR = ROOT / "models" / "cifar10-cnn"
DEFAULT_CIFAR_DRIVE_ID = "1qF7DiPo-iaGbAG-LG4oZ_t39kNgf48wG"
CIFAR_ARCHIVE = DATA_DIR / "cifar-10-python.tar.gz"
CIFAR_DIR = DATA_DIR / "cifar-10-batches-py"


class LeNet(nnx.Module):
    """Classic LeNet-style network adapted for 32x32 RGB CIFAR-10 images."""

    def __init__(self, rngs: nnx.Rngs):
        self.conv1 = nnx.Conv(3, 6, kernel_size=(5, 5), padding="VALID", rngs=rngs)
        self.conv2 = nnx.Conv(6, 16, kernel_size=(5, 5), padding="VALID", rngs=rngs)
        self.linear1 = nnx.Linear(16 * 5 * 5, 120, rngs=rngs)
        self.linear2 = nnx.Linear(120, 84, rngs=rngs)
        self.linear3 = nnx.Linear(84, 10, rngs=rngs)

    def __call__(self, images: jax.Array) -> jax.Array:
        # 32 -> 28 -> 14 -> 10 -> 5 spatial dimensions.
        x = nnx.relu(self.conv1(images))
        x = max_pool(x)
        x = nnx.relu(self.conv2(x))
        x = max_pool(x)
        x = x.reshape(x.shape[0], -1)
        x = nnx.relu(self.linear1(x))
        x = nnx.relu(self.linear2(x))
        return self.linear3(x)


def max_pool(x: jax.Array) -> jax.Array:
    """2x2 valid max pooling for NHWC tensors."""
    return jax.lax.reduce_window(
        x,
        -jnp.inf,
        jax.lax.max,
        window_dimensions=(1, 2, 2, 1),
        window_strides=(1, 2, 2, 1),
        padding="VALID",
    )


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


def read_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as stream:
        batch = pickle.load(stream, encoding="bytes")
    images = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.asarray(batch[b"labels"], dtype=np.int32)
    return images.astype(np.float32) / 255.0, labels


def load_cifar10(drive_id: str = DEFAULT_CIFAR_DRIVE_ID) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    download_dataset(drive_id)
    train_parts = [read_batch(CIFAR_DIR / f"data_batch_{i}") for i in range(1, 6)]
    train_images = np.concatenate([part[0] for part in train_parts])
    train_labels = np.concatenate([part[1] for part in train_parts])
    test_images, test_labels = read_batch(CIFAR_DIR / "test_batch")
    return train_images, train_labels, test_images, test_labels


def batches(images, labels, batch_size: int, *, shuffle: bool, seed: int):
    indices = np.arange(len(images))
    if shuffle:
        np.random.default_rng(seed).shuffle(indices)
    for start in range(0, len(indices), batch_size):
        selected = indices[start : start + batch_size]
        yield jnp.asarray(images[selected]), jnp.asarray(labels[selected])


def loss_and_logits(model, images, labels):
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
    for images_batch, labels_batch in batches(images, labels, batch_size, shuffle=False, seed=0):
        eval_step(model, metrics, images_batch, labels_batch)
    return metrics.compute()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--drive-id", default=DEFAULT_CIFAR_DRIVE_ID, help="Google Drive file ID for the CIFAR-10 archive")
    parser.add_argument("--log-file", type=Path, default=None)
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
        model = LeNet(rngs=nnx.Rngs(args.seed))
        optimizer = nnx.Optimizer(model, optax.adam(args.learning_rate), wrt=nnx.Param)
        manager = ocp.CheckpointManager(
            args.checkpoint_dir,
            options=ocp.CheckpointManagerOptions(max_to_keep=3, create=True),
        )

        for epoch in range(args.epochs):
            epoch_start = time.perf_counter()
            metrics = nnx.MultiMetric(loss=nnx.metrics.Average(), accuracy=nnx.metrics.Accuracy())
            batch_count = 0
            for images, labels in batches(
                train_images, train_labels, args.batch_size, shuffle=True, seed=args.seed + epoch
            ):
                train_step(model, optimizer, metrics, images, labels)
                batch_count += 1
            train_result = metrics.compute()
            train_loss = float(train_result["loss"])
            train_accuracy = float(train_result["accuracy"])
            train_seconds = time.perf_counter() - epoch_start

            test_start = time.perf_counter()
            test_result = evaluate(model, test_images, test_labels, args.batch_size)
            test_seconds = time.perf_counter() - test_start
            epoch_seconds = time.perf_counter() - epoch_start
            log(
                f"epoch {epoch + 1}/{args.epochs} "
                f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
                f"test_loss={float(test_result['loss']):.4f} "
                f"test_acc={float(test_result['accuracy']):.4f} "
                f"train_time={train_seconds:.2f}s test_time={test_seconds:.2f}s "
                f"epoch_time={epoch_seconds:.2f}s "
                f"samples_per_sec={len(train_images) / train_seconds:.1f} "
                f"batches_per_sec={batch_count / train_seconds:.2f} "
                f"avg_batch_time={train_seconds / batch_count * 1000:.1f}ms"
            )
            manager.save(epoch, args=ocp.args.StandardSave(nnx.state(model)))
            manager.wait_until_finished()
            log(f"checkpoint saved: {args.checkpoint_dir} (epoch {epoch + 1})")

        manager.close()
        log(f"training complete; latest checkpoint: {args.checkpoint_dir}")


if __name__ == "__main__":
    main()
