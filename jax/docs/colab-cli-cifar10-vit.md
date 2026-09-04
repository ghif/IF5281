# Run CIFAR-10 ViT Training with Colab CLI

This guide explains how to open a notebook in Google Colab and run the CIFAR-10 Vision Transformer training script.

> `colab-cli` is a third-party command-line tool for syncing local Jupyter notebooks with Google Drive and Colab. It does not directly execute a Python script on a hosted Colab runtime.

## Prerequisites

- A Google account with Google Colab access.
- Python and `pip` installed locally.
- A copy of this repository available on GitHub.
- Internet access from the Colab runtime. The training script downloads the public Google Drive archive automatically when it is not already present.

## Install Colab CLI

```bash
pip install colab-cli
```

The tool requires Google Drive API OAuth credentials for its first-time setup.

1. Create an OAuth client in the [Google Cloud Console](https://console.cloud.google.com/apis/credentials).
2. Enable the Google Drive API.
3. Download the OAuth JSON file and rename it to `client_secrets.json`.
4. Run these commands from the directory containing that file:

```bash
colab-cli set-config client_secrets.json
colab-cli set-auth-user 0
```

If several Google accounts are signed in, change `0` to the account index you want to use.

## Run directly with the Colab CLI

The current Colab CLI can provision a GPU session and execute a local Python file without creating a notebook first. Use the supported accelerator name `T4` or `v6e1` (not `v6e`).

Create a persistent GPU session:

```bash
colab new --session cifar10-vit --gpu T4
```

If the session needs GCS credentials, authenticate the VM when prompted:

```bash
colab auth --session cifar10-vit
```

Install pinned, mutually compatible runtime dependencies:

```bash
colab install --session cifar10-vit \
    gdown \
    jax==0.11.1 \
    jaxlib==0.11.1 \
    flax==0.12.9 \
    optax==0.2.8 \
    orbax-checkpoint==0.12.4
```

The default Colab image may contain an older JAX with a newer Flax. That combination can fail with an error such as:

```text
ImportError: cannot import name 'mutable_array' from 'jax._src.core'
```

After installing or changing JAX/Flax packages, restart the remote kernel so the running Python process does not retain the old imported package:

```bash
colab restart-kernel --session cifar10-vit
```

Optionally verify the versions before training:

```bash
printf 'import jax, flax, optax, orbax.checkpoint as ocp\\nprint(jax.__version__, flax.__version__, optax.__version__, ocp.__version__)\\n' \\
  | colab exec --session cifar10-vit
```

Expected versions are:

```text
0.11.1 0.12.9 0.2.8 0.12.4
```

Execute the local ViT script on the remote session:

```bash
colab exec --session cifar10-vit \
    --file scripts/train_cifar10_vit.py \
    --timeout 1800
```

The script downloads the archive from Google Drive using `gdown` and caches it under `/content/data/`. The default file can be changed with `--drive-id`.

Check the session or attach to it in a browser with:

```bash
colab status --session cifar10-vit
colab url --session cifar10-vit --open
```

Always release the GPU session when training finishes:

```bash
colab stop --session cifar10-vit
```

For a one-shot run that automatically releases the session, use:

```bash
colab run --session cifar10-vit --gpu T4 \
    --timeout 1800 \
    scripts/train_cifar10_vit.py \
    --epochs 10 \
    --batch-size 128
```

If the one-shot runtime has an incompatible preinstalled Flax/JAX combination, use the persistent-session workflow above so dependencies can be installed before execution.

## Create a Colab notebook wrapper

`colab-cli` works with Jupyter notebooks, so create a notebook named `run_cifar10_vit.ipynb` in the repository. Add a code cell containing:

```python
!git clone https://github.com/ghif/IF5281.git
%cd IF5281/jax

# Install the libraries used by the ViT training script.
!pip install -U gdown flax optax orbax-checkpoint

# Run the CIFAR-10 ViT trainer. The script reads the archive from GCS.
!python scripts/train_cifar10_vit.py \
    --epochs 10 \
    --batch-size 128
```

The script downloads the archive from Google Drive file `1qF7DiPo-iaGbAG-LG4oZ_t39kNgf48wG` and extracts CIFAR-10 into `data/cifar-10-batches-py/` during the first run. The Drive file must be shared as **Anyone with the link > Viewer**. The dataset is ignored by Git and is not uploaded to the repository.

## Open the notebook in Colab

From the repository directory, run:

```bash
colab-cli open-nb run_cifar10_vit.ipynb
```

In the Colab tab, select **Runtime > Change runtime type**, choose a GPU if desired, and run the code cell.

The script writes model checkpoints and the training log to:

```text
models/cifar10-vit/
models/cifar10-vit/trainlog.txt
```

These generated files are ignored by Git and are not committed.

## Useful training options

```bash
python scripts/train_cifar10_vit.py \
    --epochs 20 \
    --batch-size 256 \
    --learning-rate 0.0003 \
    --checkpoint-dir models/cifar10-vit
```

To choose a different log location:

```bash
python scripts/train_cifar10_vit.py \
    --log-file /content/cifar10-vit-trainlog.txt
```

## Sync notebook changes

After editing the notebook locally or in Google Drive:

```bash
colab-cli pull-nb run_cifar10_vit.ipynb
```

To send local notebook changes back to Google Drive:

```bash
colab-cli push-nb run_cifar10_vit.ipynb
```

## Direct Colab alternative

The CLI is optional. In an already-open Colab notebook, the same training can be started with:

```python
!git clone https://github.com/ghif/IF5281.git
%cd IF5281/jax
!pip install -U gdown flax optax orbax-checkpoint
!python scripts/train_cifar10_vit.py --epochs 10 --drive-id 1qF7DiPo-iaGbAG-LG4oZ_t39kNgf48wG
```

## References

- [colab-cli documentation and setup](https://github.com/Akshay090/colab-cli)
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html)
- [Google Colab local runtimes](https://research.google.com/colaboratory/local-runtimes.html)
