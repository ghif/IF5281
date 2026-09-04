colab new --session cifar10-vit --gpu T4
colab install --session cifar10-vit \
    gdown \
    jax==0.11.1 \
    jaxlib==0.11.1 \
    flax==0.12.9 \
    optax==0.2.8 \
    orbax-checkpoint==0.12.4
colab restart-kernel --session cifar10-vit
colab exec --session cifar10-vit \
    --file scripts/train_cifar10_vit.py \
    --timeout 1800
colab stop --session cifar10-vit