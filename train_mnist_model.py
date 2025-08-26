import jax.numpy as jnp
from jax import random
from flax import nnx
import optax
from mnist_cnn_model import MnistCNN
from datasets import load_dataset
import orbax.checkpoint as ocp
import os
import pathlib

def preprocess(dataset):
    images = jnp.array(dataset["image"]).astype(jnp.float32) / 255.0
    images = jnp.expand_dims(images, axis=-1)
    labels = jnp.array(dataset["label"]).astype(jnp.int32)
    return images, labels

@nnx.jit
def random_rotation(key, image, max_angle=15.0):
    key, subkey = random.split(key)
    angle = random.uniform(subkey, (), minval=-max_angle, maxval=max_angle) * jnp.pi / 180.0
    cos_angle = jnp.cos(angle)
    sin_angle = jnp.sin(angle)
    h, w = image.shape[:2]
    center_h, center_w = h // 2, w // 2
    shift_h = jnp.round(sin_angle * 2).astype(jnp.int32)
    shift_w = jnp.round(sin_angle * 2).astype(jnp.int32)
    rotated = jnp.roll(image, shift_h, axis=0)
    rotated = jnp.roll(rotated, shift_w, axis=1)
    return rotated

@nnx.jit
def random_shift(key, image, max_shift=2):
    key, subkey1, subkey2 = random.split(key, 3)
    shift_h = random.randint(subkey1, (), -max_shift, max_shift + 1)
    shift_w = random.randint(subkey2, (), -max_shift, max_shift + 1)
    shifted = jnp.roll(image, shift_h, axis=0)
    shifted = jnp.roll(shifted, shift_w, axis=1)
    return shifted

@nnx.jit
def random_brightness(key, image, max_delta=0.1):
    key, subkey = random.split(key)
    delta = random.uniform(subkey, (), minval=-max_delta, maxval=max_delta)
    return jnp.clip(image + delta, 0.0, 1.0)

@nnx.jit
def random_contrast(key, image, lower=0.9, upper=1.1):
    key, subkey = random.split(key)
    factor = random.uniform(subkey, (), minval=lower, maxval=upper)
    mean = jnp.mean(image)
    return jnp.clip((image - mean) * factor + mean, 0.0, 1.0)

@nnx.jit
def random_noise(key, image, noise_factor=0.05):
    key, subkey = random.split(key)
    noise = random.normal(subkey, image.shape) * noise_factor
    return jnp.clip(image + noise, 0.0, 1.0)

@nnx.jit
def augment_image(key, image, augment_prob=0.8):
    key, k1, k2, k3, k4, k5, k6 = random.split(key, 7)
    apply_rotation = random.uniform(k1) < augment_prob
    apply_shift = random.uniform(k2) < augment_prob
    apply_brightness = random.uniform(k3) < augment_prob
    apply_contrast = random.uniform(k4) < augment_prob
    apply_noise = random.uniform(k5) < augment_prob * 0.5
    augmented = image
    augmented = jnp.where(apply_rotation, random_rotation(k1, augmented), augmented)
    augmented = jnp.where(apply_shift, random_shift(k2, augmented), augmented)
    augmented = jnp.where(apply_brightness, random_brightness(k3, augmented), augmented)
    augmented = jnp.where(apply_contrast, random_contrast(k4, augmented), augmented)
    augmented = jnp.where(apply_noise, random_noise(k6, augmented), augmented)
    return augmented

def create_batches(x, y, batch_size):
    n_samples = x.shape[0]
    n_batches = n_samples // batch_size
    x_batch = x[:n_batches * batch_size].reshape(n_batches, batch_size, *x.shape[1:])
    y_batch = y[:n_batches * batch_size].reshape(n_batches, batch_size)
    return x_batch, y_batch

@nnx.jit
def compute_loss(model, x, labels):
  logits = model(x)
  loss = optax.softmax_cross_entropy_with_integer_labels(logits=logits, labels=labels).mean()
  return loss, logits

@nnx.jit
def train_step(carry, batch):
    model, optimizer, metrics = carry
    x, y = batch
    model.train()
    (loss, logits), grads = nnx.value_and_grad(compute_loss, has_aux=True)(model, x, y)
    metrics.update(loss=loss, logits=logits, labels=y)
    optimizer.update(grads)
    return (model, optimizer, metrics), None

@nnx.jit
def eval_step(carry, batch):
    model, metrics = carry
    x, y = batch
    model.eval()
    loss, logits = compute_loss(model, x, y)
    metrics.update(loss=loss, logits=logits, labels=y)
    return (model, metrics), None

def train_model(model, x_train, y_train, x_test, y_test, batch_size=32, epochs=20):
    steps_per_epoch = x_train.shape[0] // batch_size
    total_steps = epochs * steps_per_epoch

    scheduler = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=5e-3,
        warmup_steps=int(0.1 * total_steps),
        decay_steps=int(0.9 * total_steps),
        end_value=1e-6
    )
    optimizer = nnx.Optimizer(model, optax.adamw(learning_rate=scheduler), wrt=nnx.Param)
    metrics = nnx.MultiMetric(
        accuracy=nnx.metrics.Accuracy(),
        loss=nnx.metrics.Average('loss'),
    )

    augment_batch = nnx.vmap(augment_image, in_axes=(0, 0, None), out_axes=0)

    key = random.key(0)
    for epoch in range(epochs):
        key, subkey = random.split(key)
        idx = random.permutation(subkey, x_train.shape[0])
        x_shuffled = x_train[idx]
        y_shuffled = y_train[idx]
        key, aug_key = random.split(key)
        aug_key = random.split(aug_key, x_shuffled.shape[0])
        x_batch, y_batch = create_batches(augment_batch(aug_key, x_shuffled), y_shuffled, batch_size)
        
        train_carry = (model, optimizer, metrics)
        train_batch = (x_batch, y_batch)
        model.train()
        (model, optimizer, metrics), _ = nnx.scan(train_step)(train_carry, train_batch)
        train_metrics = metrics.compute()
        train_loss = train_metrics['loss']
        train_acc = train_metrics['accuracy']
        metrics.reset()
        
        x_batch, y_batch = create_batches(x_test, y_test, batch_size)
        
        model.eval()
        test_carry = (model, metrics)
        test_batch = (x_batch, y_batch)
        (model, metrics), _ = nnx.scan(eval_step)(test_carry, test_batch)
        test_metrics = metrics.compute()
        test_loss = test_metrics['loss']
        test_acc = test_metrics['accuracy']
        metrics.reset()

        print(f"Epoch {epoch} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")

def save_model(model, name="mnist_cnn"):
    current_dir = pathlib.Path.cwd()
    ckpt_dir = current_dir / "checkpoints"
    _, state = nnx.split(model)
    nnx.display(state)
    checkpointer = ocp.PyTreeCheckpointer()
    checkpointer.save(f"{ckpt_dir}/{name}", state)

def main():
    ds = load_dataset("mnist")
    train_data = ds['train']
    test_data = ds['test']
    x_train, y_train = preprocess(train_data)
    x_test, y_test = preprocess(test_data)

    model = MnistCNN(rngs=nnx.Rngs(0))
    train_model(model, x_train, y_train, x_test, y_test)
    save_model(model)

if __name__ == "__main__":
    main()
