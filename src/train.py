"""
Stable training entrypoint for facial expression recognition.
"""
import argparse
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(PROJECT_ROOT)

import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks, losses, optimizers

from model import CLASS_NAMES, IMAGE_SIZE, NUM_CLASSES, CNN3
from visualize import plot_acc, plot_loss


AUTOTUNE = tf.data.AUTOTUNE
WEIGHTS_PATH = "./models/cnn3_best_weights.h5"
MODEL_PATH = "./models/cnn3_best_savedmodel"


def str2bool(value):
    if isinstance(value, bool):
        return value
    return value.lower() in ("true", "1", "yes", "y")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="fer2013", choices=["fer2013"])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--freeze_epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--fine_tune_lr", type=float, default=5e-5)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--plot_history", type=str2bool, default=True)
    parser.add_argument("--cache", type=str2bool, default=False)
    parser.add_argument("--fine_tune_at", type=int, default=100)
    return parser.parse_args()


def make_dataset(split_dir, batch_size, training, use_cache):
    dataset = tf.keras.utils.image_dataset_from_directory(
        split_dir,
        labels="inferred",
        label_mode="int",
        color_mode="grayscale",
        class_names=CLASS_NAMES,
        image_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=batch_size,
        shuffle=training,
        seed=42,
    )

    dataset = dataset.map(
        lambda images, labels: (
            tf.cast(images, tf.float32),
            tf.one_hot(tf.cast(labels, tf.int32), depth=NUM_CLASSES),
        ),
        num_parallel_calls=AUTOTUNE,
    )

    if use_cache or not training:
        dataset = dataset.cache()
    return dataset.prefetch(AUTOTUNE)


def count_images(split_dir):
    counts = []
    for class_name in CLASS_NAMES:
        class_dir = os.path.join(split_dir, class_name)
        counts.append(len([name for name in os.listdir(class_dir) if os.path.isfile(os.path.join(class_dir, name))]))
    return np.array(counts, dtype=np.int32)


def compute_class_weight(counts):
    total = np.sum(counts)
    raw = np.array([total / (NUM_CLASSES * count) for count in counts], dtype=np.float32)
    smooth = np.sqrt(raw)
    smooth = np.clip(smooth, 0.75, 3.0)
    return {index: float(weight) for index, weight in enumerate(smooth)}


def build_callbacks(csv_path):
    return [
        callbacks.ModelCheckpoint(
            WEIGHTS_PATH,
            monitor="val_accuracy",
            verbose=1,
            save_best_only=True,
            save_weights_only=True,
        ),
        callbacks.ModelCheckpoint(
            MODEL_PATH,
            monitor="val_accuracy",
            verbose=1,
            save_best_only=True,
            save_weights_only=False,
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        callbacks.CSVLogger(csv_path, append=os.path.exists(csv_path)),
    ]


def compile_model(model, learning_rate, label_smoothing):
    optimizer = optimizers.Adam(learning_rate=learning_rate)
    loss_fn = losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=["accuracy"])


def merge_histories(*histories):
    merged = {}
    for history in histories:
        if history is None:
            continue
        for key, values in history.history.items():
            merged.setdefault(key, []).extend(values)
    return merged


def configure_fine_tune(model, fine_tune_at):
    backbone = model.backbone
    backbone.trainable = True
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= fine_tune_at
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False


def run_stage(model, train_ds, valid_ds, epochs, initial_epoch, class_weight, csv_path):
    if epochs <= initial_epoch:
        return None
    return model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=epochs,
        initial_epoch=initial_epoch,
        callbacks=build_callbacks(csv_path),
        class_weight=class_weight,
    )


def main():
    opt = parse_args()
    print(opt)
    print("tensorflow:", tf.__version__)
    print("devices:", [device.device_type + ":" + device.name for device in tf.config.list_physical_devices()])

    dataset_root = os.path.join(PROJECT_ROOT, "dataset", "fer2013")
    train_dir = os.path.join(dataset_root, "Training")
    valid_dir = os.path.join(dataset_root, "PublicTest")
    test_dir = os.path.join(dataset_root, "PrivateTest")

    train_counts = count_images(train_dir)
    valid_counts = count_images(valid_dir)
    print("class names:", CLASS_NAMES)
    print("train counts:", train_counts.tolist())
    print("valid counts:", valid_counts.tolist())

    train_ds = make_dataset(train_dir, opt.batch_size, training=True, use_cache=opt.cache)
    valid_ds = make_dataset(valid_dir, opt.batch_size, training=False, use_cache=opt.cache)
    test_ds = make_dataset(test_dir, opt.batch_size, training=False, use_cache=opt.cache)

    class_weight = compute_class_weight(train_counts)
    print("class weight:", class_weight)

    model = CNN3(training=True, train_backbone=False)

    freeze_epochs = min(opt.freeze_epochs, opt.epochs)
    csv_path = "./output/train_log.csv"
    if os.path.exists(csv_path):
        os.remove(csv_path)
    if os.path.isdir(MODEL_PATH):
        import shutil
        shutil.rmtree(MODEL_PATH)

    print("stage 1: frozen backbone")
    compile_model(model, opt.learning_rate, opt.label_smoothing)
    history_stage1 = run_stage(
        model,
        train_ds,
        valid_ds,
        epochs=freeze_epochs,
        initial_epoch=0,
        class_weight=class_weight,
        csv_path=csv_path,
    )

    history_stage2 = None
    if opt.epochs > freeze_epochs:
        print("stage 2: fine tune backbone from layer", opt.fine_tune_at)
        configure_fine_tune(model, opt.fine_tune_at)
        compile_model(model, opt.fine_tune_lr, opt.label_smoothing)
        history_stage2 = run_stage(
            model,
            train_ds,
            valid_ds,
            epochs=opt.epochs,
            initial_epoch=freeze_epochs,
            class_weight=class_weight,
            csv_path=csv_path,
        )

    test_loss, test_acc = model.evaluate(test_ds, verbose=1)
    print("test loss:", test_loss)
    print("test accuracy:", test_acc)

    merged_history = merge_histories(history_stage1, history_stage2)
    if opt.plot_history and merged_history:
        plot_loss(merged_history, opt.dataset)
        plot_acc(merged_history, opt.dataset)


if __name__ == "__main__":
    main()
