"""
Stable model definition for facial expression recognition.
"""
from tensorflow.keras import applications, layers, models


CLASS_NAMES = ["anger", "disgust", "fear", "happy", "sad", "surprised", "neutral"]
NUM_CLASSES = len(CLASS_NAMES)
N_CLASSES = NUM_CLASSES
IMAGE_SIZE = 128


def _augmentation_block(x, training):
    x = layers.RandomFlip("horizontal", name="aug_flip")(x, training=training)
    x = layers.RandomRotation(0.05, name="aug_rotate")(x, training=training)
    x = layers.RandomZoom(0.1, name="aug_zoom")(x, training=training)
    x = layers.RandomTranslation(0.08, 0.08, name="aug_translate")(x, training=training)
    x = layers.RandomContrast(0.1, name="aug_contrast")(x, training=training)
    return x


def _build_backbone(train_backbone):
    backbone = applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        pooling=None,
    )
    backbone.trainable = train_backbone
    return backbone


def _build_classifier(features, n_classes):
    x = layers.GlobalAveragePooling2D(name="avg_pool")(features)
    x = layers.Dropout(0.35, name="dropout_head_1")(x)
    x = layers.Dense(256, activation="swish", name="dense_head_1")(x)
    x = layers.Dropout(0.35, name="dropout_head_2")(x)
    return layers.Dense(n_classes, activation="softmax", name="predictions")(x)


def build_model(training=False, train_backbone=False, n_classes=NUM_CLASSES):
    inputs = layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1), name="input_image")
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)
    x = _augmentation_block(x, training=training)
    x = layers.Concatenate(axis=-1, name="gray_to_rgb")([x, x, x])
    x = applications.mobilenet_v2.preprocess_input(x * 255.0)

    backbone = _build_backbone(train_backbone=train_backbone)
    features = backbone(x, training=train_backbone)
    outputs = _build_classifier(features, n_classes=n_classes)

    model = models.Model(inputs=inputs, outputs=outputs, name="fer_mobilenetv2")
    model.backbone = backbone
    return model


def CNN1(input_shape=None, n_classes=None, training=False, train_backbone=False):
    return build_model(training=training, train_backbone=train_backbone, n_classes=n_classes or NUM_CLASSES)


def CNN2(input_shape=None, n_classes=None, training=False, train_backbone=False):
    return build_model(training=training, train_backbone=train_backbone, n_classes=n_classes or NUM_CLASSES)


def CNN3(input_shape=None, n_classes=None, training=False, train_backbone=False, config=None):
    return build_model(training=training, train_backbone=train_backbone, n_classes=n_classes or NUM_CLASSES)
