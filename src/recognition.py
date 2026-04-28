"""
author: Zhou Chen
datetime: 2019/6/19 18:49
desc: 本模块为表情预测处理模块
"""
import os
import cv2
import numpy as np
from utils import index2emotion, expression_analysis, cv2_img_add_text
from blazeface import blaze_detect
from model import NUM_CLASSES

NO_FACE_MESSAGE = (
    "未成功检测到人脸，可能的原因是：\n"
    "人脸太小\n"
    "人脸角度太偏\n"
    "遮挡严重\n"
    "光照太差\n"
    "多人远景\n"
    "卡通形象检测不正确等"
)


def face_detect(img_path, model_selection="default"):
    """
    检测测试图片的人脸
    :param img_path: 图片的完整路径
    :return:
    """
    # 使用 np.fromfile 处理中文路径
    img_array = np.fromfile(img_path, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if model_selection == "default":
        face_cascade = cv2.CascadeClassifier('./dataset/params/haarcascade_frontalface_alt.xml')
        faces = face_cascade.detectMultiScale(
            img_gray,
            scaleFactor=1.1,
            minNeighbors=1,
            minSize=(30, 30)
        )
    elif model_selection == "blazeface":
        faces = blaze_detect(img)
    else:
        raise NotImplementedError("this face detector is not supported now!!!")

    return img, img_gray, faces


def sort_faces_by_priority(faces, image_shape):
    if len(faces) <= 1:
        return list(faces)

    height, width = image_shape[:2]
    center_x = width / 2.0
    center_y = height / 2.0

    def score(face):
        x, y, w, h = face
        area = w * h
        face_center_x = x + w / 2.0
        face_center_y = y + h / 2.0
        distance = ((face_center_x - center_x) ** 2 + (face_center_y - center_y) ** 2) ** 0.5
        return area - 0.35 * distance

    return sorted(list(faces), key=score, reverse=True)


def generate_faces(face_img, img_size):
    """
    将探测到的人脸进行增广
    :param face_img: 灰度化的单个人脸图
    :param img_size: 目标图片大小
    :return:
    """
    face_img = cv2.resize(face_img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    face_img = clahe.apply(face_img)

    crop = max(4, img_size // 16)
    resized_images = [
        face_img,
        cv2.flip(face_img, 1),
        face_img[crop:, :],
        face_img[:-crop, :],
        face_img[:, crop:],
        face_img[:, :-crop],
        face_img[crop:-crop, crop:-crop],
    ]

    processed = []
    for image in resized_images:
        image = cv2.resize(image, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        image = np.expand_dims(image, axis=-1).astype("float32")
        processed.append(image)
    resized_images = np.array(processed, dtype="float32")
    return resized_images


def crop_face(img_gray, x, y, w, h):
    height, width = img_gray.shape[:2]
    pad_x = int(w * 0.15)
    pad_y = int(h * 0.2)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(width, x + w + pad_x)
    y2 = min(height, y + h + pad_y)
    return img_gray[y1:y2, x1:x2], (x1, y1, x2, y2)


def crop_face_color(img_bgr, box):
    x1, y1, x2, y2 = box
    return img_bgr[y1:y2, x1:x2]


def predict_expression(img_path, model):
    """
    对图中n个人脸进行表情预测
    :param img_path:
    :return:
    """

    border_color = (0, 0, 0)  # 黑框框
    font_color = (255, 255, 255)  # 白字字
    image_size = int(model.input_shape[1])

    img, img_gray, faces = face_detect(img_path, 'blazeface')
    if faces is None or len(faces) == 0:
        return 'no_face', [0] * NUM_CLASSES, []

    sorted_faces = sort_faces_by_priority(faces, img.shape)
    face_results = []

    for face_index, (x, y, w, h) in enumerate(sorted_faces):
        face_img_gray, (x1, y1, x2, y2) = crop_face(img_gray, x, y, w, h)
        faces_img_gray = generate_faces(face_img_gray, image_size)
        results = model.predict(faces_img_gray, verbose=0)
        result_sum = np.sum(results, axis=0).reshape(-1)
        result_prob = result_sum / np.sum(result_sum)
        label_index = int(np.argmax(result_prob, axis=0))
        emotion = index2emotion(label_index, 'en')

        cv2.rectangle(img, (x1, y1), (x2, y2), border_color, thickness=2)
        img = cv2_img_add_text(img, emotion, x1 + 10, max(0, y1 - 30), font_color, 20)
        face_results.append({
            "emotion": emotion,
            "probability": result_prob,
            "box": (x1, y1, x2, y2),
            "area": (x2 - x1) * (y2 - y1),
            "index": face_index,
        })

    primary_face = face_results[0]
    if not os.path.exists("./output"):
        os.makedirs("./output")
    cv2.imwrite('./output/rst.png', img)
    return primary_face["emotion"], primary_face["probability"], face_results


if __name__ == '__main__':
    from tensorflow.keras.models import load_model
    if os.path.isdir('./models/cnn3_best_savedmodel'):
        model = load_model('./models/cnn3_best_savedmodel', compile=False)
    else:
        from model import CNN3
        model = CNN3()
        model.load_weights('./models/cnn3_best_weights.h5', by_name=True, skip_mismatch=True)
    predict_expression('./input/test/happy2.png', model)
