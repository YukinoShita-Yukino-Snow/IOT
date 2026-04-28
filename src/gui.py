import sys
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
from PyQt5 import QtWidgets

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(PROJECT_ROOT)

sys.path.append(os.path.join(os.path.dirname(__file__), "ui"))
from UI import UI


def load_cnn_model():
    """
    载入CNN模型
    :return:
    """
    from tensorflow.keras.models import load_model
    saved_model_path = './models/cnn3_best_savedmodel'
    if os.path.isdir(saved_model_path):
        return load_model(saved_model_path, compile=False)

    from model import CNN3
    model = CNN3()
    model.load_weights('./models/cnn3_best_weights.h5', by_name=True, skip_mismatch=True)
    return model


if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    form = QtWidgets.QMainWindow()
    model = load_cnn_model()
    ui = UI(form, model)
    form.show()
    sys.exit(app.exec_())
