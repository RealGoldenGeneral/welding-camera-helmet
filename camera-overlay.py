import sys

import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication, QWidget, QLabel, QVBoxLayout, QComboBox, QHBoxLayout
from PyQt6.QtCore import pyqtSignal, pyqtSlot, Qt, QThread
from PyQt6.QtGui import QPixmap, QImage, QMovie
from cv2_enumerate_cameras import enumerate_cameras

RESOLUTION = (1920, 1080)

RECTANGLES = [
    {
        "pt1": (0, RESOLUTION[1] - 100),
        "pt2": (RESOLUTION[0], RESOLUTION[1]),
        "colour" : (0, 0, 0),
        "thickness": -1
    },
    {
        "pt1": (10, RESOLUTION[1] - 80),
        "pt2": (52, RESOLUTION[1] - 20),
        "colour" : (0, 0, 255),
        "thickness": -1
    },
    {
        "pt1": (52, RESOLUTION[1] - 80),
        "pt2": (70, RESOLUTION[1] - 20),
        "colour" : (0, 0, 128),
        "thickness": -1
    },
    {
        "pt1": (70, RESOLUTION[1] - 80),
        "pt2": (220, RESOLUTION[1] - 20),
        "colour" : (0,128, 0),
        "thickness": -1
    },
    {
        "pt1": (220, RESOLUTION[1] - 80),
        "pt2": (290, RESOLUTION[1] - 20),
        "colour" : (0, 0, 128),
        "thickness": -1
    },
    {
        "pt1": (410, RESOLUTION[1] - 80),
        "pt2": (470, RESOLUTION[1] - 20),
        "colour" : (0, 0, 255),
        "thickness": -1
    },
    {
        "pt1": (470, RESOLUTION[1] - 80),
        "pt2": (524, RESOLUTION[1] - 20),
        "colour" : (0, 255, 0),
        "thickness": -1
    },
    {
        "pt1": (524, RESOLUTION[1] - 80),
        "pt2": (620, RESOLUTION[1] - 20),
        "colour" : (0,128, 0),
        "thickness": -1
    },
    {
        "pt1": (620, RESOLUTION[1] - 80),
        "pt2": (690, RESOLUTION[1] - 20),
        "colour" : (0, 0, 128),
        "thickness": -1
    },
]

TEXT = [
    {
        "data": "3 V",
        "pos": (300, RESOLUTION[1] - 30),
        "font": cv2.FONT_HERSHEY_SIMPLEX,
        "scale": 2,
        "colour": (255, 255, 255),
        "thickness": 2,
        "line_type": cv2.LINE_AA
    },
    {
        "data": "1.5 A",
        "pos": (700, RESOLUTION[1] - 30),
        "font": cv2.FONT_HERSHEY_SIMPLEX,
        "scale": 2,
        "colour": (255, 255, 255),
        "thickness": 2,
        "line_type": cv2.LINE_AA
    }
]

class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)

    def __init__(self, camera_id=0):
        super().__init__()
        self._run_flag = True
        self._camera_id = camera_id

    def set_camera(self, camera_id):
        self._camera_id = camera_id

    def draw_overlay(self, cv_img):
        h, w = cv_img.shape[:2]

        scale_x = w / RESOLUTION[0]
        scale_y = h / RESOLUTION[1]
        text_scale = (scale_x + scale_y) / 2

        for rect in RECTANGLES:
            pt1 = (int(rect["pt1"][0] * scale_x), int(rect["pt1"][1] * scale_y))
            pt2 = (int(rect["pt2"][0] * scale_x), int(rect["pt2"][1] * scale_y))
            cv2.rectangle(cv_img, pt1, pt2,
                          rect["colour"], rect["thickness"])
        for text in TEXT:
            pos = (int(text["pos"][0] * scale_x), int(text["pos"][1] * scale_y))
            scale = int(text["scale"] * text_scale)
            thickness = max(1, round(text["thickness"] * scale))

            cv2.putText(cv_img, text["data"], pos, text["font"],
                        scale, text["colour"], thickness, text["line_type"])


    def run(self):
        # capture from web cam
        cap = cv2.VideoCapture(self._camera_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, RESOLUTION[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUTION[1])
        while self._run_flag:
            ret, cv_img = cap.read()
            if ret:
                self.draw_overlay(cv_img)
                self.change_pixmap_signal.emit(cv_img)
        # shut down capture system
        cap.release()

    def stop(self):
        """Sets run flag to False and waits for thread to finish"""
        self._run_flag = False
        self.wait()


class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Welding Camera Overlay")
        self.display_width = 1920
        self.display_height = 1080
        # Camera Label
        self.camera_label = QLabel('Cameras:')
        # Combo box to change the camera
        self.camera_combo = QComboBox()
        # for camera in QMediaDevices.videoInputs():
        #     self.camera_combo.addItem(camera.description())
        for camera_info in enumerate_cameras(cv2.CAP_DSHOW):
            self.camera_combo.addItem(camera_info.name)
        # create the label that holds the image
        self.image_label = QLabel(self)
        self.image_label.resize(self.display_width, self.display_height)
        # create a text label
        self.textLabel = QLabel('Webcam')

        hbox = QHBoxLayout()
        hbox.addWidget(self.camera_label)
        hbox.addWidget(self.camera_combo)
        hbox.addStretch(1)

        # create a vertical box layout and add the two labels
        vbox = QVBoxLayout()
        vbox.addLayout(hbox)
        vbox.addWidget(self.image_label)
        vbox.addWidget(self.textLabel)
        # set the vbox layout as the widgets layout
        self.setLayout(vbox)

        # create the video capture thread
        self.thread = VideoThread()
        # connect its signal to the update_image slot
        self.thread.change_pixmap_signal.connect(self.update_image)
        # start the thread
        self.thread.start()
        # Connect the combo box
        self.camera_combo.currentIndexChanged.connect(self.change_camera)

    def closeEvent(self, event):
        self.thread.stop()
        event.accept()

    @pyqtSlot(int)
    def change_camera(self, index):
        """Changes the camera to a new value"""
        self.thread.stop()
        self.thread.set_camera(index)
        self.thread._run_flag = True
        self.thread.start()

    @pyqtSlot(np.ndarray)
    def update_image(self, cv_img):
        """Updates the image_label with a new opencv image"""
        qt_img = self.convert_cv_qt(cv_img)
        self.image_label.setPixmap(qt_img)

    def convert_cv_qt(self, cv_img):
        """Convert from an opencv image to QPixmap"""
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        p = convert_to_Qt_format.scaled(self.display_width, self.display_height, Qt.AspectRatioMode.KeepAspectRatio)
        return QPixmap.fromImage(p)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    a = App()
    a.show()
    sys.exit(app.exec())
