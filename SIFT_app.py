#!/usr/bin/env python3

from PyQt5 import QtCore, QtGui, QtWidgets
from python_qt_binding import loadUi

import numpy as np
import cv2
import cv2 as cv
import sys


class My_App(QtWidgets.QMainWindow):

	def __init__(self):
		super(My_App, self).__init__()
		loadUi("./SIFT_app.ui", self)

		self._cam_id = 1
		self._cam_fps = 10
		self._is_cam_enabled = False
		self._is_template_loaded = False

		self.browse_button.clicked.connect(self.SLOT_browse_button)
		self.toggle_cam_button.clicked.connect(self.SLOT_toggle_camera)

		self._camera_device = cv2.VideoCapture(self._cam_id)
		self._camera_device.set(3, 320)
		self._camera_device.set(4, 240)

		# Timer used to trigger the camera
		self._timer = QtCore.QTimer(self)
		self._timer.timeout.connect(self.SLOT_query_camera)
		self._timer.setInterval(1000 / self._cam_fps)

		self._sift = cv.SIFT_create()

		# Feature matching
		self._index_params = dict(algorithm=0, trees=5)
		self._search_params = dict()
		self._flann = cv2.FlannBasedMatcher(self._index_params, self._search_params)

		self._img = None

		

	def SLOT_browse_button(self):
		dlg = QtWidgets.QFileDialog()
		dlg.setFileMode(QtWidgets.QFileDialog.ExistingFile)

		if not dlg.exec_():
			return

		self.template_path = dlg.selectedFiles()[0]
		print("Loaded template image file:", self.template_path)

		# OpenCV pipeline (same pattern as camera)
		img = cv.imread(self.template_path)
		if img is None:
			raise RuntimeError("Failed to load template image")
		
		self._img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

		kp = self._sift.detect(self._img, None)

		img = cv.drawKeypoints(self._img, kp, img)

		#Display
		pixmap = self.convert_cv_to_pixmap(img)
		self.template_label.setPixmap(pixmap)

	# Source: stackoverflow.com/questions/34232632/
	def convert_cv_to_pixmap(self, cv_img):
		cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
		height, width, channel = cv_img.shape
		bytesPerLine = channel * width
		q_img = QtGui.QImage(cv_img.data, width, height, 
					bytesPerLine, QtGui.QImage.Format_RGB888)
		return QtGui.QPixmap.fromImage(q_img)

	def SLOT_query_camera(self):
		ret, frame = self._camera_device.read()

		gray = cv.cvtColor(frame,cv.COLOR_BGR2GRAY)

		kp_image, desc_image = self._sift.detectAndCompute(self._img, None)
		kp_grayframe, desc_grayframe = self._sift.detectAndCompute(gray, None)
	
		matches = self._flann.knnMatch(desc_image, desc_grayframe, k=2)
		good_points = []
		for m, n in matches:
			if m.distance < 0.6 * n.distance:
				good_points.append(m)

		kp_image, desc_image = self._sift.detectAndCompute(self._img, None)
		matched = cv.drawMatches(
			self._img, kp_image,
			gray, kp_grayframe,
			good_points, None
		)


		if len(good_points) < 4:
			pixmap = self.convert_cv_to_pixmap(matched)
			self.live_image_label.setPixmap(pixmap)
			return

		query_pts = np.float32([kp_image[m.queryIdx].pt for m in good_points]).reshape(-1, 1, 2)
		train_pts = np.float32([kp_grayframe[m.trainIdx].pt for m in good_points]).reshape(-1, 1, 2)
		matrix, mask = cv2.findHomography(query_pts, train_pts, cv2.RANSAC, 5.0)

		# Perspective transform
		
		h, w = np.shape(gray)
		pts = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
		dst = cv2.perspectiveTransform(pts, matrix)

		homography = cv2.polylines(frame, [np.int32(dst)], True, (255, 0, 0), 3)
		
		cv2.imwrite("homography.jpg", homography)
		cv.imwrite('matched.jpg', matched)

		pixmap = self.convert_cv_to_pixmap(matched)
		self.live_image_label.setPixmap(pixmap)

		pixmap = self.convert_cv_to_pixmap(homography)
		self.homography.setPixmap(pixmap)


	def SLOT_toggle_camera(self):
		if self._is_cam_enabled:
			self._timer.stop()
			self._is_cam_enabled = False
			self.toggle_cam_button.setText("&Enable camera")
		else:
			self._timer.start()
			self._is_cam_enabled = True
			self.toggle_cam_button.setText("&Disable camera")

if __name__ == "__main__":
	app = QtWidgets.QApplication(sys.argv)
	myApp = My_App()
	myApp.showMinimized()
	sys.exit(app.exec_())
