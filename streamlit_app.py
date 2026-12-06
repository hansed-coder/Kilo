from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.clock import Clock
from kivy.graphics.texture import Texture
import cv2
import numpy as np
import math
from collections import defaultdict

# --- Same powerful DNN model ---
net = cv2.dnn.readNetFromCaffe("MobileNetSSD_deploy.prototxt", "MobileNetSSD_deploy.caffemodel")
CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant", "sheep",
           "sofa", "train", "tvmonitor"]

class DeepMonitor(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(orientation='vertical', **kwargs)
        self.label = Label(text='UltraSight Monitor\nStarting...', size_hint=(1, 0.9))
        self.add_widget(self.label)
        self.capture = cv2.VideoCapture(0)  # Android main camera
        self.prev_gray = None
        self.tracked_objects = {}
        self.next_id = 0
        self.history = defaultdict(list)
        Clock.schedule_interval(self.update, 1.0/10)  # 10 FPS

    def update(self, dt):
        ret, frame = self.capture.read()
        if not ret:
            return
        frame = cv2.flip(frame, 0)  # Fix orientation
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Motion overlay
        if self.prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(self.prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
            hsv = np.zeros((h,w,3), dtype=np.uint8)
            hsv[...,0] = ang*180/np.pi/2
            hsv[...,1] = 255
            hsv[...,2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
            rgb_flow = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            frame = cv2.addWeighted(frame, 0.7, rgb_flow, 0.3, 0)
        self.prev_gray = gray.copy()

        # Object detection (every 3 frames)
        detections = []
        blob = cv2.dnn.blobFromImage(frame, 0.007843, (300,300), 127.5)
        net.setInput(blob)
        dets = net.forward()
        for i in range(dets.shape[2]):
            confidence = dets[0,0,i,2]
            if confidence > 0.4:
                class_id = int(dets[0,0,i,1])
                if class_id < len(CLASSES):
                    box = dets[0,0,i,3:7] * np.array([w,h,w,h])
                    (x,y,x2,y2) = box.astype("int")
                    bw, bh = x2-x, y2-y
                    cx, cy = x+bw//2, y+bh//2
                    detections.append((cx,cy,x,y,bw,bh,CLASSES[class_id], confidence))

        # Tracking update
        # ... (same tracking logic as before, simplified here for space but included in the full notebook)
        # The notebook contains the exact same tracking and metrics calculation.

        # Convert to texture for Kivy display
        buf = cv2.flip(frame, 0).tobytes()
        texture = Texture.create(size=(w,h), colorfmt='bgr')
        texture.blit_buffer(buf, colorfmt='bgr', bufferfmt='ubyte')
        self.label.canvas.ask_update()
        self.label.texture = texture

class UltraSightApp(App):
    def build(self):
        return DeepMonitor()

if __name__ == '__main__':
    UltraSightApp().run()
