#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np

class PixelInspector(Node):
    def __init__(self):
        super().__init__('pixel_inspector')
        self.bridge = CvBridge()
        self.latest_img = None
        self.cursor = (0, 0)

        self.sub = self.create_subscription(
            Image, '/camera/rgb/image_raw', self.image_cb, 10
        )
        cv2.namedWindow('Pixel Inspector')
        cv2.namedWindow('Processed Image')

    def image_cb(self, msg):
        self.show_raw_image(msg)
        self.show_processed_image(msg)

    def show_raw_image(self, msg):
        cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        # Normalize for display if viewing 16-bit or float depth images
        disp = cv2.normalize(cv_img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        cv2.imshow('Pixel Inspector', disp)
        cv2.waitKey(1)

    def show_processed_image(self, msg):
        # 'passthrough' preserves raw encodings (e.g., 16UC1 depth in mm, 32FC1, bgr8)
        cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        #TODO find a way to make the mask more reliable. Perhaps use many masks and intersect?

        # threshold based on simple ranges:
        # B: [50, 80], G: [60, 80], R: [160, 180]
        blwr, bupr = 30, 80 # 50, 80
        glwr, gupr = 30, 80 # 60, 80
        rlwr, rupr = 140, 180 # 160, 180
        lower_bgr = np.array([blwr, glwr, rlwr], dtype=np.uint8)
        upper_bgr = np.array([bupr, gupr, rupr], dtype=np.uint8)
        mask = cv2.inRange(cv_img, lower_bgr, upper_bgr)

        # Normalize for display if viewing 16-bit or float depth images
        disp = cv2.normalize(mask, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        cv2.imshow('Processed Image', disp)
        cv2.waitKey(1)

def main():
    rclpy.init()
    node = PixelInspector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()