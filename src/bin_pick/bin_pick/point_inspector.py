#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
import numpy as np
from numpy.typing import NDArray
from rclpy.qos import QoSProfile, HistoryPolicy, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from cv_bridge import CvBridge
import matplotlib.patches as patches
import cv2
from typing import Tuple
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker
import math
import tf2_ros
import tf2_geometry_msgs
from std_msgs.msg import Header
import copy
import rclpy.time

# U and V bounds for the bin picking area
U_LOWER = 255
U_UPPER = 420
V_LOWER = 160
V_UPPER = 326

# Cube side length
CUBE_SIZE = 0.0250

# Bin dimensions
BASE_HEIGHT = 0.0190

SAFETY_Z = -0.02

# nanoseconds
CUBE_LIFETIME = int(2e8)

# Picking area Z floor - used for depth-based masking
# BIN_FLOOR = 0.8960
# Z_DIFF_THRESH = 0.0150 # how much different the z has to be from the floor to be counted # 0.0180 works well.
# Z_MARGIN = 0.010 # how close the robot can get to the floor - maybe belongs in a different file.

# Color thresholds for red cube detection. Lower thresh -> less pixels in mask
LAB = True

# Home rules
BLUE_MAX = 130 # 130 works at home
GREEN_MAX = 130 # 150 works at home

# Lab Rules
RED_GREEN_DIFF_MIN = 75 # 100 or more could probably increase
LAB_GREEN_MAX = 20 # could probably be lowered more tbh

XYZ_BGR = Tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.uint8],
]

class PointInspector(Node):
    def __init__(self):
        super().__init__('point_inspector')

        self.bridge = CvBridge()
        cv2.namedWindow('RGB from PointCloud2')
        cv2.namedWindow('Median Blur')
        cv2.namedWindow('RGB Detected Object Mask')
        cv2.namedWindow('RGB Detected Object Overlay')

        self.tf_buffer =tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)        
        
        self.point_cloud_sub = self.create_subscription(
            PointCloud2, '/camera/depth_registered/points', self.cloud_cb, 10
        )
        self.marker_pub = self.create_publisher(Marker, "cube_marker", 10)
        # self.pose_pub = self.create_publisher(PoseStamped, "cube_pose", 10)

        self.get_logger().info('Point inspector started.')

    def cloud_cb(self, msg: PointCloud2):
        """
        Find the cube's configuration and publish a cube marker with the result
        in the base_link frame of reference.
        """
        # extract 2d position and 2d image from PointCloud2
        xs, ys, zs, full_bgr_image = self.extract_xyz_bgr(msg)

        # xyz and angle for the pixel centroid
        u, v, grip_angle = self.find_cube_color(full_bgr_image)

        # check for no cube return value
        if ((u == 0) & (v == 0) & (grip_angle == 0.0)):
            return
        
        x, y, z = xs[v,u], ys[v,u], zs[v,u]
        ox, oy, oz, ow = self.yaw_deg_to_quat(-grip_angle)

        # put the x,y,z, grip angle into a PoseStamped and transform to base_link
        optical_pose = self.create_pose(msg.header, x, y, z, ox, oy, oz, ow)
        base_pose = self.transform_pose(optical_pose, 'base_link')
        if (not base_pose is None) \
        :
        # and (np.isnan(not base_pose.pose.position.x)) \
        # and (np.isnan(not base_pose.pose.position.y)) \
        # and (np.isnan(not base_pose.pose.position.z)):
            base_pose.pose.position.z = SAFETY_Z + BASE_HEIGHT + (CUBE_SIZE / 2.0)

            # publish a marker with the pose
            cube_marker = self.create_marker(base_pose)
            self.marker_pub.publish(cube_marker)

    def create_marker(self, pose: PoseStamped):
        marker = Marker()
        marker.header = pose.header
        marker.ns = 'cube'
        marker.id = 0
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose = pose.pose
        marker.scale.x = CUBE_SIZE
        marker.scale.y = CUBE_SIZE
        marker.scale.z = CUBE_SIZE
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 1.0
        marker.lifetime.sec = math.floor(CUBE_LIFETIME / int(1e9))
        marker.lifetime.nanosec = CUBE_LIFETIME % int(1e9)
        marker.frame_locked = False
        return marker
    
    def create_pose(self,
        header: Header,
        x: float,
        y: float,
        z: float,
        ox: float,
        oy: float,
        oz: float,
        ow: float,
    ):
        pose = PoseStamped()
        pose.header = header
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = z
        pose.pose.orientation.x = ox
        pose.pose.orientation.y = oy
        pose.pose.orientation.z = oz
        pose.pose.orientation.w = ow
        return pose

    def transform_pose(self, pose_in: PoseStamped, target_frame: str) -> PoseStamped | None:
        pose_latest = copy.deepcopy(pose_in)
        pose_latest.header.stamp = rclpy.time.Time().to_msg()
        try:
            pose_out = self.tf_buffer.transform(
                pose_latest,
                target_frame,
                timeout=Duration(seconds=0.5),
            )
            return pose_out
        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
            tf2_ros.TransformException,
        ) as ex:
            original_frame = pose_in.header.frame_id
            self.get_logger().warn(
                f"Transform of cube configuration from '{original_frame}' to "
                f"'{target_frame}' failed: {ex}"
            )
            return None
        
    def yaw_deg_to_quat(self, yaw_deg: float) -> tuple[float, float, float, float]:
        """Converts a yaw angle in degrees (around Z) to a quaternion (x, y, z, w)."""
        half_rad = math.radians(yaw_deg) / 2.0
        
        x = 0.0
        y = 0.0
        z = math.sin(half_rad)
        w = math.cos(half_rad)
        
        return (x, y, z, w)

    def extract_xyz_bgr(self, msg: PointCloud2) -> XYZ_BGR:
        """
        Helper for cloud_cb. Extracts x,y,z and RGB image from point cloud data.
        Returns a tuple with 4 elements:
        - xs : NDArray[np.float32] of shape (msg.height, msg.width)
        - ys : NDArray[np.float32] of shape (msg.height, msg.width)
        - zs : NDArray[np.float32] of shape (msg.height, msg.width)
        - bgr: NDArray[np.uint8]   of shape (msg.height, msg.width, 3)
        """
        # extract data from the PointCloud2 message
        points = point_cloud2.read_points(
            msg,
            field_names=('x', 'y', 'z', 'rgb'),
            skip_nans=False
        )

        # named x, y, z arrays
        xs = points['x'].reshape((msg.height, msg.width))
        ys = points['y'].reshape((msg.height, msg.width))
        zs = points['z'].reshape((msg.height, msg.width))

        # convert goofy ahh float32 repr of rgb to 3 uint8s with a pad
        rgb_f32 = np.asarray(points['rgb'], dtype=np.float32)
        rgb_u32 = rgb_f32.view(np.uint32) # treat the bits an an int instead
        r = ((rgb_u32 >> 16) & 0xFF).astype(np.uint8)
        g = ((rgb_u32 >> 8) & 0xFF).astype(np.uint8)
        b = (rgb_u32 & 0xFF).astype(np.uint8)
        bgr_channels = np.stack((b, g, r), axis=-1)
        
        # convert channels into a shaped image array
        bgr = bgr_channels.reshape((msg.height, msg.width, 3))
        return xs, ys, zs, bgr

    def log_four_corners(self, xs: NDArray[np.float32], ys: NDArray[np.float32],
    zs: NDArray[np.float32]):
        """
        Debugging function. Logs the XYZ location of the 4 corners of the bin
        viewing area.
        """
        self.get_logger().info(
            "top    left : "
            f"(X:{xs[V_LOWER, U_LOWER]:>7.4f},"
            f" Y:{ys[V_LOWER, U_LOWER]:>7.4f},"
            f" Z:{zs[V_LOWER, U_LOWER]:>7.4f})",
            throttle_duration_sec=1
        )
        self.get_logger().info(
            "top    right: "
            f"(X:{xs[V_LOWER, U_UPPER]:>7.4f},"
            f" Y:{ys[V_LOWER, U_UPPER]:>7.4f},"
            f" Z:{zs[V_LOWER, U_UPPER]:>7.4f})",
            throttle_duration_sec=1
        )
        self.get_logger().info(
            "bottom left : "
            f"(X:{xs[V_UPPER, U_LOWER]:>7.4f},"
            f" Y:{ys[V_UPPER, U_LOWER]:>7.4f},"
            f" Z:{zs[V_UPPER, U_LOWER]:>7.4f})",
            throttle_duration_sec=1
        )
        self.get_logger().info(
            "bottom right: "
            f"(X:{xs[V_UPPER, U_UPPER]:>7.4f},"
            f" Y:{ys[V_UPPER, U_UPPER]:>7.4f},"
            f" Z:{zs[V_UPPER, U_UPPER]:>7.4f})",
            throttle_duration_sec=1
        )

    def find_cube_color(self, bgr: NDArray[np.uint8]) -> Tuple[int, int, float]:
        """
        bgr: full size image from camera, not just bin
        ---
        returns:
        (int) u coordinate in bgr of the cube
        (int) v coordinate in bgr of the cube
        (float) grip angle in degrees between [-90.0, 90.0)

        returns 0, 0, 0.0 if no cube found.
        """
        # filter to just bin
        bgr_bin = bgr[
            V_LOWER:V_UPPER+1,
            U_LOWER:U_UPPER+1,
            :      
        ]

        # run a gaussian kernel over the bin_rgb to smooth colors and display
        # bgr_gauss = cv2.GaussianBlur(src=bgr_bin, ksize=(5, 5), sigmaX=0, sigmaY=0, borderType=cv2.BORDER_DEFAULT)  
        # cv2.imshow('Gaussian Blur', bgr_gauss)

        # run a median kernel over the bin_rgb to smooth colors and display
        bgr_median = cv2.medianBlur(src=bgr_bin, ksize=5)

        # create a color mask based on blue and green channels
        blue = bgr_bin[:,:,0]
        green = bgr_bin[:,:,1]
        red = bgr_bin[:,:,2]
        if LAB:
            color_mask = 1.0 * np.asarray(
                (np.abs(red - green) > RED_GREEN_DIFF_MIN) & (green < LAB_GREEN_MAX),
                dtype=np.uint8
            )
        else:
            color_mask = 1.0 * np.asarray(
                (blue < BLUE_MAX) & (green < GREEN_MAX),
                dtype=np.uint8
            )
        
        color_mask = self.filter_small_blobs(
            np.ascontiguousarray(color_mask, dtype=np.uint8))

        # check for no "cube" pixels
        if not (color_mask > 0.0).any():
            return 0, 0, 0.0

        # find pixel centroid location, orientation, bounding box
        v, u = self.pixel_centroid(color_mask)

        # find pixel orientation
        # Find the orientation and bounding box using minimum area rectangle
        pts = cv2.findNonZero(color_mask)
        try:
            rect = cv2.minAreaRect(pts)
            (cx, cy), (w, h), angle = rect
            angle = 90.0 - angle # account for weird angle system
            angle = float(int(angle) % 90) # take mod of 90. precision is not important for this project
            box_corners = cv2.boxPoints(rect)
        except Exception as e:
            self.get_logger().info('Unable to calculate minimum area rectangle', throttle_duration_sec=1)
            angle = None
            box_corners = None

        # find the grip angle:
        u_max = 1 + U_UPPER - U_LOWER
        v_max = 1 + V_UPPER - V_LOWER
        dist_u = min(u, u_max - u)
        dist_v = min(v, v_max - v)
        if (dist_u < dist_v) and (angle < 45.0):
            grip_angle = angle - 90.0
        elif (dist_u > dist_v) and (angle > 45.0):
            grip_angle = angle - 90.0
        else:
            grip_angle = angle

        # show all intermediate results relative to 2d color image
        self.display_color( bgr_bin, bgr_median, color_mask, u, v, box_corners,
            grip_angle)

        # transform u and v back to full image dimensions and return
        return u + U_LOWER, v + V_LOWER, grip_angle

    def display_color(self, bgr_bin, bgr_median, color_mask, u, v, box_corners,
    grip_angle):
        """
        Helper for find_cube_color that vizualizes all intermediate steps
        """
        cv2.imshow('RGB from PointCloud2', bgr_bin)
        cv2.imshow('Median Blur', bgr_median)
        cv2.imshow('RGB Detected Object Mask', color_mask)
        
        # draw green dot and min area rect on rgb image and display
        bgr_overlay = bgr_median.copy()
        if (v is not None) and (box_corners is not None):
            cv2.circle(
                bgr_overlay,
                center=(u,v),
                radius=2,
                color=(0,255,0),
                thickness=cv2.FILLED
            )

            corners = np.int32(box_corners).reshape((-1, 1, 2))
            cv2.polylines(
                bgr_overlay,
                [corners],
                isClosed=True,
                color=(0,255,0),
                thickness=1
            )

            text_v_offset = -30
            text_u_offset = -40
            switch_factor = -1.8
            if v < switch_factor*text_v_offset:
                text_v_offset *= -1
            cv2.putText(
                img=bgr_overlay,
                text=f"angle: {grip_angle:>3.0f}",
                org=(u + text_u_offset, v + text_v_offset),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.5,
                color=(0, 255, 0),              # BGR format (Green)
                thickness=1,
                lineType=cv2.LINE_AA            # Anti-aliased (smooth) edges
            )

            # plot normal grip angle
            line_length = 40.0
            top_v = int(v + ((line_length/2.0)*np.sin(np.deg2rad(grip_angle))))
            top_u = int(u - ((line_length/2.0)*np.cos(np.deg2rad(grip_angle))))
            bot_v = int(v - ((line_length/2.0)*np.sin(np.deg2rad(grip_angle))))
            bot_u = int(u + ((line_length/2.0)*np.cos(np.deg2rad(grip_angle))))
            cv2.line(
                img=bgr_overlay,
                pt1=(top_u, top_v),
                pt2=(bot_u, bot_v),
                color=(255, 0, 0),
                thickness=1,
                lineType=cv2.LINE_AA    # Anti-aliased (smooth) line
            )

        cv2.imshow('RGB Detected Object Overlay', bgr_overlay)
        cv2.waitKey(1)

    def filter_small_blobs(self, mask: np.ndarray, min_area: int = 10) -> np.ndarray:
        """
        Keeps only connected white blobs in a binary mask with area >= min_area.
        
        Args:
            mask: Single-channel binary uint8 image (0 and 255).
            min_area: Minimum pixel count required to keep a blob.
        """
        # Find all connected components (connectivity=8 checks diagonals too)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        
        # Create an empty output mask
        clean_mask = np.zeros_like(mask)
        
        # Start at label 1 to skip label 0 (the black background)
        for label in range(1, num_labels):
            area = stats[label, cv2.CC_STAT_AREA]
            if area >= min_area:
                clean_mask[labels == label] = 255
                
        return clean_mask

        

    # def process_depth(self, xs: NDArray[np.float32], ys: NDArray[np.float32],
    # zs: NDArray[np.float32]):
    #         # Find the locations in the bin boundaries with Z greater than the floor plus a thresh (depth mask)
    #         zs_bin = zs[V_LOWER:V_UPPER+1,U_LOWER:U_UPPER+1]
    #         mask_obj = np.asarray(zs_bin < (BIN_FLOOR - Z_DIFF_THRESH)) # lower Z is higher in space.
    #         v, u = self.pixel_centroid(mask_obj)
    #         # self.get_logger().info(f'v:{v}, u:{u}', throttle_duration_sec=1)
    
    #         # # Find the orientation and bounding box using minimum area rectangle
    #         # pts = cv2.findNonZero(1 * mask_obj)
    #         # try:
    #         #     rect = cv2.minAreaRect(pts)
    #         #     (cx, cy), (w, h), angle = rect
    #         #     box_corners = cv2.boxPoints(rect)
    #         # except AssertionError as e:
    #         #     self.get_logger().info('Unable to calculate minimum area rectangle', throttle_duration_sec=1)
    #         #     angle = None
    #         #     box_corners = None
    
    #         # display the mask, object pixel centroid, and min area rect
    #         if v is not None:
    #             mask_img = 0.5 * mask_obj
    #             mask_img[v,u] = 1.0
    #             # corners = np.int32(box_corners).reshape((-1, 1, 2))
    #             # cv2.polylines(mask_img, [corners], isClosed=True, color=1, thickness=1)
    #         else:
    #             mask_img = 0 * mask_obj
    #         cv2.imshow('Detected Object Mask', (mask_img * 255).astype(np.uint8))
    
    #         # calculate bounding box pixel positions
    #         if v is not None:
    #             # TODO
    #             pass
    #         else:
    #             pass

    def pixel_centroid(self, mask: NDArray) -> Tuple[int|None, int|None]:
        """
        Based on a mask of 0 vs non-zero values, find the average activated
        pixel location and return its v, u coordinates in the mask.
        """
        idxs_obj = np.nonzero(mask) # tuple of arrays
        if len(idxs_obj[0] > 0):
            vf, uf = np.mean(idxs_obj, axis=1) # float pixel position
            v, u = int(vf), int(uf) # closest real pixel position
        else:
            v, u = None, None
        return v, u
    
def main():
    rclpy.init()
    node = PointInspector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()