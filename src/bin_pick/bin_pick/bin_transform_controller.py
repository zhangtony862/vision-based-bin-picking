import numpy as np
from scipy.spatial.transform import Rotation as R
from geometry_msgs.msg import TransformStamped
import rclpy
from rclpy.node import Node
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener, TransformBroadcaster

def pose_to_matrix(t):
    mat = np.eye(4)
    q = [t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]
    mat[:3, :3] = R.from_quat(q).as_matrix()
    mat[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
    return mat

def matrix_to_transform(mat, parent_frame, child_frame, stamp):
    msg = TransformStamped()
    msg.header.stamp = stamp
    msg.header.frame_id = parent_frame
    msg.child_frame_id = child_frame
    msg.transform.translation.x = float(mat[0, 3])
    msg.transform.translation.y = float(mat[1, 3])
    msg.transform.translation.z = float(mat[2, 3])
    q = R.from_matrix(mat[:3, :3]).as_quat()
    msg.transform.rotation.x = float(q[0])
    msg.transform.rotation.y = float(q[1])
    msg.transform.rotation.z = float(q[2])
    msg.transform.rotation.w = float(q[3])
    return msg

class BinTransformController(Node):
    def __init__(self):
        super().__init__("bin_transform_controller")
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = TransformBroadcaster(self)

        # Replace with your initial static transform (x, y, z, roll, pitch, yaw)
        init_mat = np.eye(4)
        init_mat[:3, :3] = R.from_euler("xyz", [0.0, 0.0, 0.0]).as_matrix()
        init_mat[:3, 3] = [0.5, 0.0, 0.0]
        self.active_mat = init_mat

        self.set_bin_service = self.create_service(Trigger, "set_bin_from_tool_flipped", self.on_command)
        self.timer = self.create_timer(0.02, self.publish_tf)

    def on_command(self, request, response):
        self.get_logger().info('set_bin service command reached.')
        try:
            tf_msg = self.tf_buffer.lookup_transform(
                "bin_base_link", "tool_frame", rclpy.time.Time()
            )
        except Exception as exc:
            response.success = False
            response.message = f"TF lookup failed: {exc}"
            return response

        t_bin_to_tool = pose_to_matrix(tf_msg.transform)
        # t_tool_to_bin = np.linalg.inv(t_bin_to_tool)

        flip_180 = np.eye(4)
        # Flip 180 deg around X; change to [0.0, np.pi, 0.0] if flipping around Y
        flip_180[:3, :3] = R.from_euler("xyz", [np.pi, 0.0, 0.0]).as_matrix()

        self.active_mat = t_bin_to_tool @ flip_180
        response.success = True
        response.message = "Updated base_link -> bin_base_link from inverted tool transform"
        return response

    def publish_tf(self):
        msg = matrix_to_transform(
            self.active_mat, "base_link", "bin_base_link", self.get_clock().now().to_msg()
        )
        self.tf_broadcaster.sendTransform(msg)


def main():
    rclpy.init()
    node = BinTransformController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()