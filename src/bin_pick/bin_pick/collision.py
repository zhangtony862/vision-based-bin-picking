import xml.etree.ElementTree as ET
import xacro
import math
import rclpy
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject
from shape_msgs.msg import SolidPrimitive

def rpy_to_quat(roll, pitch, yaw):
    """
    return a quaternion describing a rotation parameterized in roll, pitch, and yaw.
    roll: rotation about ox
    pitch: rotation about oy
    yaw: rotation about oz
    """
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )

def compile_xacro_to_urdf_root(file_path: str, mappings: dict | None = None) -> ET.Element:
    """
    Load in a xacro file and run the substitutions to get plain urdf xml.
    """
    if file_path.endswith(".xacro") or file_path.endswith(".urdf.xacro"):
        # mappings corresponds to <xacro:arg name="..." default="..."/> in your xacro file
        doc = xacro.process_file(file_path, mappings=mappings or {})
        xml_string = doc.toxml()
        return ET.fromstring(xml_string)

    return ET.parse(file_path).getroot()

def parse_floats_attr(elem, attr="xyz") -> list[float]:
    """
    Parse the float values out of the attributes of an XML element
    elem: an xml element
    attr: name of the attribute of the element
    returns a list of floats parsed from the attribute
    """
    if elem is None or attr not in elem.attrib:
        raise ValueError(f"elem value '{elem}' invalid or doesn't contain attr '{attr}' as an attribute.")
        # return [0.0, 0.0, 0,0] # not doing this cause it seems like it would silently hide an error occuring
    return [float(v) for v in elem.attrib[attr].split()]

BoxData = tuple[ list[float], list[float], list[float] ]

class UrdfCollisionSpawner(Node):
    def __init__(self, planning_frame="world", obj_id="obstacle_bin"):

        super().__init__(node_name="bin_collision_spawner")

        self.declare_parameter('urdf_path', '/home/magtonius/Desktop/umn/csci5551/ros2_kortex_ws/src/bin_description/urdf/bin.urdf.xacro')
        self.urdf_path = self.get_parameter('urdf_path').get_parameter_value().string_value
        self.get_logger().info(f"Now attemping to load collision info from: '{self.urdf_path}'")
        
        self.planning_frame = planning_frame
        self.obj_id = obj_id

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.collision_publisher = self.create_publisher(CollisionObject, "/collision_object", 10)

        self.boxes_by_link = self._load_urdf_boxes(self.urdf_path)
        self.done = False
        self.timer = self.create_timer(0.5, self._try_publish)

    def _load_urdf_boxes(self, urdf_path, mappings=None) -> dict[str, list[BoxData]]:
        """
        Parses the collision boxes from an XML file and returns a dictionary keyed by
        link name and valued by a list of (size, xyz, rpy) tuples. Only works for boxes.
        (size, xyz, rpy) have the same meaning that they do in a urdf collision tag.
        urdf_path: the path to the urdf with the collision boxes.
        mappings: mappings for overriding xacro args
        """
        root = compile_xacro_to_urdf_root(urdf_path, mappings=mappings)
        result = {}
        for link in root.findall("link"):
            link_name = link.attrib.get("name")
            link_boxes = []
            for col in link.findall("collision"):
                box = col.find("geometry/box")
                if box is None or "size" not in box.attrib:
                    continue
                size = parse_floats_attr(box, attr='size')
                org = col.find('origin')
                xyz = parse_floats_attr(org, attr='xyz')
                rpy = parse_floats_attr(org, attr='rpy')
                link_boxes.append((size, xyz, rpy))
            if link_boxes:
                result[link_name] = link_boxes
        return result

    def _try_publish(self):
        """
        Callback function for collision publisher timer. Tries to publish the parsed collision boxes.
        If succeeds, sets self.done to True. If the frame transformations are not ready yet, does nothing.
        Errors if no boxes have been parsed.
        """
        if self.done:
            self.get_logger().warn("collision.py: This code should never run.")
            return
        if not self.boxes_by_link: # Activates if self.boxes_by_link is {}
            self.get_logger().error(f"_try_publish: No <collision><box> elements found in URDF at path: {self.urdf_path}.")
            raise ValueError(f"_try_publish: No <collision><box> elements found in URDF at path: {self.urdf_path}.")
        
        obj = CollisionObject()
        obj.header.frame_id = self.planning_frame
        obj.id = self.obj_id
        obj.operation = CollisionObject.ADD # TODO ???

        for link_name, boxes in self.boxes_by_link.items():
            if not self.tf_buffer.can_transform(
                self.planning_frame, link_name, rclpy.time.Time()
            ):
                self.get_logger().info(
                    f"Waiting for TF {self.planning_frame} -> {link_name}..."
                )
                return
            tf = self.tf_buffer.lookup_transform(
                self.planning_frame, link_name, rclpy.time.Time()
            )
            tx = tf.transform.translation.x
            ty = tf.transform.translation.y
            tz = tf.transform.translation.z
            # since none of my joints have rpy other than "0 0 0", i will not account for joint rotation

            for size, xyz, rpy in boxes:
                prim = SolidPrimitive()
                prim.type = SolidPrimitive.BOX
                prim.dimensions = size # [x, y, z]

                qx, qy, qz, qw = rpy_to_quat(*rpy)
                pose = Pose()
                # Note: For non-zero link rotations, compose TF + origin rotation properly
                pose.position.x = tx + xyz[0]
                pose.position.y = ty + xyz[1]
                pose.position.z = tz + xyz[2]
                pose.orientation.x = qx
                pose.orientation.y = qy
                pose.orientation.z = qz
                pose.orientation.w = qw

                obj.primitives.append(prim)
                obj.primitive_poses.append(pose)

        self.collision_publisher.publish(obj)
        self.get_logger().info(
            f"Published {len(obj.primitives)} collision boxes as '{self.obj_id}'"
        )
        self.done = True


def main():
    rclpy.init()
    node = UrdfCollisionSpawner(planning_frame="world") # urdf path is a ros2 parameter passed to the node
    while rclpy.ok() and not node.done:
        rclpy.spin_once(node, timeout_sec=0.2)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
            
