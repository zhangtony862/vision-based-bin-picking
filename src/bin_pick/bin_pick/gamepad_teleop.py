from sensor_msgs.msg import Joy

class TeleopController:
    def __init__(self, node, servo):
        self.servo = servo
        self.node = node
        
        # Subscribe to joystick
        node.create_subscription(
            Joy, "/joy", self.joy_callback, 10
        )
    
    def joy_callback(self, msg):
        # Map joystick axes to velocities
        # Assumes standard gamepad layout
        linear_x = msg.axes[1] * 0.1   # Left stick Y
        linear_y = msg.axes[0] * 0.1   # Left stick X
        linear_z = msg.axes[4] * 0.1   # Right stick Y
        angular_z = msg.axes[3] * 0.3  # Right stick X
        
        self.servo(
            linear=(linear_x, linear_y, linear_z),
            angular=(0.0, 0.0, angular_z),
        )