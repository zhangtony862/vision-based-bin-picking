import rclpy
from std_msgs.msg import String

rclpy.init()

node = rclpy.create_node('pick_terminal')
publisher = node.create_publisher(String, '/pick_terminal_command', 10)

# Add more commands here (move handled seperatly)
allowed_commands = [
    'pick',
    'set_ready',
    'ready',
    'set_drop',
    'drop',
    'stop',
    's',
    'open',
    'close',
    'vertical',
    'set_bin',
    'test',
]

print("================================")
print("       PICK COMMAND TERMINAL")
print("================================")
# print("Enter 'calibrate' to set the bin at the end_effector position.")
print("Enter 'set_ready' to set the ready position at the current robot position." \
    " Also sets drop position to ready.")
print("Enter 'ready' to move to the ready position.")
print("Enter 'set_drop' to set the drop position at the current robot position.")
print("Enter 'drop' to move to the drop position.")
print("Enter 'pick' to have the robot go to ready, grab the cube, drop it at the" \
    " drop position, then return to 'ready' position.")
print("Enter 'open' or 'close' to open and close the gripper.")
print("Enter 'vertical' to make the gripper go vertically down at the current " \
    "position.")
print("Enter 'set_bin' to show the robot where the bin calibration marker is")
print("Enter 'move x y z roll pitch yaw' to move the end effector by the specified amount.")
print("Enter 'stop' or 's' to stop the robot's motion (not guarenteed)." \
" Spamming may help.")
print("================================")

try:
    while True:
        user_input = input("Command: ").strip().lower()

        if (not user_input in allowed_commands) and user_input[:4] != 'move':
            print(f"Unknown command '{user_input}'. Enter a valid command.")
            continue

        msg = String()
        msg.data = user_input
        publisher.publish(msg)
        # Allow the message to be transmitted
        rclpy.spin_once(node, timeout_sec=0.1)
        print(f"{user_input} command published.")

except KeyboardInterrupt:
    print("\\nClosing terminal...")

finally:
    node.destroy_node()
    rclpy.shutdown()