import rclpy
from std_msgs.msg import String
import os

def update_terminal(msg: String) -> None:
    os.subprocess.run("cls" if os.name == "nt" else "clear", shell=True)
    print(f'teleop mode: {msg.data}', flush=True)

def main() -> None:
    print('Waiting for mode message...')
    rclpy.init()
    node = rclpy.create_node('teleop_mode_terminal')
    node.create_subscription(String, 'mode', update_terminal, 10)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()