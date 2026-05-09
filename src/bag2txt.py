import rosbag

import matplotlib.pyplot as plt


import numpy as np
import os

BAG_PATH_LIST = [
    '/home/xuminghao/xmh_ws/rl_deployment/data_process/dongbu_bag/20260204-1.bag',
    '/home/xuminghao/xmh_ws/rl_deployment/data_process/dongbu_bag/20260204-2.bag',
    '/home/xuminghao/xmh_ws/rl_deployment/data_process/dongbu_bag/baseline0204.bag',
    '/home/xuminghao/xmh_ws/rl_deployment/data_process/dongbu_bag/noAD.bag',
    '/home/xuminghao/xmh_ws/rl_deployment/data_process/dongbu_bag/noTS0204.bag',
]
JOINT_NUM = 10


def quat_to_rpy(q, degrees: bool = False):
    """
    Convert quaternion to Euler angles (roll, pitch, yaw) using ZYX convention (yaw-pitch-roll).
    Assumes quaternion q is [w, x, y, z].

    Returns:
        roll, pitch, yaw (in radians by default; degrees if degrees=True)
    """
    w, x, y, z = q

    # Roll (x-axis rotation)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # Pitch (y-axis rotation)
    sinp = 2.0 * (w * y - z * x)
    # Clamp to handle numerical errors near |sinp|=1
    sinp = np.clip(sinp, -1.0, 1.0)
    pitch = np.arcsin(sinp)

    # Yaw (z-axis rotation)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    if degrees:
        return np.degrees([roll, pitch, yaw])
    return roll, pitch, yaw

# 一个bag中的数据集合
class Data:
    def __init__(self):
        self.bag_name = ""
        self.rl_cmd_stamps = []
        # RLCommand
        self.des_motor_pos = []
        # imu
        self.imu_stamps = []
        self.imu_angular_vel = []
        self.imu_orientation = []
        # motor state
        self.motor_state_stamps = []
        self.joint_pos = []
        self.joint_vel = []
        # joycmd
        self.joy_cmd_stamps = []
        self.joy_robot_state = []
        self.joy_v_cmd = []
        
class Bag2Txt:
    def __init__(self, bag_path_list=BAG_PATH_LIST):
        
        self.bag_path_list = bag_path_list
        
    def process(self):
        
        self._read_bag()
        
        self._generate_txt()
        
    def _generate_txt(self):
        """
        不做时间对齐，直接按 Data 的结构把所有数据写到 txt：
        - 4 列时间戳分别是：rl_cmd_stamp, imu_stamp, motor_state_stamp, joy_cmd_stamp
        - 每一行 i 对应各自列表的第 i 个元素（如果某个列表更短则该块写 NaN / -1）
        - 列顺序固定，方便后续用 numpy/pandas 读
        """
        import os
        import numpy as np

        if not hasattr(self, "total_data") or len(self.total_data) == 0:
            raise RuntimeError("self.total_data 为空，请先调用 _read_bag()")

        # 预先定义每块数据的维度（与 Data 结构一致）
        J = JOINT_NUM

        # header
        header_cols = []
        header_cols += ["rl_cmd_stamp"] + [f"des_motor_pos_{k}" for k in range(J)]
        header_cols += ["imu_stamp"] + ["imu_wx", "imu_wy", "imu_wz"] + ["imu_roll", "imu_pitch", "imu_yaw"]
        header_cols += ["motor_state_stamp"] + [f"joint_pos_{k}" for k in range(J)] + [f"joint_vel_{k}" for k in range(J)]
        header_cols += ["joy_cmd_stamp"] + ["joy_robot_state"] + ["joy_vx", "joy_vy", "joy_wz"]
        header = self.delimiter.join(header_cols) if hasattr(self, "delimiter") else "\t".join(header_cols)
        delim = self.delimiter if hasattr(self, "delimiter") else "\t"

        for data in self.total_data:
            bag_path = data.bag_name
            # 输出路径：默认 bag 同目录
            out_dir = self.out_dir if hasattr(self, "out_dir") and self.out_dir is not None else os.path.dirname(bag_path)
            os.makedirs(out_dir, exist_ok=True)
            bag_name = data.bag_name if getattr(data, "bag_name", "") else os.path.splitext(os.path.basename(bag_path))[0]
            out_path = os.path.join(out_dir, f"{bag_name}.txt")

            # 转 numpy（可能为空）
            rl_t = np.asarray(data.rl_cmd_stamps, dtype=np.float64)
            rl_des = np.asarray(data.des_motor_pos, dtype=np.float64) if len(data.des_motor_pos) else np.empty((0, J), dtype=np.float64)

            imu_t = np.asarray(data.imu_stamps, dtype=np.float64)
            imu_w = np.asarray(data.imu_angular_vel, dtype=np.float64) if len(data.imu_angular_vel) else np.empty((0, 3), dtype=np.float64)
            imu_rpy = np.asarray(data.imu_orientation, dtype=np.float64) if len(data.imu_orientation) else np.empty((0, 3), dtype=np.float64)

            ms_t = np.asarray(data.motor_state_stamps, dtype=np.float64)
            jpos = np.asarray(data.joint_pos, dtype=np.float64) if len(data.joint_pos) else np.empty((0, J), dtype=np.float64)
            jvel = np.asarray(data.joint_vel, dtype=np.float64) if len(data.joint_vel) else np.empty((0, J), dtype=np.float64)

            joy_t = np.asarray(data.joy_cmd_stamps, dtype=np.float64)
            joy_state = np.asarray(data.joy_robot_state, dtype=np.float64) if len(data.joy_robot_state) else np.empty((0,), dtype=np.float64)
            joy_cmd = np.asarray(data.joy_v_cmd, dtype=np.float64) if len(data.joy_v_cmd) else np.empty((0, 3), dtype=np.float64)

            # 行数：四个 topic 的最大长度（不对齐，仅并排写）
            n = max(rl_t.size, imu_t.size, ms_t.size, joy_t.size)
            if n == 0:
                print(f"[WARN] {bag_name}: 所有数据为空，跳过生成 txt")
                continue

            # 每行总列数：
            # RL: 1 + J
            # IMU: 1 + 3 + 3
            # MS: 1 + J + J
            # JOY: 1 + 1 + 3
            total_cols = (1 + J) + (1 + 3 + 3) + (1 + J + J) + (1 + 1 + 3)

            mat = np.full((n, total_cols), np.nan, dtype=np.float64)

            # 逐块填充
            col = 0

            # RL block
            if rl_t.size:
                mat[:rl_t.size, col] = rl_t
            col += 1
            if rl_des.shape[0]:
                mat[:rl_des.shape[0], col:col + J] = rl_des
            col += J

            # IMU block
            if imu_t.size:
                mat[:imu_t.size, col] = imu_t
            col += 1
            if imu_w.shape[0]:
                mat[:imu_w.shape[0], col:col + 3] = imu_w
            col += 3
            if imu_rpy.shape[0]:
                mat[:imu_rpy.shape[0], col:col + 3] = imu_rpy
            col += 3

            # MotorState block
            if ms_t.size:
                mat[:ms_t.size, col] = ms_t
            col += 1
            if jpos.shape[0]:
                mat[:jpos.shape[0], col:col + J] = jpos
            col += J
            if jvel.shape[0]:
                mat[:jvel.shape[0], col:col + J] = jvel
            col += J

            # Joy block
            if joy_t.size:
                mat[:joy_t.size, col] = joy_t
            col += 1

            # joy_state：缺失用 -1（比 NaN 更好区分离散状态）
            if joy_state.size:
                mat[:joy_state.size, col] = joy_state
            else:
                mat[:, col] = -1.0
            # 若部分行缺失，也填 -1
            if joy_state.size < n:
                mat[joy_state.size:, col] = -1.0
            col += 1

            if joy_cmd.shape[0]:
                mat[:joy_cmd.shape[0], col:col + 3] = joy_cmd
            col += 3

            # 写文件
            np.savetxt(
                out_path,
                mat,
                fmt="%.10f",
                delimiter=delim,
                header=header,
                comments=""
            )

            print(f"[OK] write: {out_path}  shape={mat.shape}")
    
    def _read_bag(self):
        self.total_data = []
        
        
        for bag_idx in range(len(self.bag_path_list)):
            bag_path = self.bag_path_list[bag_idx]
            bag = rosbag.Bag(bag_path)
            
            print(bag_path)
            with rosbag.Bag(bag_path) as bag:
                data = self._extract_data_from_bag(bag, bag_path)
            
            self.total_data.append(data)
                
    def _extract_data_from_bag(self, bag, bag_path):
        data = Data()
        data.bag_name = bag_path
        
        for topic, msg, t in bag.read_messages(topics=['/RLCommand', '/imu/data', '/jointState', '/robot_msgl/JoyCmd']):
            time = t.to_sec()
            
            if topic == '/imu/data':
                data.imu_stamps.append(time)
                angular_velocity = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
                q = (msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z)
                roll, pitch, yaw = quat_to_rpy(q)
                orientation = np.array([roll, pitch, yaw])
                
                data.imu_angular_vel.append(angular_velocity)
                data.imu_orientation.append(orientation)
                
            elif topic == '/jointState':
                data.motor_state_stamps.append(time)
                
                pos = np.zeros(JOINT_NUM)
                vel = np.zeros(JOINT_NUM)
                for i in range(JOINT_NUM):
                    pos[i] = msg.position[i]
                    vel[i] = msg.velocity[i]
                    
                data.joint_pos.append(pos)
                data.joint_vel.append(vel)
                
            elif topic == '/RLCommand':
                data.rl_cmd_stamps.append(time)
                
                curr_des_pos = np.zeros((JOINT_NUM))
                for i in range(JOINT_NUM):
                    curr_des_pos[i] = msg.DesMotorState[i].angle
                
                data.des_motor_pos.append(curr_des_pos)
                
            elif topic == '/robot_msgl/JoyCmd':
                data.joy_cmd_stamps.append(time)
                
                data.joy_robot_state.append(msg.RobotState)
                joy_cmd = np.array([msg.vx, msg.vy, msg.wz])
                data.joy_v_cmd.append(joy_cmd)
        
        return data    
