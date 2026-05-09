import rosbag

import matplotlib.pyplot as plt


import numpy as np
import torch

# 注意,这里的BAG_PATH_LIST应该是一个二维数组,
# 第一维对应的是各个方法,第二维是各个方法得到的实验数据
BAG_PATH_LIST = [
            [# 只使用armature\damping随机化的实验
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/walk_only_ad_1.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/walk_only_ad_2.bag",
            ],
            [# 这里先复制上面的实验数据
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/walk_only_ad_1.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/walk_only_ad_2.bag",
            ],
            ]
JOINT_NUM = 10

STOP_TIME = 4.0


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

class Data:
    rl_cmd_stamps = []
    # RLCommand
    des_motor_pos = []
    # imu
    imu_stamps = []
    imu_angular_vel = []
    imu_orientation = []
    # motor state
    motor_state_stamps = []
    joint_pos = []
    joint_vel = []
    
    def length(self):
        return ((self.rl_cmd_stamps.shape),
                (self.des_motor_pos.shape),
                
                (self.imu_stamps.shape), 
                (self.imu_angular_vel.shape), 
                (self.imu_orientation.shape),
                
                (self.motor_state_stamps.shape),
                (self.joint_pos.shape),
                (self.joint_vel.shape))

class DataExtractor:
    def __init__(self, bag_file_path_list=BAG_PATH_LIST):
        
        self.count = 0
        self.time = 0.0
        self.bag_file_path_list = bag_file_path_list
        
        self._data_init()
    
    # 
    def _data_init(self):
        
        self.total_data = []
        for method_idx in range(len(self.bag_file_path_list)):
            self.total_data.append([])
            
            for bag_idx in range(len(self.bag_file_path_list)):
                bag = rosbag.Bag(self.bag_file_path_list[bag_idx])
                
                # 初始化存储数据的变量
                data = Data()

                rl_start_flag = False
                rl_end_flag = False
                
                data.rl_cmd_stamps.append([])
                data.des_motor_pos.append([])
                data.imu_stamps.append([])
                data.imu_angular_vel.append([])
                data.imu_orientation.append([])
                data.motor_state_stamps.append([])
                data.joint_pos.append([])
                data.joint_vel.append([])
                
                for topic, msg, t in bag:
                    
                    if topic == '/RLCommand':

                        if not rl_start_flag and msg.Robot_State==2:
                            rl_start_time = t.to_sec()
                            rl_start_flag = True
                        
                        if not rl_end_flag and rl_start_flag and \
                            (msg.Robot_State != 2 or t.to_sec() - rl_start_time > STOP_TIME):
                            rl_end_time = t.to_sec()
                            rl_end_flag = True
                        
                        if rl_start_flag and not rl_end_flag and msg.Robot_State==2:
                            time = t.to_sec() - rl_start_time

                            self.data.rl_cmd_stamps[-1].append(time)
                            
                            curr_des_pos = np.zeros((JOINT_NUM))
                            for i in range(JOINT_NUM):
                                curr_des_pos[i] = msg.DesMotorState[i].angle
                            
                            self.data.des_motor_pos[-1].append(curr_des_pos)

                print("rl_start_time {}".format(rl_start_time))
                print("rl_end_time {}".format(rl_end_time))
            
                for topic, msg, t in bag:
                    time = t.to_sec()
                    if time < rl_start_time or time > rl_end_time:
                        continue
                    
                    if topic == '/imu/data':
                        self.data.imu_stamps[-1].append(time-rl_start_time)
                        
                        angular_velocity = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
                        q = (msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z)
                        roll, pitch, yaw = quat_to_rpy(q)
                        orientation = np.array([roll, pitch, yaw])
                        
                        self.data.imu_angular_vel[-1].append(angular_velocity)
                        self.data.imu_orientation[-1].append(orientation)
                    
                    elif topic == '/jointState':
                        self.data.motor_state_stamps[-1].append(time-rl_start_time)
                        
                        pos = np.zeros(JOINT_NUM)
                        vel = np.zeros(JOINT_NUM)
                        for i in range(JOINT_NUM):
                            pos[i] = msg.position[i]
                            vel[i] = msg.velocity[i]
                            
                        self.data.joint_pos[-1].append(pos)
                        self.data.joint_vel[-1].append(vel)
                    
        self._data_process_2_nparray()
                
    def _data_process_2_nparray(self):
        
        for i in range(len(BAG_PATH_LIST)):
            self.data.rl_cmd_stamps[i] = np.array(self.data.rl_cmd_stamps[i])
            self.data.des_motor_pos[i] = np.array(self.data.des_motor_pos[i])
            
            self.data.imu_stamps[i] = np.array(self.data.imu_stamps[i])
            self.data.imu_angular_vel[i] = np.array(self.data.imu_angular_vel[i])
            self.data.imu_orientation[i] = np.array(self.data.imu_orientation[i])
            
            self.data.motor_state_stamps[i] = np.array(self.data.motor_state_stamps[i])
            self.data.joint_pos[i] = np.array(self.data.joint_pos[i])
            self.data.joint_vel[i] = np.array(self.data.joint_vel[i])
    
    # 这里面会计算RMS.画RMS前,要把数据处理成二维列表的形式[[]], 
    # 最里面的list表示单个方法每次实验得到的RMS, 最外面的list对应各个方法
    def plot_data(self):
        # 先可视化关节速度——先注释，这是单bag的vel可视化
        # self.show_vel()
        
        # 计算各关节RMS
        bag_level_joint_vel_rms, joint_level_joint_vel_rms = self.cal_RMS(self.data.joint_vel)
        print("关节角速度RMS:{}".format(bag_level_joint_vel_rms))
        
        self.plot_box_pic(bag_level_joint_vel_rms)
        self.plot_box_pic(joint_level_joint_vel_rms)
        
        # 计算各关节action RMS
        action_rms,_ = self.cal_RMS(self.data.des_motor_pos)
        print("关节action RMS:{}".format(action_rms))
        
        # 计算触地
        
        # 可视化机身平稳性
        # self.show_body_stability()
        # 计算机身角速度RMS
        omega_rms,_ = self.cal_RMS(self.data.imu_angular_vel)
        
        print("机身角速度 RMS:{}".format(omega_rms))
        
        # 机身姿态波动幅度(peak-to-peak)
        p2p = self.cal_p2p(self.data.imu_orientation)
        average_p2p = np.mean(p2p[:2])
        print("机身姿态波动幅度 {}".format(average_p2p))
        # 高频
        
        
    def show_vel(self):
        plt.figure()
        
        x_axis = self.data.motor_state_stamps
        
        # y_axis = self.data.joint_pos[:,0]
        for i in range(10):
            plt.subplot(2,5,i+1)
            plt.plot(x_axis, self.data.joint_vel[:,i])
        
        plt.show()
        
    # array是1维list[], 元素是2维np array
    def cal_RMS(self, array):
        bag_level_rms = [] # np.zeros(len(array))
        # joint_level_rms = []
        for i in range(len(array)): # 遍历包
            
            # joint_level_rms.append(np.zeros(array[0].shape[-1]))
            for j in range(array[i].shape[-1]): # 遍历包里各个关节
                curr_joint_traj = array[i][:, j] # 第j个关节的速度轨迹
                curr_joint_rms = np.square(curr_joint_traj)
                
                # joint_level_rms[-1][j] = curr_joint_rms
                
            bag_level_rms.append(np.mean(joint_level_rms[-1]))
            
        return bag_level_rms # , joint_level_rms
    
    def cal_p2p(self, array):
        res = np.zeros(array.shape[-1])
        
        for i in range(array.shape[-1]):
            a_max = np.max(array[:,i])
            a_min = np.min(array[:,i])
            
            res[i] = a_max - a_min
            
        return res

        
    def show_IMU_data(self):
        plt.figure()
        
        time = self.data.imu_stamps
        for i in range(6):
            plt.subplot(2,3,i+1)
            if i < 3:
                plt.plot(time, self.data.imu_angular_vel[:,i])
            else:
                plt.plot(time, self.data.imu_orientation[:,i-3])
        
        plt.show()
        
    def show_body_stability(self):
        self.show_IMU_data()
        
    def plot_box_pic(self, data): #, categories, group_labels):
        positions = []
        for i in range(len(data)):
            positions.append(i+1)
            
        # print(positions)
        # data[0] = np.random.normal(100, 10, 100)
        # data[1] = np.random.normal(100, 10, 100)
        # print(data)
        
        plt.figure(figsize=(12, 8))
        bp = plt.boxplot(data, positions=positions,
                    patch_artist=True,
                    widths=0.6)
        
        # # 设置颜色
        # colors = ['lightblue', 'lightgreen'] * len(categories)
        # for patch, color in zip(bp['boxes'], colors):
        #     patch.set_facecolor(color)

        # # 设置x轴标签
        # plt.xticks([1.5, 4.5, 7.5], categories)
        # plt.title('分组箱线图示例', fontsize=14)
        # plt.ylabel('数值')
        # plt.xlabel('类别')

        # # 添加图例
        # from matplotlib.patches import Patch
        # legend_elements = [Patch(facecolor='lightblue', label='子类A'),
        #                 Patch(facecolor='lightgreen', label='子类B')]
        # plt.legend(handles=legend_elements, loc='upper right')

        plt.grid(True, alpha=0.3)
        plt.show()
    