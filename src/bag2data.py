# written by Xu Minghao, Buaa, MRRR
# date: 2026-01-26

import rosbag

import matplotlib.pyplot as plt


import numpy as np
import torch

import copy

# 注意,这里的BAG_PATH_LIST应该是一个二维数组,
# 第一维对应的是各个方法,第二维是各个方法得到的实验数据
BAG_PATH_LIST = [
            ####
            # [# 只使用armature\damping随机化的实验 (好像是0907的实验结果) 260127 
                
            #     "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data_0907_1.bag",
            #     "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/260127_T4.bag",
                
            # ],
            [
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_T1.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_T2.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_T3.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_T5.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_T6.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_T7.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_T8.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_T9.bag",
            ],
            # [
            #     "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data_0907_1.bag",
            #     "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data0907_T2.bag",
            #     "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data0907_T3.bag",
            #     "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data0907_T4.bag",  
            # ],
            ####
            [ # 有ad，无TS 260128
                
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_T1.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_T2.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_T3.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_T5.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_T6.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_T7.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_T8.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_T9.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_T10.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_T4.bag", 
            ],
            
            # [ # 有ad，无ad随机化，无TS 260126 260127_3 这部分训练的时候开了对称
            #     "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_3_T1.bag",
            #     "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_3_T2.bag",
            #     "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_3_T3.bag",
            # ],
            [# 有TS，没AD 260125————这里先复制上面的实验数据
                # "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_2_T1.bag",
                # "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_2_T2.bag",
                # "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_2_T3.bag",
                
                # "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_2_T4.bag",
                # "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_2_T5.bag",
                
                # "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_2_T6.bag",
                # "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_2_T7.bag",
                # "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_2_T8.bag",
                
                # "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_2_T9.bag",
                # "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_2_T10.bag",
                
                # 这部分260128_2 把对称关了
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_2_T1.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_2_T2.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_2_T3.bag",
                
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_2_T4.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_2_T5.bag",
                # "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_2_T6.bag", # 坏包
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_2_T7.bag",
                # "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_2_T8.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_2_T9.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260128_2_T10.bag",
            ],
            [ # base: 无ad，无TS 260126-3 260127-4
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/base_data.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/base_data2.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/base_data3.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260126_3.bag",
             # base
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_4_T1.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_4_T2.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_4_T3.bag",
                "/home/xuminghao/xmh_ws/rl_deployment/data_process/bag/data260127_4_T4.bag",
            ],
            
            ]
JOINT_NUM = 10

STOP_TIME = 10.0

from scipy.signal import butter, filtfilt

def lowpass_filter(data, fs, cutoff, order=4):
    """
    data: (T,) numpy array
    fs: sampling frequency [Hz]
    cutoff: cutoff frequency [Hz]
    """
    b, a = butter(order, cutoff / (fs / 2), btype='low')
    return filtfilt(b, a, data)

def estimate_fs(t):
    dt = np.mean(np.diff(t))
    return 1.0 / dt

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
    

class DataExtractor:
    def __init__(self, bag_file_path_list=BAG_PATH_LIST):
        
        self.bag_file_path_list = bag_file_path_list
        
        self.total_data = []
    
        self._data_init()
    # 
    def _data_init(self):
        
        for method_idx in range(len(self.bag_file_path_list)):
            self.total_data.append([])
            method_bag_list = self.bag_file_path_list[method_idx]
            
            for bag_idx in range(len(method_bag_list)):
                bag_path = method_bag_list[bag_idx]
                bag = rosbag.Bag(bag_path)
                
                print(bag_path)
                data = self._extract_data_from_bag(bag, bag_path)
                self.total_data[-1].append(data)
        
        self.print_data_size()
        self._data_process_2_nparray()
    
    def print_data_size(self):
        print("方法数量：{}".format(len(self.total_data)))
        for i in range(len(self.total_data)):
            print("方法{} 中bag数量: {}".format(i+1, len(self.total_data[i])))
            for j in range(len(self.total_data[i])):
                print("bag名:{}".format(self.total_data[i][j].bag_name))
                print("方法{} rl_cmd_stamps数据长度:{}".format(i+1, len(self.total_data[i][j].rl_cmd_stamps)))
                print("方法{} imu_stamps数据长度:{}".format(i+1, len(self.total_data[i][j].imu_stamps)))
                print("方法{} motor_state_stamps数据长度:{}".format(i+1, len(self.total_data[i][j].motor_state_stamps)))
        
        
    def _extract_data_from_bag(self, bag, bag_path):
        # 初始化存储数据的变量
        data = Data()
        data.bag_name = bag_path

        rl_start_flag = False
        rl_end_flag = False
        
        for topic, msg, t in bag.read_messages(topics=['/RLCommand']):

            if not rl_start_flag and msg.Robot_State==2:
                rl_start_time = t.to_sec()
                rl_start_flag = True
            
            if not rl_end_flag and rl_start_flag and \
                (msg.Robot_State != 2 or t.to_sec() - rl_start_time > STOP_TIME):
                rl_end_time = t.to_sec()
                rl_end_flag = True
            
            if rl_start_flag and not rl_end_flag and msg.Robot_State==2:
                time = t.to_sec() - rl_start_time

                data.rl_cmd_stamps.append(time)
                
                curr_des_pos = np.zeros((JOINT_NUM))
                for i in range(JOINT_NUM):
                    curr_des_pos[i] = msg.DesMotorState[i].angle
                
                data.des_motor_pos.append(curr_des_pos)

    
        for topic, msg, t in bag.read_messages(topics=['/imu/data', '/jointState']):
            time = t.to_sec()
            if time < rl_start_time or time > rl_end_time:
                continue
            
            if topic == '/imu/data':
                data.imu_stamps.append(time-rl_start_time)
                
                angular_velocity = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
                q = (msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z)
                roll, pitch, yaw = quat_to_rpy(q)
                orientation = np.array([roll, pitch, yaw])
                
                data.imu_angular_vel.append(angular_velocity)
                data.imu_orientation.append(orientation)
            
            elif topic == '/jointState':
                data.motor_state_stamps.append(time-rl_start_time)
                
                pos = np.zeros(JOINT_NUM)
                vel = np.zeros(JOINT_NUM)
                for i in range(JOINT_NUM):
                    pos[i] = msg.position[i]
                    vel[i] = msg.velocity[i]
                    
                data.joint_pos.append(pos)
                data.joint_vel.append(vel)
                
        return data
                
    def _data_process_2_nparray(self):
        
        for i in range(len(self.total_data)):
            for j in range(len(self.total_data[i])): # 遍历第i个方法的所有bag
        
                self.total_data[i][j].rl_cmd_stamps = np.array(self.total_data[i][j].rl_cmd_stamps)
                self.total_data[i][j].des_motor_pos = np.array(self.total_data[i][j].des_motor_pos)
                
                self.total_data[i][j].imu_stamps = np.array(self.total_data[i][j].imu_stamps)
                self.total_data[i][j].imu_angular_vel = np.array(self.total_data[i][j].imu_angular_vel)
                self.total_data[i][j].imu_orientation = np.array(self.total_data[i][j].imu_orientation)
                
                self.total_data[i][j].motor_state_stamps = np.array(self.total_data[i][j].motor_state_stamps)
                self.total_data[i][j].joint_pos = np.array(self.total_data[i][j].joint_pos)
                self.total_data[i][j].joint_vel = np.array(self.total_data[i][j].joint_vel)
    
    ####################################################################
    # 这里面会计算RMS.画RMS前,要把数据处理成二维列表的形式[[]], 
    # 最里面的list表示单个方法每次实验得到的RMS, 最外面的list对应各个方法
    def plot_box_data(self):
        # 先可视化关节速度——先注释，这是单bag的vel可视化
        # self.show_vel()
        plt.figure() # figsize=(12, 8))
        # 计算各关节RMS
        method_level_rms_data = self.cal_joint_vel_RMS()
        print("关节角速度RMS:{}".format(method_level_rms_data))
        self.plot_box_pic(method_level_rms_data, 'Joint velocity RMS','rad/s', 1,3,1)
        
        
        # 计算各关节action RMS
        action_rms = self.cal_joint_action_RMS()
        print("关节action RMS:{}".format(action_rms))
        self.plot_box_pic(action_rms, 'Joint action RMS','rad', 1,3,2)
        # 计算触地
        
        # 可视化机身平稳性
        # self.show_body_stability()
        # 计算机身角速度RMS
        omega_rms = self.cal_base_omega_RMS()
        # 使用原始字符串避免转义问题
        self.plot_box_pic(omega_rms, r'Base angular velocity $\omega_x$ & $\omega_y$ RMS', 'rad/s', 1, 3, 3)
        
        print("机身角速度 RMS:{}".format(omega_rms))
        
        # 机身姿态波动幅度(peak-to-peak)
        # orientation_rms = self.cal_base_orientation_RMS() #cal_p2p(self.data.imu_orientation)
        # self.plot_box_pic(orientation_rms, 'base theta x/y RMS', 2,2,4)
        # print("机身姿态波动幅度 {}".format(average_p2p))
        # 高频
        
        plt.show()
    
    def plot_time_data(self):
        
        # 找最稳的full
        min_metric = 99999.0
        for i in range(len(self.total_data[0])):
            data = self.total_data[0][i]
            metirc = np.max(data.imu_angular_vel[:,0]) - np.min(data.imu_angular_vel[:,0]) + \
                    np.max(data.imu_angular_vel[:,1]) - np.min(data.imu_angular_vel[:,1]) + \
                    np.max(data.imu_orientation[:,0]) - np.min(data.imu_orientation[:,0]) + \
                    np.max(data.imu_orientation[:,1]) - np.min(data.imu_orientation[:,1])
            if metirc < min_metric:
                min_metric = metirc
                full_method_data = data
                print(i)
        # 找最差的base
        max_metric = 0.0
        for i in range(len(self.total_data[-1])):
            data = self.total_data[-1][i]
            metirc = np.max(data.imu_angular_vel[:,0]) - np.min(data.imu_angular_vel[:,0]) + \
                    np.max(data.imu_angular_vel[:,1]) - np.min(data.imu_angular_vel[:,1]) + \
                    np.max(data.imu_orientation[:,0]) - np.min(data.imu_orientation[:,0]) + \
                    np.max(data.imu_orientation[:,1]) - np.min(data.imu_orientation[:,1])
            if metirc > max_metric:
                max_metric = metirc
                base_method_data = data
                print(i)
        
        # 滤波
        # sampling frequency
        fs_full = estimate_fs(full_method_data.imu_stamps)
        fs_base = estimate_fs(base_method_data.imu_stamps)

        # angular velocity (wx, wy)
        full_wx = lowpass_filter(full_method_data.imu_angular_vel[:, 0], fs_full, cutoff=8.0)
        full_wy = lowpass_filter(full_method_data.imu_angular_vel[:, 1], fs_full, cutoff=8.0)

        base_wx = lowpass_filter(base_method_data.imu_angular_vel[:, 0], fs_base, cutoff=8.0)
        base_wy = lowpass_filter(base_method_data.imu_angular_vel[:, 1], fs_base, cutoff=8.0)

        # orientation (roll, pitch)
        full_roll = lowpass_filter(full_method_data.imu_orientation[:, 0], fs_full, cutoff=5.0)
        full_pitch = lowpass_filter(full_method_data.imu_orientation[:, 1], fs_full, cutoff=5.0)

        base_roll = lowpass_filter(base_method_data.imu_orientation[:, 0], fs_base, cutoff=5.0)
        base_pitch = lowpass_filter(base_method_data.imu_orientation[:, 1], fs_base, cutoff=5.0)

        # 画图
        plt.figure(figsize=(10, 6))

        plt.subplot(2, 2, 1)
        plt.plot(base_method_data.imu_stamps, base_wx, 'b', label='Baseline')
        plt.plot(full_method_data.imu_stamps, full_wx, 'r', label='Proposed')
        plt.title('Base angular velocity $\omega_x$')
        plt.grid(True)
        plt.legend()

        plt.subplot(2, 2, 2)
        plt.plot(base_method_data.imu_stamps, base_wy, 'b', label='Baseline')
        plt.plot(full_method_data.imu_stamps, full_wy, 'r', label='Proposed')
        plt.title('Base angular velocity $\omega_y$')
        plt.grid(True)
        plt.legend()

        plt.subplot(2, 2, 3)
        plt.plot(base_method_data.imu_stamps, base_roll, 'b', label='Baseline')
        plt.plot(full_method_data.imu_stamps, full_roll, 'r', label='Proposed')
        plt.title('Base roll angle')
        plt.grid(True)
        plt.legend()

        plt.subplot(2, 2, 4)
        plt.plot(base_method_data.imu_stamps, base_pitch, 'b', label='Baseline')
        plt.plot(full_method_data.imu_stamps, full_pitch, 'r', label='Proposed')
        plt.title('Base pitch angle')
        plt.grid(True)
        plt.legend()

        plt.legend()
        plt.tight_layout()
        plt.show()
    ####################################################################

    # array是1维list[], 元素是2维np array
    # 目的是把total_data中joint_vel相关的数据直接处理成能够用box_plot画图的程度
    # method_level_rms_data: 用于比较各个方法的关节平顺度，需要的数据是[[bag0 rms, bag1 rms,...],[bag0 rms, bag1 rms...]]
    def cal_joint_vel_RMS(self):
        method_level_rms_data = []
        
        method_num = len(self.total_data)
        for i in range(method_num):
            method_level_rms_data.append([])
            for j in range(len(self.total_data[i])): # 遍历第i个方法的所有bag
                bag_rms = self._cal_rms(self.total_data[i][j].joint_vel)
                method_level_rms_data[-1].append(bag_rms)
            
        return method_level_rms_data
    
    def cal_joint_action_RMS(self):
        method_level_rms_data = []
        
        method_num = len(self.total_data)
        for i in range(method_num):
            method_level_rms_data.append([])
            for j in range(len(self.total_data[i])): # 遍历第i个方法的所有bag
                bag_rms = self._cal_rms(self.total_data[i][j].des_motor_pos)
                method_level_rms_data[-1].append(bag_rms)
            
        return method_level_rms_data    
    
    def cal_base_omega_RMS(self):
        method_level_rms_data = []
        
        method_num = len(self.total_data)
        for i in range(method_num):
            method_level_rms_data.append([])
            for j in range(len(self.total_data[i])): # 遍历第i个方法的所有bag
                bag_rms = self._cal_rms(self.total_data[i][j].imu_angular_vel[:,:2])
                method_level_rms_data[-1].append(bag_rms)
            
        return method_level_rms_data    
    
    def cal_base_orientation_RMS(self):
        method_level_rms_data = []
        
        method_num = len(self.total_data)
        for i in range(method_num):
            method_level_rms_data.append([])
            for j in range(len(self.total_data[i])): # 遍历第i个方法的所有bag
                bag_rms = self._cal_rms(self.total_data[i][j].imu_orientation[:,:2])
                method_level_rms_data[-1].append(bag_rms)
            
        return method_level_rms_data    
          
    # 计算单个bag的rms，这个array应该是2维np.array, time * joint
    def _cal_rms(self, array):
        bag_rms = 0
        for joint_idx in range(array.shape[-1]):
        
            curr_joint_traj = array[:, joint_idx] # 第j个关节的速度轨迹
            curr_joint_rms = np.sqrt(np.mean(np.square(curr_joint_traj)))
                
            bag_rms += curr_joint_rms
        
        bag_rms /= array.shape[-1]
            
        return bag_rms
        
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
        
    def plot_box_pic(self, data, title,ylabel, row, col, idx): #, categories, group_labels):
        positions = []
        for i in range(len(data)):
            positions.append(i+1)
            
        # print(positions)
        # data[0] = np.random.normal(100, 10, 100)
        # data[1] = np.random.normal(100, 10, 100)
        # print(data)
        
        
        plt.subplot(row, col, idx)
        bp = plt.boxplot(data, positions=positions,
                    patch_artist=True,
                    widths=0.6)
        for b in bp["boxes"]:
            b.set_alpha(0.4)      # 箱体透明一点
            b.set_zorder(1)
        
        # 散点图
        for i, vals in enumerate(data):
            vals = np.asarray(vals)
            if vals.size == 0:
                continue
            # x = np.ones(len(vals)) * positions[i]
            x = positions[i] + 0.05*np.random.randn(vals.size)
            plt.scatter(x, vals, alpha=0.9)
    
        # # 设置颜色
        # colors = ['lightblue', 'lightgreen'] * len(categories)
        # for patch, color in zip(bp['boxes'], colors):
        #     patch.set_facecolor(color)

        # # 设置x轴标签
        plt.xticks([1,2,3,4], ['A', 'B', 'C', 'D'])
        plt.title(title, fontsize=14)
        # plt.xlabel('Method')
        plt.ylabel(ylabel)

        # # 添加图例
        # from matplotlib.patches import Patch
        # legend_elements = [Patch(facecolor='lightblue', label='子类A'),
        #                 Patch(facecolor='lightgreen', label='子类B')]
        # plt.legend(handles=legend_elements, loc='upper right')

        plt.grid(True, alpha=0.3)
        
    