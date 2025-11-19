from rosbag2_reader_py import Rosbag2Reader
from nav_msgs.msg import Odometry
import numpy as np
from scipy.interpolate import interp1d
from rclpy.time import Time
from utils import mae, rmse
import matplotlib.pyplot as plt

path = "../../../rosbag2_2024_12_02-12_06_58"

reader = Rosbag2Reader(path)
topics = reader.all_topics
topics

time_gt = []
gt_data = []
time_odom = []
odom_data = []
time_ekf=[]
ekf_data=[]

for topic_name, msg, t in reader:
    if topic_name == "/ground_truth":
        time_gt.append(Time.from_msg(msg.header.stamp).nanoseconds)
        gt_data.append((msg.pose.pose.position.x, msg.pose.pose.position.y))
    elif topic_name == "/odom":
        time_odom.append(Time.from_msg(msg.header.stamp).nanoseconds)
        odom_data.append((msg.pose.pose.position.x, msg.pose.pose.position.y))
    elif topic_name == "/ekf":
        time_ekf.append(Time.from_msg(msg.header.stamp).nanoseconds)
        ekf_data.append((msg.pose.pose.position.x, msg.pose.pose.position.y))

time_gt = np.array(time_gt)
gt_data = np.array(gt_data)
time_odom = np.array(time_odom)
odom_data = np.array(odom_data)
time_ekf=np.array(time_ekf)
ekf_data=np.array(ekf_data)

#faccio partire da zero
print(f'ekf(0) = {time_ekf[0]}')
print(f'gt(0) = {time_gt[0]}')

time_gt=time_gt-time_gt[0]
time_ekf=time_ekf-time_ekf[0]

print(time_gt[0:5])
print(time_ekf[0:5])
print(f'time ekf-time_gt = {time_ekf[-1]-time_gt[-1]}')

# time_odom = time_odom-time_odom[0]

print(f"Ground truth points: {len(gt_data)}")
print(f"Odometry points: {len(odom_data)}")
print(f"Ekf points: {len(ekf_data)}")

gt_interpol = interp1d(time_gt, gt_data, axis=0, fill_value="extrapolate")
gt_data_interp = gt_interpol(time_ekf)

ekf_interpol = interp1d(time_ekf, ekf_data, axis=0, fill_value="extrapolated")
ekf_data_interp = ekf_interpol(time_gt)

# odom_interpol = interp1d(time_odom, odom_data, axis=0, fill_value="extrapolate")
# odom_data_interp = odom_interpol(time_ekf)


print(f"Interpolated ground truth points: {len(gt_data_interp)}")
#print(f"Interpolated odom points: {len(odom_data_interp)}")

#plots
# plt.plot(gt_data[:,0], gt_data[:,1], color="red")
# plt.title("Ground Truth")
# plt.xlabel("X")
# plt.ylabel("Y")
# plt.show()

# plt.plot(gt_data_interp[:,0], gt_data_interp[:,1], color="red")
plt.plot(gt_data[:,0], gt_data[:,1], color="red")
# plt.plot(odom_data_interp[:,0], odom_data_interp[:,1], color="red")
plt.title("Comparison ground_truth/ekf")
# plt.plot(ekf_data[:,0], ekf_data[:,1])
plt.plot(ekf_data_interp[:,0], ekf_data_interp[:,1])
plt.xlabel("X")
plt.ylabel("Y")
# plt.legend(["odom", "ekf"], loc='upper left')
plt.legend(["ground_truth", "ekf"], loc='upper right')
plt.show()

plt.plot(gt_data[:, 0], gt_data[:, 1], color = "red")
plt.plot(ekf_data[:, 0], ekf_data[:, 1], color = "blue")
plt.title("Original data")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend(["ground_truth", "ekf"], loc='upper right')
plt.show()
# print(f"time EKF: {time_ekf}")
# print(f"gt_time: {time_gt}")
# print(f"odom_time: {time_odom}")
# print(gt_data[:,0])
# print(type(gt_data))





#MAE
MAE1=np.mean(np.linalg.norm(ekf_data - gt_data_interp, axis=1), axis=0)
# print(f"Mean Absolute Error: {MAE1}")
# MAE2=mae(ekf_data-gt_data_interp)
MAE2 = mae(ekf_data_interp-gt_data)
print(f"Mean Absolute Error: {MAE2}")

#RMSE
# RMSE=rmse(gt_data_interp, ekf_data)
RMSE=rmse(gt_data, ekf_data_interp)
print(f"Root Mean Square Error: {RMSE}")
