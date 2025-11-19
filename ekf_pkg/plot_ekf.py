import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
import matplotlib.pyplot as plt
import tf_transformations
import yaml
import numpy as np
from .plot_utils import plot_covariance
from functools import partial



class plot_ekf(Node):
    def __init__(self):
        super().__init__('plot_ekf')
        self.subscription_ekf = self.create_subscription(Odometry, '/ekf', partial(self.listener_callback, '/ekf'), 10)
        self.subscription_pred = self.create_subscription(Odometry, '/pred', partial(self.listener_callback, '/pred'), 10)
        self.subscription_odom = self.create_subscription(Odometry, '/odom', partial(self.listener_callback, '/odo'), 10)
        self.subscription_gt = self.create_subscription(Odometry, '/ground_truth', partial(self.listener_callback, '/ground_truth'), 10)

        self.ellipse_timer = 4.0  
        self.timer = self.create_timer(self.ellipse_timer, self.ellipse_creator)
        
        #self.timer = self.create_timer(0.2, self.listener_callback)

        self.fig, self.ax = plt.subplots(1, 2, figsize=(9, 4))

        self.states_ekf = []
        self.covariances_ekf =[]
        self.states_prev =[]
        self.covariances_prev =[]
        self.states_odom =[]
        self.covariances_odom =[]
        self.states_gt =[]
        self.covariances_gt = []

        self.ellipses_ekf = []
        self.ellipses_prev = []

    def listener_callback(self, topic_name, msg):
        self.get_logger().info(f"Ricevuto messaggio da {topic_name}")
        if topic_name == '/ekf':
            self.states_ekf, self.covariances_ekf = self.odometry_plot_data_estraction(msg, self.states_ekf, self.covariances_ekf)
        elif topic_name == '/pred':
            self.states_pred, self.covariances_pred = self.odometry_plot_data_estraction(msg, self.states_prev, self.covariances_prev)
        elif topic_name == '/odom':
            self.states_odom, self.covariances_odom = self.odometry_plot_data_estraction(msg, self.states_odom, self.covariances_odom)
        elif topic_name == '/ground_truth':
            self.states_gt, self.covariances_gt = self.odometry_plot_data_estraction(msg, self.states_gt, self.covariances_gt)

    def odometry_plot_data_estraction(self, msg, states, covariances):
        quat = [msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w]
        _, _, yaw = tf_transformations.euler_from_quaternion(quat)
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        states.append([x, y, yaw])
        covariance = np.array(msg.pose.covariance).reshape((6, 6))
        covariances.append(covariance[:2, :2])

        return states, covariances

    def ellipse_creator(self):
        if len(self.states_prev) < 1 or len(self.states_ekf) < 1:
            return  

        print(f'{self.covariances_prev[-1] }')
        ellipse_prev = plot_covariance(
            (self.states_prev[-1][0], self.states_prev[-1][1]),
            self.covariances_prev[-1],
            std=6, facecolor="k", alpha=0.4, label="Predicted Cov",ax=self.ax[0],)
        self.ellipses_prev.append(ellipse_prev)

        ellipse_ekf = plot_covariance(
            (self.states_ekf[-1][0], self.states_ekf[-1][1]),
            self.covariances_ekf[-1],
            std=6, facecolor="g", alpha=0.8, label="Corrected Cov",ax=self.ax[0],)
        self.ellipses_ekf.append(ellipse_ekf)

    def plot_all(self):
        print("PLOTTING")
        with open('src/turtlebot3_perception/turtlebot3_perception/config/landmarks.yaml', 'r') as file:
            landmark_file = yaml.safe_load(file)
        landmark_x = np.array(landmark_file['landmarks']['x'], dtype=float)
        landmark_y = np.array(landmark_file['landmarks']['y'], dtype=float)

        self.ax[0].cla()
        self.ax[1].cla()

        lmarks_legend = self.ax[0].scatter(landmark_x, landmark_y, marker="s", s=60, label="Landmarks")

        self.states_ekf= np.array(self.states_ekf)
        self.states_odom= np.array(self.states_odom)
        self.states_gt= np.array(self.states_gt)
        self.states_prev= np.array(self.states_prev)
        #print(self.states_odom[:, 0])

        legends = []  # Lista per le legende dinamiche
        if len(self.states_ekf) > 0:
            ekf_legend, = self.ax[0].plot(self.states_ekf[:, 0], self.states_ekf[:, 1], "-*", label="EKF path", linewidth=0.5)
            legends.append(ekf_legend)
        if len(self.states_prev) > 0:
            prev_legend, = self.ax[0].plot(self.states_prev[:, 0], self.states_prev[:, 1], "--", label="Predicted path", linewidth=0.5)
            legends.append(prev_legend)
        if len(self.states_odom) > 0:
            odom_legend, = self.ax[0].plot(self.states_odom[:, 0], self.states_odom[:, 1], "-", label="Odometry path", linewidth=0.5)
            legends.append(odom_legend)
        if len(self.states_gt) > 0:
            gt_legend, = self.ax[0].plot(self.states_gt[:, 0], self.states_gt[:, 1], "^-", label="Ground truth path", linewidth=0.5)
            legends.append(gt_legend)

        for ellipse in self.ellipses_ekf:
            self.ax[0].add_patch(ellipse)
        for ellipse in self.ellipses_prev:
            self.ax[0].add_patch(ellipse)

        self.ax[0].axis("equal")
        self.ax[0].set_title("EKF Robot localization")
        self.ax[0].legend(handles=[lmarks_legend]+legends)#, ekf_legend, prev_legend, odom_legend, gt_legend])

        # ekf_err, = ax[1].plot(np.linalg.norm(self.states_gt[:, :2] - self.states_ekf[:, :2], axis=1), "-o", label="EKF error")
        # odom_err, = ax[1].plot(np.linalg.norm(self.states_gt[:, :2] - self.states_odom[:, :2], axis=1), "-o", label="Odometry error")
        # ax[1].legend(handles=[ekf_err, odom_err])
        # ax[1].set_title("Robot path error")

        self.fig.suptitle("EKF Robot localization, Velocity Motion Model")
        self.fig.tight_layout()

        plt.show()

def main(args=None):
    rclpy.init(args=args)
    plot_node = plot_ekf()
    try:
        rclpy.spin(plot_node)
    except KeyboardInterrupt:
        pass
    finally:
        plot_node.plot_all()
        plot_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()


# def animate(i, plot_node):
#     plt.cla()  # Cancella l'area del grafico
#     plt.plot(plot_node.data)  # Grafica i dati
#     plt.xlabel('Time')
#     plt.ylabel('Value')


# import matplotlib.pyplot as plt
# import matplotlib.animation as animation
# import numpy as np

# # Creazione di un grafico vuoto
# fig, ax = plt.subplots()
# xdata, ydata = [], []
# ln, = plt.plot([], [], 'r-')

# # Funzione di inizializzazione per l'animazione
# def init():
#     ax.set_xlim(0, 10)
#     ax.set_ylim(-1, 1)
#     return ln,

# # Funzione animate che riceve i come parametro
# def animate(i):
#     xdata.append(i * 0.1)  # Usa i per creare l'asse x dinamico
#     ydata.append(np.sin(i * 0.1))  # Usa i per generare un'onda sinusoidale
#     ln.set_data(xdata, ydata)
#     return ln,

# # Creazione dell'animazione
# ani = animation.FuncAnimation(fig, animate, frames=100, init_func=init, blit=True)
# plt.show()


# if __name__ == '__main__':
#     main()