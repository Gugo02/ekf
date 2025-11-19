import rclpy 
from rclpy.node import Node
from geometry_msgs.msg import Twist
from geometry_msgs.msg import Pose
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from landmark_msgs.msg import LandmarkArray
from sensor_msgs.msg import Imu
from std_msgs.msg import Header

from .probabilistic_models import velocity_mm_simpy,velocity_mm_simpy2, landmark_sm_simpy, landmark_sm_simpy2, odom_sm_simpy, imu_sm_simpy 
from .utils import residual
from .ekf import RobotEKF

import tf_transformations as tf
import numpy as np
import yaml
from math import cos, sin, degrees, sqrt

# landmark real coordinates file
with open('src/turtlebot3_perception/turtlebot3_perception/config/landmarks.yaml', 'r') as file:
    config_sim = yaml.safe_load(file)

with open('src/ekf_pkg/landmarks/landmarks_task3.yaml', 'r') as file:
    config_real = yaml.safe_load(file)


class ekf_node(Node):
    #inizializing Extended Kalman Filter
    def __init__(self):
        super().__init__('ekf_node')
        
        # task selection with parameters
        self.declare_parameter('task',1)
        task=self.get_parameter('task').get_parameter_value().integer_value
        # mode selection
        self.declare_parameter('mode', 'sim')
        mode = self.get_parameter('mode').get_parameter_value().string_value

        

        if mode == 'sim':
            config = config_sim
            xytheta_0 = [-2.0, -0.5, 0.0]
            land_topic = '/landmarks'
            self.std_lin_vel    = 0.001  
            self.std_ang_vel    = 0.001  
            self.std_range      = 0.001
            self.std_bearing    = np.deg2rad(0.1)
            self.std_odom_lin   = 0.01
            self.std_odom_ang   = 0.01 
            self.std_imu_ang    = 0.1
            
        elif mode == 'real':
            config = config_real
            xytheta_0 = [.0, .0, .0 ]
            land_topic = '/camera/landmarks'
            self.std_lin_vel    = 0.001     #aumentando aumenta rumore velocita ma posizion meno sfasata almeno all'inizio
            self.std_ang_vel    = 0.001     #aumentando aumenta rumore velocita ma posizion meno sfasata almeno all'inizio
            self.std_range      = 0.5
            self.std_bearing    = np.deg2rad(5)
            self.std_odom_lin   = 0.005         
            self.std_odom_ang   = 0.005          
            self.std_imu_ang    = 0.01
        else:
            self.get_logger().info("Mode not defined")
            return


        if task == 1:
            dim_x = 3
            eval_gux, eval_Gt, eval_Vt = velocity_mm_simpy()    
            mu_0 = np.array(xytheta_0)                
            Sigma_0 = np.diag([0.01, 0.01, 0.01]) 
            odom_func = self.odom_listener
            pred_func = self.prediction
            self.landmark_model = landmark_sm_simpy
            cmd_vel_func = self.cmd_vel_listener
        elif task == 2:
            dim_x = 5
            eval_gux, eval_Gt, eval_Vt = velocity_mm_simpy2()
            mu_0 = np.array([*xytheta_0, 0.0, 0.0])
            Sigma_0 = np.diag([0.1, 0.1, 0.05, 0.01, 0.01]) 
            odom_func = self.odom_update
            pred_func = self.prediction2
            self.landmark_model = landmark_sm_simpy2
            cmd_vel_func = self.cmd_vel_update
        else:
            self.get_logger().info("Task not defined")
            return
        
       
    
        # subscriptions
        self.subscription_odom      =   self.create_subscription(Odometry, 'odom', odom_func, 10) if mode == 'sim' else None
        #self.subscription_land     =   self.create_subscription(LandmarkArray, 'landmarks', self.landmark_update, 10)
        self.subscription_land      =   self.create_subscription(LandmarkArray, land_topic, self.landmark_update_synch, 10)
        self.subscription_imu       =   self.create_subscription(Imu, 'imu',self.imu_update,10) if task==2 else None
        self.subscription_cmd_vel   =   self.create_subscription(Twist, 'cmd_vel', cmd_vel_func, 10) if mode == 'real' else None
        # publischer
        self.publisher_ekf  =   self.create_publisher(Odometry, 'ekf', 10)
        self.publisher_pred =   self.create_publisher(Odometry, 'pred', 10)
        frequency=20.0          #timer for prediction at 20Hz 
        self.timer_period=1/frequency
        self.timer=self.create_timer(self.timer_period, pred_func)
        
        # commands array
        self.vel=np.empty((2,))

        # landmark map positions
        id=np.array(config['landmarks']['id'], dtype=int)
        x=np.array(config['landmarks']['x'], dtype=float)
        y=np.array(config['landmarks']['y'], dtype=float)
        self.landmarks=np.column_stack((id, x, y))

        # PREDICTION 
        # general noise parameters on velocities
        self.sigma_u = np.array([self.std_lin_vel, self.std_ang_vel]) # velocities noise array to copute the mu prediction
        Mt = np.diag([self.std_lin_vel**2, self.std_ang_vel**2]) # M_t noise velocities matrix
        # prediction functions assigment
        
        # EKF istance 
        self.ekf = RobotEKF(
        dim_x = dim_x,
        dim_u = 2,
        eval_gux = eval_gux,        # velocity model
        eval_Gt = eval_Gt,          # jacobian wrt x
        eval_Vt = eval_Vt           # jacobian wrt u
        )
        self.ekf.mu = mu_0          # initial state x, y, theta 
        self.ekf.Sigma = Sigma_0    # initial covariance of the state
        self.ekf.Mt = Mt          


    def odom_func_2(self, msg:Twist):
        self.vel = np.array([msg.linear.x, msg.angular.z])
    
    def msg_assignment_odometry(self):
        state = Odometry()
        state.header.frame_id = "Filtro EKF"
        state.header.stamp =  self.get_clock().now().to_msg()
        # POSITION & ORIENTATION
        state.pose.pose.position.x = self.ekf.mu[0]
        state.pose.pose.position.y = self.ekf.mu[1]
        # orientation quaternion
        quaternion = tf.quaternion_from_euler(0, 0, self.ekf.mu[2])
        state.pose.pose.orientation.x = quaternion[0]
        state.pose.pose.orientation.y = quaternion[1]
        state.pose.pose.orientation.z = quaternion[2]
        state.pose.pose.orientation.w = quaternion[3]
        # covarancies
        state.pose.covariance[0:2] = self.ekf.Sigma[0, 0:2]  
        state.pose.covariance[5] = self.ekf.Sigma[0, 2]
        state.pose.covariance[6:8] = self.ekf.Sigma[1,0:2] 
        state.pose.covariance[11] = self.ekf.Sigma[1, 2]
        state.pose.covariance[30:32] = self.ekf.Sigma[2, 0:2]
        state.pose.covariance[35] = self.ekf.Sigma[2, 2] 
        # VELOCITIES
        if len(self.ekf.mu)>3.:
            state.twist.twist.linear.x = self.ekf.mu[3]
            state.twist.twist.angular.z = self.ekf.mu[4]
            state.twist.covariance[0] = self.ekf.Sigma[3,3]
            state.twist.covariance[5] = self.ekf.Sigma[3,4]
            state.twist.covariance[30] = self.ekf.Sigma[4,3]
            state.twist.covariance[35] = self.ekf.Sigma[4,4]
        return state

    def prediction(self):
        if self.vel.size != 0:
            self.ekf.predict(
                            u               =   self.vel, 
                            sigma_u         =   self.sigma_u, 
                            g_extra_args    =   (self.timer_period,)
                            )

        state = self.msg_assignment_odometry()
        self.publisher_pred.publish(state)
        self.get_logger().info(f' \n PREDICT x={self.ekf.mu[0]}, y={self.ekf.mu[1]}, yaw = {self.ekf.mu[2]}')

    def odom_listener(self, odom:Odometry):
        self.vel    =   np.array([odom.twist.twist.linear.x, odom.twist.twist.angular.z])
    
    def cmd_vel_listener(self, twist:Twist):
        self.vel    =   np.array([twist.linear.x, twist.angular.z])


    def prediction2(self):
        if self.vel.size != 0:
            self.ekf.predict( 
                            u               =   [],
                            sigma_u         =   self.sigma_u,
                            g_extra_args    =   (self.timer_period,)
                            )

        state = self.msg_assignment_odometry()
        self.publisher_pred.publish(state)
        self.get_logger().info(f' \n PREDICT x={self.ekf.mu[0]}, y={self.ekf.mu[1]}, yaw = {self.ekf.mu[2]}, v = {self.ekf.mu[3]}, w = {self.ekf.mu[4]}')

    def landmark_update(self, msg:LandmarkArray):
        
        # if no landmark detected
        if len(msg.landmarks) == 0:
            state = self.msg_assignment_odometry()
            self.publisher_ekf.publish(state)
            #self.get_logger().info(f' \n LANDMARK UPDATE  x={self.ekf.mu[0]} , y={self.ekf.mu[1]}, theta={self.ekf.mu[2]} \n position covariance {state.pose.covariance} \n velocity covariance {state.twist.covariance}')
            return  
                 
        # general noise parameters on sensor measures
        sigma_z = np.array([self.std_range, self.std_bearing])       # measurement noise array 
        Q_landm = np.diag([self.std_range**2, self.std_bearing**2])  # Q_t measurement noise matrix

        # landmark update function and jacobian assigmet
        eval_hx, eval_Ht = self.landmark_model()   

        landmarks_sens = []
        for land in msg.landmarks:
            landmarks_sens.append([int(land.id),land.range,land.bearing])
        landmarks_sens=np.array(landmarks_sens)
        #self.get_logger().info(f'{landmarks_sens}')

        for land_sens in landmarks_sens:
            for land in self.landmarks:
                if land_sens[0] == land[0]:
                    self.ekf.update(
                        z           =   land_sens[1:3], 
                        sigma_z     =   sigma_z,
                        h_data      =   land[1:3],
                        eval_hx     =   eval_hx, 
                        eval_Ht     =   eval_Ht, 
                        Qt          =   Q_landm, 
                        residual    =   residual, 
                        angle_idx   =   -1)

        state = self.msg_assignment_odometry()
        self.publisher_ekf.publish(state)
        self.get_logger().info(f' \n LANDMARK UPDATE  x={self.ekf.mu[0]} , y={self.ekf.mu[1]}, theta={self.ekf.mu[2]} \n position covariance {state.pose.covariance} \n velocity covariance {state.twist.covariance}')

    def landmark_update_synch(self, msg:LandmarkArray):  

        self.get_logger().info(f'{msg.landmarks}')
        # if no landmark detected
        if len(msg.landmarks) == 0:
            state = self.msg_assignment_odometry()
            self.publisher_ekf.publish(state)
            #self.get_logger().info(f' \n LANDMARK UPDATE  x={self.ekf.mu[0]} , y={self.ekf.mu[1]}, theta={self.ekf.mu[2]} \n position covariance {state.pose.covariance} \n velocity covariance {state.twist.covariance}')
            return  
             
        # general noise parameters on sensor measures
        sigma_z = np.array([self.std_range, self.std_bearing])    # measurement noise array 
        Q_landm = np.diag([self.std_range**2, self.std_bearing**2])  # Q_t measurement noise matrix
        
        # landmark update function and jacobian assigmet
        eval_hx, eval_Ht = self.landmark_model()   

        # landmark detected array
        landmarks_sens = []
        for land in msg.landmarks:
            landmarks_sens.append([int(land.id),land.range,land.bearing])
        landmarks_sens=np.array(landmarks_sens)
        # self.get_logger().info(f'{landmarks_sens}')
        
        # matching landmark array
        landmarks_match = []
        for land_sens in landmarks_sens:
            for land in self.landmarks:
                if land_sens[0] == land[0]:
                    landmarks_match.append(land)
        if len(landmarks_match)==0:
            return
        landmarks_sens  =   np.array(landmarks_sens)[:,1:3].T
        landmarks_match =   np.array(landmarks_match)[:,1:3].T
        
        self.ekf.update(
            z           =   landmarks_sens,
            sigma_z     =   sigma_z,
            h_data      =   landmarks_match,
            eval_hx     =   eval_hx,
            eval_Ht     =   eval_Ht,
            Qt          =   Q_landm,
            residual    =   residual, 
            angle_idx   =   -1
            )

        state = self.msg_assignment_odometry()
        self.publisher_ekf.publish(state)
        self.get_logger().info(f' \n LANDMARK UPDATE  x={self.ekf.mu[0]} , y={self.ekf.mu[1]}, theta={self.ekf.mu[2]}')# \n position covariance {state.pose.covariance} \n velocity covariance {state.twist.covariance}')

    def odom_update(self, odom:Odometry):
        self.vel=np.array([odom.twist.twist.linear.x, odom.twist.twist.angular.z])
        self.velocities_update()

    def cmd_vel_update(self, twist:Twist):
        self.vel=np.array([twist.linear.x, twist.angular.z])
        self.velocities_update()

    def velocities_update(self):
        # general noise parameters on sensor measures
        sigma_z = np.array([self.std_odom_lin, self.std_odom_ang])       # measurement noise array
        Q_landm = np.diag([self.std_odom_lin**2, self.std_odom_ang**2])  # Q_t measurement noise matrix

        # odom update function and jacobian assigment
        eval_hx, eval_Ht=odom_sm_simpy()       

        self.ekf.update(
                        z           =   self.vel, 
                        sigma_z     =   sigma_z,
                        h_data      =   [],
                        eval_hx     =   eval_hx, 
                        eval_Ht     =   eval_Ht, 
                        Qt          =   Q_landm, 
                        residual    =   residual
                        )
        
        state = self.msg_assignment_odometry()
        self.publisher_ekf.publish(state)
        self.get_logger().info(f' \n ODOM-CMDVEL UPDATE  v={self.ekf.mu[3]} , w={self.ekf.mu[4]} \n measures: v={self.vel[0]} , w={self.vel[1]}') # \n position covavariance {state.pose.covariance} \n velocity covariance {state.twist.covariance}')

    def imu_update(self, imu:Imu):
        wt = imu.angular_velocity.z

        # general noise parameters on sensor measures
        sigma_z = np.asarray([self.std_imu_ang],float)       # measurement noise array 
        Q_landm = np.asarray([self.std_imu_ang**2],float)  # Q_t measurement noise matrix
        
        # imu update function and jacbian assigment
        eval_hx, eval_Ht = imu_sm_simpy()     

        self.ekf.update(
                        z           =   wt, 
                        sigma_z     =   sigma_z,
                        h_data      =   [],
                        eval_hx     =   eval_hx, 
                        eval_Ht     =   eval_Ht, 
                        Qt          =   Q_landm, 
                        residual    =   residual)
        
        state = self.msg_assignment_odometry()
        self.publisher_ekf.publish(state)
        self.get_logger().info(f' \n IMU UPDATE  v={self.ekf.mu[3]} , w={self.ekf.mu[4]} \n measures: v={wt}') # \n position covavariance {state.pose.covariance} \n velocity covariance {state.twist.covariance}')


def main(args=None):
    rclpy.init(args=args)

    ekf=ekf_node()

    try:
        rclpy.spin(ekf)
    except KeyboardInterrupt:
        pass
    finally:
        #destroy
        ekf.destroy_node()
        rclpy.shutdown()



                  
