import math
from math import cos, sin, sqrt
import numpy as np
import sympy
from sympy import symbols, Matrix

# decorator
def squeeze_sympy_out(func):
    # inner function
    def squeeze_out(*args):
        out = func(*args).squeeze()
        return out
    return squeeze_out


def velocity_mm_simpy():
    """ 
    Sample velocity motion model and define Jacobian Gt w.r.t state x=[x, y, theta] and Vt w.r.t command u=[v_u, w_u]

    Arguments:
    pose of the robot before moving [x, y, theta]
    velocity reading obtained from the robot [v_u, w_u]
    noise of the motion model [v_noise, w_noise]
    time interval of prediction [dt]
    """
    x, y, theta, v_u, w_u, dt, v_noise, w_noise = symbols('x y theta v_u w_u dt v_noise w_noise')

    R = (v_u+v_noise) / ((w_u+w_noise))
    beta = theta + (w_u+w_noise) * dt
    gux = Matrix(
        [
            [x - R * sympy.sin(theta) + R * sympy.sin(beta)],
            [y + R * sympy.cos(theta) - R * sympy.cos(beta)],
            [beta],
        ]
    )

    eval_gux = squeeze_sympy_out(sympy.lambdify((x, y, theta, v_u, w_u, v_noise, w_noise, dt), gux, 'numpy'))

    Gt = gux.jacobian(Matrix([x, y, theta]))
    eval_Gt = squeeze_sympy_out(sympy.lambdify((x, y, theta, v_u, w_u,v_noise, w_noise, dt), Gt, "numpy"))

    Vt = gux.jacobian(Matrix([v_u, w_u]))
    eval_Vt = squeeze_sympy_out(sympy.lambdify((x, y, theta,v_u, w_u, v_noise, w_noise, dt), Vt, "numpy"))

    return eval_gux, eval_Gt, eval_Vt

def velocity_mm_simpy2():
    """
    Sample velocity motion model and define Jacobian Gt w.r.t state x=[x, y, theta, v, w] and Vt w.r.t command u=[v, w]

    Arguments:
    pose of the robot before moving [x, y, theta, v, u]
    velocity reading obtained from the robot [v, w]
    noise of the motion model [v_noise, w_noise]
    time interval of prediction [dt]
    """
    x, y, theta, v, w, dt, v_noise, w_noise = symbols('x y theta v w dt v_noise w_noise')

    R = (v+v_noise) / ((w+w_noise))
    beta = theta + (w+w_noise) * dt
    gux = Matrix(
        [
            [x - R * sympy.sin(theta) + R * sympy.sin(beta)],
            [y + R * sympy.cos(theta) - R * sympy.cos(beta)],
            [beta],
            [v+v_noise],
            [w+w_noise],
        ]
    )

    eval_gux = squeeze_sympy_out(sympy.lambdify((x, y, theta, v, w ,v_noise, w_noise,dt), gux, 'numpy'))

    Gt = gux.jacobian(Matrix([x, y, theta, v, w]))
    eval_Gt = squeeze_sympy_out(sympy.lambdify((x, y, theta, v, w,v_noise, w_noise, dt), Gt, "numpy"))

    Vt = gux.jacobian(Matrix([v, w]))
    eval_Vt = squeeze_sympy_out(sympy.lambdify((x, y, theta, v, w,v_noise, w_noise, dt), Vt, "numpy"))

    return eval_gux, eval_Gt, eval_Vt


def landmark_sm_simpy():
    """""
    Sampling z from landmark model for range and bearing
    Model and jacobian for state [x y theta v w]
    """""
    x, y, theta, mx, my, r_noise, b_noise = symbols("x y theta m_x m_y r_noise b_noise")

    hx = Matrix(
        [
            [sympy.sqrt((mx - x) ** 2 + (my - y) ** 2) + r_noise],
            [sympy.atan2(my - y, mx - x) - theta + b_noise],
        ]
    )

    hx_func = squeeze_sympy_out(sympy.lambdify((x, y, theta ,mx, my, r_noise, b_noise), hx, "numpy"))
    def eval_hx(x, y, theta, mx, my, r_noise, b_noise):
        if isinstance(mx,(list,np.ndarray)) and isinstance(my,(list,np.ndarray)):
            results = []
            for mx,my in zip(mx,my):
                results.append(hx_func(x, y, theta, mx, my, r_noise, b_noise))
            return np.vstack(results).T
        else:
            return hx_func(x, y, theta, mx, my, r_noise, b_noise)
    
    Ht = hx.jacobian(Matrix([x, y, theta ]))
    Ht_func = squeeze_sympy_out(sympy.lambdify((x, y, theta, mx, my, r_noise, b_noise), Ht, "numpy"))
    def eval_Ht(x, y, theta ,mx, my, r_noise, b_noise):
        if isinstance(mx,(list,np.ndarray)) and isinstance(my,(list,np.ndarray)):
            results = []
            for mx,my in zip(mx,my):
                results.append(Ht_func(x, y, theta,mx, my, r_noise, b_noise))
            return np.vstack(results)
        else:
            return Ht_func(x, y, theta ,mx, my, r_noise, b_noise)
    
    return eval_hx, eval_Ht

def landmark_sm_simpy2():
    """""
    Sampling z from landmark model for range and bearing
    Model and jacobian for state [x y theta ]
    """""
    x, y, theta, v, w, mx, my, r_noise, b_noise = symbols("x y theta v w m_x m_y r_noise b_noise")

    hx = Matrix(
        [
            [sympy.sqrt((mx - x) ** 2 + (my - y) ** 2) + r_noise],
            [sympy.atan2(my - y, mx - x) - theta + b_noise],
        ]
    )

    hx_func = squeeze_sympy_out(sympy.lambdify((x, y, theta, v, w ,mx, my, r_noise, b_noise), hx, "numpy"))
    def eval_hx(x, y, theta, v, w ,mx, my, r_noise, b_noise):
        if isinstance(mx,(list,np.ndarray)) and isinstance(my,(list,np.ndarray)):
            results = []
            for mx,my in zip(mx,my):
                results.append(hx_func(x, y, theta, v, w ,mx, my, r_noise, b_noise))
            return np.vstack(results).T
        else:
            return hx_func(x, y, theta, v, w ,mx, my, r_noise, b_noise)
    
    Ht = hx.jacobian(Matrix([x, y, theta, v, w]))
    Ht_func = squeeze_sympy_out(sympy.lambdify((x, y, theta, v, w, mx, my, r_noise, b_noise), Ht, "numpy"))
    def eval_Ht(x, y, theta, v, w ,mx, my, r_noise, b_noise):
        if isinstance(mx,(list,np.ndarray)) and isinstance(my,(list,np.ndarray)):
            results = []
            for mx,my in zip(mx,my):
                results.append(Ht_func(x, y, theta, v, w ,mx, my, r_noise, b_noise))
            return np.vstack(results)
        else:
            return Ht_func(x, y, theta, v, w ,mx, my, r_noise, b_noise)
    
    return eval_hx, eval_Ht


def odom_sm_simpy():
    x, y, theta,v, w, noise_v, noise_w= symbols("x y theta v w noise_v noise_w")

    hx = Matrix(
        [
            [v + noise_v],
            [w + noise_w],
        ]
    )
    eval_hx = squeeze_sympy_out(sympy.lambdify((x, y, theta,v, w, noise_v, noise_w), hx, "numpy"))
    
    Ht = hx.jacobian(Matrix([x, y, theta,v, w]))
    eval_Ht = squeeze_sympy_out(sympy.lambdify((x, y, theta,v, w, noise_v, noise_w), Ht, "numpy"))

    return eval_hx, eval_Ht


def imu_sm_simpy():
    x, y, theta,v, w, noise_w= symbols("x y theta v w noise_w")

    hx = Matrix(
        [
            [w + noise_w],
        ]
    )
    eval_hx = squeeze_sympy_out(sympy.lambdify((x, y, theta,v, w, noise_w), hx, "numpy"))
    
    Ht = hx.jacobian(Matrix([x, y, theta,v, w]))
    eval_Ht = squeeze_sympy_out(sympy.lambdify((x, y, theta,v, w, noise_w), Ht, "numpy"))

    return eval_hx, eval_Ht
