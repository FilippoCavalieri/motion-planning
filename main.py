import numpy as np
from simulation import Simulation
import pid
import purepursuit
import stanley
import mpc
import cubic_spline_planner
import math
import frenet_optimal_trajectory as fp 
from plotting_utils import plot_trajectory, plot_comparison, plot_lateral_force
from enum import Enum

class LateralController(Enum):
    NONE = 0
    PURE_PURSUIT = 1
    STANLEY = 2
    MPC = 3

TARGET_SPEED = 20.0

LATERAL_CONTROLLER = LateralController.MPC


PLOTS_FILENAMES_ROOT = 'plots/es2/20/mpc/modified/'

# Simulation parameters
dt = 0.05         # Time step (s)
ax = 0.0            # Constant longitudinal acceleration (m/s^2)
steer = 0.0      # Constant steering angle (rad)
sim_time = 88.5      # Simulation duration in seconds
steps = int(sim_time / dt)  # Simulation steps (30 seconds)

# Vehicle parameters
lf = 1.156          # Distance from COG to front axle (m)
lr = 1.42           # Distance from COG to rear axle (m)
wheelbase = lf + lr
mass = 1200         # Vehicle mass (kg)
Iz = 1792           # Yaw moment of inertia (kg*m^2)
max_steer = 3.14  # Maximum steering angle in radians


# Create instance of PID for Longitudinal Control
long_control_pid = pid.PIDController(kp=25.0, ki=0.00, kd=0.00, output_limits=(-2, 2))

# Create instances of PurePursuit, Stanley and MPC for Lateral Control
if LATERAL_CONTROLLER == LateralController.PURE_PURSUIT:
    k_vel_pp = 0.05  # Speed proportional gain for Pure Pursuit
    k_curv_pp = 0.0002   # Curvature proportional gain for Pure Pursuit
    base_look_ahead = 0.75  # Minimum look-ahead distance for Pure Pursuit
    pp_controller = purepursuit.PurePursuitController(wheelbase, max_steer)
elif LATERAL_CONTROLLER == LateralController.STANLEY:
    k_stanley = 10.0  # Gain for cross-track error for Stanley
    heading_error_weight = 1.0
    cross_track_error_weight = 1.0
    stanley_controller = stanley.StanleyController(k_stanley, lf, max_steer, heading_error_weight, cross_track_error_weight)
elif LATERAL_CONTROLLER == LateralController.MPC:
    x_error_weight = 100.0
    y_error_weight = 100.0
    heading_error_weight = 10.0
    control_rate_weight = 10000.0
    control_effort_weight = 100000.0
    mpc.casadi_model()


#Planning
# obstacle lists
obstacles = np.array([[100.0, -0.5],
                [400.0, 0.5],
                [570.0, 29.0],
                [600.0,100.0],
                [120.0, 200.0],
                [33.0, 200.0],
                [-70.0, 171.0],
                [-100.0, 100.0]
                ])

def load_path(file_path):
    xs = []
    ys = []
    with open(file_path, "r") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith('#'):  # Salta righe vuote o commenti
                continue
                
            parts = [p.strip() for p in line.split(',')]
            if len(parts) != 2:
                print(f"Riga {i} malformata: {repr(line)}")
                continue
                
            try:
                xs.append(float(parts[0]))
                ys.append(float(parts[1]))
            except ValueError as e:
                print(f"Riga {i} non numerica: {parts} -> {e}")
                continue
                
    print(f"Caricati {len(xs)} punti validi")
    return xs, ys

# Load path and create a spline
xs, ys = load_path("oval_trj.txt")
path_spline = cubic_spline_planner.Spline2D(xs, ys)


def lateral_error_calc(trg, pose, yaw):
    dx = trg[0] - pose[0]
    dy = trg[1] - pose[1]

    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)

    x_local =  cos_y * dx + sin_y * dy
    y_local = -sin_y * dx + cos_y * dy

    return [x_local, y_local]



def run_simulation(ax, steer, dt, integrator, model, steps=500):
    """ Run a simulation with the given parameters and return all states. """

    # Initialize the simulation
    sim = Simulation(lf, lr, mass, Iz, dt, vx0=0.001, integrator=integrator, model=model)

    # Storage for state variables and slip angles
    x_vals, y_vals, theta_vals, vx_vals, vy_vals, r_vals = [], [], [], [], [], []
    alpha_f_vals, alpha_r_vals = [], []  # Slip angles
    Fy_f_vals = []
    steer_vals = []
    ax_vals = []
    side_slip_vals = []
    lateral_error_vals = []
    velocity_error_vals = []
    frenet_x, frenet_y = [], []

    # states for Frenet-planner
    c_speed = 0.0  # current speed [m/s]
    c_accel = 0.0  # current acceleration [m/ss]
    c_d = 0.0  # current lateral position [m]
    c_d_d = 0.0  # current lateral speed [m/s]
    c_d_dd = 0.0  # current lateral acceleration [m/s]
    s0 = 0.0  # current course position

    for step in range(steps):
    
        # Print time
        # print("Time:", step*dt)

        # Calculate ax to track speed
        ax = long_control_pid.compute(TARGET_SPEED, sim.vx, dt)

        ############# Frenet-planner

        try:
            frenet_path = fp.frenet_optimal_planning(path_spline, s0, c_speed, c_accel, c_d, c_d_d, c_d_dd, obstacles)
        except Exception as e:
            print(e)
            break
            #print("Ending the simulation")
        if(frenet_path is None):
            print("No available paths found from Frenet...")
            break

        frenetpath_spline = cubic_spline_planner.Spline2D(frenet_path.x, frenet_path.y)

        # Update actual frenet-frame position in the spline
        # aka longitudinal position and actual lateral error
        current_position = sim.x, sim.y
        current_pose = sim.x, sim.y, sim.theta
        path_spline.update_current_s(current_position)
        frenetpath_spline.update_current_s(current_position)

        # get current position projected on the path/spline
        local_position_projected = list(path_spline.calc_position(path_spline.cur_s))
        global_error = lateral_error_calc(local_position_projected, current_position, sim.theta)

        local_position_projected = list(frenetpath_spline.calc_position(frenetpath_spline.cur_s))
        local_error = lateral_error_calc(local_position_projected, current_position, sim.theta)

        nearest_idx = 0
        nearest_distance = abs(path_spline.cur_s - frenet_path.s[0])
        for i in range(len(frenet_path.s)):
            dist = abs(path_spline.cur_s - frenet_path.s[i])
            if(dist < nearest_distance):
                nearest_distance = dist
                nearest_idx = i

        s0 = frenet_path.s[nearest_idx]
        c_speed = frenet_path.s_d[nearest_idx]
        c_accel = frenet_path.s_dd[nearest_idx]
        c_d = frenet_path.d[nearest_idx]
        c_d_d = frenet_path.d_d[nearest_idx]
        c_d_dd = frenet_path.d_dd[nearest_idx]

        ################

        if(abs(global_error[1]) > 4.0):
            print("Global lateral error is higher than 4.0... ending the simulation")
            print("Lateral error: ", global_error[1])
            break
        
        if LATERAL_CONTROLLER == LateralController.PURE_PURSUIT:
            curvature = path_spline.calc_curvature(frenetpath_spline.cur_s)
            Lf = base_look_ahead + k_vel_pp * sim.vx + k_curv_pp / max(0.01, abs(curvature))

            # get target position along the path
            target_s = frenetpath_spline.cur_s + Lf
            target = list(frenetpath_spline.calc_position(target_s))
            # Adjust CoG position to the rear axle position for Pure Pursuit
            pp_position = [current_position[0] - lr * math.cos(sim.theta), current_position[1] - lr * math.sin(sim.theta)]
            local_target = lateral_error_calc(target, pp_position, 0)
            steer = pp_controller.compute_steering_angle(local_target, sim.theta, Lf)
            
        elif LATERAL_CONTROLLER == LateralController.STANLEY:
            target = [local_position_projected[0], local_position_projected[1], frenetpath_spline.calc_yaw(frenetpath_spline.cur_s)]
            steer = stanley_controller.compute_steering_angle(current_pose, target, sim.vx)

        elif LATERAL_CONTROLLER == LateralController.MPC:
            # get future horizon targets poses
            targets = [ ]
            s_pos = frenetpath_spline.cur_s
            for i in range(mpc.N):
                step_increment = (sim.vx)*dt
                target = frenetpath_spline.calc_position(s_pos)
                target_yaw = frenetpath_spline.calc_yaw(s_pos)
                target = [ target[0], target[1], target_yaw ]
                targets.append(target)
                s_pos += step_increment

            steer = float(mpc.opt_step(targets, sim, x_error_weight, y_error_weight, heading_error_weight, control_rate_weight, control_effort_weight))


        # Make one step simulation via model integration
        sim.integrate(ax, steer)
        
        # Append each state to corresponding list
        x_vals.append(sim.x)
        y_vals.append(sim.y)
        theta_vals.append(sim.theta)
        vx_vals.append(sim.vx)
        vy_vals.append(sim.vy)
        r_vals.append(sim.r)
        alpha_f_vals.append(sim.alpha_f)
        alpha_r_vals.append(sim.alpha_r)
        Fy_f_vals.append(sim.Fy_f)
        steer_vals.append(steer)
        ax_vals.append(ax)
        side_slip_vals.append(sim.side_slip_angle())
        lateral_error_vals.append(local_error[1])
        velocity_error_vals.append(abs(TARGET_SPEED - sim.vx))

        frenet_x.append(frenet_path.x[0])
        frenet_y.append(frenet_path.y[0])

    return x_vals, y_vals, theta_vals, vx_vals, vy_vals, r_vals, alpha_f_vals, alpha_r_vals, Fy_f_vals, steer_vals, ax_vals, side_slip_vals, lateral_error_vals, velocity_error_vals, frenet_x, frenet_y

def main():

    # List of configurations
    configs = [
        ("rk4", "nonlinear"),
    ]

    # Run each simulation and store the results
    all_results = []
    actual_state = []
    labels = []
    for integrator, model in configs:
        actual_state = run_simulation(ax, steer, dt, integrator, model, steps)
        all_results.append(actual_state)
        labels.append(f"{integrator.capitalize()} - {model.capitalize()}")

    # Separate each state for plotting
    x_results = [result[0] for result in all_results]
    y_results = [result[1] for result in all_results]
    theta_results = [result[2] for result in all_results]
    vx_results = [result[3] for result in all_results]
    vy_results = [result[4] for result in all_results]
    r_results = [result[5] for result in all_results]
    alpha_f_results = [result[6] for result in all_results]
    alpha_r_results = [result[7] for result in all_results]
    F_y_f_results = [result[8] for result in all_results]
    steer_results = [result[9] for result in all_results]
    ax_results = [result[10] for result in all_results]
    side_slip_results = [result[11] for result in all_results]
    lateral_error_results = [result[12] for result in all_results]
    velocity_error_results = [result[13] for result in all_results]
    frenet_x_results = [result[14] for result in all_results]
    frenet_y_results = [result[15] for result in all_results]

    # Plot comparisons for each state variable
    plot_trajectory(x_results, y_results, labels, path_spline, obstacles, frenet_x_results, frenet_y_results, PLOTS_FILENAMES_ROOT + 'trajectory.png')
    plot_comparison(theta_results, labels, "Heading Angle", "Time Step", "Heading Angle (rad)", PLOTS_FILENAMES_ROOT + 'heading_angle.png')
    plot_comparison(vx_results, labels, "Longitudinal Velocity", "Time Step", "Velocity (m/s)", PLOTS_FILENAMES_ROOT + 'longitudinal_velocity.png' ,TARGET_SPEED)
    plot_comparison(vy_results, labels, "Lateral Velocity", "Time Step", "Lateral Velocity (m/s)", PLOTS_FILENAMES_ROOT + 'lateral_velocity.png')
    plot_comparison(r_results, labels, "Yaw Rate", "Time Step", "Yaw Rate (rad/s)", PLOTS_FILENAMES_ROOT + 'yaw.png')
    plot_comparison(alpha_f_results, labels, "Front Slip Angle", "Time Step", "Slip Angle (rad) - Front", PLOTS_FILENAMES_ROOT + 'front_slip_angle.png')
    plot_comparison(alpha_r_results, labels, "Rear Slip Angle", "Time Step", "Slip Angle (rad) - Rear", PLOTS_FILENAMES_ROOT + 'rear_slip_angle.png')
    plot_lateral_force(F_y_f_results, alpha_f_results, labels, PLOTS_FILENAMES_ROOT + 'lateral_forces.png')
    plot_comparison(steer_results, labels, "Steering Angle", "Time Step", "Steering Angle (rad)", PLOTS_FILENAMES_ROOT + 'steering_angle.png')
    plot_comparison(ax_results, labels, "Longitudinal Acceleration", "Time Step", "Longitudinal Acceleration (m/s²)", PLOTS_FILENAMES_ROOT + 'longitudinal_acceleration.png')
    plot_comparison(side_slip_results, labels, "Side Slip Angle", "Time Step", "Side Slip Angle (rad)", PLOTS_FILENAMES_ROOT + 'side_slip_angle.png')
    plot_comparison(lateral_error_results, labels, "Lateral Error", "Time Step", "Lateral Error (m)", PLOTS_FILENAMES_ROOT + 'lateral_error.png')
    plot_comparison(velocity_error_results, labels, "Velocity Error", "Time Step", "Velocity Error (m/s)", PLOTS_FILENAMES_ROOT + 'velocity_error.png')    

if __name__ == "__main__":
    main()
