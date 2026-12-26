import matplotlib.pyplot as plt
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Or 'Agg', 'Qt5Agg', etc.

def plot_trajectory(x_vals, y_vals, labels, path_spline, obstacles, frenet_x_results, frenet_y_results, filename):
    """ Plot 2D trajectory (x vs y) for all simulation configurations and path_spline trajectory. """
    plt.figure(figsize=(10, 6))
    
    # Plot the simulation trajectories
    for i in range(len(x_vals)):
        plt.plot(x_vals[i], y_vals[i], label=labels[i])

    # Plot the frenet planner trajectory
    for i in range(len(frenet_x_results)):
        plt.plot(frenet_x_results[i], frenet_y_results[i], linestyle="--", color="green")

    # Plot the path_spline trajectory
    spline_x = [path_spline.calc_position(s)[0] for s in np.linspace(0, path_spline.s[-1], 1000)]
    spline_y = [path_spline.calc_position(s)[1] for s in np.linspace(0, path_spline.s[-1], 1000)]
    plt.plot(spline_x, spline_y, label="Path Spline", linestyle="--", color="red")

    # Plot obstacles
    if(len(obstacles[0]) is not 0):
        plt.scatter(obstacles[:, 0], obstacles[:, 1], c='black', label="Obstacles", marker='x')
    
    # Customize plot
    plt.title("2D Trajectory Comparison")
    plt.xlabel("X Position (m)")
    plt.ylabel("Y Position (m)")
    plt.legend()
    plt.grid(True)
    plt.axis("equal")
    # plt.show()
    plt.savefig(filename, dpi=1000, bbox_inches="tight")
    plt.close()

def plot_comparison(results, labels, title, xlabel, ylabel, filename, target_speed=None):
    """ Plot comparison of results for a specific state variable. """
    plt.figure(figsize=(10, 6))
    
    for i, result in enumerate(results):
        plt.plot(result, label=labels[i])
    
    if target_speed is not None:
        plt.axhline(y=target_speed, color='red', linestyle='--', label='Target Speed')
    
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    # plt.show()
    plt.savefig(filename, dpi=1000, bbox_inches="tight")
    plt.close()

def plot_lateral_force(Fy_vals, alpha_vals, labels, filename):
    """ Plot lateral forces vs slip angles for all simulation configurations. """
    plt.figure(figsize=(10, 6))
    for i in range(len(Fy_vals)):
        order = np.argsort(alpha_vals[i])
        alpha_sorted = np.array(alpha_vals[i])[order]
        Fy_sorted = np.array(Fy_vals[i])[order]
        plt.plot(alpha_sorted, Fy_sorted, label=labels[i])
    plt.title("Lateral Forces vs Slip Angles")
    plt.xlabel("Slip Angle (rad)")
    plt.ylabel("Lateral Force (N)")
    plt.legend()
    plt.grid(True)
    #plt.show()
    plt.savefig(filename, dpi=1000, bbox_inches="tight")
    plt.close()