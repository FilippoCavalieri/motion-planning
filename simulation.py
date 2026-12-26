import numpy as np
from enum import Enum

class LinearizationType(Enum):
    COMPLETE = 1
    DELTA_VELOCITIES = 2
    LATERAL_FORCES = 3

class Simulation:
    def __init__(self, lf, lr, mass, Iz, dt, vx0, integrator="euler", model="kinematic", linearization_type=None):
        """
        Initialize the simulation parameters.
        """
        self.l_f = lf                   # Distance to front axle (m)
        self.l_r = lr                   # Distance to rear axle (m)
        self.l_wb = lf + lr
        self.mass = mass                # Vehicle mass (kg)
        self.I_z = Iz                   # Yaw moment of inertia (kg*m^2)
        self.dt = dt                    # Time step (s)
        self.integrator = integrator    # Integrator choice
        self.model = model              # Model choice
        self.linearization_type = linearization_type # Linearization type (specifically for linear single track model)
        
        # Aerodynamic and rolling resistance parameters
        self.rho = 1.225               # Air density (kg/m^3)
        self.C_d = 0.3                 # Drag coefficient (typical for cars)
        self.A = 2.2                   # Frontal area (m^2)
        self.C_rr = 0.015              # Rolling resistance coefficient

        # Initialize states
        self.x = 0                      # X position (m)
        self.y = 0                      # Y position (m)
        self.theta = 0                  # Heading angle (rad)
        self.vx = vx0                     # Longitudinal velocity (m/s)
        self.vy = 0                     # Lateral velocity (m/s)
        self.r = 0                      # Yaw rate (rad/s)

        # Pacejka's Magic Formula coefficients
        self.B, self.C, self.D, self.E = 7.1433, 1.3507 , 1.0489, -0.0074722
        self.B_f, self.C_f, self.D_f, self.E_f = self.B, self.C, self.D, self.E
        self.B_r, self.C_r, self.D_r, self.E_r = self.B, self.C, self.D, self.E
        
        self.Cf, self.Cr = self.B_f*self.C_f*self.D_f, self.B_r*self.C_r*self.D_r  # Cornering stiffness front/rear (N/rad)

        # Vertical forces (nominal vertical load)
        self.Fz = self.mass * 9.81
        self.Fz_f_nominal = (self.l_r / self.l_wb) * self.Fz
        self.Fz_r_nominal = (self.l_f / self.l_wb) * self.Fz
        
        # Front and rear slip angles and lateral forces
        self.alpha_f = self.alpha_r = 0
        self.Fy_f = self.Fy_r = 0
        


    def front_rear_slip_angles(self, delta):
        alpha_f, alpha_r = 0.0, 0.0
        if self.model == 'linear':
            alpha_f = delta - ((self.vy + self.l_f * self.r) / self.vx)
            alpha_r = - (self.vy - self.l_r * self.r) / self.vx
        elif self.model == 'nonlinear':
            alpha_f = delta - np.arctan((self.vy + self.l_f * self.r) / self.vx)
            alpha_r = - np.arctan((self.vy - self.l_r * self.r) / self.vx)
        return alpha_f, alpha_r
    
    def front_rear_lateral_forces(self):
        Fy_f, Fy_r = 0.0, 0.0
        if self.model == 'linear': # Cornering stiffness model
            Fy_f = self.Fz_f_nominal * self.Cf * self.alpha_f
            Fy_r = self.Fz_r_nominal * self.Cr * self.alpha_r
        elif self.model == 'nonlinear': # Pacejka magic formula
            Fy_f = self.Fz_f_nominal * self.D_f * np.sin(self.C_f * np.arctan(self.B_f * self.alpha_f - self.E_f * (self.B_f * self.alpha_f - np.arctan(self.B_f * self.alpha_f))))
            Fy_r = self.Fz_r_nominal * self.D_r * np.sin(self.C_r * np.arctan(self.B_r * self.alpha_r - self.E_r * (self.B_r * self.alpha_r - np.arctan(self.B_r * self.alpha_r))))
        return Fy_f, Fy_r
    
    def side_slip_angle(self):
        return np.arctan(self.vy / self.vx)



    def kinematic_model(self, ax, delta):
        """ Kinematic single-track model equations of motion. """
        
        # Aerodynamic drag and rolling resistance forces
        v = np.hypot(self.vx, self.vy)
        F_aero = 0.5 * self.rho * self.C_d * self.A * (v ** 2)  # L2, slide 35
        F_roll = self.C_rr * self.mass * 9.81  # L2, slide 31
        
        # Kinematic model's equations of motion, as reported in L3, slide 18
        d_x = self.vx * np.cos(self.theta) - self.vy * np.sin(self.theta)
        d_y = self.vx * np.sin(self.theta) + self.vy * np.cos(self.theta)
        d_theta = (self.vx / self.l_wb) * np.tan(delta)
        d_vx = ax + self.r * self.vy - (F_aero +  F_roll) / self.mass
        d_vy = 0
        d_r = 0

        dx = np.array([
            d_x,
            d_y,
            d_theta,
            d_vx,
            d_vy,
            d_r
        ])
        return dx



    def completely_linearized_single_track(self, ax, delta, F_aero, F_roll):
        # Linear model's equations of motion, as reported in L3, slide 29, with linearized coordinates
        d_x = self.vx
        d_y = self.vy
        d_theta = self.r
        d_vx = ax + self.r * self.vy - (F_aero +  F_roll) / self.mass
        d_vy = ((2 * self.Cf * self.alpha_f) / self.mass) + ((2 * self.Cr * self.alpha_r) / self.mass) - self.r * self.vx
        d_r = ((2 * self.l_f * self.Cf * self.alpha_f) / self.I_z) + ((2 * self.l_r * self.Cr * self.alpha_r) / self.I_z)
        return d_x, d_y, d_theta, d_vx, d_vy, d_r
    
    def deltavelocities_linearized_single_track(self, ax, delta, F_aero, F_roll):
        # Linear model's equations of motion, as reported in L3, slide 29, without linearized coordinates
        d_x = self.vx * np.cos(self.theta) - self.vy * np.sin(self.theta)
        d_y = self.vx * np.sin(self.theta) + self.vy * np.cos(self.theta)
        d_theta = self.r
        d_vx = ax + self.r * self.vy - (F_aero + F_roll) / self.mass  
        d_vy = ((2 * self.Cf * self.alpha_f) / self.mass) + ((2 * self.Cr * self.alpha_r) / self.mass) - self.r * self.vx
        d_r = ((2 * self.l_f * self.Cf * self.alpha_f) / self.I_z) + ((2 * self.l_r * self.Cr * self.alpha_r) / self.I_z)
        return d_x, d_y, d_theta, d_vx, d_vy, d_r
    
    def lateral_forces_linearized_single_track(self, ax, delta, F_aero, F_roll):
        # Linear model's equations of motion, as reported in L3, slide 11, with just linearized lateral forces
        # Total longitudinal force, computed as longitudinal tyres' forces (see the approximation in L2, slide 29) minus air drag force and rolling resistance 
        Fx = self.mass * ax - F_aero - F_roll
        
        d_x = self.vx * np.cos(self.theta) - self.vy * np.sin(self.theta)
        d_y = self.vx * np.sin(self.theta) + self.vy * np.cos(self.theta)
        d_theta = self.r
        d_vx = (Fx - self.Fy_f * np.sin(delta)) / self.mass + self.vy * self.r
        d_vy = (self.Fy_r + self.Fy_f * np.cos(delta)) / self.mass - self.vx * self.r
        d_r = (self.Fy_f * self.l_f * np.cos(delta) - self.Fy_r * self.l_r) / self.I_z
        return d_x, d_y, d_theta, d_vx, d_vy, d_r

    def linear_single_track_model(self, ax, delta):
        """ Linear single-track model with aerodynamic and rolling resistance. """
        # Tire slip angles
        self.alpha_f, self.alpha_r = self.front_rear_slip_angles(delta)
    
        # Front and rear lateral forces
        self.Fy_f, self.Fy_r = self.front_rear_lateral_forces()

        # Aerodynamic drag and rolling resistance forces
        v = np.hypot(self.vx, self.vy)
        F_aero = 0.5 * self.rho * self.C_d * self.A * (v ** 2)
        F_roll = self.C_rr * self.mass * 9.81

        if self.linearization_type == LinearizationType.COMPLETE.name:
            d_x, d_y, d_theta, d_vx, d_vy, d_r = self.completely_linearized_single_track(ax, delta, F_aero, F_roll)
        elif self.linearization_type == LinearizationType.DELTA_VELOCITIES.name:
            d_x, d_y, d_theta, d_vx, d_vy, d_r = self.deltavelocities_linearized_single_track(ax, delta, F_aero, F_roll)
        elif self.linearization_type == LinearizationType.LATERAL_FORCES.name:
            d_x, d_y, d_theta, d_vx, d_vy, d_r = self.lateral_forces_linearized_single_track(ax, delta, F_aero, F_roll)
        
        # Dynamics equations
        dx = np.array([
            d_x,  # dx/dt
            d_y,  # dy/dt
            d_theta,  # dtheta/dt
            d_vx,  # dvx/dt with resistive forces
            d_vy,  # dvy/dt
            d_r  # dr/dt
        ])
        
        return dx



    def nonlinear_single_track_model(self, ax, delta):
        """ Nonlinear single-track model with aerodynamic and rolling resistance. """
        # Tire slip angles
        self.alpha_f, self.alpha_r = self.front_rear_slip_angles(delta)

        # Front and rear lateral forces
        self.Fy_f, self.Fy_r = self.front_rear_lateral_forces()

        # Aerodynamic drag and rolling resistance forces
        v = np.hypot(self.vx, self.vy)
        F_aero = 0.5 * self.rho * self.C_d * self.A * (v ** 2)
        F_roll = self.C_rr * self.mass * 9.81

        # Total longitudinal force, computed as longitudinal tyres' forces (see the approximation in L2, slide 29) minus air drag force and rolling resistance 
        Fx = self.mass * ax - F_aero - F_roll

        d_x = self.vx * np.cos(self.theta) - self.vy * np.sin(self.theta)
        d_y = self.vx * np.sin(self.theta) + self.vy * np.cos(self.theta)
        d_theta = self.r
        d_vx = (Fx - self.Fy_f * np.sin(delta)) / self.mass + self.vy * self.r
        d_vy = (self.Fy_r + self.Fy_f * np.cos(delta)) / self.mass - self.vx * self.r
        d_r = (self.Fy_f * self.l_f * np.cos(delta) - self.Fy_r * self.l_r) / self.I_z

        # Dynamics equations
        dx = np.array([
            d_x,  # dx/dt
            d_y,  # dy/dt
            d_theta,  # dtheta/dt
            d_vx,  # dvx/dt with resistive forces
            d_vy,  # dvy/dt
            d_r,  # dr/dt
        ])
        
        return dx



    def integrate(self, ax, delta):
        """ Select the integrator method and apply it to update the state. """
        if self.integrator == "euler":
            self.euler_step(ax, delta)
        elif self.integrator == "rk4":
            self.rk4_step(ax, delta)

    def euler_step(self, ax, delta):
        """ Euler integration method. """
        dx = self.compute_dx(ax, delta)
        self.update_state(dx)

    def rk4_step(self, ax, delta):
        """ Runge-Kutta 4th order integration method. """
        k1 = self.compute_dx(ax, delta)
        self.update_state(k1, scale=0.5)
        
        k2 = self.compute_dx(ax, delta)
        self.update_state(k2, scale=0.5, revert=k1, revert_scale=0.5)
        
        k3 = self.compute_dx(ax, delta)
        self.update_state(k3, scale=1, revert=k2, revert_scale=0.5)

        k4 = self.compute_dx(ax, delta)
        self.update_state(np.zeros(6), scale=1, revert=k3, revert_scale=1)
        
        # Combine k1, k2, k3, k4 for RK4 update
        dx = (k1 + 2*k2 + 2*k3 + k4) / 6
        self.update_state(dx)

    def compute_dx(self, ax, delta):
        """ Compute the state derivatives using the chosen model. """
        if self.model == "kinematic":
            return self.kinematic_model(ax, delta)
        elif self.model == "linear":
            return self.linear_single_track_model(ax, delta)
        elif self.model == "nonlinear":
            return self.nonlinear_single_track_model(ax, delta) 

    def update_state(self, dx, scale=1, revert=None, revert_scale=1):
        """ Update state with scaled dx. Optionally revert previous state for RK4. """
        if revert is not None:
            self.x -= revert[0] * self.dt * revert_scale
            self.y -= revert[1] * self.dt * revert_scale
            self.theta -= revert[2] * self.dt * revert_scale
            self.vx -= revert[3] * self.dt * revert_scale
            self.vy -= revert[4] * self.dt * revert_scale
            self.r -= revert[5] * self.dt * revert_scale

        self.x += dx[0] * self.dt * scale
        self.y += dx[1] * self.dt * scale
        self.theta += dx[2] * self.dt * scale
        self.vx += dx[3] * self.dt * scale
        self.vy += dx[4] * self.dt * scale
        self.r += dx[5] * self.dt * scale


