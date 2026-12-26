from cubic_spline_planner import *
from casadi import *
from casadi.tools import *

# MPC time
T =  1.0 # Horizon length in seconds
dt = 0.05 # Horizon timesteps
N = int(T/dt) # Horizon total points

max_steer = 3.14  # Maximum steering angle in radians
min_steer = -3.14  # Minimum steering angle in radians

def casadi_model():
    global F

    # Control
    # Create 1r-1c matrix containing control inputs. 
    # Set steer as element
    u = MX.sym("u",1)
    steer = u[0]
    
    # Constants - Model parameters
    Lr = 1.42 
    Lf = 1.156
    L = Lf + Lr
    mass = 1200
    Iz = 1792
    #Paceijka's Magic Formula parameters
    B, C, D, E = 7.1433, 1.3507 , 1.0489, -0.0074722
    Fz = mass*9.81

    # Kinematic single-track model
    # State
    x = MX.sym("x",4)
    sx    = x[0]  # position x
    sy    = x[1]  # position y
    yaw   = x[2]  # yaw
    speed = x[3]

    beta = arctan((Lr/L)*tan(steer))

    # # ODE right hand side
    sxdot    = speed*cos(yaw+beta)
    sydot    = speed*sin(yaw+beta)
    yawdot   = (speed/Lr)*tan(beta)
    speeddot = 0.0

    # sxdot    = speed*cos(yaw)
    # sydot    = speed*sin(yaw)
    # yawdot   = (speed/L)*tan(steer)
    # speeddot = 0.0

    # Concatenate vertically the expressions creating a row vector
    xdot = vertcat(sxdot, sydot, yawdot, speeddot)

    # Non-linear single-track model
    # State
    # x = MX.sym("x",6)
    # sx    = x[0]  # position x
    # sy    = x[1]  # position y
    # yaw   = x[2]  # yaw
    # long_speed = x[3] # longitudinal speed
    # lateral_speed = x[4] # lateral speed
    # yaw_rate = x[5] # yaw rate

    # Tire parameters
    # alpha_f = steer - atan2((lateral_speed + Lf*yaw_rate), long_speed)
    # alpha_r = -atan2((lateral_speed - Lr*yaw_rate), long_speed)
    # Fz_f = Fz*Lr/L
    # Fz_r = Fz*Lf/L
    # Fy_f = Fz_f*D*sin(C*atan(B*alpha_f - E*(B*alpha_f - atan(B*alpha_f))))
    # Fy_r = Fz_r*D*sin(C*atan(B*alpha_r - E*(B*alpha_r - atan(B*alpha_r))))

    # ODE right hand side
    # sxdot    = long_speed*cos(yaw) - lateral_speed*sin(yaw)
    # sydot    = long_speed*sin(yaw) + lateral_speed*cos(yaw)
    # yawdot   = yaw_rate
    # longitudinal_speeddot = 0.0 # We do not consider the longitudinal dynamics
    # lateral_speeddot = (Fy_r + Fy_f*cos(steer))/mass - long_speed*yaw_rate
    # yaw_ratedot = (Lf*Fy_f*cos(steer) - Lr*Fy_r)/Iz

    # Concatenate vertically the expressions creating a row vector
    # xdot = vertcat(sxdot, sydot, yawdot, longitudinal_speeddot, lateral_speeddot, yaw_ratedot)

    # ODE right hand side function
    # as input are used the state and control inputs,
    # and as output the row vector containing the model expressions
    f = Function('f', [x,u],[xdot])

    # Integrate the step with Explicit Euler
    IN = 1
    xj = x
    for i in range(IN):
        fj = f(xj,u)
        xj += dt*fj/IN

    # Discrete time dynamics function
    F = Function('F', [x,u],[xj])

def opt_step(target, state, x_error_weight=100.0, y_error_weight=100.0, heading_error_weight=10.0, control_rate_weight=1000.0, control_effort_weight=1000.0):
    global F

    # Control for all segments
    nu = N #number of states
    Us = MX.sym("U",nu) #steer control input

    # Initial conditions
    x0 = [state.x, state.y, state.theta, state.vx]
    # x0 = [state.x, state.y, state.theta, state.vx, state.vy, state.r]
    X0 = MX(x0) # vector containing the initial state

    J = 0 # objective function that should be minimized by the nlp solver

    # build graph
    X=X0
    G = None
    lbg = []
    ubg = []

    # For every temporal step
    for k in range(nu):
        X = F(X, vertcat(Us[k])) #Integrate the step
        gain_mult = 1
        # give more importance to the last step using a bigger gain
        if(k == nu-1):
            gain_mult = 10 #You can use this multiplier as terminal cost
        J += x_error_weight*gain_mult*(X[0]-target[k][0])**2 #x error cost 
        J += y_error_weight*gain_mult*(X[1]-target[k][1])**2 #y error cost
        J += heading_error_weight*gain_mult*(X[2] - target[k][2])**2 #heading error cost
        if(k != nu-1):
            J += control_rate_weight*gain_mult*(Us[k+1] - Us[k])**2 #control rate cost
    # G = X[index] #if you want to set a state to constrain in arg["lbg"] and arg["ubg"]. It can be ignored
    # J coefficients can be modified

    # Objective function and constraints
    J += mtimes(Us.T,Us)*control_effort_weight #Consider to set this weight dependent on speed (to be tuned: either the constant case that the speed-dependent one)

    # NLP
    nlp = {'x':vertcat(Us), 'f':J}
    
    # Allocate an NLP solver
    opts = {
    "ipopt.tol": 1e-3,
    "ipopt.acceptable_tol": 1e-2,
    "ipopt.acceptable_iter": 5,
    "ipopt.max_iter": 20,
    "ipopt.print_level": 1,
    "expand": True,
    }

    solver = nlpsol("solver", "ipopt", nlp, opts)
    arg = {}

    # Bounds on u and initial condition
    arg["lbx"] =  vertcat(min_steer*np.ones(nu)) # lower bound for steer
    arg["ubx"] =  vertcat(max_steer*np.ones(nu)) # upper bound for steer
    arg["x0"] =    0.0 # first guess, steer initial value

    #These can be ingnored 
    # # Bounds on g
    # arg["lbg"] = lower_bound on a state
    # arg["ubg"] = inf

    # Solve the problem
    res = solver(**arg)
    #print "f:", res["f"]
    ctrls = reshape(res["x"], (nu,1)).T #reshape to have a row for each step

    # Returning the steer linked to the first time step
    return ctrls[0][0]