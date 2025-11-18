import optas
import casadi as ca
import spatial_casadi as sc

import inspect
import os
import sys 

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from dual_arm_mpc_formulation.dual_arm_mpc_formulation.solvers.casadi_solver.util import generate_robot_kinematics

script_directory = os.path.dirname(
    os.path.abspath(inspect.getfile(inspect.currentframe()))
)
parent_directory = os.path.dirname(script_directory)

print(parent_directory)
urdf_filename = parent_directory + "/dual_arm_mpc_formulation/solvers/casadi_solver/util/urdf/franka_fr3.urdf"

franka_left = optas.RobotModel(
    urdf_filename=urdf_filename, name="robot", time_derivs=[0]
)
franka_right = optas.RobotModel(
    urdf_filename=urdf_filename, name="robot", time_derivs=[0]
)

frankal_base_position = [0.0, -0.58, 0.0, 0, 0, 1.57]
frankar_base_position = [0.0, 0.58, 0.0, 0, 0, -1.57]

franka_left.add_base_frame(
    "global_world", frankal_base_position[:3], frankal_base_position[3:6]
)
franka_right.add_base_frame(
    "global_world", frankar_base_position[:3], frankar_base_position[3:6]
)

tip_left = "fr3_hand"
tip_right = "fr3_hand"

f_kin_l = franka_left.get_global_link_transform_function(tip_left)
f_kin_r = franka_right.get_global_link_transform_function(tip_left)

jacobian_function_l = franka_left.get_global_link_geometric_jacobian_function(
    tip_left, 1
)
jacobian_function_r = franka_right.get_global_link_geometric_jacobian_function(
    tip_left, 1
)

X = ca.SX.sym('X', 3, 3)

q_init = ca.DM(
    [
              0,
-0.7853981633974483,
0,
-2.356194490192345,      
0,
1.5707963267948966,
0.7853981633974483,
0,
-0.7853981633974483,
0,
-2.356194490192345,       
0,
1.5707963267948966,
0.7853981633974483,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
    ]
)
x_l = f_kin_l(q_init[0:7])
x_r = f_kin_r(q_init[7:14])

print(x_r)
print(x_l)

print("Norm: ",ca.sqrt(ca.sumsqr(x_r[:3,3] - x_l[:3,3])))
H1 = ca.DM.eye(4)


H1[1,3] = -x_l[1,3]

obj_trans = ca.DM(
        [
         [1, 0.0, 0.0, 0.0], 
         [0.0, 1, 0.0, 0], 
         [0.0, 0.0, 1, 0.590282], 
         [0, 0, 0, 1]
        ]
    )

test_l = ca.DM([[0.000796327, 1, -6.32767e-17, 0.273109], 
 [1, -0.000796327, 6.92482e-12, -0.00046187], 
 [6.92482e-12, -5.66638e-15, -1, 1.18056], 
 [6.81657e-20, 0, 2.04569e-17, 1]])

#print(ca.mtimes(ca.inv(x_r),obj_trans))
#print(ca.mtimes(ca.inv(x_l),obj_trans))

frankal_base_position = [0.0, -0.58, 0.0, 0, 0, 1.57]
frankar_base_position = [0.0, 0.58, 0.0, 0, 0, -1.57]

tip = "fr3_hand"
franka_left =  generate_robot_kinematics.RobotProperties(frankal_base_position,"franka_left",tip,True)
franka_right = generate_robot_kinematics.RobotProperties(frankar_base_position,"franka_right",tip,True)

print(franka_left.get_cartesian_pose(q_init[0:7]))
print(franka_left.robot_fk(q_init[0:7]))

