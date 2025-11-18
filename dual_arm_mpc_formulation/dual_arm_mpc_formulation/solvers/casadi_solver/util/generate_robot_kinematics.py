import optas
import casadi as ca
import spatial_casadi as sc

import inspect 
import os 


# script_directory = os.path.dirname(os.path.abspath( 
#     inspect.getfile(inspect.currentframe()))) 

# urdf_filename = script_directory + "/urdf/franka_fr3.urdf"

# franka_left = optas.RobotModel(
#     urdf_filename=urdf_filename, name="robot", time_derivs=[0]
# )
# franka_right = optas.RobotModel(
#     urdf_filename=urdf_filename, name="robot", time_derivs=[0]
# )

# frankal_base_position = [0.0, -0.75, 0.0, 0, 0, 1.57]
# frankar_base_position = [0.0, 0.75, 0.0, 0, 0, -1.57]

# franka_left.add_base_frame(
#     "global_world", frankal_base_position[:3], frankal_base_position[3:6]
# )
# franka_right.add_base_frame(
#     "global_world", frankar_base_position[:3], frankar_base_position[3:6]
# )

# tip = "fr3_hand"

# f_kin_l = franka_left.get_global_link_transform_function(tip)
# f_kin_r = franka_right.get_global_link_transform_function(tip)

# f_kin_l.save( script_directory +  "/f_kin_l.casadi")
# f_kin_r.save( script_directory +  "/f_kin_r.casadi")

# jacobian_function_l = franka_left.get_global_link_geometric_jacobian_function(
#     tip, 1
# )
# jacobian_function_r = franka_right.get_global_link_geometric_jacobian_function(
#     tip, 1
# )

# jacobian_function_l.save( script_directory +  "/jacobian_function_l.casadi")
# jacobian_function_r.save( script_directory +  "/jacobian_function_r.casadi")

class RobotProperties:
    def __init__(
        self,
        robot_base_position=[0.0, 0.0, 0.0, 0, 0, 0],
        robot_name="robot1",
        tip_link="ee_link",
        save_me = False
    ):
        self.robot_name = robot_name
        self.save_me = save_me
        self.parent_directory = self.get_parent_directory()
        self.robot_model = self.generate_robot_model(
            robot_base_position
        )  # add self collision links later
        self.nq = self.robot_model.ndof
        self.ndq = self.robot_model.ndof
        self.nddq = self.robot_model.ndof
        self.generate_robot_kinematics(tip_link=tip_link)
        self.obj_trans = ca.DM(
        [
        [0.000796327, 1, 0.0, 0.273109], 
        [1, -0.000796327, 0.0, -0.00046187], 
        [0.0, 0.0, -1, 0.0], 
        [0.0, 0, 0.0, 1]
        ]
    )
    def get_parent_directory(self):

        # loading the robot urdf for casadi functions (add type checks later)
        script_directory = os.path.dirname(
            os.path.abspath(inspect.getfile(inspect.currentframe()))
        )
        parent_directory = os.path.dirname(script_directory)

        script_directory = os.path.dirname(
        os.path.abspath(inspect.getfile(inspect.currentframe()))
        )
        parent_directory = os.path.dirname(script_directory)

        return parent_directory

    def robot_forward_kinematics_function(self):
        return self.robot_fk
    
    def robot_jacobian_function(self):
        return self.robot_jk
    
    def generate_robot_model(self, robot_base_position=[0.0, 0.0, 0.0, 0, 0, 0]):

        urdf_filename = self.parent_directory + "/util/urdf/franka_fr3.urdf"
        #print(urdf_filename)
        robot_model = optas.RobotModel(
            urdf_filename=urdf_filename, name=self.robot_name, time_derivs=[2]
        )
        # robot base position
        if robot_base_position:
            ur_base = robot_base_position
            robot_model.add_base_frame("global_world", ur_base[:3], ur_base[3:6])
        else:
            raise Exception("Base position is either empty or wrongly specified")

        return robot_model

    def generate_robot_kinematics(self, tip_link="ee_link"):

        # robot kinematics properties
        tip = tip_link
        f_kin_ur = self.robot_model.get_global_link_transform_function(tip, 1)
        j_kin_ur = self.robot_model.get_global_link_geometric_jacobian_function(tip, 1)

        self.robot_fk = f_kin_ur
        self.robot_jk = j_kin_ur

        if self.save_me:
          # saving and creating directories
          directory_name = (
              self.parent_directory
              + "/util/robot_kinematics/"
              + self.robot_name
          )
  
          if not os.path.exists(directory_name):
              try:
                  os.mkdir(directory_name)
                  print(f"Directory '{directory_name}' created successfully.")
              except PermissionError:
                  print(f"Permission denied: Unable to create '{directory_name}'.")
              except Exception as e:
                  print(f"An error occurred: {e}")
          #else:
              #print(f"Directory '{directory_name}' already exists. Saving")
  
          f_kin_ur.save(directory_name + "/" + self.robot_name + "_fk.casadi")
          j_kin_ur.save(directory_name + "/" + self.robot_name + "_jk.casadi")

    def get_cartesian_pose(self, q_init):
        if not isinstance(q_init, ca.DM):
            raise TypeError("Expected a casadi DM instance.")
        if not q_init.is_empty():
            x_trans = self.robot_fk(q_init)
            x_pos = x_trans[0:3, 3]
            x_rot = x_trans[0:3, 0:3]
            x_rot_q = sc.Rotation.from_matrix(x_rot).as_quat()
            x_pose = ca.vertcat(x_pos,x_rot_q)
        else:
            raise TypeError("q_init is empty")
        
        return x_pose
    
    def get_obj_pose(self,q):
        
        robot_fk = self.robot_forward_kinematics_function()
        obj_trans = ca.mtimes(robot_fk(q),self.obj_trans)
        obj_position = obj_trans[:3,3]
        obj_quat = sc.Rotation.from_matrix(obj_trans[:3,:3]).as_quat()
        
        return ca.vertcat(obj_position,obj_quat)