# NMPC-based Motion Planning with Adaptive Weighting for Dynamic Object Interception

A Cooperative Dual-arm system for dynamic ball catching, coordinated to mimic human upper-body behavior (two arms moving around a shared torso-like reference with shoulder-style synchronization).

![image](https://github.com/Ashray4/NMPC_based_Motion_Planning_with_Adaptive_Weighting_for_Dynamic_Object_Interception/blob/main/images/Coupled_System.png)

## Ball Trajectory Interception Point Selection Algorithm
This algorithm selects an optimal interception point from a predicted ball trajectory by filtering points within a safety region, classifying them based on proximity to an object, and choosing the point that requires minimal velocity for interception.The Code is in kalman_filter/kalman_filter_bringup/kalman_filter_action_client_3_time_based.py . 

![image](https://github.com/Ashray4/NMPC_based_Motion_Planning_with_Adaptive_Weighting_for_Dynamic_Object_Interception/blob/main/images/Point_selection_algorithm.png)

### 1. Filter Trajectory Points in Safety Region
**Input:** Full predicted ball trajectory
**Output:** Filtered set of candidate points **S**.

- Extract only trajectory points that fall within a predefined safety region **S**.
- This ensures the selected interception point is reachable and safe for the intercepting object.

### 2. Classify Candidate Points Around the Object
For each point in the filtered set **S**, calculate its distance to the object center c<sub>obj</sub>​ and assign it to one of two sets:

**Near-Object Set (S<sub>obj</sub>)**

- **Condition:** *∣∣p<sub>curr</sub>−c<sub>obj</sub>∣∣≤r<sub>obj</sub>*
- Contains points within the object radius **r<sub>obj</sub>**
- These points are in immediate proximity to the object

**Safe-Tracking Set (S<sub>safe</sub>​)**
- **Condition:** *∣∣p<sub>curr</sub>−c<sub>obj</sub>∣∣≤r<sub>safe</sub>*
- Contains points within the safe tracking radius **r<sub>safe</sub>**
- These points are further away but still trackable

**Priority Rule:** If a point qualifies for both sets, **S<sub>obj</sub>** takes priority.

### 3. Evaluate Feasibility and Select Interception Point
**Evaluation Order**

 - First evaluate candidates from **S<sub>obj</sub>**(near-object set)
 - If no feasible point found, evaluate candidates from **S<sub>safe</sub>** (safe-tracking set)

**Interception Velocity Calculation**
For each candidate point, compute the required velocity:
*v<sub>req</sub> = ∣∣p<sub>curr</sub>−c<sub>obj</sub>∣∣/ (t<sub>int</sub> − t<sub>min</sub>)* <br />
<br />
Where:<br />

<strong>p<sub>curr</sub></strong> = current candidate point position

<strong>c<sub>obj</sub></strong> = object center position

<strong>t<sub>int</sub></strong> = estimated interception time for this point

<strong>t<sub>min</sub></strong>​ = minimum time constraint


## Key Features and Software Stack

 ![image](https://github.com/Ashray4/NMPC_based_Motion_Planning_with_Adaptive_Weighting_for_Dynamic_Object_Interception/blob/main/images/Software_stack.png)
 
- **End-to-end ROS 2 stack:** perception → prediction → planning → control (C++/Python)

- **AI perception & prediction:** YOLO detection + Kalman/EKF for real-time ball trajectory estimation

- **Nonlinear MPC planning:** CasADi/Ipopt for synchronized dual-arm motion under constraints

- **Real-time control:** ros2_control torque-PD loop at 1 kHz; ~30 ms planning cycle

- **Sim-to-Real robustness:** Gazebo/MuJoCo simulation parity and reproducible launch configs

- **Safety & limits:** joint/velocity/torque limits, timeouts, and recovery behaviors

- **Modular design:** reusable ROS 2 nodes, clear interfaces , easy extension to new tasks

## Video
[![Watch the video](https://img.youtube.com/vi/LJLC-HzX3G4/0.jpg)](https://www.youtube.com/watch?v=LJLC-HzX3G4)
