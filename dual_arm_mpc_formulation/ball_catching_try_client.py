import rclpy
from rclpy.node import Node
from rclpy.service import Service

from std_srvs.srv import Trigger,SetBool

import sys
import os
import inspect
import shutil
import glob

class BallCatchingTrial(Node):

    def __init__(self):
        super().__init__('ball_catching_trial')
        self.rob_storage_cli = self.create_client(Trigger, 'storage_and_plot_points')
        self.kf_storage_cli = self.create_client(SetBool, 'plot_kf')
        while not self.rob_storage_cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('service not available, waiting again...')
        self.rob_req = Trigger.Request()
        self.kf_req = SetBool.Request()

    def send_kf_request(self):
        self.kf_req.data = True
        self.future = self.kf_storage_cli.call_async(self.kf_req)
        rclpy.spin_until_future_complete(self, self.future,timeout_sec = 6)
        return self.future.result()

    def send_rob_request(self):

        self.future = self.rob_storage_cli.call_async(self.rob_req)
        rclpy.spin_until_future_complete(self, self.future,timeout_sec = 40)
        return self.future.result()


def main(args=None):
    rclpy.init(args=args)
    count = 0

    ball_catching_client = BallCatchingTrial()

    if len(sys.argv) < 2:
        print("usage: python3 ball_catching_try_client.py <trial_name>")
        sys.exit(1)

    script_directory = os.path.dirname(
            os.path.abspath(inspect.getfile(inspect.currentframe()))
        )
    parent_directory = os.path.dirname(script_directory)

    newpath = parent_directory + "/tries"
    if not os.path.exists(newpath):
        os.makedirs(newpath)

    #create the folder for the given name
    new_folder = newpath + '/' + sys.argv[1]
    if not os.path.exists(new_folder):
        os.makedirs(new_folder)
    
    
    while True:
        kf_response = ball_catching_client.send_kf_request()
        rob_response = ball_catching_client.send_rob_request()
        print(kf_response)
        print(rob_response)

        if kf_response.success and rob_response.success:
            list_of_files_kf = glob.glob(parent_directory + '/kalman_filter/kalman_filter_bringup/plots/*')
            list_of_files_kf_pickle = glob.glob(parent_directory + '/kalman_filter/kalman_filter_bringup/pickles/*')
            list_of_files_rob = glob.glob(parent_directory + '/dual_arm_mpc_formulation/plots/*')
        
            if not os.path.exists(new_folder + '/' + str(count)):
                os.makedirs(new_folder + '/' + str(count))

            if list_of_files_kf:
                latest_file = max(list_of_files_kf, key=os.path.getctime)
                source = latest_file
                destination = new_folder + '/' + str(count)
                print("latest_file: ",latest_file)
                dest = shutil.move(source, destination)
                print(dest)
            if list_of_files_kf_pickle:
                latest_file = max(list_of_files_kf_pickle, key=os.path.getctime)
                source = latest_file
                destination = new_folder + '/' + str(count)
                print("latest_file: ",latest_file)
                dest = shutil.move(source, destination)
                source = list_of_files_kf_pickle[-2]
                destination = new_folder + '/' + str(count)
                print("latest_file: ",latest_file)
                dest = shutil.move(source, destination)
                print(dest)
            if list_of_files_rob:
                latest_file = max(list_of_files_rob, key=os.path.getctime)
                source = latest_file
                destination = new_folder + '/' + str(count)
                print("latest_file: ",latest_file)
                dest = shutil.move(source, destination)
                print(dest)
        
        else:
            print("no data available or plots generated")
        count = count + 1
        input("press enter to store new")



if __name__ == '__main__':
    main()