import numpy as np
from test_rl import DummyAgent

def main(args):
    from env.biped_env import BipedEnv 
    from controllers.walking_controller import WalkingController
    env = BipedEnv(args)
    time = 0
    siminit = True
    env.tilt_gravity_field(0)
    control = WalkingController(env,args)
    rtree_ctrl = np.zeros((3,))
    ltree_ctrl = np.zeros((3,))
    action = DummyAgent(env)

    # print(env.data.qpos)
    # print(env.data.qvel)

    env.set_leg_configuration('right',hip_q = 0,thigh_q = 0.4,shank_q= -1) 
    env.set_leg_configuration('left',hip_q = 0,thigh_q = 0.4,shank_q= -1)

    # print(env.lhip_joint_pos-env.rhip_joint_pos)
    
    # print(env.data.qpos)
    # print(env.data.qvel)

    while env.is_alive:
        while siminit: # this ensures that simulation start when both foot are touching the ground
            env.step()
            if env.lfoot_contact_flag and env.rfoot_contact_flag:
                siminit = False
                time+= env.model.opt.timestep
        env.step(rtree_ctrl,ltree_ctrl)      
        rtree_ctrl,ltree_ctrl = control.get_action(action)
        time+= env.model.opt.timestep
    env.stop()
    if control.log_enable:
        log_data = control.logger
        log_data.log_dump('biped_data.txt')  # Save the logged data to a CSV file
    


if __name__ == "__main__":

    args = {}

    # env arguments
    args['is_render']   = True
    args['xml_file']    = 'biped.xml'
    args['cam_azi']     = 90
    args['cam_ele']     = -10
    args['cam_dist']    =  5

    args['log_enable']                  = True

    # task specific arguments 
    args['foot_position_task_weight']   = 50
    args['lin_mom_task_weight']         = 50
    args['torso_ori_task_weight']       = 50
    args['joint_tracking_weight']       = 1
    args['joint_torque_control_cost']   = 0.0
    args['force_control_cost']          = 0
    args['Kp_foot_pos_track']           = 2500
    args['Kd_foot_pos_track']           = 500
    args['Kd_foot_vel_damp']            = 20
    args['Kp_com']                      = 16000
    args['Kd_com']                      = 1000
    args['Kp_torso']                    = 2800
    args['Kd_torso']                    = 100
    args['Kp_q']                        = 100
    args['Kd_q']                        = 10

    #controller arguments
    args['joint_cntrl_timestep']            = 0.001
    args['high_cntrl_timestep']             = 0.1#0.05
    args['des_com_height']                  = 0.39
    args['once_per_step_high_ctrl_flag']    = True
    args['step_height']                     = 0.05
    args['walk_mode']                       = 'alipm' 
    args['gravity']                         = 9.81
    args['mpc_horizon']                     = 4
    args['des_forward_vel']                 = 0.4
    args['des_lateral_vel']                 = 0.0
    args['hip_width']                       = 2*0.0636
    args['mass']=10


    main(args)