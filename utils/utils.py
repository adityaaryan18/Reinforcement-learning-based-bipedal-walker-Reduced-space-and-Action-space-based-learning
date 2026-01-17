import numpy as np

def RobotFixedPointState():
    nq = 13
    nv = 12
    q = np.zeros((nq,))
    qdot = np.zeros((nv,))
    q[0:3] = [0,0,0.41] #torso position x,y,z
    q[3:7] = [1,0,0,0]  #torso orientation in quaternions (quat 1,0,0,0 = euler 0,0,0); can try with a small pitch like 0.3
    q[7] = 0 #lhip AA
    q[8] = 0.4 #lthigh FE
    q[9] = -1 #lknee FE
    q[10] = 0 #rhip AA
    q[11] = 0.4 #rthigh FE
    q[12] = -1 #rknee FE
    
    return q,qdot
