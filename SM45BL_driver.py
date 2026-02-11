import sys
import os
from tkinter import *
import numpy as np
import time
sys.path.append("..")
from scservo_sdk import *                 # Uses SCServo SDK library
import pickle

class SM45BL_driver:
    def __init__(self, port:str, motor_ids, baudrate:int=1000000):
        self.motor_ids = motor_ids
        self.n_motor = len(motor_ids)
        self.portHandler = PortHandler(port)
        self.packetHandler = sms_sts(self.portHandler)
        if self.portHandler.openPort():
            print("Succeeded to open the port")
        else:
            print("Failed to open the port: ", port)
            quit()

        # Set port baudrate
        if self.portHandler.setBaudRate(baudrate):
            print("Succeeded to change the baudrate")
        else:
            print("Failed to change the baudrate")
            quit()
        self.default_pos = [2399, 3478, 3248, 699, 2080, 3066]
        self.default_speed = 4500
        self.default_acce = 254
        self.maxPos = 4095
        self.minPos = 0
        self.maxSpeed = 4500
        self.maxAcce = 254
        self.mode_list = {0:"position", 1:"speed", 3:"stepper"}
        self.cur_working_mode = 0
        self.initial_cable_length = [0.488, 0.482, 0.258]
        self.mperstep = 0.05*np.pi/4096 # meter per step
        self.stepperm = 1/self.mperstep
        self.cur_cable_length = self.initial_cable_length.copy()

    def set_midpoint(self):
        assert self.cur_working_mode == 0
        cur_poses = self.readPos(self.motor_ids)
        for i in range(self.n_motor):
            id = self.motor_ids[i]
            self.packetHandler.regWriteTxRx(id, SMS_STS_TORQUE_ENABLE, 1, [0])
        self.packetHandler.RegAction()
        time.sleep(1)
        for i in range(self.n_motor):
            id = self.motor_ids[i]
            cur_pos = cur_poses[i]
            cmd = 128
            self.packetHandler.writeTxRx(id, SMS_STS_TORQUE_ENABLE, 1, [cmd])
        time.sleep(1)
        cur_poses = self.readPos(self.motor_ids)
        for i in range(self.n_motor):
            id = self.motor_ids[i]
            self.packetHandler.regWriteTxRx(id, SMS_STS_TORQUE_ENABLE, 1, [1])    
        self.packetHandler.RegAction()


    def switch_to_mode(self, mode:int)->None:
        if mode not in [0,1,3]:
            print("Invalid mode, please choose from 0, 1, 3")
            return
        for id in self.motor_ids:
            self.packetHandler.regWriteTxRx(id, SMS_STS_MODE, 1, [mode])
        self.cur_working_mode = mode
        self.packetHandler.RegAction()

        for id in self.motor_ids:
            if mode == 3 or mode == 1:
                txpacket = [self.packetHandler.scs_lobyte(0), self.packetHandler.scs_hibyte(0), self.packetHandler.scs_lobyte(0), self.packetHandler.scs_hibyte(0)]
                self.packetHandler.regWriteTxRx(id, SMS_STS_MIN_ANGLE_LIMIT_L, len(txpacket), txpacket)
            else:
                txpacket = [self.packetHandler.scs_lobyte(0), self.packetHandler.scs_hibyte(0), self.packetHandler.scs_lobyte(4095), self.packetHandler.scs_hibyte(4095)]
                self.packetHandler.regWriteTxRx(id, SMS_STS_MIN_ANGLE_LIMIT_L, len(txpacket), txpacket)
        self.packetHandler.RegAction()
        print(f"Switched to mode: {self.mode_list[mode]}")

    def moveToPos_abs(self, motor_ids, target_pos, speed = None, acc = None):
        assert len(motor_ids) == len(target_pos)
        nMotor = len(motor_ids)
        if speed is None:
            speed = [self.default_speed for _ in range(nMotor)]
        if acc is None:
            acc = [self.default_acce for _ in range(nMotor)]
        for i in range(nMotor):
            tar_pos = target_pos[i]
            if tar_pos > self.maxPos:
                tar_pos = self.maxPos
            if tar_pos < self.minPos:
                tar_pos = self.minPos
            scs_comm_result = self.packetHandler.RegWritePosEx(motor_ids[i], tar_pos, speed[i], acc[i])
        self.packetHandler.RegAction()

    def moveToPos_rel(self, motor_ids, pos_diff, speed = None, acc = None):
        pos_list = self.readPos(motor_ids)
        for i in range(len(motor_ids)):
            pos_list[i] += pos_diff[i]
        self.moveToPos_abs(motor_ids, pos_list, speed, acc)

    def moveWithSpeed(self, motor_ids, target_speed, acc_list = None):
        assert self.cur_working_mode == 1
        nMotor = len(motor_ids)
        if acc_list is None:
            acc_list = [self.default_acce for _ in range(nMotor)]
        for i in range(nMotor):
            id = motor_ids[i]
            speed = target_speed[i]
            if speed < 0:
                speed = 65536+speed
            acc = acc_list[i]
            txpacket = [acc, 0, 0, 0, 0, self.packetHandler.scs_lobyte(speed), self.packetHandler.scs_hibyte(speed)]
            self.packetHandler.regWriteTxRx(id, SMS_STS_ACC, len(txpacket), txpacket)
        self.packetHandler.RegAction()

    def moveStepper(self, motor_ids, steps_list, target_speed = None, acc_list = None):
        assert self.cur_working_mode == 3
        nMotor = len(motor_ids)
        if target_speed is None:
            target_speed = [self.default_speed for _ in range(nMotor)]
        if acc_list is None:
            acc_list = [self.default_acce for _ in range(nMotor)]
        for i in range(nMotor):
            id = motor_ids[i]
            speed = target_speed[i]
            acc = acc_list[i]
            step = steps_list[i]
            if step < 0:
                step = max(-32766, step)
                step = -32766 - step
                speed = -32766 + abs(speed)
            txpacket = [acc, self.packetHandler.scs_lobyte(step), self.packetHandler.scs_hibyte(step), 0, 0,self.packetHandler.scs_lobyte(speed), self.packetHandler.scs_hibyte(speed)]
            self.packetHandler.regWriteTxRx(id, SMS_STS_ACC, len(txpacket), txpacket)
        self.packetHandler.RegAction()
    
    def move_all_motors_manual(self, motor_ids)->None:
        assert self.cur_working_mode == 0
        def move_id(motor_id:int):
            def move_to(position):
                self.moveToPos_abs([motor_id], [int(position)])
            return move_to
        root = Tk()
        root.title("command panel for motors")
        cur_poses = self.readPos(motor_ids)
        for i in range(len(motor_ids)):
            motor_id = motor_ids[i]
            scale_i = Scale(root, command = move_id(motor_id), from_ = 0, to = 4095, 
                    orient = HORIZONTAL, length = 400, label = 'motor id' + str(motor_id))
            scale_i.set(cur_poses[i])
            scale_i.pack()
        root.mainloop()

    def readPos(self, motor_ids):
        pos = []
        for id in motor_ids:
            posi, com_result, scs_error = self.packetHandler.ReadPos(id)
            pos.append(posi)
        return pos
    
    def close_driver(self):
        self.portHandler.closePort()

if __name__ == '__main__':
    # print("SMS_STS_MODE: ", SMS_STS_MODE)
    motor_ids = [1,2,3,4,5,6,7,8]
    driver = SM45BL_driver("/dev/ttyUSB0", motor_ids, baudrate=1000000)
    driver.switch_to_mode(0)
    time.sleep(0.1)
    # driver.set_midpoint()
    print("motor pos: ", driver.readPos(motor_ids))
    # driver.moveToPos_abs(motor_ids, [2048 for _ in motor_ids], speed = [1000 for _ in motor_ids])
    driver.move_all_motors_manual(motor_ids)
    time.sleep(1)  
    driver.close_driver()

