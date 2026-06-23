# -*- coding: utf-8 -*-
"""
Created on Sun Feb  5 18:32:40 2023

@author: tmdrj
"""

from config import Config
import numpy as np
import random


class FR:
    def __init__(self, index):
        self.index = index
        self.t = Config().t
        self.accel_sd = Config().accel_sd
        self.alpha_phi = Config().alpha_phi
        self.L = Config().Markov_chain  # In config, Markov chain L
        self.L_size = len(self.L)  # the size of L = 5
        self.L_index = np.array(range(self.L_size))  # [0, 1, 2 .. L-1]
        self.p_l = Config().p_l
        self.p = np.array([0])
        self.state_vector = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 0]]).transpose()
        self.state_vector1 = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 0]]).transpose()
        self.command_vector = np.array([[0, 0, 0]]).transpose()
        self.command_vector1 = np.array([[0, 0, 0]]).transpose()
        self.accel_vector = np.array([[0, 0, 0]]).transpose()
        self.accel_vector1 = np.array([[0, 0, 0]]).transpose()
        self.hat_phi = np.array([[1, self.t, self.t * self.t / 2], [0, 1, self.t], [0, 0, self.alpha_phi]])
        self.phi = np.vstack((np.hstack((self.hat_phi, np.zeros((3, 3)), np.zeros((3, 3)))),
                              np.hstack((np.zeros((3, 3)), self.hat_phi, np.zeros((3, 3)))),
                              np.hstack((np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3))))))
        self.hat_gam_v = np.array([[self.t * self.t / 2, self.t, 0]]).transpose()
        self.gamma_v = np.vstack((np.hstack((self.hat_gam_v, np.zeros((3, 1)), np.zeros((3, 1)))),
                                  np.hstack((np.zeros((3, 1)), self.hat_gam_v, np.zeros((3, 1)))),
                                  np.hstack((np.zeros((3, 1)), np.zeros((3, 1)), self.hat_gam_v))))
        self.hat_gam_w = np.array([[self.t * self.t / 2, self.t, 1]]).transpose()
        self.gamma_w = np.vstack((np.hstack((self.hat_gam_w, np.zeros((3, 1)), np.zeros((3, 1)))),
                                  np.hstack((np.zeros((3, 1)), self.hat_gam_w, np.zeros((3, 1)))),
                                  np.hstack((np.zeros((3, 1)), np.zeros((3, 1)), self.hat_gam_w))))

        # command vector
        self.index_now = np.array([0])
        self.index_now1 = np.array([0])
        self.L_now = np.array([0])

    # command vector and acceleration vector calculation
    def randomness(self):
        self.command_vector1 = np.copy(self.command_vector)
        self.accel_vector1 = np.copy(self.accel_vector)
        self.index_now1 = self.index_now
        self.L_now = np.copy(self.L_index)
        self.p = random.random()
        self.accel_vector = np.array([self.accel_sd * np.random.randn(1), self.accel_sd * np.random.randn(1), np.array([0])])

        if self.p >= self.p_l:
            index_tem = np.where(self.L_now == self.index_now)
            new_index = np.delete(self.L_now, index_tem)
            l_trans = random.randint(0, self.L_size - 2)
            self.index_now = new_index[l_trans]
            self.command_vector = np.array([self.L[self.index_now]]).transpose()

    # FR dynamic calculation
    def fr_dynamics(self):
        self.randomness()
        self.state_vector1 = np.copy(self.state_vector)
        self.state_vector = np.dot(self.phi, self.state_vector) + np.dot(self.gamma_v,self.command_vector) + np.dot(self.gamma_w,self.accel_vector)