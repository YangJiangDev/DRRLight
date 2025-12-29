import pickle
import numpy as np
import json
import sys
import pandas as pd
import os
import cityflow as engine
import time
from multiprocessing import Process
import copy
import torch
from models.reward_model import RewardModel


class Intersection:
    def __init__(self, inter_id, dic_traffic_env_conf, eng, light_id_dict, path_to_log, lanes_length_dict):
        self.inter_id = inter_id  
        self.inter_name = "intersection_{0}_{1}".format(inter_id[0], inter_id[1]) 
        self.eng = eng
        self.dic_traffic_env_conf = dic_traffic_env_conf
        self.lane_length = lanes_length_dict
        self.obs_length = dic_traffic_env_conf["OBS_LENGTH"] 
        self.num_lane = dic_traffic_env_conf["NUM_LANE"]
        self.max_lane = dic_traffic_env_conf["MAX_LANE"]
        self.padding = False
        self.padding1 = [0 for _ in range((self.max_lane-self.num_lane) * 4)]
        self.padding2 = [0 for _ in range(self.max_lane-self.num_lane)]  
        self.list_approachs = ["W", "E", "N", "S"]
        self.dic_approach_to_node = {"W": 0, "E": 2, "S": 1, "N": 3}
        self.dic_entering_approach_to_edge = {"W": "road_{0}_{1}_0".format(inter_id[0] - 1, inter_id[1])}
        self.dic_entering_approach_to_edge.update({"E": "road_{0}_{1}_2".format(inter_id[0] + 1, inter_id[1])})
        self.dic_entering_approach_to_edge.update({"N": "road_{0}_{1}_3".format(inter_id[0], inter_id[1] + 1)})
        self.dic_entering_approach_to_edge.update({"S": "road_{0}_{1}_1".format(inter_id[0], inter_id[1] - 1)})
        self.dic_exiting_approach_to_edge = {
            approach: "road_{0}_{1}_{2}".format(inter_id[0], inter_id[1], self.dic_approach_to_node[approach]) for
            approach in self.list_approachs}
        self.list_phases = dic_traffic_env_conf["PHASE"]
        self.list_entering_lanes = []
        for (approach, lane_number) in zip(self.list_approachs, dic_traffic_env_conf["NUM_LANES"]):
            self.list_entering_lanes += [self.dic_entering_approach_to_edge[approach] + "_" + str(i) for i in
                                         range(lane_number)]
        self.list_exiting_lanes = []
        for (approach, lane_number) in zip(self.list_approachs, dic_traffic_env_conf["NUM_LANES"]):
            self.list_exiting_lanes += [self.dic_exiting_approach_to_edge[approach] + "_" + str(i) for i in
                                        range(lane_number)]
        self.list_lanes = self.list_entering_lanes + self.list_exiting_lanes
        self.adjacency_row = light_id_dict["adjacency_row"]
        self.neighbor_ENWS = light_id_dict["neighbor_ENWS"]
        self.dic_lane_vehicle_previous_step = {}
        self.dic_lane_vehicle_previous_step_in = {}
        self.dic_lane_waiting_vehicle_count_previous_step = {}
        self.dic_vehicle_speed_previous_step = {}
        self.dic_vehicle_distance_previous_step = {}
        self.dic_vehicle_delay_previous_step_in = {}
        self.dic_lane_vehicle_current_step_in = {}
        self.dic_lane_vehicle_current_step = {}
        self.dic_lane_waiting_vehicle_count_current_step = {}
        self.dic_vehicle_speed_current_step = {}
        self.dic_vehicle_distance_current_step = {}
        self.list_lane_vehicle_previous_step_in = []
        self.list_lane_vehicle_current_step_in = []
        self.dic_vehicle_arrive_leave_time = dict()  
        self.dic_vehicle_waiting_time = dict()
        self.list_vehicle_queue = []
        self.dic_feature = {}  
        self.dic_feature_previous_step = {}  
        self.dic_vehicle_delay_current_step_in = {}
        self.all_yellow_phase_index = -1
        self.all_red_phase_index = -2
        self.current_phase_index = 1
        self.previous_phase_index = 1
        self.eng.set_tl_phase(self.inter_name, self.current_phase_index)
        path_to_log_file = os.path.join(path_to_log, "signal_inter_{0}.txt".format(self.inter_name))
        df = [self.get_current_time(), self.current_phase_index]
        df = pd.DataFrame(df)
        df = df.transpose()
        df.to_csv(path_to_log_file, mode="a", header=False, index=False)
        self.next_phase_to_set_index = None
        self.current_phase_duration = -1
        self.all_red_flag = False
        self.all_yellow_flag = False
        self.flicker = 0

    def set_signal(self, action, action_pattern, yellow_time, path_to_log):
        if self.all_yellow_flag:
            self.flicker = 0
            if self.current_phase_duration >= yellow_time:  
                self.current_phase_index = self.next_phase_to_set_index
                self.eng.set_tl_phase(self.inter_name, self.current_phase_index) 
                path_to_log_file = os.path.join(path_to_log, "signal_inter_{0}.txt".format(self.inter_name))
                df = [self.get_current_time(), self.current_phase_index]
                df = pd.DataFrame(df)
                df = df.transpose()
                df.to_csv(path_to_log_file, mode="a", header=False, index=False)
                self.all_yellow_flag = False
        else:
            if action_pattern == "switch":  
                if action == 0: 
                    self.next_phase_to_set_index = self.current_phase_index
                elif action == 1:  
                    self.next_phase_to_set_index = (self.current_phase_index + 1) % len(self.list_phases)
                else:
                    sys.exit("action not recognized\n action must be 0 or 1")
            elif action_pattern == "set": 
                self.next_phase_to_set_index = action + 1
            if self.current_phase_index == self.next_phase_to_set_index:
                pass
            else:  
                self.eng.set_tl_phase(self.inter_name, 0) 
                path_to_log_file = os.path.join(path_to_log, "signal_inter_{0}.txt".format(self.inter_name))
                df = [self.get_current_time(), self.current_phase_index]
                df = pd.DataFrame(df)
                df = df.transpose()
                df.to_csv(path_to_log_file, mode="a", header=False, index=False)
                self.current_phase_index = self.all_yellow_phase_index
                self.all_yellow_flag = True
                self.flicker = 1
    def update_previous_measurements(self):
        self.previous_phase_index = self.current_phase_index
        self.dic_lane_vehicle_previous_step = self.dic_lane_vehicle_current_step
        self.dic_lane_vehicle_previous_step_in = self.dic_lane_vehicle_current_step_in
        self.dic_lane_waiting_vehicle_count_previous_step = self.dic_lane_waiting_vehicle_count_current_step
        self.dic_vehicle_speed_previous_step = self.dic_vehicle_speed_current_step
        self.dic_vehicle_distance_previous_step = self.dic_vehicle_distance_current_step
        self.dic_vehicle_delay_previous_step_in = self.dic_vehicle_delay_current_step_in

    def update_current_measurements(self, simulator_state):
        def _change_lane_vehicle_dic_to_list(dic_lane_vehicle):
            list_lane_vehicle = []
            for value in dic_lane_vehicle.values():
                list_lane_vehicle.extend(value)
            return list_lane_vehicle
        if self.current_phase_index == self.previous_phase_index:
            self.current_phase_duration += 1
        else:
            self.current_phase_duration = 1
        self.dic_lane_vehicle_current_step = {}
        self.dic_lane_vehicle_current_step_in = {}
        self.dic_lane_waiting_vehicle_count_current_step = {}
        self.dic_vehicle_delay_current_step_in = {}
        for lane in self.list_entering_lanes:
            self.dic_lane_vehicle_current_step_in[lane] = simulator_state["get_lane_vehicles"][lane]
        for lane in self.list_lanes:
            self.dic_lane_vehicle_current_step[lane] = simulator_state["get_lane_vehicles"][lane]
            self.dic_lane_waiting_vehicle_count_current_step[lane] = simulator_state["get_lane_waiting_vehicle_count"][lane]
        self.dic_vehicle_speed_current_step = simulator_state["get_vehicle_speed"]
        self.dic_vehicle_distance_current_step = simulator_state["get_vehicle_distance"]
        self.list_lane_vehicle_current_step_in = _change_lane_vehicle_dic_to_list(self.dic_lane_vehicle_current_step_in)
        self.list_lane_vehicle_previous_step_in = _change_lane_vehicle_dic_to_list(self.dic_lane_vehicle_previous_step_in)
        for veh_id, veh_speed in self.dic_vehicle_speed_current_step.items():
            if veh_id in self.list_lane_vehicle_current_step_in:  
                if veh_id in self.dic_vehicle_delay_previous_step_in:
                    if veh_speed <= 0.1:
                        self.dic_vehicle_delay_current_step_in[veh_id] = self.dic_vehicle_delay_previous_step_in[veh_id] + 1
                    else:
                        self.dic_vehicle_delay_current_step_in[veh_id] = self.dic_vehicle_delay_previous_step_in[veh_id]
                else:
                    if veh_speed <= 0.1:
                        self.dic_vehicle_delay_current_step_in[veh_id] = 1
                    else:
                        self.dic_vehicle_delay_current_step_in[veh_id] = 0
        list_vehicle_new_arrive = list(set(self.list_lane_vehicle_current_step_in) - set(self.list_lane_vehicle_previous_step_in))
        if not self.list_lane_vehicle_previous_step_in:
            list_vehicle_new_left = []
        else:
            list_vehicle_new_left = list(set(self.list_lane_vehicle_previous_step_in) -
                                         set(self.list_lane_vehicle_current_step_in))
        self._update_arrive_time(list_vehicle_new_arrive)
        self._update_left_time(list_vehicle_new_left)
        self._update_vehicle_waiting_time(list_vehicle_new_left)
        self._update_vehicle_queue()
        self._update_feature()

    def _update_leave_entering_approach_vehicle(self):
        list_entering_lane_vehicle_left = []
        if not self.dic_lane_vehicle_previous_step:  
            for _ in self.list_entering_lanes:
                list_entering_lane_vehicle_left.append([])
        else:
            last_step_vehicle_id_list = []
            current_step_vehilce_id_list = []
            for lane in self.list_entering_lanes:
                last_step_vehicle_id_list.extend(self.dic_lane_vehicle_previous_step[lane])
                current_step_vehilce_id_list.extend(self.dic_lane_vehicle_current_step[lane])

            list_entering_lane_vehicle_left.append(
                list(set(last_step_vehicle_id_list) - set(current_step_vehilce_id_list))
            )
        return list_entering_lane_vehicle_left

    def _update_arrive_time(self, list_vehicle_arrive):
        ts = self.get_current_time()
        for vehicle in list_vehicle_arrive:
            if vehicle not in self.dic_vehicle_arrive_leave_time:
                self.dic_vehicle_arrive_leave_time[vehicle] = {"enter_time": ts, "leave_time": np.nan}

    def _update_left_time(self, list_vehicle_left):
        ts = self.get_current_time()
        for vehicle in list_vehicle_left:
            try:
                self.dic_vehicle_arrive_leave_time[vehicle]["leave_time"] = ts
            except KeyError:
                print("vehicle not recorded when entering")
                sys.exit(-1)

    def _update_vehicle_waiting_time(self, list_vehicle_left):
        for vehicle in list_vehicle_left:
            if "shadow" in vehicle:  
                vehicle = vehicle[:-7]
            self.dic_vehicle_waiting_time[vehicle] = self.dic_vehicle_delay_previous_step_in[vehicle]

    def _update_vehicle_queue(self):
        res = [self.dic_lane_waiting_vehicle_count_current_step[lane] for lane in self.list_entering_lanes]
        total_queue = sum(res)
        self.list_vehicle_queue.append(total_queue)

    def _update_feature(self):
        dic_feature = dict()
        dic_feature["cur_phase"] = [self.current_phase_index]
        if self.current_phase_index > 0:         
            dic_feature["phase_total"] = self._get_total_phase_infos(self.current_phase_index)
        dic_feature["lane_num_vehicle_in"] = self._get_lane_num_vehicles(self.list_entering_lanes)
        dic_feature["lane_num_vehicle_out"] = self._get_lane_num_vehicles(self.list_exiting_lanes)
        dic_feature["lane_queue_vehicle_in"] = self._get_lane_queue_length(self.list_entering_lanes)
        dic_feature["lane_queue_vehicle_out"] = self._get_lane_queue_length(self.list_exiting_lanes)
        dic_feature["traffic_movement_pressure"] = self._get_traffic_movement_pressure_general(
            dic_feature["lane_queue_vehicle_in"], dic_feature["lane_queue_vehicle_out"])
        _, _, _, _, lane_run_in_part, _ = self._get_part_observations_first()
        dic_feature["lane_run_in_part"] = self._get_effective_running(lane_run_in_part)
        dic_feature["num_in_deg"] = self._orgnize_several_segments2() 
        dic_feature["pressure"] = self._get_pressure(dic_feature["lane_queue_vehicle_in"],
                                                     dic_feature["lane_queue_vehicle_out"])
        dic_feature["adjacency_matrix"] = self._get_adjacency_row()
        dic_feature["total_delay_vehicle_in"] = self._get_total_delay()
        dic_feature["lane_delay_vehicle_in"] = self._get_lane_delay_in()
        self.dic_feature = dic_feature

    def _get_lane_delay_in(self):
        res = []
        for lane_id, list_veh_id in self.dic_lane_vehicle_current_step_in.items():
            delay = 0
            for veh_id in list_veh_id:
                if "shadow" in veh_id:  
                    veh_id = veh_id[:-7]
                delay += self.dic_vehicle_delay_current_step_in[veh_id]
            res.append(delay)
        if self.padding:
            res = res + self.padding2
        return res

    def _get_total_delay(self):
        total_delay = sum(self.dic_vehicle_delay_current_step_in.values())
        return total_delay

    def _get_effective_running(self, lane_run_in_part):
        res = lane_run_in_part
        if self.padding:
            res = res + self.padding2
        return res
    
    def _get_total_phase_infos(self, current_phase_index):
        res =  self.dic_traffic_env_conf['PHASETOTAL'][current_phase_index]
        if self.padding:
            res = res + self.padding2
        return res
    
    def _get_part_observations_first(self):
        f_p_num, l_p_num, l_p_q = self._get_part_observations(lane_vehicles=self.dic_lane_vehicle_current_step,
                                                              vehicle_distance=self.dic_vehicle_distance_current_step,
                                                              vehicle_speed=self.dic_vehicle_speed_current_step,
                                                              lane_length=self.lane_length,
                                                              obs_length=self.obs_length,
                                                              list_lanes=self.list_lanes)
        lane_queue_in_part = [len(l_p_q[lane]) for lane in self.list_entering_lanes]
        lane_queue_out_part = [len(l_p_q[lane]) for lane in self.list_exiting_lanes]
        lane_num_in_part_l = [len(l_p_num[lane]) for lane in self.list_entering_lanes]
        lane_num_out_part_l = [len(l_p_num[lane]) for lane in self.list_exiting_lanes]
        lane_num_in_part_f = [len(f_p_num[lane]) for lane in self.list_entering_lanes]
        lane_num_out_part_f = [len(f_p_num[lane]) for lane in self.list_exiting_lanes]
        lane_num_in_part_total = list(np.array(lane_num_in_part_f)+np.array(lane_num_in_part_l))
        lane_num_out_part_total = list(np.array(lane_num_out_part_f) + np.array(lane_num_out_part_l))
        lane_run_in_part = list(np.array(lane_num_in_part_l) - np.array(lane_queue_in_part))
        return lane_queue_in_part, lane_queue_out_part, lane_num_in_part_total, lane_num_out_part_total, lane_run_in_part, lane_num_in_part_l

    @staticmethod
    def _get_part_observations(lane_vehicles, vehicle_distance, vehicle_speed,
                               lane_length, obs_length, list_lanes):
        first_part_num_vehicle = {}
        first_part_queue_vehicle = {}  
        last_part_num_vehicle = {}
        last_part_queue_vehicle = {}
        for lane in list_lanes:
            first_part_num_vehicle[lane] = []
            first_part_queue_vehicle[lane] = []
            last_part_num_vehicle[lane] = []
            last_part_queue_vehicle[lane] = []
            last_part_obs_length = lane_length[lane] - obs_length
            for vehicle in lane_vehicles[lane]:
                if "shadow" in vehicle:  
                    vehicle = vehicle[:-7]
                temp_v_distance = vehicle_distance[vehicle]
                if temp_v_distance <= obs_length:
                    first_part_num_vehicle[lane].append(vehicle)
                    if vehicle_speed[vehicle] <= 0.1:
                        first_part_queue_vehicle[lane].append(vehicle)
                if temp_v_distance >= last_part_obs_length:
                    last_part_num_vehicle[lane].append(vehicle)
                    if vehicle_speed[vehicle] <= 0.1:
                        last_part_queue_vehicle[lane].append(vehicle)
        return first_part_num_vehicle, last_part_num_vehicle, last_part_queue_vehicle

    def _get_traffic_movement_pressure_efficient(self, enterings, exitings):
        list_approachs = ["W", "E", "N", "S"]
        if self.num_lane == 8:
            index_maps = {
                "W": [0, 1],
                "E": [2, 3],
                "N": [4, 5],
                "S": [6, 7],
                "WN": [0, 1, 4, 5],
                "SW": [0, 1, 6, 7],
                "ES": [2, 3, 6, 7],
                "NE": [2, 3, 4, 5]

            }
            turn_maps = ["S", "WN",
                         "N", "ES",
                         "W", "NE",
                         "E", "SW"]
        elif self.num_lane == 10:
            index_maps = {
                "W": [0, 1, 2],
                "E": [3, 4, 5],
                "N": [6, 7],
                "S": [8, 9],
                "NE": [6, 7, 3, 4, 5],
                "SW": [8, 9, 0, 1, 2]
            }
            turn_maps = ["S", "W", "N",
                         "N", "E", "S",
                         "W", "NE",
                         "E", "SW"]
        elif self.num_lane == 12:
            index_maps = {
                "W": [0, 1, 2],
                "E": [3, 4, 5],
                "N": [6, 7, 8],
                "S": [9, 10, 11]
            }
            turn_maps = ["S", "W", "N",
                         "N", "E", "S",
                         "W", "N", "E",
                         "E", "S", "W"]
        elif self.num_lane == 16:
            index_maps = {
                "W": [0, 1, 2, 3],
                "E": [4, 5, 6, 7],
                "N": [8, 9, 10, 11],
                "S": [12, 13, 14, 15]
            }
            turn_maps = ["S", "W", "W", "N",
                         "N", "E", "E", "S",
                         "W", "N", "N", "E",
                         "E", "S", "S", "W"]
        outs_maps = {}
        for approach in index_maps.keys():
            outs_maps[approach] = np.mean([exitings[i] for i in index_maps[approach]])
        t_m_p = [enterings[j] - outs_maps[turn_maps[j]] for j in range(self.num_lane)]
        if self.padding:
            t_m_p = t_m_p + self.padding2
        return t_m_p
    
    def _get_traffic_movement_pressure_general(self, enterings, exitings):

        list_approachs = ["W", "E", "N", "S"]
        if self.num_lane == 8:
            index_maps = {
                "W": [0, 1],
                "E": [2, 3],
                "N": [4, 5],
                "S": [6, 7],
                "WN": [0, 1, 4, 5],
                "SW": [0, 1, 6, 7],
                "ES": [2, 3, 6, 7],
                "NE": [2, 3, 4, 5]

            }
            turn_maps = ["S", "WN",
                         "N", "ES",
                         "W", "NE",
                         "E", "SW"]
        elif self.num_lane == 10:
            index_maps = {
                "W": [0, 1, 2],
                "E": [3, 4, 5],
                "N": [6, 7],
                "S": [8, 9],
                "NE": [6, 7, 3, 4, 5],
                "SW": [8, 9, 0, 1, 2]
            }
            turn_maps = ["S", "W", "N",
                         "N", "E", "S",
                         "W", "NE",
                         "E", "SW"]
        elif self.num_lane == 12:
            index_maps = {
                "W": [0, 1, 2],
                "E": [3, 4, 5],
                "N": [6, 7, 8],
                "S": [9, 10, 11]
            }
            turn_maps = ["S", "W", "N",
                         "N", "E", "S",
                         "W", "N", "E",
                         "E", "S", "W"]
        elif self.num_lane == 16:
            index_maps = {
                "W": [0, 1, 2, 3],
                "E": [4, 5, 6, 7],
                "N": [8, 9, 10, 11],
                "S": [12, 13, 14, 15]
            }
            turn_maps = ["S", "W", "W", "N",
                         "N", "E", "E", "S",
                         "W", "N", "N", "E",
                         "E", "S", "S", "W"]
        outs_maps = {}
        for approach in index_maps.keys():
            outs_maps[approach] = sum([exitings[i] for i in index_maps[approach]])
        if self.num_lane == 16:
            t_m_p = []
            for i in range(self.num_lane):
                if i in [0, 3, 4, 7, 8, 11, 12, 15]:
                    t_m_p.append(enterings[i]-outs_maps[turn_maps[i]])
                else:
                    t_m_p.append(enterings[i] - outs_maps[turn_maps[i]]/2)
        else:
            t_m_p = [enterings[j] - outs_maps[turn_maps[j]] for j in range(self.num_lane)]

        if self.padding:
            t_m_p = t_m_p + self.padding2

        return t_m_p
    
    def _orgnize_several_segments2(self):
        part1, part2, part3, part4 = self._get_several_segments(lane_vehicles=self.dic_lane_vehicle_current_step,
                                                                vehicle_distance=self.dic_vehicle_distance_current_step,
                                                                vehicle_speed=self.dic_vehicle_speed_current_step,
                                                                lane_length=self.lane_length,
                                                                list_lanes=self.list_lanes)
        num_in_part1 = [len(part1[lane]) for lane in self.list_entering_lanes]
        num_in_part2 = [len(part2[lane]) for lane in self.list_entering_lanes]
        num_in_part3 = [len(part3[lane]) for lane in self.list_entering_lanes]
        num_in_part4 = [len(part4[lane]) for lane in self.list_entering_lanes]

        total_in = []
        for i in range(len(self.list_entering_lanes)):
            total_in.extend([num_in_part1[i], num_in_part2[i], num_in_part3[i], num_in_part4[i]])
        if self.padding:
            total_in = total_in + self.padding1
        return total_in

    def _get_several_segments(self, lane_vehicles, vehicle_distance, vehicle_speed,
                              lane_length, list_lanes):
        obs_length = 100
        part1, part2, part3, part4 = {}, {}, {}, {}
        for lane in list_lanes:
            part1[lane], part2[lane], part3[lane], part4[lane] = [], [], [], []
            for vehicle in lane_vehicles[lane]:
                if "shadow" in vehicle: 
                    vehicle = vehicle[:-7]
                    continue
                temp_v_distance = vehicle_distance[vehicle]
                if temp_v_distance > lane_length[lane] - obs_length:
                    part1[lane].append(vehicle)
                elif lane_length[lane] - 2 * obs_length < temp_v_distance <= lane_length[lane] - obs_length:
                    part2[lane].append(vehicle)
                elif lane_length[lane] - 3 * obs_length < temp_v_distance <= lane_length[lane] - 2 * obs_length:
                    part3[lane].append(vehicle)
                elif lane_length[lane] - 4 * obs_length < temp_v_distance <= lane_length[lane] - 3 * obs_length:
                    part4[lane].append(vehicle)
        return part1, part2, part3, part4
    
    def _orgnize_several_segments3(self):
        part1, part2, part3, part4 = self._get_several_segments2(lane_vehicles=self.dic_lane_vehicle_current_step,
                                                                vehicle_distance=self.dic_vehicle_distance_current_step,
                                                                vehicle_speed=self.dic_vehicle_speed_current_step,
                                                                lane_length=self.lane_length,
                                                                list_lanes=self.list_lanes)
        num_in_part1 = [len(part1[lane]) for lane in self.list_exiting_lanes]
        num_in_part2 = [len(part2[lane]) for lane in self.list_exiting_lanes]
        num_in_part3 = [len(part3[lane]) for lane in self.list_exiting_lanes]
        num_in_part4 = [len(part4[lane]) for lane in self.list_exiting_lanes]

        total_in = []
        for i in range(len(self.list_entering_lanes)):
            total_in.extend([num_in_part1[i], num_in_part2[i], num_in_part3[i], num_in_part4[i]])
        if self.padding:
            total_in = total_in + self.padding1
        return total_in

    def _get_several_segments2(self, lane_vehicles, vehicle_distance, vehicle_speed,
                              lane_length, list_lanes):
        obs_length = 100
        part1, part2, part3, part4 = {}, {}, {}, {}
        for lane in list_lanes:
            part1[lane], part2[lane], part3[lane], part4[lane] = [], [], [], []
            for vehicle in lane_vehicles[lane]:
                if "shadow" in vehicle: 
                    vehicle = vehicle[:-7]
                    continue
                temp_v_distance = vehicle_distance[vehicle]
                if temp_v_distance <= obs_length:
                    part1[lane].append(vehicle)
                elif obs_length*2>= temp_v_distance > obs_length:
                    part2[lane].append(vehicle)
                elif obs_length*3>= temp_v_distance > obs_length*2:
                    part3[lane].append(vehicle)
                elif obs_length*4>= temp_v_distance > obs_length*3:
                    part4[lane].append(vehicle)
        return part1, part2, part3, part4

    def _get_pressure(self, l_in, l_out):
        return list(np.array(l_in)-np.array(l_out))

    def _get_pressure_map(self):
        return [self.dic_lane_waiting_vehicle_count_current_step[lane] for lane in self.list_entering_lanes] + \
               [-self.dic_lane_waiting_vehicle_count_current_step[lane] for lane in self.list_exiting_lanes]

    def _get_lane_queue_length(self, list_lanes):
        res = [self.dic_lane_waiting_vehicle_count_current_step[lane] for lane in list_lanes]
        if self.padding:
            res = res + self.padding2
        return res

    def _get_lane_num_vehicles(self, list_lanes):
        res = [len(self.dic_lane_vehicle_current_step[lane]) for lane in list_lanes]
        if self.padding:
            res = res + self.padding2
        return res

    def _get_lane_num_vehicle_entring(self):
        res = [len(self.dic_lane_vehicle_current_step[lane]) for lane in self.list_entering_lanes]
        if self.padding:
            res = res + self.padding2
        return res

    def _get_lane_num_vehicle_downstream(self):
        return [len(self.dic_lane_vehicle_current_step[lane]) for lane in self.list_exiting_lanes]

    def get_current_time(self):
        return self.eng.get_current_time()

    def get_dic_vehicle_arrive_leave_time(self):
        return self.dic_vehicle_arrive_leave_time
    
    def get_dic_vehicle_waiting(self):
        return self.dic_vehicle_waiting_time

    def get_list_vehicle_queue(self): 
        return self.list_vehicle_queue

    def get_feature(self):
        return self.dic_feature

    def get_state(self, list_state_features):
        dic_state = {state_feature_name: self.dic_feature[state_feature_name] for
                     state_feature_name in list_state_features}
        return dic_state

    def get_total_delay(self):
        return self.dic_feature["total_delay_vehicle_in"]

    def _get_adjacency_row(self):
        return self.adjacency_row

    def get_reward(self, dic_reward_info):
        dic_reward = dict()
        dic_reward["pressure"] = np.absolute(np.sum(self.dic_feature["pressure"]))
        dic_reward["queue_length"] = np.absolute(np.sum(self.dic_feature["lane_queue_vehicle_in"]))
        dic_reward["total_delay"] = self.dic_feature["total_delay_vehicle_in"]
        reward = 0
        for r in dic_reward_info:
            if dic_reward_info[r] != 0:
                reward += dic_reward_info[r] * dic_reward[r]
        return reward


class CityFlowEnv:

    def __init__(self, path_to_log, path_to_work_directory, dic_traffic_env_conf):
        self.path_to_log = path_to_log
        self.path_to_work_directory = path_to_work_directory
        self.dic_traffic_env_conf = dic_traffic_env_conf
        self.num_intersection = dic_traffic_env_conf["NUM_INTERSECTIONS"]

        self.current_time = None
        self.id_to_index = None
        self.traffic_light_node_dict = None
        self.eng = None
        self.list_intersection = None
        self.list_inter_log = None
        self.list_lanes = None
        self.system_states = None
        self.lane_length = None
        self.list_action = None
        self.list_need_action = None
        self.list_memory = None
        self.list_reward_memory = None
        self.list_action_memory = None
        if self.dic_traffic_env_conf["MIN_ACTION_TIME"] <= self.dic_traffic_env_conf["YELLOW_TIME"]:
            """ include the yellow time in action time """
            print("MIN_ACTION_TIME should include YELLOW_TIME")
            sys.exit()
        for inter_ind in range(self.dic_traffic_env_conf["NUM_INTERSECTIONS"]):
            path_to_log_file = os.path.join(self.path_to_log, "inter_{0}.pkl".format(inter_ind))
            f = open(path_to_log_file, "wb")
            f.close()
        if dic_traffic_env_conf["TRAFFIC_FILE"] == 'anon_4_4_hangzhou_real.json':
            input_size = 85
            hidden_size = 128
            output_size = 1  
            self.phase_reward_model = RewardModel(input_size, hidden_size, output_size)
            self.dur_reward_model = RewardModel(input_size, hidden_size, output_size)
            self.phase_dur_reward_model = RewardModel(86, hidden_size, output_size)
            self.phase_reward_model.load_state_dict(torch.load('reward_models/hz1_pha_reward_model.pth'))
            self.dur_reward_model.load_state_dict(torch.load('reward_models/hz1_dur_reward_model.pth'))
            self.phase_dur_reward_model.load_state_dict(torch.load('reward_models/hz1_reward_model.pth'))
        if dic_traffic_env_conf["TRAFFIC_FILE"] == 'anon_4_4_hangzhou_real_5816.json':
            input_size = 85
            hidden_size = 128
            output_size = 1  
            self.phase_reward_model = RewardModel(input_size, hidden_size, output_size)
            self.dur_reward_model = RewardModel(input_size, hidden_size, output_size)
            self.phase_dur_reward_model = RewardModel(86, hidden_size, output_size)
            self.phase_reward_model.load_state_dict(torch.load('reward_models/hz2_pha_reward_model.pth'))
            self.dur_reward_model.load_state_dict(torch.load('reward_models/hz2_dur_reward_model.pth'))
            self.phase_dur_reward_model.load_state_dict(torch.load('reward_models/hz2_reward_model.pth'))
        if dic_traffic_env_conf["TRAFFIC_FILE"] == 'anon_3_4_jinan_real.json':
            input_size = 85
            hidden_size = 128
            output_size = 1  
            self.phase_reward_model = RewardModel(input_size, hidden_size, output_size)
            self.dur_reward_model = RewardModel(input_size, hidden_size, output_size)
            self.phase_dur_reward_model = RewardModel(86, hidden_size, output_size)
            self.phase_reward_model.load_state_dict(torch.load('reward_models/jn1_pha_reward_model.pth'))
            self.dur_reward_model.load_state_dict(torch.load('reward_models/jn1_dur_reward_model.pth'))
            self.phase_dur_reward_model.load_state_dict(torch.load('reward_models/jn1_reward_model.pth'))
        if dic_traffic_env_conf["TRAFFIC_FILE"] == 'anon_3_4_jinan_real_2000.json':
            input_size = 85
            hidden_size = 128
            output_size = 1  
            self.phase_reward_model = RewardModel(input_size, hidden_size, output_size)
            self.dur_reward_model = RewardModel(input_size, hidden_size, output_size)
            self.phase_dur_reward_model = RewardModel(86, hidden_size, output_size)
            self.phase_reward_model.load_state_dict(torch.load('reward_models/jn2_pha_reward_model.pth'))
            self.dur_reward_model.load_state_dict(torch.load('reward_models/jn2_dur_reward_model.pth'))
            self.phase_dur_reward_model.load_state_dict(torch.load('reward_models/jn2_reward_model.pth'))
        if dic_traffic_env_conf["TRAFFIC_FILE"] == 'anon_3_4_jinan_real_2500.json':
            input_size = 85
            hidden_size = 128
            output_size = 1  
            self.phase_reward_model = RewardModel(input_size, hidden_size, output_size)
            self.dur_reward_model = RewardModel(input_size, hidden_size, output_size)
            self.phase_dur_reward_model = RewardModel(86, hidden_size, output_size)
            self.phase_reward_model.load_state_dict(torch.load('reward_models/jn3_pha_reward_model.pth'))
            self.dur_reward_model.load_state_dict(torch.load('reward_models/jn3_dur_reward_model.pth'))
            self.phase_dur_reward_model.load_state_dict(torch.load('reward_models/jn3_reward_model.pth'))
        if dic_traffic_env_conf["TRAFFIC_FILE"] == 'anon_28_7_newyork_real_double.json':
            input_size = 85
            hidden_size = 128
            output_size = 1  
            self.phase_reward_model = RewardModel(input_size, hidden_size, output_size)
            self.dur_reward_model = RewardModel(input_size, hidden_size, output_size)
            self.phase_dur_reward_model = RewardModel(86, hidden_size, output_size)
            self.phase_reward_model.load_state_dict(torch.load('reward_models/ny_pha_reward_model.pth'))
            self.dur_reward_model.load_state_dict(torch.load('reward_models/ny_dur_reward_model.pth'))
            self.phase_dur_reward_model.load_state_dict(torch.load('reward_models/ny_reward_model.pth'))

    def reset(self):
        print(" ============= self.eng.reset() to be implemented ==========")
        cityflow_config = {
            "interval": self.dic_traffic_env_conf["INTERVAL"],
            "seed": 0,
            "laneChange": True,
            "dir": self.path_to_work_directory+"/",
            "roadnetFile": self.dic_traffic_env_conf["ROADNET_FILE"],
            "flowFile": self.dic_traffic_env_conf["TRAFFIC_FILE"],
            "rlTrafficLight": True,
            "saveReplay": False,
            "roadnetLogFile": "frontend/web/roadnetLogFile.json",
            "replayLogFile": "frontend/web/replayLogFile.txt"
        }
        with open(os.path.join(self.path_to_work_directory, "cityflow.config"), "w") as json_file:
            json.dump(cityflow_config, json_file)
        self.eng = engine.Engine(os.path.join(self.path_to_work_directory, "cityflow.config"), thread_num=1)
        self.traffic_light_node_dict = self._adjacency_extraction()
        _, self.lane_length = self.get_lane_length()
        self.list_intersection = [Intersection((i+1, j+1), self.dic_traffic_env_conf, self.eng,
                                               self.traffic_light_node_dict["intersection_{0}_{1}".format(i+1, j+1)],
                                               self.path_to_log,
                                               self.lane_length)
                                  for i in range(self.dic_traffic_env_conf["NUM_COL"])
                                  for j in range(self.dic_traffic_env_conf["NUM_ROW"])]
        self.list_inter_log = [[] for _ in range(self.dic_traffic_env_conf["NUM_COL"] *
                                                 self.dic_traffic_env_conf["NUM_ROW"])] 
        self.list_action = [[] for _ in range(self.num_intersection)] 
        self.list_need_action = [i for i in range(self.dic_traffic_env_conf["NUM_INTERSECTIONS"])]  
        self.list_memory = [[[], [], [], [], [], [], [], [], []] for _ in range(self.num_intersection)]
        self.list_reward_memory = [[] for _ in range(self.num_intersection)]
        self.list_action_memory = [[] for _ in range(self.num_intersection)]
        self.id_to_index = {}
        count = 0
        for i in range(self.dic_traffic_env_conf["NUM_COL"]):
            for j in range(self.dic_traffic_env_conf["NUM_ROW"]):
                self.id_to_index["intersection_{0}_{1}".format(i+1, j+1)] = count
                count += 1
        self.list_lanes = []
        for inter in self.list_intersection:
            self.list_lanes += inter.list_lanes
        self.list_lanes = np.unique(self.list_lanes).tolist() 
        self.system_states = {"get_lane_vehicles": self.eng.get_lane_vehicles(),
                              "get_lane_waiting_vehicle_count": self.eng.get_lane_waiting_vehicle_count(),
                              "get_vehicle_speed": self.eng.get_vehicle_speed(),
                              "get_vehicle_distance": self.eng.get_vehicle_distance(),
                              }
        for inter in self.list_intersection:
            inter.update_current_measurements(self.system_states)
        state = self.get_state()
        return state, self.get_current_time(), self.list_need_action

    def step(self, action1, action2, old_action1, old_action2):
        before_action_state = self.get_state2(self.list_need_action)     
        states = self.construct_state(before_action_state)
        old_phase_action = np.array(old_action1)
        old_phase_action = np.expand_dims(old_phase_action, axis=1)
        old_pha_input_data = np.concatenate((states, old_phase_action), axis=1)
        old_pha_input_tensor = torch.tensor(old_pha_input_data, dtype=torch.float32)
        old_phase_reward = self.phase_reward_model(old_pha_input_tensor)  
        old_phase_reward_array = np.array(old_phase_reward.detach().numpy())
        old_phase_reward_array[old_phase_reward_array > 0] = 0
        old_duration_action = np.array(old_action2)
        old_duration_action = np.expand_dims(old_duration_action, axis=1)
        old_dur_input_data = np.concatenate((states, old_duration_action), axis=1)
        old_dur_input_tensor = torch.tensor(old_dur_input_data, dtype=torch.float32)
        old_dur_reward = self.dur_reward_model(old_dur_input_tensor)  
        old_dur_reward_array = np.array(old_dur_reward.detach().numpy())
        old_dur_reward_array[old_dur_reward_array > 0] = 0
        old_phase_dur_input_data = np.concatenate((states, old_phase_action, old_duration_action), axis=1)
        old_phase_dur_input_tensor = torch.tensor(old_phase_dur_input_data, dtype=torch.float32)
        old_phase_dur_reward = self.phase_dur_reward_model(old_phase_dur_input_tensor)  
        old_phase_dur_reward_array = np.array(old_phase_dur_reward.detach().numpy())
        old_phase_dur_reward_array[old_phase_dur_reward_array > 0] = 0
        new_phase_action = np.array(action1)
        new_phase_action = np.expand_dims(new_phase_action, axis=1)
        new_pha_input_data = np.concatenate((states, new_phase_action), axis=1)
        new_pha_input_tensor = torch.tensor(new_pha_input_data, dtype=torch.float32)
        new_phase_reward = self.phase_reward_model(new_pha_input_tensor)  
        new_phase_reward_array = np.array(new_phase_reward.detach().numpy())
        new_phase_reward_array[new_phase_reward_array > 0] = 0
        new_duration_action = np.array(action2)
        new_duration_action = np.expand_dims(new_duration_action, axis=1)
        new_dur_input_data = np.concatenate((states, new_duration_action), axis=1)
        new_dur_input_tensor = torch.tensor(new_dur_input_data, dtype=torch.float32)
        new_dur_reward = self.dur_reward_model(new_dur_input_tensor) 
        new_dur_reward_array = np.array(new_dur_reward.detach().numpy())
        new_dur_reward_array[new_dur_reward_array > 0] = 0
        before_total_delay  = self.get_total_delay(self.list_need_action)
        for i, inter_id in enumerate(self.list_need_action):
            tmp_duration = self.dic_traffic_env_conf["ACTION_DURATION"][action2[i]]
            self.list_action[inter_id].extend([action1[i]] * tmp_duration)
            self.list_memory[inter_id][0] = action1[i]
            self.list_memory[inter_id][1] = action2[i]
            self.list_memory[inter_id][3] = before_action_state[i]
            self.list_memory[inter_id][5] = [old_phase_reward_array[i], old_dur_reward_array[i], new_phase_reward_array[i], new_dur_reward_array[i], old_phase_dur_reward_array[i]]
            self.list_memory[inter_id][6] = before_total_delay[i]
            self.list_memory[inter_id][7] = old_action1[i]
            self.list_memory[inter_id][8] = old_action2[i]
        list_len = []
        for i in range(self.num_intersection):
            list_len.append(len(self.list_action[i]))
        min_duartion = min(list_len)
        list_action_in_sec = [[] for _ in range(min_duartion)]
        for i in range(min_duartion):
            list_action_in_sec[i].extend([self.list_action[id][i] for id in range(self.num_intersection)])
        new_need = []
        for i in range(self.num_intersection):
            self.list_action[i] = self.list_action[i][min_duartion:]
            if len(self.list_action[i]) == 0:
                new_need.append(i)
        self.list_need_action = new_need
        step_start_time = time.time()
        for i in range(min_duartion):
            action_in_sec = list_action_in_sec[i]
            instant_time = self.get_current_time()
            self.current_time = self.get_current_time()
            if i == 0:
                print("time: {0}".format(instant_time))
            self._inner_step(action_in_sec)
            tmp_reward = self.get_reward()
            for inter_id in range(self.num_intersection):
                self.list_memory[inter_id][4].append(tmp_reward[inter_id])
        final_reward_p = self.get_reward2(self.list_need_action)
        next_state = self.get_state2(self.list_need_action)
        after_total_delay = self.get_total_delay(self.list_need_action)
        final_reward_d = after_total_delay
        final_reward = [final_reward_p, final_reward_d]
        self.log(after_action_state=next_state,
                 final_reward=final_reward,
                 )
        step_time = self.get_current_time()
        print("Step time: ", time.time() - step_start_time)
        return next_state, step_time, self.list_need_action, final_reward

    def construct_state(self, states):
        dic_state_feature_arrays = {}
        used_feature = copy.deepcopy(self.dic_traffic_env_conf["LIST_STATE_FEATURE_1"])
        cur_phase = []
        for feature_name in used_feature:
            dic_state_feature_arrays[feature_name] = []
        for s in states:
            for feature_name in used_feature:
                if feature_name == "phase_total":
                    cur_phase.append(s[feature_name])
                else:
                    dic_state_feature_arrays[feature_name].append(s[feature_name])
        used_feature.remove("phase_total")
        state_input = [np.array(dic_state_feature_arrays[feature_name]).reshape(len(states), -1) for feature_name in
                        used_feature]
        state_input = np.concatenate(state_input, axis=-1)
        Xs_p = np.concatenate([state_input, cur_phase], axis=1)
        return Xs_p

    def get_total_delay(self,inter_idx):
        list_state = [self.list_intersection[idx].get_total_delay()
                      for idx in inter_idx]
        return list_state
    
    def select_phase_feature(self, state):
        feat = state[self.dic_traffic_env_conf["LIST_STATE_FEATURE"][1]]
        return state

    def _get_phase_reward(self, list_state):
        phase_rewards = []
        reward_name = self.dic_traffic_env_conf["LIST_STATE_FEATURE"][0]
        for i in range(self.list_intersection):
            tmp_state = list_state[i][reward_name]
            tmp_action = self.list_action[i][0]
            if tmp_action == 0:
                p_reward = tmp_state[1] + tmp_state[4]
            elif tmp_action == 1:
                p_reward = tmp_state[7] + tmp_state[10]
            elif tmp_action == 2:
                p_reward = tmp_state[0] + tmp_state[3]
            elif tmp_action == 3:
                p_reward = tmp_state[6] + tmp_state[9]
            phase_rewards.append(-p_reward)
        return phase_rewards

    def _inner_step(self, action):
        for inter in self.list_intersection:
            inter.update_previous_measurements()
        for inter_ind, inter in enumerate(self.list_intersection):
            inter.set_signal(
                action=action[inter_ind],
                action_pattern=self.dic_traffic_env_conf["ACTION_PATTERN"],
                yellow_time=self.dic_traffic_env_conf["YELLOW_TIME"],
                path_to_log=self.path_to_log
            )
        for i in range(int(1/self.dic_traffic_env_conf["INTERVAL"])):
            self.eng.next_step()
        self.system_states = {"get_lane_vehicles": self.eng.get_lane_vehicles(),
                              "get_lane_waiting_vehicle_count": self.eng.get_lane_waiting_vehicle_count(),
                              "get_vehicle_speed": self.eng.get_vehicle_speed(),
                              "get_vehicle_distance": self.eng.get_vehicle_distance()
                              }
        for inter in self.list_intersection:
            inter.update_current_measurements(self.system_states)

    def get_feature(self):
        list_feature = [inter.get_feature() for inter in self.list_intersection]
        return list_feature

    def get_state2(self, inter_idx):
        list_state = [self.list_intersection[idx].get_state(self.dic_traffic_env_conf["LIST_STATE_FEATURE"])
                      for idx in inter_idx]
        return list_state

    def get_state(self):
        list_state = [inter.get_state(self.dic_traffic_env_conf["LIST_STATE_FEATURE"]) for inter in self.list_intersection]
        return list_state

    def get_reward2(self, inter_idx):
        list_reward = [self.list_intersection[idx].get_reward(self.dic_traffic_env_conf["DIC_REWARD_INFO"]) for
                       idx in inter_idx]
        return list_reward

    def get_reward(self):
        list_reward = [inter.get_reward(self.dic_traffic_env_conf["DIC_REWARD_INFO"]) for inter in self.list_intersection]
        return list_reward

    def get_current_time(self):
        return self.eng.get_current_time()

    def calculate_shapley_values(self, empty_reward, phase_reward, duration_reward, combined_reward):
        shapley_phase = 0.5 * ((phase_reward - empty_reward) + (combined_reward - duration_reward))
        shapley_duration = 0.5 * ((duration_reward - empty_reward) + (combined_reward - phase_reward))
        return shapley_phase, shapley_duration

    def log(self, after_action_state, final_reward):
        for i, inter_ind in enumerate(self.list_need_action):
            average_reward = np.mean(self.list_memory[inter_ind][4])
            self.list_memory[inter_ind][4] = []
            old_pha = self.list_memory[inter_ind][7]
            old_dur = self.list_memory[inter_ind][8]
            new_pha = self.list_memory[inter_ind][0]
            new_dur = self.list_memory[inter_ind][1]
            env_reward = final_reward[0][i]
            old_phase_model_reward = float(self.list_memory[inter_ind][5][0])
            old_dur_model_reward = float(self.list_memory[inter_ind][5][1])
            new_phase_model_reward = float(self.list_memory[inter_ind][5][2])
            new_dur_model_reward = float(self.list_memory[inter_ind][5][3])
            old_phase_dur_model_reward = float(self.list_memory[inter_ind][5][4])
            old_reward_p, old_reward_d = self.calculate_shapley_values(0, old_phase_model_reward, old_dur_model_reward, old_phase_dur_model_reward)
            env_reward_p, env_reward_d = self.calculate_shapley_values(0, new_phase_model_reward, new_dur_model_reward, env_reward)
            delta_reward_p = env_reward_p - old_reward_p
            delta_reward_d = env_reward_d - old_reward_d
            reward_p = env_reward_p + 1 * delta_reward_p
            reward_d = env_reward_d + 1 * delta_reward_d   
            self.list_inter_log[inter_ind].append([self.select_phase_feature(self.list_memory[inter_ind][3]),
                                                   self.list_memory[inter_ind][0], 
                                                   self.list_memory[inter_ind][1],  
                                                   self.select_phase_feature(after_action_state[i]),
                                                   reward_p,  
                                                   reward_d,  
                                                   env_reward, 
                                                   ])
            self.list_action_memory[inter_ind].append([old_pha, old_dur, new_pha, new_dur, old_phase_model_reward, old_dur_model_reward, new_phase_model_reward, new_dur_model_reward, env_reward_p, env_reward_d, env_reward, delta_reward_p, delta_reward_d, reward_p, reward_d])


    def batch_log_2(self):
        for inter_ind in range(self.dic_traffic_env_conf["NUM_INTERSECTIONS"]):
            if int(inter_ind) % 100 == 0:
                print("Batch log for inter ", inter_ind)
            path_to_log_file = os.path.join(self.path_to_log, "vehicle_inter_{0}.csv".format(inter_ind))
            dic_vehicle = self.list_intersection[inter_ind].get_dic_vehicle_arrive_leave_time()
            df = pd.DataFrame.from_dict(dic_vehicle, orient="index")
            df.to_csv(path_to_log_file, na_rep="nan")

    def batch_log_3(self, records_dir):
        list_avg_queue = []
        dict_list = []
        for inter_ind in range(self.dic_traffic_env_conf["NUM_INTERSECTIONS"]):
            if int(inter_ind) % 100 == 0:
                print("Batch log for inter ", inter_ind)
            dic_vehicle_wait = self.list_intersection[inter_ind].get_dic_vehicle_waiting()
            dict_list.append(dic_vehicle_wait)
            list_vehicle_queue = self.list_intersection[inter_ind].get_list_vehicle_queue()
            if len(list_vehicle_queue) != 0:
                list_avg_queue.append(list_vehicle_queue)
        total_wait_time = dict()
        for d in dict_list:
            for car_id, wait_time in d.items():
                if car_id in total_wait_time:
                    total_wait_time[car_id] += wait_time
                else:
                    total_wait_time[car_id] = wait_time
        total_wait_time_list = list(total_wait_time.values())
        if len(total_wait_time_list) != 0:
            res_avg_waiting_time = sum(total_wait_time_list) / len(total_wait_time_list)
        else:
            res_avg_waiting_time = 0
        with open(os.path.join(records_dir, "avg_waiting_time.csv"), 'a+') as ttf:
            ttf.write("{}\n".format(res_avg_waiting_time))
        ttf.close()        
        avg_queue_np = np.array(list_avg_queue)
        sum_list = np.sum(avg_queue_np, axis=0) 
        res_avg_queue_length = np.mean(sum_list)
        with open(os.path.join(records_dir, "avg_queue_length.csv"), 'a+') as ttf:
            ttf.write("{}\n".format(res_avg_queue_length))
        ttf.close()

    def batch_log_4(self):
        np_arrays = [np.array(sublist) for sublist in self.list_action_memory]
        for i, array in enumerate(np_arrays):
            path_to_log_file = os.path.join(self.path_to_log, "action_reward_inter_{0}.csv".format(i))
            np.savetxt(path_to_log_file, array, delimiter=",", fmt='%d')

    def batch_log(self, start, stop):
        for inter_ind in range(start, stop):
            if int(inter_ind) % 100 == 0:
                print("Batch log for inter ", inter_ind)
            path_to_log_file = os.path.join(self.path_to_log, "inter_{0}.pkl".format(inter_ind))
            f = open(path_to_log_file, "wb")
            pickle.dump(self.list_inter_log[inter_ind], f)
            f.close()

    def bulk_log_multi_process(self, batch_size=100):
        assert len(self.list_intersection) == len(self.list_inter_log)
        if batch_size > len(self.list_intersection):
            batch_size_run = len(self.list_intersection)
        else:
            batch_size_run = batch_size
        process_list = []
        for batch in range(0, len(self.list_intersection), batch_size_run):
            start = batch
            stop = min(batch + batch_size, len(self.list_intersection))
            p = Process(target=self.batch_log, args=(start, stop))
            print("before")
            p.start()
            print("end")
            process_list.append(p)
        print("before join")
        for t in process_list:
            t.join()
        print("end join")

    def _adjacency_extraction(self):
        traffic_light_node_dict = {}
        file = os.path.join(self.path_to_work_directory, self.dic_traffic_env_conf["ROADNET_FILE"])
        with open("{0}".format(file)) as json_data:
            net = json.load(json_data)
            for inter in net["intersections"]:
                if not inter["virtual"]:
                    traffic_light_node_dict[inter["id"]] = {"location": {"x": float(inter["point"]["x"]),
                                                                         "y": float(inter["point"]["y"])},
                                                            "total_inter_num": None, "adjacency_row": None,
                                                            "inter_id_to_index": None,
                                                            "neighbor_ENWS": None}

            top_k = self.dic_traffic_env_conf["TOP_K_ADJACENCY"]
            total_inter_num = len(traffic_light_node_dict.keys())
            inter_id_to_index = {}
            edge_id_dict = {}
            for road in net["roads"]:
                if road["id"] not in edge_id_dict.keys():
                    edge_id_dict[road["id"]] = {}
                edge_id_dict[road["id"]]["from"] = road["startIntersection"]
                edge_id_dict[road["id"]]["to"] = road["endIntersection"]
            index = 0
            for i in traffic_light_node_dict.keys():
                inter_id_to_index[i] = index
                index += 1
            for i in traffic_light_node_dict.keys():
                location_1 = traffic_light_node_dict[i]["location"]
                row = np.array([0]*total_inter_num)
                for j in traffic_light_node_dict.keys():
                    location_2 = traffic_light_node_dict[j]["location"]
                    dist = self._cal_distance(location_1, location_2)
                    row[inter_id_to_index[j]] = dist
                if len(row) == top_k:
                    adjacency_row_unsorted = np.argpartition(row, -1)[:top_k].tolist()
                elif len(row) > top_k:
                    adjacency_row_unsorted = np.argpartition(row, top_k)[:top_k].tolist()
                else:
                    adjacency_row_unsorted = [k for k in range(total_inter_num)]
                adjacency_row_unsorted.remove(inter_id_to_index[i])
                traffic_light_node_dict[i]["adjacency_row"] = [inter_id_to_index[i]]+adjacency_row_unsorted
                traffic_light_node_dict[i]["total_inter_num"] = total_inter_num
            for i in traffic_light_node_dict.keys():
                traffic_light_node_dict[i]["total_inter_num"] = inter_id_to_index
                traffic_light_node_dict[i]["neighbor_ENWS"] = []
                for j in range(4):
                    road_id = i.replace("intersection", "road")+"_"+str(j)
                    if edge_id_dict[road_id]["to"] not in traffic_light_node_dict.keys():
                        traffic_light_node_dict[i]["neighbor_ENWS"].append(None)
                    else:
                        traffic_light_node_dict[i]["neighbor_ENWS"].append(edge_id_dict[road_id]["to"])
        return traffic_light_node_dict

    @staticmethod
    def _cal_distance(loc_dict1, loc_dict2):
        a = np.array((loc_dict1["x"], loc_dict1["y"]))
        b = np.array((loc_dict2["x"], loc_dict2["y"]))
        return np.sqrt(np.sum((a-b)**2))

    @staticmethod
    def end_cityflow():
        print("============== cityflow process end ===============")

    def get_lane_length(self):
        file = os.path.join(self.path_to_work_directory, self.dic_traffic_env_conf["ROADNET_FILE"])
        with open(file) as json_data:
            net = json.load(json_data)
        roads = net['roads']
        lanes_length_dict = {}
        lane_normalize_factor = {}
        for road in roads:
            points = road["points"]
            road_length = abs(points[0]['x'] + points[0]['y'] - points[1]['x'] - points[1]['y'])
            for i in range(4):
                lane_id = road['id'] + "_{0}".format(i)
                lanes_length_dict[lane_id] = road_length
        min_length = min(lanes_length_dict.values())

        for key, value in lanes_length_dict.items():
            lane_normalize_factor[key] = value / min_length
        return lane_normalize_factor, lanes_length_dict
