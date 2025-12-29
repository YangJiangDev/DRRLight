import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
from .agent import Agent
import traceback
import random
import time
import math

DEVICE = 'cuda:0'
class BasePhaseModule(nn.Module):
    def __init__(self, max_lane, num_feat1, num_phases, phase_map, num_action_dur):
        super(BasePhaseModule, self).__init__()
        self.max_lane = max_lane  
        self.num_feat1 = num_feat1 
        self.num_phases = num_phases
        self.phase_map = phase_map
        self.num_action_dur = num_action_dur

        self.embedding = nn.Embedding(2, 4)
        self.dense_feat_embs = nn.ModuleList([nn.Linear(1, 4) for _ in range(self.num_feat1)])
        self.dense_feats = nn.Linear(4 * (self.num_feat1 + 1), 16)
        self.multihead_attn1 = nn.MultiheadAttention(16, 4)
        self.multihead_attn2 = nn.MultiheadAttention(16, 4)
        self.dense1 = nn.Linear(16, 20)
        self.dense2 = nn.Linear(20, 20)
        self.phase_feature_final = nn.Linear(20, 1)

    def forward(self, source):
        ins0 = source[:,:,:6] 
        ins1 = source[:,:,6]  
        ins1 = ins1.long()

        phase_emb = torch.sigmoid(self.embedding(ins1)) 
        feat_list = torch.split(ins0, 1, dim=2)  
        feat_embs = [torch.sigmoid(self.dense_feat_embs[i](feat_list[i])) for i in range(self.num_feat1)]  
        feat_embs.append(phase_emb)  
        feats = torch.cat(feat_embs, dim=2)    
        feats = F.relu(self.dense_feats(feats))   
        lane_feats = torch.split(feats, 1, dim=1) 
        phase_feats = []
        for i in range(self.num_phases):
            tmp_feat_1 = torch.cat([lane_feats[idx] for idx in self.phase_map[i]], dim=1)  
            tmp_feat_1 = tmp_feat_1.permute(1, 0, 2)  
            tmp_feat_2, _ = self.multihead_attn1(tmp_feat_1, tmp_feat_1, tmp_feat_1)  
            tmp_feat_2 = tmp_feat_2.permute(1, 0, 2)  
            tmp_feat_3 = torch.mean(tmp_feat_2, dim=1, keepdim=True)  
            phase_feats.append(tmp_feat_3) 
        phase_feat_all = torch.cat(phase_feats, dim=1)  
        phase_feat_all = phase_feat_all.permute(1, 0, 2) 
        att_encoding, _ = self.multihead_attn2(phase_feat_all, phase_feat_all, phase_feat_all)
        att_encoding = att_encoding.permute(1, 0, 2)
        hidden = F.relu(self.dense1(att_encoding))
        hidden = F.relu(self.dense2(hidden))
        phase_feature_final = self.phase_feature_final(hidden)
        pscore = phase_feature_final.view(phase_feature_final.size(0), -1)

        return pscore, att_encoding

class BaseDurationModule(nn.Module):
    def __init__(self, max_lane, num_feat1, num_phases, phase_map, num_action_dur):
        super(BaseDurationModule, self).__init__()
        self.max_lane = max_lane
        self.num_feat1 = num_feat1
        self.num_phases = num_phases
        self.phase_map = phase_map
        self.num_action_dur = num_action_dur

        self.embedding2 = nn.Embedding(2, 4)
        self.dense_feat_embs2 = nn.ModuleList([nn.Linear(1, 4) for _ in range(self.num_feat1)])
        self.dense_feats2 = nn.Linear(4 * (self.num_feat1 + 1), 16)
        self.multihead_attn3 = nn.MultiheadAttention(16, 4)
        self.multihead_attn4 = nn.MultiheadAttention(16, 4)
        self.dense1 = nn.Linear(64, 128)
        self.dense2 = nn.Linear(128, 128)
        self.phase_feature_final = nn.Linear(128, self.num_action_dur)

    def forward(self, source, pscore):
        ins0 = source[:,:,:6]  
        ins1 = source[:,:,6]  
        ins1 = ins1.long()

        phase_emb2 = torch.sigmoid(self.embedding2(ins1)) 
        feat_list2 = torch.split(ins0, 1, dim=2)
        feat_embs2 = [torch.sigmoid(self.dense_feat_embs2[i](feat_list2[i])) for i in range(self.num_feat1)]  
        feat_embs2.append(phase_emb2)  
        feats2 = torch.cat(feat_embs2, dim=2)   
        feats2 = F.relu(self.dense_feats2(feats2))   
        lane_feats2 = torch.split(feats2, 1, dim=1)  
        phase_feats2 = []
        for i in range(self.num_phases):
            tmp_feat_1 = torch.cat([lane_feats2[idx] for idx in self.phase_map[i]], dim=1)  
            tmp_feat_1 = tmp_feat_1.permute(1, 0, 2)  
            tmp_feat_2, _ = self.multihead_attn3(tmp_feat_1, tmp_feat_1, tmp_feat_1) 
            tmp_feat_2 = tmp_feat_2.permute(1, 0, 2) 
            tmp_feat_3 = torch.mean(tmp_feat_2, dim=1, keepdim=True) 
            phase_feats2.append(tmp_feat_3)  
        phase_feat_all2 = torch.cat(phase_feats2, dim=1)  
        phase_feat_all = phase_feat_all2.permute(1, 0, 2)  
        att_encoding, _ = self.multihead_attn4(phase_feat_all, phase_feat_all, phase_feat_all)
        att_encoding = att_encoding.permute(1, 0, 2)
        d_hidden = att_encoding.reshape(att_encoding.shape[0], att_encoding.shape[1]*att_encoding.shape[2])
        hidden = F.relu(self.dense1(d_hidden))
        hidden = F.relu(self.dense2(hidden))
        dscore = self.phase_feature_final(hidden)
        return dscore, att_encoding
    
    def phase_index2matrix(self, phase_index):
        lab = torch.nn.functional.one_hot(phase_index, num_classes=self.num_phases)
        return lab    

class DRC(nn.Module):
    def __init__(self, max_lane, num_feat1, num_phases, phase_map, num_action_pha, num_action_dur):
        super(DRC, self).__init__()
        self.max_lane = max_lane
        self.num_feat1 = num_feat1
        self.num_phases = num_phases
        self.phase_map = phase_map
        self.num_action_pha = num_action_pha
        self.num_action_dur = num_action_dur
        self.embedding3 = nn.Embedding(2, 4)
        self.dense_feat_embs3 = nn.ModuleList([nn.Linear(1, 4) for _ in range(self.num_feat1)])
        self.h_inter = nn.Linear(12 * 28, 32)
        self.h_p = nn.Linear(4, 32)
        self.h_d = nn.Linear(7, 32)
        input_dim = 32 + 32 + 32
        hidden_dim = 128
        self.h_res = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 64), 
            nn.ReLU(),
            nn.Linear(64, 32), 
            nn.ReLU(),
        )
        self.p_res = nn.Linear(32, self.num_action_pha)
        self.d_res = nn.Linear(32, self.num_action_dur)

    def forward(self, source, q_value_pha, q_value_dur, h_p, h_d):
        ins0 = source[:,:,:6] 
        ins1 = source[:,:,6]  
        ins1 = ins1.long()
        phase_emb3 = torch.sigmoid(self.embedding3(ins1)) 
        feat_list3 = torch.split(ins0, 1, dim=2)  
        feat_embs3 = [torch.sigmoid(self.dense_feat_embs3[i](feat_list3[i])) for i in range(self.num_feat1)]  
        feat_embs3.append(phase_emb3) 
        inter_feat = torch.cat(feat_embs3, dim=2) 
        num = inter_feat.shape[0]
        inter_feat = inter_feat.reshape(num, -1)
        h_inter = F.relu(self.h_inter(inter_feat))
        h_pha = F.relu(self.h_p(q_value_pha))
        h_dur = F.relu(self.h_d(q_value_dur))
        q_input = torch.cat([h_inter, h_pha, h_dur], dim=-1)
        h_res = self.h_res(q_input)
        p_res = self.p_res(h_res)
        d_res = self.d_res(h_res)
        p_res_add = q_value_pha + p_res
        d_res_add = q_value_dur + d_res
        return p_res_add, d_res_add

class DRRLight(nn.Module):
    def __init__(self, max_lane, num_feat1, num_phases, phase_map, num_action_dur):
        super(DRRLight, self).__init__()
        self.phase_net = BasePhaseModule(max_lane, num_feat1, num_phases, phase_map, num_action_dur)
        self.duration_net = BaseDurationModule(max_lane, num_feat1, num_phases, phase_map, num_action_dur)
        self.pha_dur_res_net = DRC(max_lane, num_feat1, num_phases, phase_map, num_phases, num_action_dur)

    def forward(self, source):
        pscore, h_p = self.phase_net(source)
        dscore, h_d = self.duration_net(source, pscore)
        pscore_res_add, dscore_res_add = self.pha_dur_res_net(source, pscore, dscore, h_p, h_d)
        return pscore, dscore, pscore_res_add, dscore_res_add

class DRRLightAgent(Agent):
    def __init__(self, dic_agent_conf, dic_traffic_env_conf, dic_path, cnt_round, intersection_id="0"):
        super(DRRLightAgent, self).__init__(
            dic_agent_conf, dic_traffic_env_conf, dic_path)
        self.num_actions = len(dic_traffic_env_conf["PHASE"])
        self.num_phases = len(dic_traffic_env_conf["PHASE"])
        self.num_action_dur = len(dic_traffic_env_conf["ACTION_DURATION"])
        self.memory = self.build_memory()
        self.cnt_round = cnt_round
        self.num_intersections = dic_traffic_env_conf["NUM_INTERSECTIONS"]
        self.cyclicInd = [[0] * self.num_phases for _ in range(self.num_intersections)]
        self.cyclicInd2 = [0] * self.num_intersections
        self.Xs, self.Ys, self.Xs_one, self.Y_one = None, None, None, None
        self.num_lane = dic_traffic_env_conf["NUM_LANE"]
        self.max_lane = dic_traffic_env_conf["NUM_LANE"]
        self.phase_map = dic_traffic_env_conf["PHASE_MAP"]
        len_feat1, len_feat2 = self.cal_input_len()
        self.num_feat1 = int(len_feat1/self.max_lane)  
        self.num_feat2 = int(len_feat2/self.max_lane)  
        if cnt_round == 0:
            if os.listdir(self.dic_path["PATH_TO_MODEL"]):
                self.load_network("round_0_inter_{0}".format(intersection_id))
            else:
                self.q_network = self.build_network()
                if dic_traffic_env_conf["TRAFFIC_FILE"] == 'anon_4_4_hangzhou_real.json':
                    phase_net_path = "base_modules/hz1_phase.pth"
                    duration_net_path = "base_modules/hz1_dur.pth"
                if dic_traffic_env_conf["TRAFFIC_FILE"] == 'anon_4_4_hangzhou_real_5816.json':
                    phase_net_path = "base_modules/hz2_phase.pth"
                    duration_net_path = "base_modules/hz2_dur.pth"
                if dic_traffic_env_conf["TRAFFIC_FILE"] == 'anon_3_4_jinan_real.json':
                    phase_net_path = "base_modules/jn1_phase.pth"
                    duration_net_path = "base_modules/jn1_dur.pth"
                if dic_traffic_env_conf["TRAFFIC_FILE"] == 'anon_3_4_jinan_real_2000.json':
                    phase_net_path = "base_modules/jn2_phase.pth"
                    duration_net_path = "base_modules/jn2_dur.pth"
                if dic_traffic_env_conf["TRAFFIC_FILE"] == 'anon_3_4_jinan_real_2500.json':
                    phase_net_path = "base_modules/jn3_phase.pth"   
                    duration_net_path = "base_modules/jn3_dur.pth"
                if dic_traffic_env_conf["TRAFFIC_FILE"] == 'anon_28_7_newyork_real_double.json':
                    phase_net_path = "base_modules/ny_phase.pth"   
                    duration_net_path = "base_modules/ny_dur.pth"
                phase_net = torch.load(phase_net_path, map_location=DEVICE)
                self.q_network.phase_net.load_state_dict(phase_net)
                duration_net = torch.load(duration_net_path, map_location=DEVICE)
                self.q_network.duration_net.load_state_dict(duration_net)
            self.q_network_bar = self.build_network_from_copy(self.q_network)
        else:
            try:
                self.load_network("round_{0}_inter_{1}".format(cnt_round-1, self.intersection_id))
                if "UPDATE_Q_BAR_EVERY_C_ROUND" in self.dic_agent_conf:
                    if self.dic_agent_conf["UPDATE_Q_BAR_EVERY_C_ROUND"]:
                        self.load_network_bar("round_{0}_inter_{1}".format(
                                max((cnt_round - 1) // self.dic_agent_conf["UPDATE_Q_BAR_FREQ"] *
                                    self.dic_agent_conf["UPDATE_Q_BAR_FREQ"], 0), self.intersection_id))
                    else:
                        self.load_network_bar("round_{0}_inter_{1}".format(
                            max(cnt_round - self.dic_agent_conf["UPDATE_Q_BAR_FREQ"], 0),
                            self.intersection_id))
                else:
                    self.load_network_bar("round_{0}_inter_{1}".format(
                            max(cnt_round - self.dic_agent_conf["UPDATE_Q_BAR_FREQ"], 0), self.intersection_id))
            except Exception:
                print('traceback.format_exc():\n%s' % traceback.format_exc())
        decayed_epsilon = self.dic_agent_conf["EPSILON"] * pow(self.dic_agent_conf["EPSILON_DECAY"], cnt_round)
        self.dic_agent_conf["EPSILON"] = max(decayed_epsilon, self.dic_agent_conf["MIN_EPSILON"])
    
    def cal_input_len(self):
        N1, N2 = 0, 0
        used_feature1 = self.dic_traffic_env_conf["LIST_STATE_FEATURE_1"]
        used_feature2 = self.dic_traffic_env_conf["LIST_STATE_FEATURE_2"]
        for feat_name1 in used_feature1:
            if "num_in_deg" in feat_name1:
                N1 += self.max_lane*4
            elif "phase_total" in feat_name1:
                N1 += 0
            else:
                N1 += self.max_lane
        for feat_name2 in used_feature2:
            if "num_in_deg" in feat_name2:
                N2 += self.max_lane*4
            elif "phase_total" in feat_name2:
                N2 += 0
            else:
                N2 += self.max_lane
        return N1, N2

    def choose_action(self, states, list_need):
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
        state_input = [np.array(dic_state_feature_arrays[feature_name]).reshape(len(states), self.max_lane, -1) for feature_name in
                       used_feature]
        state_input = np.concatenate(state_input, axis=-1)
        _cur_phase = np.expand_dims(np.array(cur_phase), axis=2)

        Xs_p = np.concatenate([state_input, _cur_phase], axis=2)
        Xs_p = torch.FloatTensor(Xs_p)
        Xs_p = Xs_p.to(DEVICE)
        tmp_p, tmp_d, tmp_p_res, tmp_d_res = self.q_network(Xs_p)  
        if self.cnt_round < self.dic_agent_conf["SROUND"]:
            paction = self.epsilon_choice_one(tmp_p)
            daction = [1] * len(states)
            old_paction = paction
            old_daction = daction
        elif self.cnt_round < self.dic_agent_conf["SROUND2"]:
            paction = self.sequential_phase(list_need)
            daction = self.epsilon_choice_two(tmp_d)
            old_paction = paction
            old_daction = daction
        else:
            old_paction = np.argmax(tmp_p.cpu().detach().numpy(), axis=1)
            old_daction = np.argmax(tmp_d.cpu().detach().numpy(), axis=1)
            paction = self.epsilon_choice_one(tmp_p_res)
            daction = self.epsilon_choice_two(tmp_d_res)
        return paction, daction, old_paction, old_daction

    def phase_control_policy(self, inter_id):
        idx = self.cyclicInd2[inter_id]
        if self.cyclicInd2[inter_id] == self.num_phases - 1:
            self.cyclicInd2[inter_id] = 0
        else:
            self.cyclicInd2[inter_id] += 1
        return idx
    
    def sequential_phase(self, list_need):
        acts = []
        for inter_id in list_need:
            act = self.phase_control_policy(inter_id)
            acts.append(act)
        return acts

    def phase_index2matrix(self, phase_index):
        phase_index_tensor = torch.tensor(phase_index, dtype=torch.int64)
        lab = torch.nn.functional.one_hot(phase_index_tensor, num_classes=self.num_phases).numpy()
        return lab
    
    def epsilon_choice_one(self, q_values):
        max_1 = np.expand_dims(np.argmax(q_values.cpu().detach().numpy(), axis=-1), axis=-1)
        rand_1 = np.random.randint(self.num_phases, size=(len(q_values), 1)) 
        _p = np.concatenate([max_1, rand_1], axis=-1)
        select = np.random.choice([0, 1], size=len(q_values), p=[1 - self.dic_agent_conf["EPSILON"],
                                                                 self.dic_agent_conf["EPSILON"]])
        act = _p[np.arange(len(q_values)), select]
        return act
    
    def epsilon_choice_two(self, q_values):
        max_1 = np.expand_dims(np.argmax(q_values.cpu().detach().numpy(), axis=-1), axis=-1)
        rand_1 = np.random.randint(self.num_action_dur, size=(len(q_values), 1))
        _p = np.concatenate([max_1, rand_1], axis=-1)
        select = np.random.choice([0, 1], size=len(q_values), p=[1 - self.dic_agent_conf["EPSILON"],
                                                                 self.dic_agent_conf["EPSILON"]])
        act = _p[np.arange(len(q_values)), select]
        return act

    def epsilon_choice_three(self, q_values):
        max_1 = np.expand_dims(np.argmax(q_values.cpu().detach().numpy(), axis=-1), axis=-1)
        rand_1 = np.random.randint(self.num_phase_dur_action, size=(len(q_values), 1)) 
        _p = np.concatenate([max_1, rand_1], axis=-1)
        select = np.random.choice([0, 1], size=len(q_values), p=[1 - self.dic_agent_conf["EPSILON"],
                                                                 self.dic_agent_conf["EPSILON"]])
        act = _p[np.arange(len(q_values)), select]
        return act

    def prepare_Xs_Y(self, memory):
        ind_end = len(memory)
        print("memory size before forget: {0}".format(ind_end))
        ind_sta = max(0, ind_end - self.dic_agent_conf["MAX_MEMORY_LEN"])
        memory_after_forget = memory[ind_sta: ind_end]
        print("memory size after forget:", len(memory_after_forget))
        sample_size = min(self.dic_agent_conf["SAMPLE_SIZE1"], len(memory_after_forget))
        sample_slice = random.sample(memory_after_forget, sample_size)
        print("memory samples number:", sample_size)
        used_feature = self.dic_traffic_env_conf["LIST_STATE_FEATURE_1"][1:]
        _phase1, _phase2 = [], []
        _state = [[] for _ in used_feature]
        _next_state = [[] for _ in used_feature]
        _action1 = []
        _action2 = []
        _action4 = []
        _reward_p = []
        _reward_d = []
        _reward_env = []
        _reward = []
        for i in range(len(sample_slice)):
            state, action1, action2, next_state, reward_p, reward_d, reward_env = sample_slice[i]
            for feat_idx, feat_name in enumerate(used_feature):
                _state[feat_idx].append(state[feat_name])
                _next_state[feat_idx].append(next_state[feat_name])
            _phase1.append(state["phase_total"])
            _phase2.append(next_state["phase_total"])
            _action1.append(action1)
            _action2.append(action2)
            _action4.append([[action1]])
            _reward_p.append(reward_p)
            _reward_env.append(reward_env)
            _reward_d.append(reward_d)
            reward = reward_p + reward_d
            _reward.append(reward)
        _state2 = np.concatenate([np.array(ss).reshape(len(ss), self.max_lane, -1) for ss in _state], axis=-1)
        _next_state2 = np.concatenate([np.array(ss).reshape(len(ss), self.max_lane, -1) for ss in _next_state], axis=-1)
        phase_matrix = self.phase_index2matrix(np.array(_action4))
        phase_matrix = phase_matrix.squeeze(1)
        phase1 = np.expand_dims(np.array(_phase1), axis=2)
        _phase_matrix = phase_matrix.repeat(self.max_lane, axis=1)
        select_p2 = np.array([self.dic_traffic_env_conf['PHASETOTAL'][index + 1] for index in np.array(_action1)])
        select_p2_ = np.expand_dims(select_p2, axis=2)
        Xs = np.concatenate([_state2, phase1], axis=2)
        cur_p, cur_d, cur_p_res, cur_d_res = [], [], [], []
        batch_size = min(self.dic_agent_conf["BATCH_SIZE1"], Xs.shape[0])
        for i in range(0, Xs.shape[0], batch_size):
            end_i = i + batch_size
            if i + batch_size > Xs.shape[0]:
                end_i = Xs.shape[0]            
            q_Xs = torch.from_numpy(Xs[i:end_i]).float()
            q_Xs = q_Xs.to(DEVICE)
            cur_p_, cur_d_, cur_p_res_, cur_d_res_ = self.q_network(q_Xs)
            cur_p = cur_p + cur_p_.tolist()
            cur_d = cur_d + cur_d_.tolist()
            cur_p_res = cur_p_res + cur_p_res_.tolist()
            cur_d_res = cur_d_res + cur_d_res_.tolist()
        cur_p = np.array(cur_p)
        cur_d = np.array(cur_d)
        cur_p_res = np.array(cur_p_res)
        cur_d_res = np.array(cur_d_res)
        target1 = cur_p
        target2 = cur_d
        target3 = cur_p_res
        target4 = cur_d_res
        phase2 = np.expand_dims(np.array(_phase2), axis=2)
        Xs_bar = np.concatenate([_next_state2, phase2], axis=2)
        next_p, next_d, next_p_res, next_d_res = [], [], [], []
        batch_size = min(self.dic_agent_conf["BATCH_SIZE1"], Xs_bar.shape[0])
        for i in range(0, Xs_bar.shape[0], batch_size):
            end_i = i + batch_size
            if i + batch_size > Xs_bar.shape[0]:
                end_i = Xs_bar.shape[0]            
            q_bar_Xs_ = torch.from_numpy(Xs_bar[i:end_i]).float()
            q_bar_Xs_ = q_bar_Xs_.to(DEVICE)
            next_p_, next_d_, next_p_res_, next_d_res_ = self.q_network_bar(q_bar_Xs_)
            next_p = next_p + next_p_.tolist()
            next_d = next_d + next_d_.tolist()
            next_p_res = next_p_res + next_p_res_.tolist()
            next_d_res = next_d_res + next_d_res_.tolist()
        next_p = np.array(next_p)
        next_d = np.array(next_d)
        next_p_res = np.array(next_p_res)
        next_d_res = np.array(next_d_res)
        if self.cnt_round < self.dic_agent_conf["SROUND"]:
            for i in range(len(sample_slice)):
                target1[i, _action1[i]] = _reward_env[i] / self.dic_agent_conf["NORMAL_FACTOR"] + self.dic_agent_conf["GAMMA"] * np.max(next_p[i, :])
        elif self.cnt_round < self.dic_agent_conf["SROUND2"]:
            for i in range(len(sample_slice)):
                target2[i, _action2[i]] = _reward_env[i] / self.dic_agent_conf["NORMAL_FACTOR"] + self.dic_agent_conf["GAMMA"] * np.max(next_d[i, :])
        else:
            for i in range(len(sample_slice)):
                target3[i, _action1[i]] = _reward_p[i] / self.dic_agent_conf["NORMAL_FACTOR"] + self.dic_agent_conf["GAMMA"] * np.max(next_p_res[i, :])
                target4[i, _action2[i]] = _reward_d[i] / self.dic_agent_conf["NORMAL_FACTOR_D"] + self.dic_agent_conf["GAMMA_D"] * np.max(next_d_res[i, :])
        Ys = np.concatenate([target1, target2, target3, target4], axis=1)
        self.Xs, self.Ys = Xs, Ys
        
    def train_network(self):
        def data_loader(X, Y, batch_size, shuffle=True, drop_last=True): 
            TensorFloat = torch.FloatTensor
            X = TensorFloat(X)
            Y = TensorFloat(Y)
            X = X.to(DEVICE)
            Y = Y.to(DEVICE)
            data = torch.utils.data.TensorDataset(X, Y)
            dataloader = torch.utils.data.DataLoader(data, batch_size=batch_size,
                                                     shuffle=shuffle, drop_last=drop_last)
            return dataloader

        def train(loss_fun, optimizer, train_loader, val_loader):
            def train_epoch():
                self.q_network.train()
                total_td_loss = 0
                for batch_idx, (data, target) in enumerate(train_loader):
                    target1 = target[:, :4]  
                    target2 = target[:, 4:11] 
                    target3 = target[:, 11:15]
                    target4 = target[:, 15:]
                    optimizer.zero_grad()
                    pvalue, dvalue, pvalue_res, dvalue_res = self.q_network(data)
                    td_loss1 = loss_fun(pvalue, target1.detach())
                    td_loss2 = loss_fun(dvalue, target2.detach())
                    td_loss3 = loss_fun(pvalue_res, target3.detach())
                    td_loss4 = loss_fun(dvalue_res, target4.detach())
                    if self.cnt_round < self.dic_agent_conf["SROUND"]:
                        td_loss = td_loss1
                    elif self.cnt_round < self.dic_agent_conf["SROUND2"]:
                        td_loss = td_loss2
                    else:
                        td_loss = td_loss3 + 1 * td_loss4
                    td_loss.backward()
                    optimizer.step()
                    total_td_loss += td_loss.item()
                train_epoch_loss = total_td_loss / len(train_loader)
                return train_epoch_loss

            def val_epoch():
                self.q_network.eval()
                total_td_loss = 0
                with torch.no_grad():
                    for batch_idx, (data, target) in enumerate(val_loader):
                        target1 = target[:, :4]  
                        target2 = target[:, 4:11]  
                        target3 = target[:, 11:15]
                        target4 = target[:, 15:]
                        pvalue, dvalue, pvalue_res, dvalue_res = self.q_network(data)
                        td_loss1 = loss_fun(pvalue, target1.detach())
                        td_loss2 = loss_fun(dvalue, target2.detach())
                        td_loss3 = loss_fun(pvalue_res, target3.detach())
                        td_loss4 = loss_fun(dvalue_res, target4.detach())
                        if self.cnt_round < self.dic_agent_conf["SROUND"]:
                            td_loss = td_loss1
                        elif self.cnt_round < self.dic_agent_conf["SROUND2"]:
                            td_loss = td_loss2
                        else:
                            td_loss = td_loss3 + 1 * td_loss4
                        total_td_loss += td_loss.item()
                val_epoch_loss = total_td_loss / len(val_loader)                
                return val_epoch_loss
            best_model = None
            best_loss = float('inf')
            not_improved_count = 0
            train_loss_list = []
            val_loss_list = []
            for epoch in range(1, self.dic_agent_conf["EPOCHS"] + 1):
                start_time = time.time()  
                train_epoch_loss = train_epoch()
                val_epoch_loss = val_epoch()
                train_loss_list.append(train_epoch_loss)
                val_loss_list.append(val_epoch_loss)
                end_time = time.time()  
                epoch_time = end_time - start_time  
                print(f"Epoch: {epoch}, Time: {epoch_time:.2f} seconds, Train Loss: {train_epoch_loss:.10f}, Val Loss: {val_epoch_loss:.10f}")                
                if train_epoch_loss > 1e6:
                    break
                if val_epoch_loss < best_loss:
                    best_loss = val_epoch_loss
                    not_improved_count = 0
                    best_state = True
                else:
                    not_improved_count += 1
                    best_state = False
                if self.dic_agent_conf["EARLY_STOP"]:
                    if not_improved_count == self.dic_agent_conf["PATIENCE"]:
                        print('Early stopping triggered at epoch', epoch + 1)
                        break
                if best_state == True:
                    best_model = copy.deepcopy(self.q_network.state_dict())
            self.q_network.load_state_dict(best_model)
        batch_size = min(self.dic_agent_conf["BATCH_SIZE1"], len(self.Ys))
        data_len = self.Xs.shape[0]
        train_dataloader = data_loader(np.array(self.Xs[:-int(data_len * 0.2)]),
                                       np.array(self.Ys[:-int(data_len * 0.2)]), batch_size, shuffle=True,
                                       drop_last=False)
        val_dataloader = data_loader(np.array(self.Xs[-int(data_len * 0.2):]), np.array(self.Ys[-int(data_len * 0.2):]),
                                     batch_size, shuffle=False, drop_last=False)
        if self.dic_agent_conf["LOSS_FUNCTION"] == 'mae':
            loss = torch.nn.L1Loss()
        elif self.dic_agent_conf["LOSS_FUNCTION"] == 'mse':
            loss = torch.nn.MSELoss()
        else:
            raise ValueError
        if self.cnt_round < self.dic_agent_conf["SROUND"]:
            for param in self.q_network.duration_net.parameters():
                param.requires_grad = False
            for param in self.q_network.pha_dur_res_net.parameters():
                param.requires_grad = False
            lr = self.dic_agent_conf["LEARNING_RATE"]
            optimizer = torch.optim.Adam([{'params':self.q_network.phase_net.parameters(),
                                            'lr':lr, 'eps':1.0e-8,
                                            'weight_decay':0, 'amsgrad':False}])
        elif self.cnt_round < self.dic_agent_conf["SROUND2"]:
            for param in self.q_network.phase_net.parameters():
                param.requires_grad = False
            for param in self.q_network.pha_dur_res_net.parameters():
                param.requires_grad = False
            lr = self.dic_agent_conf["LEARNING_RATE2"]
            optimizer = torch.optim.Adam([{'params':self.q_network.duration_net.parameters(),
                                            'lr':lr, 'eps':1.0e-8,
                                            'weight_decay':0, 'amsgrad':False}])
        else:
            for param in self.q_network.phase_net.parameters():
                param.requires_grad = False
            for param in self.q_network.duration_net.parameters():
                param.requires_grad = False
            lr = self.dic_agent_conf["LEARNING_RATE3"]
            optimizer = torch.optim.Adam([{'params':self.q_network.pha_dur_res_net.parameters(),
                                            'lr':lr, 'eps':1.0e-8,
                                            'weight_decay':0, 'amsgrad':False}]) 
        train(loss, optimizer, train_dataloader, val_dataloader)

    def build_network(self):
        model = DRRLight(self.max_lane, self.num_feat1, self.num_phases, self.phase_map, self.num_action_dur)
        model = model.to(DEVICE)
        return model

    def load_network(self, file_name, file_path=None):
        if file_path is None:
            file_path = self.dic_path["PATH_TO_MODEL"]
        self.q_network = self.build_network()
        q_network_path = os.path.join(file_path, "%s.pth" % file_name)
        q_network = torch.load(q_network_path)
        self.q_network.load_state_dict(q_network['q_network'])
        print("succeed in loading model %s" % file_name)


    def load_network_bar(self, file_name, file_path=None):
        if file_path is None:
            file_path = self.dic_path["PATH_TO_MODEL"]
        self.q_network_bar = self.build_network()
        q_network_bar_path = os.path.join(file_path, "%s.pth" % file_name)
        q_network_bar = torch.load(q_network_bar_path)
        self.q_network_bar.load_state_dict(q_network_bar['q_network'])
        print("succeed in loading model %s" % file_name)


    def save_network(self, file_name):
        q_network_path = os.path.join(self.dic_path["PATH_TO_MODEL"], "%s.pth" % file_name)
        q_network = copy.deepcopy(self.q_network.state_dict())
        save_model = {
            'q_network': q_network,
        }
        torch.save(save_model, q_network_path)

    @staticmethod
    def build_memory():
        return []


    def build_network_from_copy(self, network_copy):
        """Initialize a Q network from a copy"""
        network = self.build_network()
        network.load_state_dict(network_copy.state_dict())
        return network

