import os
import pandas as pd
import numpy as np
import json
import shutil
import copy
import csv
import matplotlib.pyplot as plt


def summary_detail_RL(memo_rl, memo2, metirc, summary):
    records_dir = os.path.join("records", memo_rl)
    for traffic_file in os.listdir(records_dir):
        if ".json" not in traffic_file:
            continue        
        file_path = os.path.join(records_dir, traffic_file, metirc) 
        result_dir = os.path.join(summary, memo2, traffic_file)
        if not os.path.exists(result_dir):
            os.makedirs(result_dir)
        shutil.copyfile(file_path, os.path.join(result_dir, metirc))      
        with open(file_path, 'r') as csvfile:
            csv_reader = csv.reader(csvfile)
            round_travel_time = [float(row[0]) for row in csv_reader]
        if len(round_travel_time) >= 10:
            avg_travel_time = sum(round_travel_time[-10:]) / 10 
            _res = {
                "traffic":[traffic_file.split(".json")[0]],
                "duration": [avg_travel_time]     
            }
            result = pd.DataFrame(_res)
            result.to_csv(os.path.join(result_dir, "test_results.csv"), index=None)
            plt.plot(range(len(round_travel_time)), round_travel_time)
            plt.xlabel('Round')
            plt.ylabel(metirc)
            plt.title(memo_rl)
            plt.savefig(os.path.join(result_dir, "ave_each_round.png"))
            plt.close()

if __name__ == "__main__":
    memo = "DRRLight"
    memo2 = "DRRLight_ATT"
    metirc = "avg_travel_time.csv"
    summary = "summary_ATT_DRRLight"
    summary_detail_RL(memo, memo2, metirc, summary)


