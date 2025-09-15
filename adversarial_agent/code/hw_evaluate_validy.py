import pandas as pd
from config_highway import config_rt , config_ma_2, model, e, best_ego, best_adv, budget
from utils.focus_training_auxiliary import read_failures, focus_train_agent_1, update_failures_file_after_focus_train
from utils.my_utils import callback_function_multi
import utils.register
import time, datetime, os
import csv

model_ego = model

model_adv = '../models/random.json'
start_time = time.time()

base_path = './out/HighwayEnvMA/DQNAgent/'

file_name = 'hw_sc3_evaluate_validity_random_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'
folder_name = './output/highway_sc3'
file_name = os.path.join(folder_name, file_name)

path_list = [
"./out/HighwayEnvMA/RandomUniformAgent/run_20250718-193551_25938/run_20250718-193551_25938.csv",
"./out/HighwayEnvMA/RandomUniformAgent/run_20250717-150310_2612322/run_20250717-150310_2612322.csv",
"./out/HighwayEnvMA/RandomUniformAgent/run_20250717-133022_2612322/run_20250717-133022_2612322.csv",
"./out/HighwayEnvMA/RandomUniformAgent/run_20250717-152305_2612322/run_20250717-152305_2612322.csv",
"./out/HighwayEnvMA/RandomUniformAgent/run_20250717-131121_2612322/run_20250717-131121_2612322.csv",
"./out/HighwayEnvMA/RandomUniformAgent/run_20250718-200452_25938/run_20250718-200452_25938.csv",
"./out/HighwayEnvMA/RandomUniformAgent/run_20250718-190313_25938/run_20250718-190313_25938.csv",
"./out/HighwayEnvMA/RandomUniformAgent/run_20250717-121820_2612322/run_20250717-121820_2612322.csv",
"./out/HighwayEnvMA/RandomUniformAgent/run_20250718-174028_25938/run_20250718-174028_25938.csv",]
    
#'./out/HighwayEnvMA/DQNAgent/run_20250711-115914_1348562/run_20250711-115914_1348562_mini.csv',
#'./out/HighwayEnvMA/DQNAgent/run_20250715-104759_68284/run_20250715-104759_68284_mini.csv'
#'./out/HighwayEnvMA/DQNAgent/run_20250711-120215_1348562/run_20250711-120215_1348562.csv',f
#'./out/HighwayEnvMA/DQNAgent/run_20250711-120522_1348562/run_20250711-120522_1348562.csv',
#'./out/HighwayEnvMA/DQNAgent/run_20250711-120824_1348562/run_20250711-120824_1348562.csv',
#'./out/HighwayEnvMA/DQNAgent/run_20250711-121127_1348562/run_20250711-121127_1348562.csv',
#'./out/HighwayEnvMA/DQNAgent/run_20250711-121430_1348562/run_20250711-121430_1348562.csv',
#'./out/HighwayEnvMA/DQNAgent/run_20250711-121734_1348562/run_20250711-121734_1348562.csv',
#'./out/HighwayEnvMA/DQNAgent/run_20250711-122056_1348562/run_20250711-122056_1348562.csv',
#'./out/HighwayEnvMA/DQNAgent/run_20250711-122410_1348562/run_20250711-122410_1348562.csv',
#'./out/HighwayEnvMA/DQNAgent/run_20250711-122713_1348562/run_20250711-122713_1348562.csv',



for i in range(len(path_list)):
    print('i: ', i)
    path = path_list[i]
    #adv = best_adv[0]
    adv = None
    ego = best_ego[0]
    print('path: ', path)
    print('adv: ', best_adv)
        
    col_names = list(range(120))
    col_names.extend(['success','episode','seed'])
    df = pd.read_csv(path, names=col_names)

    failures = read_failures(df)
    #print('failures')
    #print(failures)
  
    
    new_failures,valid_failures = focus_train_agent_1(failures,budget, ego, adv, e, config_rt, config_ma_2, model_ego, model_adv, 1, callback_function_multi, maxlen_queue=100, option='zero')
    
    #print('valid_failures = ', valid_failures)
    save_path = f'{path}_focus_training.csv'
    df_updated = update_failures_file_after_focus_train(new_failures, df, save_path)
    print(f'Focus training info saved in: {save_path}')

    end_time = time.time()

    ##Calculate success rate after dropping invalid failures
    total_episodes = df.shape[0]
    total_success = total_episodes - valid_failures
    updated_success_rate = total_success/total_episodes


    execution_time = end_time - start_time  # Calculate time taken
    execution_time_min = execution_time/60
    print(f"Updated success rate: {updated_success_rate}")
    print(f"Execution time: {execution_time:.4f} seconds")
    print(f"Execution time: {execution_time_min:.4f} minutes")
    print(f"Valid failures: {valid_failures}")
    
    info = [path, save_path, updated_success_rate, execution_time_min, valid_failures]
    with open(file_name,'a') as f_object:
        writer_object = csv.writer(f_object)
        writer_object.writerow(info)

    f_object.close()
    