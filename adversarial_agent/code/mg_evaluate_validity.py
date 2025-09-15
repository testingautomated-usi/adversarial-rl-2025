import pandas as pd
from config_merge import rt_env , multi_env, model, e_single, best_ego_merge, best_adv, budget
from utils.focus_training_auxiliary import read_failures, focus_train_agent_1, update_failures_file_after_focus_train
from utils.my_utils import callback_function_multi
import utils.register
import time, datetime, os
import csv

model_ego = model

model_adv = '../models/random.json'
start_time = time.time()

file_name = 'mg_evaluate_validity_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'
folder_name = './output/merge'
file_name = os.path.join(folder_name, file_name)

# adversarial
'''
path_list = [
#"./out/MergeEnv/DQNAgent/run_20250722-055438_611789/run_20250722-055438_611789.csv",
"./out/MergeEnv/DQNAgent/run_20250722-060005_611789/run_20250722-060005_611789.csv",
"./out/MergeEnv/DQNAgent/run_20250722-060535_611789/run_20250722-060535_611789.csv",
"./out/MergeEnv/DQNAgent/run_20250722-061102_611789/run_20250722-061102_611789.csv",
"./out/MergeEnv/DQNAgent/run_20250722-061626_611789/run_20250722-061626_611789.csv",
"./out/MergeEnv/DQNAgent/run_20250722-062155_611789/run_20250722-062155_611789.csv",
"./out/MergeEnv/DQNAgent/run_20250722-062721_611789/run_20250722-062721_611789.csv",
"./out/MergeEnv/DQNAgent/run_20250722-063244_611789/run_20250722-063244_611789.csv",
"./out/MergeEnv/DQNAgent/run_20250722-063813_611789/run_20250722-063813_611789.csv",
"./out/MergeEnv/DQNAgent/run_20250722-064339_611789/run_20250722-064339_611789.csv",
]
'''
#random
path_list = [
#"./out/MergeEnv/RandomUniformAgent/run_20250722-100442_613348/run_20250722-100442_613348.csv",
"./out/MergeEnv/RandomUniformAgent/run_20250722-053608_613348/run_20250722-053608_613348.csv",
"./out/MergeEnv/RandomUniformAgent/run_20250722-070355_613348/run_20250722-070355_613348.csv",
"./out/MergeEnv/RandomUniformAgent/run_20250722-033045_613348/run_20250722-033045_613348.csv",
"./out/MergeEnv/RandomUniformAgent/run_20250722-072235_613348/run_20250722-072235_613348.csv",
"./out/MergeEnv/RandomUniformAgent/run_20250722-051106_613348/run_20250722-051106_613348.csv",
"./out/MergeEnv/RandomUniformAgent/run_20250722-060734_613348/run_20250722-060734_613348.csv",
"./out/MergeEnv/RandomUniformAgent/run_20250722-104654_613348/run_20250722-104654_613348.csv",
"./out/MergeEnv/RandomUniformAgent/run_20250722-101646_613348/run_20250722-101646_613348.csv",
"./out/MergeEnv/RandomUniformAgent/run_20250722-054224_613348/run_20250722-054224_613348.csv",

]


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
    #adv = best_adv
    adv = None
    ego = best_ego_merge
    print('path: ', path)
    print('ego: ', ego)
    print('adv: ', adv)
    print('model: ', model_adv)
    
    col_names = list(range(120))
    col_names.extend(['success','episode','seed'])
    df = pd.read_csv(path, names=col_names)

    failures = read_failures(df)
    #print('failures')
    #print(failures)
  
    
    new_failures,valid_failures = focus_train_agent_1(failures,budget, ego, adv, e_single, rt_env, multi_env, model_ego, model_adv, 1, callback_function_multi, maxlen_queue=100, option='zero')
    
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
    