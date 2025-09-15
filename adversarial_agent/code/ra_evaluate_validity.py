import pandas as pd
from config_roundabout_new import rt_env , multi_env, model, e_single, best_ego, new_new_best_adv, budget
from utils.focus_training_auxiliary import read_failures, focus_train_agent_1, update_failures_file_after_focus_train
from utils.my_utils import callback_function_multi
import utils.register
import time, datetime, os
import csv

model_ego = model
#model_adv = model
model_adv = '../models/random.json'
start_time = time.time()

file_name = 'ra_evaluate_validity_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'
folder_name = './output/roundabout'
file_name = os.path.join(folder_name, file_name)

# adversarial

#path_list = [
#'./out/RoundaboutEnv/DQNAgent/run_20250810-121711_1636443/run_20250810-121711_1636443_mini.csv',

#]

'''
path_list = [
#'./out/RoundaboutEnv/DQN_202507/run_20250731-144625_335886/run_20250731-144625_335886.csv',
'./out/RoundaboutEnv/DQN_202507/run_20250731-145849_335886/run_20250731-145849_335886.csv',
'./out/RoundaboutEnv/DQN_202507/run_20250731-151119_335886/run_20250731-151119_335886.csv',
'./out/RoundaboutEnv/DQN_202507/run_20250731-152338_335886/run_20250731-152338_335886.csv',
'./out/RoundaboutEnv/DQN_202507/run_20250731-153622_335886/run_20250731-153622_335886.csv',
'./out/RoundaboutEnv/DQN_202507/run_20250731-154850_335886/run_20250731-154850_335886.csv',
'./out/RoundaboutEnv/DQN_202507/run_20250731-160114_335886/run_20250731-160114_335886.csv',
'./out/RoundaboutEnv/DQN_202507/run_20250731-161400_335886/run_20250731-161400_335886.csv',
'./out/RoundaboutEnv/DQN_202507/run_20250731-162638_335886/run_20250731-162638_335886.csv',
'./out/RoundaboutEnv/DQN_202507/run_20250731-163920_335886/run_20250731-163920_335886.csv',
]


path_list = [
#'./out/RoundaboutEnv/DQNAgent/run_20250827-034116_3698533/run_20250827-034116_3698533.csv',
'./out/RoundaboutEnv/DQNAgent/run_20250827-034549_3698533/run_20250827-034549_3698533.csv',
'./out/RoundaboutEnv/DQNAgent/run_20250827-035024_3698533/run_20250827-035024_3698533.csv',
'./out/RoundaboutEnv/DQNAgent/run_20250827-035446_3698533/run_20250827-035446_3698533.csv',
'./out/RoundaboutEnv/DQNAgent/run_20250827-035921_3698533/run_20250827-035921_3698533.csv',
'./out/RoundaboutEnv/DQNAgent/run_20250827-033805_3697968/run_20250827-033805_3697968.csv',
'./out/RoundaboutEnv/DQNAgent/run_20250827-034231_3697968/run_20250827-034231_3697968.csv',
'./out/RoundaboutEnv/DQNAgent/run_20250827-034647_3697968/run_20250827-034647_3697968.csv',
'./out/RoundaboutEnv/DQNAgent/run_20250827-035118_3697968/run_20250827-035118_3697968.csv',
'./out/RoundaboutEnv/DQNAgent/run_20250827-035541_3697968/run_20250827-035541_3697968.csv',
]

'''

#random
path_list = [
'./out/RoundaboutEnv/RandomUniformAgent/run_20250829-055121_3940482/run_20250829-055121_3940482.csv',
'./out/RoundaboutEnv/RandomUniformAgent/run_20250829-075434_3940482/run_20250829-075434_3940482.csv',
'./out/RoundaboutEnv/RandomUniformAgent/run_20250829-093326_3940482/run_20250829-093326_3940482.csv',
'./out/RoundaboutEnv/RandomUniformAgent/run_20250828-201846_3940482/run_20250828-201846_3940482.csv',
'./out/RoundaboutEnv/RandomUniformAgent/run_20250829-090038_3940482/run_20250829-090038_3940482.csv',
'./out/RoundaboutEnv/RandomUniformAgent/run_20250829-071318_3940482/run_20250829-071318_3940482.csv',
'./out/RoundaboutEnv/RandomUniformAgent/run_20250829-090852_3940482/run_20250829-090852_3940482.csv',
'./out/RoundaboutEnv/RandomUniformAgent/run_20250829-044537_3940482/run_20250829-044537_3940482.csv',
'./out/RoundaboutEnv/RandomUniformAgent/run_20250829-021733_3940482/run_20250829-021733_3940482.csv',
'./out/RoundaboutEnv/RandomUniformAgent/run_20250828-201044_3940482/run_20250828-201044_3940482.csv',


]


for i in range(len(path_list)):
    print('i: ', i)
    path = path_list[i]
    #adv = best_adv
    #adv = new_new_best_adv
    adv = None
    ego = best_ego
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
    