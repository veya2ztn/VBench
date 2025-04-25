import io
import os
import json
import zipfile
import argparse

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from constant import *
import numpy as np

def parser_json(json_file):
    with open(json_file) as ff:
        cur_json = json.load(ff)
    upload_data = {}
    if isinstance(cur_json, dict):
        for key in cur_json:
            # print(cur_file)
            results = cur_json[key]
            mean_value, score_list = results[0], results[-1]
            score_list = [i['video_results'] for i in score_list]
            real_mean = np.mean(score_list)
            std = np.std(score_list)
            #print(f"key: {key}, mean_value:{mean_value}, mean: {real_mean}, std: {std}")
            upload_data[I2VKEY[key]] = (mean_value, real_mean, std*mean_value/real_mean)
    return upload_data
from pathlib import Path
def scan_folder(folder_path):

    upload_data = {}
    all_files = Path(folder_path).glob('**/*eval_results.json')
    
    for file in all_files:

        upload_data = upload_data|parser_json(file)
    # load your score
    # for file in os.listdir(folder_path):
    #     if file.startswith('.') or file.startswith('__'):
    #         print(f"Skip the file: {file}")
    #         continue
        
    #     cur_file = os.path.join(folder_path, file)
    #     if os.path.isdir(cur_file):
    #         for subfile in os.listdir(cur_file):
    #             upload_data = upload_data|parser_json(os.path.join(cur_file, subfile))
                
    #     elif cur_file.endswith('eval_results.json'):
    #         upload_data = upload_data|parser_json(cur_file)
                        
        
    for key in TASK_INFO_I2V:
        if key not in upload_data:
            upload_data[key] = (0, None)
    return upload_data

        

def submission(model_name, zip_file):
    os.makedirs(model_name, exist_ok=True)
    with zipfile.ZipFile(zip_file, 'r') as zip_ref:
        zip_ref.extractall(model_name)
    return scan_folder(model_name)

def get_nomalized_score(upload_data):
    # get the normalize score
    normalized_score = {}
    for key in TASK_INFO_I2V:
        min_val = NORMALIZE_DIC_I2V[key]['Min']
        max_val = NORMALIZE_DIC_I2V[key]['Max']
        normalized_score[key] = (upload_data[key] - min_val) / (max_val - min_val)
        normalized_score[key] = normalized_score[key] * DIM_WEIGHT_I2V[key]
    return normalized_score

def get_i2v_quality_score(normalized_score):
    quality_score = []
    for key in I2V_QUALITY_LIST:
        quality_score.append(normalized_score[key])
    quality_score = sum(quality_score)/sum([DIM_WEIGHT_I2V[i] for i in I2V_QUALITY_LIST])
    return quality_score

def get_i2v_score(normalized_score):
    i2v_score = []
    for key in I2V_LIST:
        i2v_score.append(normalized_score[key])
    i2v_score  = sum(i2v_score)/sum([DIM_WEIGHT_I2V[i] for i in I2V_LIST ])
    return i2v_score

def get_final_score(quality_score,i2v_score):
    return (quality_score * I2V_QUALITY_WEIGHT + i2v_score * I2V_WEIGHT) / (I2V_QUALITY_WEIGHT + I2V_WEIGHT)

from rich.console import Console
from rich.table import Table
from rich import box
def rich_show():
    parser = argparse.ArgumentParser(description='Load submission file')
    parser.add_argument('--zip_file', type=str, required=False, default='evaluation_results.zip', help='Name of the zip file')
    parser.add_argument('--model_name', type=str, required=False, default='t2v_model', help='Name of the model')
    parser.add_argument('--folder_path', type=str, required=False, help='Name of the folder', default='./')
    args = parser.parse_args()
    
    if not args.folder_path:
        upload_dict = submission(args.model_name, args.zip_file)
    else:
        upload_dict = scan_folder(args.folder_path)
    
    original_upload_dict = {k:v[0] for k,v in upload_dict.items()}
    std_upload_dict = {k:v[-1] for k,v in upload_dict.items()}
    normalized_score = get_nomalized_score(original_upload_dict)
    quality_score = get_i2v_quality_score(normalized_score)
    i2v_score = get_i2v_score(normalized_score)
    final_score = get_final_score(quality_score, i2v_score)
    
    console = Console()
    
    # Create a table for all information
    submission_table = Table(title="Evaluation Results", box=box.ROUNDED)
    submission_table.add_column("Metric", style="cyan")
    submission_table.add_column("Value", style="green")
    # submission_table.add_column("Std", style="yellow")
    upload_dict = sorted(upload_dict.items(), key=lambda x: x[0],reverse=True)
    # Add original metrics
    for k, v in upload_dict:
        submission_table.add_row(k, f"{v[0]:.4f}±{v[-1]:.4f}" if v[1] is not None else f"{v[0]:.4f}")
    
    # Add separator
    submission_table.add_row("─" * 20, "─" * 10)
    
    # Add final scores
    submission_table.add_row("Quality Score", f"{quality_score:.4f}")
    submission_table.add_row("I2V Score", f"{i2v_score:.4f}")
    submission_table.add_row("Total Score", f"{final_score:.4f}")
    
    console.print(submission_table)

def console_show(upload_dict):
    parser = argparse.ArgumentParser(description='Load submission file')
    parser.add_argument('--zip_file', type=str, required=False, default='evaluation_results.zip', help='Name of the zip file')
    parser.add_argument('--model_name', type=str, required=False, default='t2v_model', help='Name of the model')
    parser.add_argument('--folder_path', type=str, required=False, help='Name of the folder', default='./')
    args = parser.parse_args()
    if not args.folder_path:
        upload_dict = submission(args.model_name, args.zip_file)
    else:
        upload_dict = scan_folder(args.folder_path)
    print(f"your submission info: \n{upload_dict} \n")
    mean_upload_dict = {k:v[0] for k,v in upload_dict.items()}
    std_upload_dict = {k:v[-1] for k,v in upload_dict.items()}
   
    normalized_score = get_nomalized_score(mean_upload_dict)
    quality_score    = get_i2v_quality_score(normalized_score)
    i2v_score        = get_i2v_score(normalized_score)
    final_score      = get_final_score(quality_score, i2v_score)
    print('+------------------|------------------+')
    print(f'|     Quality Score|{quality_score}|')
    print(f'|         I2V Score|{i2v_score}|')
    print(f'|       Total Score|{final_score}|')
    print('+------------------|------------------+')

if __name__=="__main__":
    rich_show()