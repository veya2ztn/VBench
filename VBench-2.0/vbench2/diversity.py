import torch
from torchvision.models import vgg19
from torch import nn
from torchvision import transforms
from collections import OrderedDict
import cv2
from vbench2.utils import get_frames
import numpy as np
import os
import json
from vbench2.utils import load_dimension_info
from tqdm import tqdm
import tempfile
import shutil
from pathlib import Path


class VGG(nn.Module):
    def __init__(self):
        super(VGG, self).__init__()
        self.features = vgg19(pretrained=True).features.eval()

    def forward(self, x):
        features = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in {0, 5, 10, 19, 28, 30}:
                features.append(x)
        return features

@torch.no_grad()
def gram_matrix(tensor):
    batch_size, channels, height, width = tensor.shape
    features = tensor.view(batch_size, channels, -1)
    #gram = torch.bmm(features, features.transpose(1,2))  
    gram_list = []
    for metrix in tqdm(features, desc=f"Processing {len(features)} features", position=3, leave=False):
        gram = torch.einsum('id,jd->ij', metrix, metrix)
        gram_list.append(gram)
    gram = torch.stack(gram_list, dim=0)
    #gram = torch.einsum('bid,bjd->bij', features, features)
    gram = gram / (channels * height * width)
    return gram

@torch.no_grad()
def content_loss(content, target_content):
    return torch.mean(torch.abs(content - target_content)).item()

def style_loss(style, target_style):
    gram_style = gram_matrix(style)
    gram_target_style = gram_matrix(target_style)
    return torch.mean(torch.abs(gram_style - gram_target_style)).item()

def evaluate(style_features, content_features):
    content_diversity = 0
    style_diversity = 0
    len_seed = len(content_features)
    for i in range(len_seed):
        for j in range(i+1, len_seed):
            content_diversity += content_loss(content_features[i], content_features[j])
            for k in range(5):
                style_diversity += style_loss(style_features[i][k], style_features[j][k])
    content_diversity/=(0.5*len_seed*(len_seed-1))
    style_diversity/=(2.5*len_seed*(len_seed-1))
    diversity=(content_diversity+1000*style_diversity)/2
    return content_diversity, 1000*style_diversity, diversity / 17.712 # Empirical maximum


from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
def load_all_video_frames(prompt_dict_ls):
    all_videos = []
    for prompt_idx, prompt_dict in enumerate(tqdm(prompt_dict_ls, desc=f"Processing {len(prompt_dict_ls)} prompts", position=0)):
        video_paths = prompt_dict['video_list']
        all_videos.extend(video_paths)
    video_path_to_frames = {}
    with ThreadPoolExecutor(max_workers=10) as executor:    
        futures = [executor.submit(get_frames, video_path) for video_path in all_videos]
        for future, video_path in tqdm(zip(as_completed(futures), all_videos), total=len(futures), desc=f"Processing {len(all_videos)} videos", position=1, leave=False):
            frames = future.result()
            frames = torch.cat(frames, dim=0)
            video_path_to_frames[video_path] = frames
    return video_path_to_frames

import itertools
def Diversity(prompt_dict_ls, model, device):
    final_score = 0
    processed_json = []
    
    for prompt_idx, prompt_dict in enumerate(tqdm(prompt_dict_ls, desc=f"Processing {len(prompt_dict_ls)} prompts", position=0)):
        video_paths = prompt_dict['video_list']
        if len(video_paths) < 2:continue
        content_diversity = 0
        style_diversity = 0
        video_path_to_frames = load_all_video_frames([prompt_dict])
        ### we need compare any 2 video from the whole video_paths
        all_combinations = list(itertools.combinations(video_paths, 2))
        for video_path1,video_path2 in tqdm(all_combinations, desc=f"Processing {len(all_combinations)} pairs", position=2, leave=False):

            frames1 = video_path_to_frames[video_path1]
            frames2 = video_path_to_frames[video_path2]
            frames1 = frames1.to(device)
            frames2 = frames2.to(device)
            with torch.no_grad():
                features1 = model(frames1)
                features2 = model(frames2)
         
            style1=features1[:5] 
            style2=features2[:5]
            content1=features1[5]
            content2=features2[5]
            content_diversity += content_loss(content1, content2)
            for k in range(5):
                style_diversity += style_loss(style1[k], style2[k])
        content_diversity /= (0.5 * len(video_paths) * (len(video_paths)-1))
        style_diversity /= (2.5 * len(video_paths) * (len(video_paths)-1))
        diversity = (content_diversity + 1000*style_diversity) / 2
        diversity = diversity / 17.712  # Empirical maximum
        new_item = {
            'video_path': video_paths[0],
            'video_results': float(diversity)
        }
        print(prompt_dict)
        print(new_item)
        processed_json.append(new_item)
        final_score+=diversity
    return final_score/len(prompt_dict_ls), processed_json     






def Diversity_OLD(prompt_dict_ls, model, device):
    final_score=0
    processed_json=[]
    for prompt_dict in tqdm(prompt_dict_ls):
        video_paths = prompt_dict['video_list']
        style_features=[]
        content_features=[]
        for video_path in video_paths:
            frames=get_frames(video_path)
            frames=torch.cat(frames, dim=0)
            frames=frames.to(device)
            with torch.no_grad():
                features = model(frames)
            style=features[:5] 
            content=features[5]
            style_features.append(style)
            content_features.append(content)
            del style, content, frames
            torch.cuda.empty_cache()

        content_diversity, style_diversity, diversity=evaluate(style_features, content_features)
        diversity = torch.clamp(diversity, min=0, max=1)
        new_item={
                'video_path':video_paths[0],
                'video_results':diversity.tolist()
            }
        processed_json.append(new_item)
        final_score+=diversity
    return final_score/len(prompt_dict_ls), processed_json     
            
def Diversity_Cache(prompt_dict_ls, model, device):
    final_score = 0
    processed_json = []
    # 创建临时目录
    for prompt_idx, prompt_dict in enumerate(tqdm(prompt_dict_ls, desc=f"Processing {len(prompt_dict_ls)} prompts", position=0)):
        video_paths = prompt_dict['video_list']
        prompt = prompt_dict['prompt']
        prompt_md5 = hashlib.md5(prompt.encode()).hexdigest()
        temp_dir = Path(f"/home/niubility2/tianning/sampled_videos/vbench2/temp/{prompt_md5}")
        os.makedirs(temp_dir, exist_ok=True)
        # 为每个视频创建临时存储
        for vid_idx, video_path in enumerate(tqdm(video_paths, desc=f"Processing {len(video_paths)} videos", position=1, leave=False)):
            style_feature_path_exist = all(os.path.exists(temp_dir / f"style_{prompt_md5}_{vid_idx}_{i}.npy") for i in range(5))
            content_feature_path_exist = os.path.exists(temp_dir / f"content_{prompt_md5}_{vid_idx}.npy")
            if style_feature_path_exist and content_feature_path_exist:
                continue
            frames = get_frames(video_path)
            frames = torch.cat(frames, dim=0)
            frames = frames.to(device)
            with torch.no_grad():
                features = model(frames)
            
            # 保存 style features (前5个)
            for i in range(5):
                np.save(temp_dir / f"style_{prompt_md5}_{vid_idx}_{i}.npy", features[i])
            # 保存 content feature (第6个)
            np.save(temp_dir / f"content_{prompt_md5}_{vid_idx}.npy", features[5])
            
            del frames, features
            torch.cuda.empty_cache()
        
        # 计算当前 prompt 的 diversity
        content_diversity = 0
        style_diversity = 0
        n_videos = len(video_paths)
        
        ij_pairs = []
        # 计算 diversity
        for i in range(n_videos):
            for j in range(i+1, n_videos):
                ij_pairs.append((i,j))
        for i,j in tqdm(ij_pairs, desc=f"Processing {len(ij_pairs)} pairs", position=2, leave=False):
            # 加载并计算 content diversity
            content_i = np.load(temp_dir / f"content_{prompt_md5}_{i}.npy")
            content_j = np.load(temp_dir / f"content_{prompt_md5}_{j}.npy")
            content_diversity += content_loss(content_i, content_j)
            
            # 加载并计算 style diversity
            for k in range(5):
                style_i = np.load(temp_dir / f"style_{prompt_md5}_{i}_{k}.npy")
                style_j = np.load(temp_dir / f"style_{prompt_md5}_{j}_{k}.npy")
                style_diversity += style_loss(style_i, style_j)
            
        # # 清理当前 prompt 的临时文件
        # for f in temp_dir.glob(f"*_{prompt_md5}_*.npy"):
        #     f.unlink()
        
        # 计算最终分数
        content_diversity /= (0.5 * n_videos * (n_videos-1))
        style_diversity /= (2.5 * n_videos * (n_videos-1))
        diversity = (content_diversity + 1000*style_diversity) / 2
        diversity = diversity / 17.712  # Empirical maximum
        
        new_item = {
            'video_path': video_paths[0],
            'video_results': float(diversity)
        }
        processed_json.append(new_item)
        final_score += diversity

    
    return final_score/len(prompt_dict_ls), processed_json

import hashlib
def Diversity_Cache(prompt_dict_ls, model, device):
    final_score = 0
    processed_json = []
    # 创建临时目录
    for prompt_idx, prompt_dict in enumerate(tqdm(prompt_dict_ls, desc=f"Processing {len(prompt_dict_ls)} prompts", position=0)):
        video_paths = prompt_dict['video_list']
        prompt = prompt_dict['prompt']
        prompt_md5 = hashlib.md5(prompt.encode()).hexdigest()
        temp_dir = Path(f"/home/niubility2/tianning/sampled_videos/vbench2/temp/{prompt_md5}")
        os.makedirs(temp_dir, exist_ok=True)
        # 为每个视频创建临时存储
        for vid_idx, video_path in enumerate(tqdm(video_paths, desc=f"Processing {len(video_paths)} videos", position=1, leave=False)):
            style_feature_path_exist = all(os.path.exists(temp_dir / f"style_{prompt_md5}_{vid_idx}_{i}.npy") for i in range(5))
            content_feature_path_exist = os.path.exists(temp_dir / f"content_{prompt_md5}_{vid_idx}.npy")
            if style_feature_path_exist and content_feature_path_exist:
                continue
            frames = get_frames(video_path)
            frames = torch.cat(frames, dim=0)
            frames = frames.to(device)
            with torch.no_grad():
                features = model(frames)
            
            # 保存 style features (前5个)
            for i in range(5):
                np.save(temp_dir / f"style_{prompt_md5}_{vid_idx}_{i}.npy", features[i])
            # 保存 content feature (第6个)
            np.save(temp_dir / f"content_{prompt_md5}_{vid_idx}.npy", features[5])
            
            del frames, features
            torch.cuda.empty_cache()
        
        # 计算当前 prompt 的 diversity
        content_diversity = 0
        style_diversity = 0
        n_videos = len(video_paths)
        
        ij_pairs = []
        # 计算 diversity
        for i in range(n_videos):
            for j in range(i+1, n_videos):
                ij_pairs.append((i,j))
        for i,j in tqdm(ij_pairs, desc=f"Processing {len(ij_pairs)} pairs", position=2, leave=False):
            # 加载并计算 content diversity
            content_i = np.load(temp_dir / f"content_{prompt_md5}_{i}.npy")
            content_j = np.load(temp_dir / f"content_{prompt_md5}_{j}.npy")
            content_diversity += content_loss(content_i, content_j)
            
            # 加载并计算 style diversity
            for k in range(5):
                style_i = np.load(temp_dir / f"style_{prompt_md5}_{i}_{k}.npy")
                style_j = np.load(temp_dir / f"style_{prompt_md5}_{j}_{k}.npy")
                style_diversity += style_loss(style_i, style_j)
            
        # # 清理当前 prompt 的临时文件
        # for f in temp_dir.glob(f"*_{prompt_md5}_*.npy"):
        #     f.unlink()
        
        # 计算最终分数
        content_diversity /= (0.5 * n_videos * (n_videos-1))
        style_diversity /= (2.5 * n_videos * (n_videos-1))
        diversity = (content_diversity + 1000*style_diversity) / 2
        diversity = diversity / 17.712  # Empirical maximum
        
        new_item = {
            'video_path': video_paths[0],
            'video_results': float(diversity)
        }
        processed_json.append(new_item)
        final_score += diversity

    
    return final_score/len(prompt_dict_ls), processed_json

def compute_diversity(json_dir, device, submodules_dict, **kwargs):
    _, prompt_dict_ls = load_dimension_info(json_dir, dimension='diversity', lang='en')
    model = VGG().to(device)
    
    all_results, video_results = Diversity(prompt_dict_ls, model, device)
    all_results = sum([d['video_results'] for d in video_results]) / len(video_results)
    return all_results, video_results