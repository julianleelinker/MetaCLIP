import json
import random
import numpy as np
from tqdm import tqdm
import torch

def balance_sampling(matched_entry_ids, entry_prob):
    # this can be placed in a pipeline or on-the-fly in a data loader.
    # see a numpy impl. at metaclip.indexing.balance_sampling.balance_sampling
    random_arr = np.random.rand(len(matched_entry_ids))
    matched_entry_prob = entry_prob[matched_entry_ids]
    # for entry_id in matched_entry_ids:
    #     if random.random() < entry_prob[entry_id]:
    #         return True
    return (random_arr < matched_entry_prob).any()

with open("metadata.json") as f: # 500k common word
    metadata = json.load(f)

# entry counts for our 1.6B(pool) -> 400M(curated); please check balance_sampling:main and substr match and count on your own data.
# with open("/mnt/data-home/raytan/MetaCLIP/entry_count_test.json") as f:
with open("/mnt/data-home/raytan/MetaCLIP/01_generate_entry_count_json_gpu_makeup_20250113163535/01_entry_count.json") as f:
    entry_count_json = json.load(f)

import ipdb;ipdb.set_trace()
entry_count = np.array([entry_count_json[entry] for entry in metadata], dtype=np.uint64)  # uint64 to be safe for scaling.
    
t = 7
entry_count[entry_count < t] = t
entry_prob = t / entry_count
entry_prob = torch.from_numpy(entry_prob).cuda()

remove_img_entry_ids_file = '/mnt/data-home/raytan/MetaCLIP/03_curated_Sports_Development_20241223_t11.json'

with open(remove_img_entry_ids_file,'r') as f:
	remove_img_entry_ids_list = json.load(f)

remove_img_path_set = {remove_img['image_path'] for remove_img in remove_img_entry_ids_list}

img_entry_ids_file = '/mnt/data-home/mobility-multimodal/data-curation/Sport_Development/20241223/Sport_Development_20241223_img_entry_ids.json'
with open(img_entry_ids_file,'r') as f:
	img_entry_ids_list = json.load(f)
D_star = []

for img_entry_ids in tqdm(img_entry_ids_list):
    if img_entry_ids['image_path'] in remove_img_path_set:
        continue
    entry_id = img_entry_ids['entry_id']
    img_entry_prob = entry_prob[entry_id]
    rand_num = torch.rand(len(img_entry_prob),device='cuda')
    curated = (rand_num<img_entry_prob).any()
    if curated:
        D_star.append(img_entry_ids)
        # print(f"[curation_prob={curation_prob:.3f}, curated={curated}] {text}")

print(f'curated number: {len(D_star)}')
with open(f"./03_curated_t{10}_makeup.json", "w") as fw:
        json.dump(D_star, fw, ensure_ascii=False)
