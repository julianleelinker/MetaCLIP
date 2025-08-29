import json
import numpy as np
from tqdm import tqdm
from metaclip.substr_matching import substr_matching
from metaclip.balancing import balance_sampling

with open("metadata.json") as f: # 500k common word
    metadata = json.load(f)

# entry counts for our 1.6B(pool) -> 400M(curated); please check balance_sampling:main and substr match and count on your own data.
# with open("/mnt/data-home/raytan/MetaCLIP/entry_count_test.json") as f:
with open("/mnt/data-home/raytan/MetaCLIP/entry_count.json") as f:
    entry_count_json = json.load(f)

entry_count = np.array([entry_count_json[entry] if entry in entry_count_json else 0 for entry in metadata], dtype=np.uint64)  # uint64 to be safe for scaling.

t = 2000
entry_count[entry_count < t] = t
entry_prob = t / entry_count

# img_text_pair_file = '/home/chungan/transformers/mydata.json'
img_text_pair_file = '/home/chungan/mydata-13b-full.json'

with open(img_text_pair_file,'r') as f:
	img_text_pair_list = json.load(f)

img_text_prob_list = []

for img_text_pair in tqdm(img_text_pair_list):
    text = img_text_pair['text']
    matched_entry_ids = substr_matching(text, metadata)  # this is for demo purpose that redo substr_matching; see metaclip/README.md.
    curation_prob = min(entry_prob[matched_entry_ids].sum(), 1.0)
    img_text_pair['curation_prob'] = curation_prob
    img_text_prob_list.append(img_text_pair)

with open(f"./02_curation_prob.json", "w") as fw:
        json.dump(img_text_prob_list, fw)
