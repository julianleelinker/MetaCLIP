import json
import matplotlib.pyplot as plt

entry_count_path = "./image_text-back/image_text-back_entry_count.json"

with open(entry_count_path,'r') as f:
	entry_count = json.load(f)

sorted_entry_count_img = './01_sorted_entry_count.jpg'

sorted_items = sorted(entry_count.items(), key=lambda x: x[1])
sorted_items = [x for x in sorted_items if x[1] != 0]

threshold = 100

# 分離 x 和 y 值
x = list(range(len(sorted_items)))  # 索引作為 x 值
y = [value for _, value in sorted_items]
labels = [key for key, _ in sorted_items]
import ipdb; ipdb.set_trace()


# 創建圖表
plt.figure(figsize=(10, 6))
plt.plot(x, y, '-', color='blue', alpha=0.6)
# plt.scatter(x, y, alpha=0.6)

plt.axhline(y=threshold, color='red', linestyle='--', alpha=0.5, 
                   label=f'參考線 (y={threshold})')
# plt.ylim(top=1000)

plt.grid(True, linestyle='--', alpha=0.7)

plt.savefig(sorted_entry_count_img, dpi=300, bbox_inches='tight')
plt.close()
