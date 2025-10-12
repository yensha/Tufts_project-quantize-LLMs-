import os
import json
import re

def extract_acc_and_config(folder_path):
    result = []
    for filename in os.listdir(folder_path):
        if filename.endswith('.json'):
            # 擷取 quantization config（例如：afloat_i2_f3）
            match = re.search(r'(\w+_i\d+_f\d+)', filename)
            if match:
                quant_config = match.group(1)
            else:
                continue  # 如果找不到格式，跳過

            # 擷取 eval 類別（例如：mmlu, arc25）
            eval_match = re.search(r'_(mmlu|arc\d+)', filename)
            if eval_match:
                eval_type = eval_match.group(1)
            else:
                eval_type = "unknown"

            file_path = os.path.join(folder_path, filename)
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)

                    # 從 results -> task -> acc,none 取值
                    acc = None
                    if "results" in data:
                        for task in data["results"].values():
                            if "acc,none" in task:
                                acc = task["acc,none"]
                                break

                    if acc is not None:
                        result.append((quant_config, eval_type, acc))
                    else:
                        print(f" {filename} 裡沒有 acc,none")
            except Exception as e:
                print(f" 無法處理 {filename}: {e}")
    
    return result

# 替換為你的資料夾路徑
folder_path = "./eval_jsons"
results = extract_acc_and_config(folder_path)

# 依準確率由高到低排序
results.sort(key=lambda x: x[2], reverse=True)

# 顯示結果
for config, eval_type, acc in results:
    print(f"{config} ({eval_type}): {acc:.6f}")

# 將結果存成 txt 檔
txt_path = os.path.join(folder_path, "acc_summary.txt")
with open(txt_path, "w") as f:
    for config, eval_type, acc in results:
        f.write(f"{config} ({eval_type}): {acc:.6f}\n")

print(f"\n 已將結果存到 {txt_path}")
