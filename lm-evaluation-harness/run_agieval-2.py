import subprocess
import re
from pathlib import Path
import json

tasks = [
    "agieval_aqua_rat",
    "agieval_gaokao_english",
    "agieval_logiqa_en",
    "agieval_lsat_ar",
    "agieval_lsat_lr",
    "agieval_lsat_rc",
    "agieval_math",
    "agieval_sat_en",
    "agieval_sat_en_without_passage",
    "agieval_sat_math"
]

base_cmd = [
    "accelerate", "launch", "-m", "lm_eval",
    "--model", "hf",
    "--model_args", "pretrained=/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/requant_model_nf4-13",
    "--num_fewshot", "3",
    "--device", "cuda:0",
    "--batch_size", "1"
]

output_dir = Path("./results")
output_dir.mkdir(exist_ok=True)

results = {}

for task in tasks:
    print(f"\n▶ Running task: {task}")
    output_path = output_dir / f"{task}_requant_model_nf4-13.json"
    cmd = base_cmd + ["--tasks", task, "--output_path", str(output_path)]

    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        output = result.stdout

        # 存成功任務的 stdout 到 log
        with open(output_dir / f"{task}_stdout.txt", "w") as log_file:
            log_file.write(output)

        # 提取 accuracy
        match = re.search(rf"\|{task}\|.*?\|.*?\|.*?\|.*?\|↑\s*\|([\d\.]+)\|", output)
        if match:
            acc = float(match.group(1))
            results[task] = acc
        else:
            print(f" 無法擷取 accuracy for {task}")
            results[task] = 0.0

    except subprocess.CalledProcessError as e:
        print(f" 任務 {task} 執行失敗（ExitCode={e.returncode}）：")
        # Print first 20 lines of stderr for quick preview
        if e.stderr:
            error_lines = e.stderr.strip().split('\n')
            print("  [stderr 頭部摘錄]:")
            for line in error_lines[:20]:
                print("    " + line)
        else:
            print("  [無 stderr 輸出]")

        # 將完整 stdout, stderr 都存檔方便後續細查
        with open(output_dir / f"{task}_stdout.txt", "w") as out_file:
            out_file.write(e.stdout if e.stdout else "")
        with open(output_dir / f"{task}_stderr.txt", "w") as err_file:
            err_file.write(e.stderr if e.stderr else "")
        results[task] = 0.0

print("\n Accuracy by Task:")
for k, v in results.items():
    print(f"{k:40s} → {v:.4f}")

avg_acc = sum(results.values()) / len(results)
print(f"\n Average Accuracy (acc or acc_char): {avg_acc:.4f}")

summary_path = output_dir / "summary_accuracy_requant_model_nf4-13.json"
with open(summary_path, "w") as f:
    json.dump({"results": results, "average_accuracy": avg_acc}, f, indent=2)
print(f"\n Saved all outputs and summary to: {output_dir.resolve()}")