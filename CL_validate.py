import os
import yaml
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLOE
import seaborn as sns

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["QT_LOGGING_RULES"] = "*.debug=false;qt.qpa.*=false"

ROOT = "/LENA/runs/CL/"
DATA_YAML = "coco.yaml"

# -----------------------------
# 0. METHODS (ADD AS MANY AS YOU WANT)
# -----------------------------
METHODS = {
    # "5000": "B128_E10_AdamW_lr0.001_wlr0.0_wDec0.025_mom0.9_distill1.5_CL_40x40_Buff5000",
    "15000": "B128_E10_AdamW_lr0.001_wlr0.0_wDec0.025_mom0.9_distill0.1_CL_40x40_Buff15000_lossBackwards",
    # "50000": "B128_E10_AdamW_lr0.001_wlr0.0_wDec0.025_mom0.9_distill1.5_CL_40x40_Buff50000",

    # "methodX": "folder_name_here",
}

# -----------------------------
# 1. Load task directories
# -----------------------------
def get_task_dirs(base_dir):
    tasks = sorted([d for d in os.listdir(base_dir) if d.startswith("task")])
    return tasks


# -----------------------------
# 2. Load class lists correctly
# -----------------------------
def load_task_classes(base_dir, tasks):
    all_classes = []
    for i, task in enumerate(tasks):
        args_path = os.path.join(base_dir, task, "train", "args.yaml")
        with open(args_path, "r") as f:
            args = yaml.safe_load(f)

        # Always read 'classes' — that's the current task's classes for every task
        classes = args.get("classes", None)
        if classes is None:
            raise ValueError(f"No 'classes' in {args_path}")
        all_classes.append(classes)

    return all_classes


# -----------------------------
# 3. Evaluation logic (FIXED)
# -----------------------------
def evaluate_models(base_dir, tasks, task_classes, label="method"):
    """
    rows = model trained up to task i
    cols = task j evaluated on
    """
    num_tasks = len(tasks)
    perf_matrix = np.full((num_tasks, num_tasks), np.nan)

    for i, task in enumerate(tasks):
        model_path = os.path.join(base_dir, task, "train", "weights", "last.pt")
        print(f"\n[{label}] Loading model: {model_path}")
        model = YOLOE(model_path)

        for j in range(i + 1):
            eval_classes = task_classes[j]   # direct, no j==0 special case needed

            print(f"  Eval task{j} using classes: {eval_classes}")

            _, stats = model.val(
                data=DATA_YAML,
                classes=eval_classes,
                plots=False,
                verbose=False,
                workers=0,
                save_json=True,
            )

            if "tp_metrics/mAP50(B)" in stats:
                perf_matrix[i, j] = stats["tp_metrics/mAP50(B)"]
            elif "metrics/mAP50(B)" in stats:
                perf_matrix[i, j] = stats["metrics/mAP50(B)"]

    return perf_matrix


# -----------------------------
# 4. Plot
# -----------------------------
def plot_perf_matrix(matrix, title, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(8, 6))
    sns.heatmap(matrix, annot=True, fmt=".3f", cmap="viridis", cbar=True)

    plt.xlabel("Evaluated Task")
    plt.ylabel("Model Trained Up To Task")
    plt.title(title)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# -----------------------------
# 5. Forgetting
# -----------------------------
def compute_forgetting(perf_matrix):
    num_tasks = perf_matrix.shape[0]
    forgetting = np.zeros(num_tasks)

    for j in range(num_tasks):
        best = np.nanmax(perf_matrix[j:, j])
        final = perf_matrix[-1, j]
        forgetting[j] = best - final

    return forgetting


# -----------------------------
# 6. RUN ALL METHODS
# -----------------------------
results = {}

for method_name, method_dir in METHODS.items():
    print(f"\n================ {method_name} ================")

    base_dir = os.path.join(ROOT, method_dir)

    tasks = get_task_dirs(base_dir)
    print(f"{method_name}: {len(tasks)} tasks")

    task_classes = load_task_classes(base_dir, tasks)
    print(f"{method_name} classes: {task_classes}")

    perf = evaluate_models(base_dir, tasks, task_classes, label=method_name)

    results[method_name] = perf

    save_path = os.path.join(base_dir, f"{method_name}_performance_matrix.png")

    plot_perf_matrix(
        perf,
        f"{method_name} Performance Matrix (mAP50)",
        save_path
    )

    forgetting = compute_forgetting(perf)
    print(f"{method_name} forgetting:", forgetting)


# -----------------------------
# 7. OPTIONAL: COMPARE METHODS
# -----------------------------
for name, matrix in results.items():
    print(f"\n{name} matrix:\n", matrix)