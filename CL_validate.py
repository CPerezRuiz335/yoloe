import os
import yaml
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLOE
from sklearn.metrics import confusion_matrix
import seaborn as sns

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["QT_LOGGING_RULES"] = "*.debug=false;qt.qpa.*=false"


ROOT = "/LENA/runs/CL/"
CL_DIR = "B128_E10_AdamW_lr0.001_wlr0.0_wDec0.025_mom0.9_distill0._CL_40x40"
noCL_DIR = "B128_E10_AdamW_lr0.001_wlr0.0_wDec0.025_mom0.9_distill1.5_noCL_40x40"
DATA_YAML = "coco.yaml"


# -----------------------------
# 1. Load task directories
# -----------------------------
def get_task_dirs(base_dir):
    tasks = sorted([d for d in os.listdir(base_dir) if d.startswith("task")])
    return tasks


cl_tasks = get_task_dirs(os.path.join(ROOT, CL_DIR))
nocl_tasks = get_task_dirs(os.path.join(ROOT, noCL_DIR))

assert len(cl_tasks) == len(nocl_tasks), "CL and noCL have different number of tasks!"

NUM_TASKS = len(cl_tasks)
print(f"Detected {NUM_TASKS} tasks.")


# -----------------------------
# 2. Load class lists from args.yaml
# -----------------------------
def load_task_classes(base_dir, tasks):
    all_classes = []
    for task in tasks:
        args_path = os.path.join(base_dir, task, "train", "args.yaml")
        with open(args_path, "r") as f:
            args = yaml.safe_load(f)
        classes = args.get("classes", None)
        if classes is None:
            raise ValueError(f"No 'classes' field in {args_path}")
        all_classes.append(classes)
    return all_classes


cl_task_classes = load_task_classes(os.path.join(ROOT, CL_DIR), cl_tasks)
nocl_task_classes = load_task_classes(os.path.join(ROOT, noCL_DIR), nocl_tasks)

print("CL task classes:", cl_task_classes)
print("noCL task classes:", nocl_task_classes)


# -----------------------------
# 3. Build lower triangular evaluation matrices
# -----------------------------
def evaluate_models(base_dir, tasks, task_classes, label="CL"):
    """
    Returns a lower triangular matrix:
    rows = model trained up to task i
    cols = task j evaluated on
    values = mAP50-95
    """
    num_tasks = len(tasks)
    perf_matrix = np.full((num_tasks, num_tasks), np.nan)

    for i, task in enumerate(tasks):
        model_path = os.path.join(base_dir, task, "train", "weights", "last.pt")
        print(f"\n[{label}] Loading model from: {model_path}")
        model = YOLOE(model_path)

        for j in range(i + 1):  # lower triangular
            eval_classes = task_classes[j]
            print(f"  Evaluating on task{j} classes: {eval_classes}")

            _, stats = model.val(
                data=DATA_YAML,
                classes=eval_classes,
                plots=False,
                verbose=False,
                workers=0,
                save_json=True,
                #device=0,
            )

            print(stats)
            if "tp_metrics/mAP50(B)" in stats:
                perf_matrix[i, j] = stats['tp_metrics/mAP50(B)']  # mAP50-95
            elif "metrics/mAP50(B)" in stats:
                perf_matrix[i, j] = stats['metrics/mAP50(B)']  # mAP50-95

    return perf_matrix


cl_perf = evaluate_models(os.path.join(ROOT, CL_DIR), cl_tasks, cl_task_classes, label="CL")
#nocl_perf = evaluate_models(os.path.join(ROOT, noCL_DIR), nocl_tasks, cl_task_classes, label="noCL")

print("\nCL performance matrix:\n", cl_perf)
print("\nnoCL performance matrix:\n", nocl_perf)


# -----------------------------
# 4. Plot confusion-like matrices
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


cl_save_path = os.path.join(ROOT, CL_DIR, "cl_performance_matrix_50.png")
nocl_save_path = os.path.join(ROOT, noCL_DIR, "nocl_performance_matrix_50.png")

plot_perf_matrix(cl_perf,
                 "Continual Learning Performance Matrix (mAP50)",
                 cl_save_path)

plot_perf_matrix(nocl_perf,
                 "No-CL Performance Matrix (mAP50)",
                 nocl_save_path)

# -----------------------------
# 5. (Optional) Convert to forgetting metrics
# -----------------------------
def compute_forgetting(perf_matrix):
    """
    Forgetting for task j = max performance on task j - final performance on task j
    """
    num_tasks = perf_matrix.shape[0]
    forgetting = np.zeros(num_tasks)

    for j in range(num_tasks):
        best = np.nanmax(perf_matrix[j:, j])
        final = perf_matrix[-1, j]
        forgetting[j] = best - final

    return forgetting


cl_forgetting = compute_forgetting(cl_perf)
nocl_forgetting = compute_forgetting(nocl_perf)

print("\nCL forgetting per task:", cl_forgetting)
print("noCL forgetting per task:", nocl_forgetting)
