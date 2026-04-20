from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe.train_pe import YOLOEPECLSegTrainer, \
                                                   YOLOEPESegTrainer, \
                                                   YOLOEPECLSegTrainerSAVPE

from ultralytics.models.yolo.yoloe.train_vp import YOLOEVPTrainer 

import os
from ultralytics.nn.tasks import guess_model_scale
from ultralytics.utils import yaml_load, LOGGER
import torch
from ultralytics.data.utils import check_det_dataset
import random 

TASKS = 2
NEW_LABELS_PER_TASK = 40
NAME = "B128_E10_AdamW_lr0.001_wlr0.0_wDec0.025_mom0.9_distill0.1_CL_40x40_Buff15000_lossBackwards"
NAME = "VP" 


def main():

    random.seed(1234)
    os.environ["PYTHONHASHSEED"] = "0"

    model = YOLOE(f"/LENA/pretrained_weights/yoloe-11l-seg.pt")

    # Ensure pe is set for classes
    DATA = "ultralytics/cfg/datasets/coco.yaml"
    labels = list(yaml_load(DATA)['names'].values())
    tpe = model.get_text_pe(labels)
    pe_path = "coco-pe.pt"
    torch.save({"names": labels, "pe": tpe}, pe_path)

    # Freeze
    head_index = len(model.model.model) - 1
    freeze = [str(f) for f in range(0, head_index)]
    for name, child in model.model.model[-1].named_children():
        if 'cv3' not in name and 'savpe' not in name:
            freeze.append(f"{head_index}.{name}")

    freeze.extend([f"{head_index}.cv3.0.0", 
                   f"{head_index}.cv3.0.1", 
                   f"{head_index}.cv3.1.0", 
                   f"{head_index}.cv3.1.1", 
                   f"{head_index}.cv3.2.0", 
                   f"{head_index}.cv3.2.1"])

    # INVERTED NAMES DICT
    cfg = check_det_dataset('coco.yaml')
    name2idx = {v.lower().replace(" ", "_") : k for k,v in cfg['names'].items()}
    labels = [v.lower().replace(" ", "_") for v in cfg['names'].values()]

    
    # Trainig configuration
    kwargs = {
        'data': DATA,
        'batch': 128,
        # 'epochs': 6,
        'optimizer': "AdamW",
        'lr0': 1e-3,
        'warmup_bias_lr': 0.00,
        'weight_decay': 0.025,
        'momentum': 0.9,
        'warmup_momentum': 0.8,
        'workers': 4,
        # 'trainer': YOLOEPECLSegTrainer, 
        'device': "0",
        'deterministic': True,
        'train_pe_path': pe_path,
        # disable data augmentation
        'hsv_h': 0.0,
        'hsv_s': 0.0,
        'hsv_v': 0.0,
        'translate': 0.0,
        'scale': 0.0,
        'fliplr': 0.0,
        'mosaic': 0.0,
        'erasing': 0.0,
        'auto_augment': None
    }
    prev_labels = [] #random.sample(labels, k=NEW_LABELS_PER_TASK)
    # labels_ = set(labels).difference(prev_labels)
    # labels_ = list(labels_)
    current_labels = random.sample(labels, k=NEW_LABELS_PER_TASK)
    epochs = [6, 12, 12]

    for i in range(0, TASKS):
        # get feature maps, logits, etc
        if i > 0:
            try:
                model.train(
                    save_feature_maps=True, # !!!
                    distillation=False,
                    freeze=len(model.model.model),
                    classes=[name2idx[name] for name in current_labels],
                    prev_classes=[name2idx[name] for name in prev_labels],
                    trainer=YOLOEPECLSegTrainerSAVPE,
                    epochs=epochs[i],
                    **kwargs
                )
            except StopIteration:
                pass
        
        # train
        model.train(
            save_feature_maps=False,
            distillation=i > 0,
            distill=0.1, # distillation weight
            save=True,
            freeze=freeze,
            classes=[name2idx[name] for name in current_labels],
            prev_classes=[name2idx[name] for name in prev_labels],
            project=f"/LENA/runs/CL/{NAME}/task{i}",
            trainer=YOLOEPECLSegTrainerSAVPE if i > 0 else YOLOEVPTrainer,
            epochs=epochs[i],
            **kwargs,
        )

        del model
        torch.cuda.empty_cache()
        
        model = YOLOE(f"/LENA/runs/CL/{NAME}/task{i}/train/weights/last.pt")
        
        labels_ = set(labels).difference(current_labels)
        labels_ = list(labels_)
        prev_labels += current_labels.copy() 
        current_labels = random.sample(labels_, k=NEW_LABELS_PER_TASK)




if __name__ == "__main__":
    main()