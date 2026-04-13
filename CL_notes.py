from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe.train_pe import YOLOEPECLSegTrainer, YOLOEPESegTrainer
import os
from ultralytics.nn.tasks import guess_model_scale
from ultralytics.utils import yaml_load, LOGGER
import torch
from ultralytics.data.utils import check_det_dataset
import random 