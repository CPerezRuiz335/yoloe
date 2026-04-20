# Ultralytics YOLO 🚀, AGPL-3.0 license

from ultralytics.data import YOLOConcatDataset, build_grounding, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.yoloe.train_yoloe import YOLOETrainerFromScratch
from ultralytics.models.yolo.yoloe.train_seg import YOLOESegTrainer
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.torch_utils import de_parallel


class YOLOESegTrainerFromScratch(YOLOETrainerFromScratch, YOLOESegTrainer):
    pass


class YOLOECLSegTrainerFromScratch(YOLOETrainerFromScratch, YOLOESegTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        """
        Build YOLO Dataset.

        Args:
            img_path (List[str] | str): Path to the folder containing images.
            mode (str): `train` mode or `val` mode, users are able to customize different augmentations for each mode.
            batch (int, optional): Size of batches, this is for `rect`. Defaults to None.
        """
        #breakpoint()
        gs = max(int(de_parallel(self.model).stride.max() if self.model else 0), 32)
        if mode != "train":
            return build_yolo_dataset(self.args, 
                                      img_path, 
                                      batch, 
                                      self.data, 
                                      mode=mode, 
                                      rect=False, 
                                      stride=gs)
        if self.args.prev_classes:
            dataset = []
            for im_path in img_path:
                if isinstance(im_path, str):
                    dataset = [
                        build_yolo_dataset(self.args, im_path, batch, 
                                           self.training_data[im_path], stride=gs, 
                                           multi_modal=True),
                        build_yolo_dataset(self.args, im_path, batch, 
                                           self.training_data[im_path], stride=gs, 
                                           multi_modal=True, CL=True),                   
                    ]
                else:
                    raise ValueError("No CL grounding datasets")
        else:
            dataset = [
                build_yolo_dataset(self.args, im_path, batch, 
                                self.training_data[im_path], stride=gs, 
                                multi_modal=True)
                if isinstance(im_path, str)
                else build_grounding(self.args, im_path["img_path"], 
                                    im_path["json_file"], batch, stride=gs)
                for im_path in img_path
            ]    
        return YOLOConcatDataset(dataset) if len(dataset) > 1 else dataset[0]