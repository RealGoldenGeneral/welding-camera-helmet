"""
Custom YOLOX experiment for a single-class weld-pool detector.
Use for training:  python tools/train.py -f weld_pool_exp.py -d 1 -b 16 --fp16 -o -c yolox_s.pth
Use for inference: pass as --exp-file to detect_weld_pool.py

Expects COCO-format annotations (export from Roboflow / CVAT / Label Studio):
    datasets/weld_pool/train2017/*.jpg
    datasets/weld_pool/val2017/*.jpg
    datasets/weld_pool/annotations/instances_train2017.json
    datasets/weld_pool/annotations/instances_val2017.json
"""
import os

from yolox.exp import Exp as MyExp


class Exp(MyExp):
    def __init__(self):
        super().__init__()
        self.depth = 0.33          # YOLOX-Tiny
        self.width = 0.375
        self.num_classes = 2       # weld_pool, arc_splatter
        self.data_dir = "datasets/weld_pool"
        self.train_ann = "instances_train2017.json"
        self.val_ann = "instances_val2017.json"

        self.input_size = (416, 416)   # frame is 640x480 (HUD cropped -> ~430x640)
        self.mosaic_scale = (0.5, 1.5)
        self.random_size = (10, 20)
        self.test_size = (416, 416)
        self.enable_mixup = False
        self.max_epoch = 100
        self.test_conf = 0.4
        self.nmsthre = 0.45

        # Arc light varies enormously, so keep brightness augmentation (HSV) on,
        # but turn off mosaic/mixup late so the model sees realistic frames at the end.
        self.no_aug_epochs = 15
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]
