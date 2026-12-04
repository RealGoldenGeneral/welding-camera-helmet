# YOLOX Object Detection
Creates a welding camera video that detects the welding pool created by a welding robot using YOLOX.

## Dataset
To train the model, 5 welding videos were used to create 481 frames for welding pools and 145 frames for negatives. The script used to extract frames can be found at `extract_frame.py`. To create more frames for training purposes, run the script with
``` python
python extract_frame.py --video <video>
```

The python script supports the following arguments:

* --step N keeps every Nth frame, and --fps F samples at about F frames per second instead.
* --start and --end limit the extraction to a time window in seconds, which helps if you only want the arc-on sections.
* --hud-height sets how many pixels to crop from the bottom. The default is 50, and 0 keeps the HUD.
* --min-diff skips frames that are nearly identical to the last saved one. Start around 3–5 and raise it if you still get too many similar frames.
* --ext png saves lossless frames, and --quality sets the JPEG quality (default 95).

The filenames are named with the following format: `<name>_f<frame_number>_<timestamp>.jpg`. This is to organize each video for splitting purposes.

## Model

This model uses YOLOX-s 0.3.0 to create an annotated video. The dataset was prepared by splitting the videos into a 3/1/1 train/validation/test split. The 1st, 2nd, and 4th videos were used for training, the 3rd video was used for validation, and the last videos was used for testing.

## Training Details

The model was trained for 100 epochs. After running training, the model scored an average precision at intersection over union 0.5 of 0.605 and a per-class average recall of 0.251. The training can be ran by cloning the [YOLOx](https://github.com/Megvii-BaseDetection/YOLOX/tree/main) repo, copying `weld_pool_exp.py` to the `tools/` folder and running `extract_frame.py` to create a dataset of frames to copy to `datasets/`.

## Inference

To run inference, use the following steps:
* Install YOLOx from the cloned repo by following the "Installation" instructions in YOLOx, including the requirements labeled on the repo
* Run this command:
``` python
python detect_weld_pool.py --video <video file> --weights models/best_ckpt.pth --exp-file weld_pool_exp.py
```

The model should output two files. First a csv detailing every annotation that the model generates for a welding video. The model detects every welding pool in the video. Second, the annotated video itself. The video should appear as below:



https://github.com/user-attachments/assets/c1582508-fc82-4363-b393-de7d5ace1f90



[Youtube Alternative](https://youtu.be/Cghwfww-mmI)

## References
``` bibtex
 @article{yolox2021,
  title={YOLOX: Exceeding YOLO Series in 2021},
  author={Ge, Zheng and Liu, Songtao and Wang, Feng and Li, Zeming and Sun, Jian},
  journal={arXiv preprint arXiv:2107.08430},
  year={2021}
}
```
