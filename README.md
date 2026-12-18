# SeDIR

Inference and evaluation code for **Reliability-Guided Semantic–Detail Interaction for One-Step Diffusion-Based Camouflaged Object Detection**.

## Installation

The reference environment uses Python 3.8, PyTorch 2.1.0, TorchVision 0.16.0, and CUDA 12.1 on Linux.

~~~bash
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
~~~

## Checkpoint and prediction masks

Download the epoch-132 **SeDIR-epoch132.pt** checkpoint and the CAMO, COD10K, and NC4K prediction archives from [Release v1.0.0](https://github.com/ad7438/SeDIR/releases/tag/v1.0.0). The checkpoint includes the DINOv2 backbone weights. The archives contain the binary masks used for the reported metrics.

## Datasets

- CAMO: [Google Drive](https://drive.google.com/open?id=1h-OqZdwkuPhBvGcVAwmh0f1NGqlH_4B6)
- COD10K: [Google Drive](https://drive.google.com/file/d/1vRYAie0JcNStcSwagmCq55eirGyMYGm5/view?usp=sharing)
- NC4K: [Google Drive](https://drive.google.com/file/d/1kzpX_U3gbgO9MuwZIWTuRVpiB7V6yrAQ/view?usp=sharing)

## Inference

For one image:

~~~bash
python test.py --checkpoint SeDIR-epoch132.pt --image example.jpg --output-dir results
~~~

For the benchmark, place the test images under `CAMO/Image/`, `COD10K/Image/`, and `NC4K/Image/` inside a common `datasets/` directory. Use the 250 CAMO test images, the 2,026 camouflaged COD10K test images, and all 4,121 NC4K images.

~~~bash
python test.py --checkpoint SeDIR-epoch132.pt --data-root datasets --output-dir predictions
~~~

The benchmark command processes CAMO, COD10K, and NC4K in that order, sorting filenames within each dataset and setting the random seed to 42 once. It uses one denoising step at 448 × 448, resizes each prediction to the original image dimensions, then binarizes at 0.5.

## Evaluation

Point the evaluator to one prediction directory and its corresponding PNG ground-truth directory. For example:

~~~bash
python evaluate.py --pred-dir predictions/CAMO --gt-dir /path/to/CAMO/GT --workers 4
~~~

The evaluator prints S-measure, mean E-measure, weighted F-measure, and MAE. It also accepts the unzipped prediction archives.

The checkpoint was selected by MAE over epochs 101–150 using CAMO test images and a subset of COD10K test images. The training data used for this checkpoint contain exact image matches with the test benchmarks. The released scores document this evaluation protocol.

## Acknowledgements

The implementation builds on [CODiff](https://github.com/KiiSooo/CODiff), [DINOv2](https://github.com/facebookresearch/dinov2), and [denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch). See the license files for their respective terms.
