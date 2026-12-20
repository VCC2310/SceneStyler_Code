# Capacity-Controlled Multi-View Stylization of 3D Gaussian Splatting
Zhihao Wen, Yixin Yang, Bojian Wu, Yang Zhou, Dani Lischinski, Daniel Cohen-Or, Hui Huang
<br>
| [Project Page](https://vcc2310.github.io/SceneStyler/) | [Full Paper](https://arxiv.org/pdf/2606.26754) |
<br>

## Installation

Create virtual environment.
```shell
conda create -n AuGS python=3.9
conda activate AuGS
```

Install pytorch.
```shell
pip install torch==2.0.0 torchvision==0.15.1 torchaudio==2.0.1 --index-url https://download.pytorch.org/whl/cu118
```

Install dependencies.
```shell
pip install -r requirements.txt
```

## Quick Start

### 1. Download Dataset and Model

We prepare the Dataset used in our paper and the Pre-Trained Model

Please download from Google Drive | [Dataset](https://drive.google.com/file/d/1CRr0W5dr2uyzueSdJYOrXKbBoboS3cd-/view?usp=drive_link) | [Pre-Trained Model](https://drive.google.com/file/d/11GUFzzwlS8ZuKHKw8kG6SkOt-MvkdFSG/view?usp=drive_link) |

And place the extracted `gaussian-dataset` and `gaussian-output` folders in the same directory as `train_style.sh`

### 2. Run train_style.sh

```shell
SRC_PATH="[path to dataset]" \
PLY_PATH="[path to pre-trained ply]" \
STYLE_PATH="[path to style image]" \
bash train_style.sh
```

e.g.

```shell
SRC_PATH="./gaussian-dataset/llff/fern/" \
PLY_PATH="./gaussian-output/llff/fern/point_cloud/iteration_30000/point_cloud.ply" \
STYLE_PATH="./gaussian-dataset/styles/style_0.jpg" \
bash train_style.sh
```

## Training Your Own Scenes

### 1. Prepare Dataset

You can refer to [Processing your own Scenes](https://github.com/graphdeco-inria/gaussian-splatting#processing-your-own-scenes) on 3DGS Github to obtain your dataset

And follow the steps in [Depth regularization](https://github.com/graphdeco-inria/gaussian-splatting#depth-regularization) to obtain the depth map of your image

```shell
python train_3dgs.py \
    -s /path/to/your_dataset \
    -m output/your_scene \
    --eval \
    --sh_degree 3 \
    --iterations 30000 \
    --disable_viewer
```



For the MCMC variant (used in our paper):
```shell
python train_mcmc.py \
    -s /path/to/your_dataset \
    -m output/your_scene \
    --eval \
    --sh_degree 3 \
    --iterations 30000 \
    --cap_max [estimated_gaussian_count] \
    --opacity_lr 0.05 \ 
    --densify_until_iter 25000 \
    --disable_viewer
```
**Key parameters:**
| Parameter | Description | Default |
|-----------|-------------|---------|
| `-s` | Path to source dataset | Required |
| `-m` | Path to output model | Required |
| `--sh_degree` | Spherical harmonics degree | 3 |
| `--iterations` | Number of training iterations | 30000 |
| `--white_background` | Use white background | False |
| `--resolution` | Image resolution multiplier | -1 |
| `--cap_max` | Maximum number of Gaussians (for MCMC mode) | -1 |

### 2. Training 2D Kernels and Projection (Stage 2)

After Stage 1 completes, train and project 2D refinement kernels to 3D space:

```shell
python train_2d.py \
    -m output/your_scene \
    --ratio 0.1
```

**Key parameters:**
| Parameter | Description | Default |
|-----------|-------------|---------|
| `--ratio` | Ratio of 2D kernels to original Gaussians | 0.1 |
| `--workers` | Number of CPU workers for projection | 16 |
| `--skip_train_2d` | Skip 2D training, only do projection |  |

### 3. Refining 3D Gaussians (Stage 3)

Refine the augmented Gaussian model from Stage 2:

```shell
python refine.py \
    --source_path /data/my_scene \
    -m output/my_scene \
    --start_checkpoint output/my_scene/point_cloud/iteration_30000/aug_point_cloud_init.ply \
    --eval \
    --iterations [30000 + num_cameras * 30] \
    --sh_degree 3 \
    --position_lr_init 0.000016 \
    --position_lr_final 0.000016 \
    --feature_lr 0.001 \
    --opacity_lr 0.02 \
    --scaling_lr 0.002 \
    --rotation_lr 0.0005 \
    --opadir_lr 0.001 \
    --theta_lr 0.0002 \
    --beta_lr 0.002
```

### 4. Rendering and Evaluation

Render novel views and compute metrics:

```shell
python render.py \
    --source_path /path/to/your_dataset \
    -m output/your_scene \
    --eval \
    --skip_train \
    --iterations [30000 + num_cameras * 30]
```


<section class="section" id="BibTeX">
  <div class="container is-max-desktop content">
    <h2 class="title">BibTeX</h2>
    <pre><code>@inproceedings{
    wen2026capacity,
    title={Capacity-Controlled Multi-View Stylization of 3D Gaussian Splatting},
    author={Zhihao Wen and Yixin Yang and Bojian Wu and Yang Zhou and Dani Lischinski and Daniel Cohen-Or and Hui Huang},
    booktitle={European Conference on Computer Vision},
    year={2026},
    url={https://vcc2310.github.io/SceneStyler/}
}</code></pre>
  </div>
</section>
