# Capacity-Controlled Multi-View Stylization of 3D Gaussian Splatting
Zhihao Wen, Yixin Yang, Bojian Wu, Yang Zhou, Dani Lischinski, Daniel Cohen-Or, Hui Huang
<br>
| [Project Page](https://vcc2310.github.io/SceneStyler/) | [Full Paper](https://arxiv.org/pdf/2606.26754) |
<br>

## Installation

Clone the repository
```shell
git clone https://github.com/VCC2310/SceneStyler_Code.git --recursive
```

Create virtual environment
```shell
conda create -n SceneStyler python=3.9
conda activate SceneStyler
```

Install pytorch
```shell
pip install torch==2.0.0 torchvision==0.15.1 torchaudio==2.0.1 --index-url https://download.pytorch.org/whl/cu118
```

Install dependencies
```shell
pip install -r requirements.txt
```

## Quick Start

### 1. Download Dataset and Model

We prepare the Dataset used in our paper and the Pre-Trained Model

Please download from Google Drive | [Dataset](https://drive.google.com/file/d/1CRr0W5dr2uyzueSdJYOrXKbBoboS3cd-/view?usp=drive_link) | [Pre-Trained Model](https://drive.google.com/file/d/11GUFzzwlS8ZuKHKw8kG6SkOt-MvkdFSG/view?usp=drive_link) |

Then place the `gaussian-dataset` and `gaussian-output` folders in the same directory as `train_style.sh`

### 2. Run train_style.sh

```shell
cd [the directory containing train_style.sh]
```

```shell
GPU_ID=[GPU ID] \
SRC_PATH="[path to dataset]" \
PLY_PATH="[path to pre-trained ply]" \
STYLE_PATH="[path to style image]" \
bash train_style.sh
```

e.g.

```shell
GPU_ID=0 \
SRC_PATH="./gaussian-dataset/llff/fern/" \
PLY_PATH="./gaussian-output/llff/fern/point_cloud/iteration_30000/point_cloud.ply" \
STYLE_PATH="./gaussian-dataset/styles/style_0.jpg" \
bash train_style.sh
```

`Stylized PLY` and `Rendered images` will be placed in the `style-output` folder

## Your Own Scenes

### 1. Prepare Dataset

You can refer to [Processing your own Scenes](https://github.com/graphdeco-inria/gaussian-splatting#processing-your-own-scenes) on 3DGS Github to obtain your dataset

And follow the steps in [Depth regularization](https://github.com/graphdeco-inria/gaussian-splatting#depth-regularization) to obtain the depth map of your image

### 2. Run train_gs.sh

```shell
cd [the directory containing train_gs.sh]
```

```shell
GPU_ID=[GPU ID] \
SRC_PATH="[path to your dataset]" \
MODEL_PATH="[path to save ply]" \
DEPTH_PATH="[path to depth map]" \
bash train_gs.sh
```

### 3. Run train_style.sh

```shell
GPU_ID=[GPU ID] \
SRC_PATH="[path to your dataset]" \
PLY_PATH="[path to trained ply]" \
STYLE_PATH="[path to style image]" \
STYLE_MODEL_PATH="[path to save style ply]" \
bash train_style.sh
```

`Stylized PLY` and `Rendered images` will be placed in your `STYLE_MODEL_PATH` folder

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
