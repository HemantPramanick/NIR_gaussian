# 3D Gaussian Splatting with Multispectral Support

Extended version of [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) with support for multispectral (RGB + NIR) training.

## Overview

This extended codebase adds multispectral capabilities to the original 3D Gaussian Splatting method. The main addition is `train_multi.py`, which allows training on datasets with both RGB and Near-Infrared (NIR) images captured from the same viewpoints.

### Key Features

- **Dual-Band Training**: Train on RGB and NIR images simultaneously
- **Parallel NIR Head**: Optional learned mapping from RGB rendering to NIR predictions
- **Shared 3D Representation**: Single Gaussian field optimized for both modalities
- **Standard Output**: Produces standard 3DGS models (RGB rendering)

### Components

- `train_multi.py` - Multispectral training script (RGB + NIR)
- `train.py` - Original single-band training script
- `render.py` - Rendering script (with `--rgb_images` flag for multispectral models)
- `metrics.py` - Evaluation script (with `--rgb_images` flag for multispectral models)
- Network viewer and real-time viewer (same as original)

---

## Hardware Requirements

- CUDA-ready GPU with Compute Capability 7.0+
- 24 GB VRAM recommended (to train to paper evaluation quality)
- For smaller VRAM: see [FAQ section](#faq) for optimization tips

---

## Software Requirements

- Conda (recommended for easy setup)
- C++ Compiler for PyTorch extensions (Visual Studio 2019 on Windows, g++ on Linux)
- CUDA SDK 11 (we used 11.8, **known issues with 11.6**)
- C++ Compiler and CUDA SDK must be compatible

---

## Installation

### 1. Clone the Repository

```shell
# SSH
git clone git@github.com:graphdeco-inria/gaussian-splatting.git --recursive
# or HTTPS
git clone https://github.com/graphdeco-inria/gaussian-splatting --recursive
```

### 2. Set Up Environment

We provide a complete environment file that includes all dependencies:

```shell
conda env create --file environment.yml
conda activate gaussian_splatting3
```

This will install:
- Python 3.8
- PyTorch 2.4.1 with CUDA 11.8
- All required dependencies (NumPy, Pillow, OpenCV, etc.)
- CUDA toolkit 11.8

**Note**: The environment setup assumes CUDA SDK 11.8. If you have CUDA 12, you may need to modify `environment.yml` or install dependencies manually.

### 3. Build Submodules

The Gaussian rasterizer and simple-knn will be built automatically when first imported, but you can pre-build them:

```shell
pip install submodules/diff-gaussian-rasterization
pip install submodules/simple-knn
```

---

## Multispectral Dataset: `multispectral_splatting`

### Dataset Structure

The `multispectral_splatting/data` folder contains a drone-captured dataset with both RGB and NIR imagery:

```
multispectral_splatting/data/
├── rgb_input/              # RGB images from drone camera
│   ├── frame_0001.jpg
│   ├── frame_0002.jpg
│   └── ...
├── nir_input/              # NIR images from drone camera (same viewpoints)
│   ├── frame_0001.jpg
│   ├── frame_0002.jpg
│   └── ...
└── sparse/                 # COLMAP reconstruction (from RGB images)
    └── 0/
        ├── cameras.bin
        ├── images.bin
        ├── points3D.bin
        └── depth_params.json (optional, for depth regularization)
```

### Dataset Characteristics

- **Capture Platform**: Drone/UAV with co-registered RGB and NIR cameras
- **Image Pairs**: Each RGB image has a corresponding NIR image from the same viewpoint
- **COLMAP**: Camera calibration performed on RGB images (stored in `sparse/0/`)
- **Alignment**: RGB and NIR images share the same camera poses and intrinsics
- **Format**: JPEG or PNG (NIR stored as grayscale or 3-channel identical values)

### Preprocessing

If starting from raw RGB+NIR images without COLMAP data, first run COLMAP on the RGB images:

```shell
python convert.py -s multispectral_splatting/data/rgb_input --skip_matching
# This creates the sparse/ folder with camera calibration
```

Then move the RGB images into `rgb_input/` and NIR images into `nir_input/` as shown above.

---

## Training: Multispectral Gaussian Splatting

### Basic Training Command

```shell
python train_multi.py \
  -s multispectral_splatting/data \
  --rgb_images rgb_input \
  --nir_images nir_input \
  --nir_l1_weight 0.1 \
  --nir_head_lr 1e-3
```

### Key Arguments for `train_multi.py`

#### Multispectral-Specific Arguments

- `--rgb_images` (default: `rgb_input`)  
  Subdirectory containing RGB images

- `--nir_images` (default: `nir_input`)  
  Subdirectory containing NIR images

- `--nir_l1_weight` (default: `0.0`)  
  Weight for NIR supervision loss. Set to `0.1` to `0.5` to enable NIR branch training.  
  Setting to `0.0` disables NIR loss (trains on RGB only).

- `--nir_head_lr` (default: `1e-3`)  
  Learning rate for the NIR prediction head (1×1 conv layer: RGB → NIR)

#### Standard Arguments (inherited from `train.py`)

- `-s` / `--source_path`  
  Path to dataset folder (contains `rgb_input/`, `nir_input/`, `sparse/`)

- `-m` / `--model_path`  
  Output directory for trained model (default: `./output/<random>`)

- `--iterations` (default: `30000`)  
  Total training iterations

- `--eval`  
  Use train/test split for evaluation

- `--test_iterations` (default: `[7000, 30000]`)  
  Iterations at which to evaluate test set

- `--save_iterations` (default: `[7000, 30000]`)  
  Iterations at which to save model checkpoints

All other arguments from the original `train.py` are supported (learning rates, densification settings, etc.).

### How Multispectral Training Works

1. **Scene Initialization**: COLMAP reconstruction (from RGB) provides initial 3D points and cameras
2. **Gaussian Optimization**: 3D Gaussians optimized to render RGB images (standard 3DGS)
3. **NIR Branch** (if `--nir_l1_weight > 0`):
   - A small 1×1 conv layer maps rendered RGB to predicted NIR
   - NIR prediction compared to ground truth NIR images
   - Additional loss term encourages shared RGB/NIR representation
4. **Output**: Standard 3DGS model (renders RGB by default)

### Example Training Configurations

**Fast Training (Sparse Adam)**
```shell
python train_multi.py \
  -s multispectral_splatting/data \
  --rgb_images rgb_input \
  --nir_images nir_input \
  --nir_l1_weight 0.1 \
  --optimizer_type sparse_adam
```

**With Depth Regularization**
```shell
python train_multi.py \
  -s multispectral_splatting/data \
  --rgb_images rgb_input \
  --nir_images nir_input \
  --nir_l1_weight 0.1 \
  -d depths_any
```

**With Exposure Compensation**
```shell
python train_multi.py \
  -s multispectral_splatting/data \
  --rgb_images rgb_input \
  --nir_images nir_input \
  --nir_l1_weight 0.1 \
  --exposure_lr_init 0.001 \
  --exposure_lr_final 0.0001 \
  --exposure_lr_delay_steps 5000 \
  --exposure_lr_delay_mult 0.001 \
  --train_test_exp
```

---

## Output Structure

After training, the output folder contains:

```
output/<model_id>/
├── point_cloud/
│   ├── iteration_7000/
│   │   └── point_cloud.ply       # Gaussian parameters at 7k iterations
│   └── iteration_30000/
│       └── point_cloud.ply       # Final Gaussian parameters
├── cameras.json                   # Camera parameters (for viewer)
├── cfg_args                       # Training configuration
├── input.ply                      # Initial point cloud (from COLMAP)
├── exposure.json                  # Per-image exposure parameters (if used)
└── chkpnt<iteration>.pth         # Training checkpoints (if saved)
```

### What's in `point_cloud.ply`?

Each Gaussian is stored with:
- **Position** (`x`, `y`, `z`)
- **Spherical Harmonics** coefficients (color, up to degree 3)
- **Opacity** (alpha)
- **Scale** (3 values for anisotropic scaling)
- **Rotation** (4 quaternion values)

### Model Size

- Typical model: 5-20 million Gaussians
- File size: 500 MB - 2 GB per checkpoint
- Render speed: 30-100+ FPS at 1080p (real-time viewer)

---

## Rendering Trained Models

### Render Test Set

```shell
python render.py \
  -m output/<model_id> \
  -s multispectral_splatting/data \
  --rgb_images rgb_input
```

**Important**: Specify `--rgb_images rgb_input` so the renderer uses the correct image folder.

### Output

Rendered images are saved to:
```
output/<model_id>/
├── train/
│   └── ours_30000/
│       ├── renders/    # Rendered RGB images
│       └── gt/         # Ground truth RGB images
└── test/
    └── ours_30000/
        ├── renders/
        └── gt/
```

---

## Evaluation

### Compute Metrics (PSNR, SSIM, LPIPS)

```shell
python metrics.py \
  -m output/<model_id> \
  --rgb_images rgb_input
```

Results saved to:
- `output/<model_id>/results.json` - Average metrics
- `output/<model_id>/per_view.json` - Per-image metrics

---

## Viewing Results

### Real-Time Viewer

After training, view the model interactively:

```shell
# From SIBR_viewers/install/bin/
./SIBR_gaussianViewer_app -m ../../output/<model_id>
```

**Navigation**:
- **W/A/S/D/Q/E**: Move camera
- **I/K/J/L/U/O**: Rotate camera
- **Mouse**: Trackball navigation (select from menu)

### Network Viewer (During Training)

Monitor training in real-time:

```shell
# Terminal 1: Start training with viewer enabled
python train_multi.py -s multispectral_splatting/data --rgb_images rgb_input --nir_images nir_input

# Terminal 2: Launch network viewer
./SIBR_viewers/install/bin/SIBR_remoteGaussian_app
```

The viewer connects automatically to `localhost:6009` and shows optimization progress.

---

## Comparing RGB-Only vs. Multispectral Training

### RGB-Only Training
```shell
python train.py -s multispectral_splatting/data --images rgb_input
```

### Multispectral Training (RGB + NIR)
```shell
python train_multi.py \
  -s multispectral_splatting/data \
  --rgb_images rgb_input \
  --nir_images nir_input \
  --nir_l1_weight 0.1
```

**Expected Benefits**:
- Better reconstruction in low-texture regions (roads, vegetation)
- Improved geometry consistency (NIR provides complementary features)
- Potential quality improvements: +0.5 to +2.0 dB PSNR (scene-dependent)

---

## Processing Your Own Multispectral Data

### Step 1: Organize Images

```
my_multispectral_scene/
├── rgb_input/
│   └── <rgb_image_001.jpg>
│   └── <rgb_image_002.jpg>
│   └── ...
└── nir_input/
    └── <nir_image_001.jpg>
    └── <nir_image_002.jpg>
    └── ...
```

**Requirements**:
- RGB and NIR filenames must match (same frame number/name)
- Images must be from the same viewpoints (synchronized capture)
- NIR can be grayscale or 3-channel (only first channel used)

### Step 2: Run COLMAP on RGB Images

```shell
python convert.py -s my_multispectral_scene/rgb_input
# This creates sparse/ folder with camera calibration
```

Move `sparse/` folder to parent directory:
```shell
mv my_multispectral_scene/rgb_input/sparse my_multispectral_scene/
```

### Step 3: Train

```shell
python train_multi.py \
  -s my_multispectral_scene \
  --rgb_images rgb_input \
  --nir_images nir_input \
  --nir_l1_weight 0.1
```

---

## Depth Regularization (Optional)

Improve reconstruction quality using monocular depth priors:

### Generate Depth Maps

```shell
# 1. Clone Depth Anything V2
git clone https://github.com/DepthAnything/Depth-Anything-V2.git

# 2. Download weights
wget https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth \
  -O Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth

# 3. Generate depth maps for RGB images
python Depth-Anything-V2/run.py \
  --encoder vitl \
  --pred-only \
  --grayscale \
  --img-path multispectral_splatting/data/rgb_input \
  --outdir multispectral_splatting/data/depths_any

# 4. Generate depth scale parameters
python utils/make_depth_scale.py \
  --base_dir multispectral_splatting/data \
  --depths_dir multispectral_splatting/data/depths_any
```

### Train with Depth

```shell
python train_multi.py \
  -s multispectral_splatting/data \
  --rgb_images rgb_input \
  --nir_images nir_input \
  --nir_l1_weight 0.1 \
  -d depths_any
```

---

## Training Speed Acceleration

### Install Accelerated Rasterizer

```shell
pip uninstall diff-gaussian-rasterization -y
cd submodules/diff-gaussian-rasterization
rm -r build
git checkout 3dgs_accel
pip install .
cd ../..
```

### Use Sparse Adam Optimizer

```shell
python train_multi.py \
  -s multispectral_splatting/data \
  --rgb_images rgb_input \
  --nir_images nir_input \
  --nir_l1_weight 0.1 \
  --optimizer_type sparse_adam
```

**Speedup**: 2.7× faster training compared to default Adam optimizer.

---

## FAQ

### How much VRAM do I need?

- **24 GB**: Recommended for full-quality training
- **16 GB**: Possible with `--densify_grad_threshold 0.0003` or `--densify_until_iter 10000`
- **12 GB**: Try `--densify_grad_threshold 0.0005 --densify_until_iter 7000 --test_iterations -1`
- **8 GB**: Use `--data_device cpu` to offload images to CPU

### Do RGB and NIR images need to be perfectly aligned?

Yes, they should be captured from the same camera pose. Small misalignments (<1 pixel) are tolerable, but larger errors will degrade NIR supervision quality.

### Can I train on RGB-only first, then fine-tune with NIR?

Not directly supported, but you can:
1. Train with `train.py` on RGB
2. Resume with `train_multi.py` using `--start_checkpoint`

### What if NIR images are at different resolution than RGB?

The code automatically resizes NIR to match RGB resolution via bilinear interpolation (see `load_rgb_nir_images` in `train_multi.py`).

### Can I train on other spectral bands (e.g., thermal)?

Yes! Replace NIR with any single-channel modality. Adjust `--nir_l1_weight` and `--nir_head_lr` as needed.

### How do I know if multispectral training is helping?

Compare metrics:
```shell
# RGB-only
python train.py -s multispectral_splatting/data --images rgb_input -m output/rgb_only
python render.py -m output/rgb_only -s multispectral_splatting/data --rgb_images rgb_input
python metrics.py -m output/rgb_only --rgb_images rgb_input

# RGB+NIR
python train_multi.py -s multispectral_splatting/data --rgb_images rgb_input --nir_images nir_input --nir_l1_weight 0.1 -m output/multispectral
python render.py -m output/multispectral -s multispectral_splatting/data --rgb_images rgb_input
python metrics.py -m output/multispectral --rgb_images rgb_input
```

Check for PSNR/SSIM improvements, especially in vegetation, roads, or low-texture areas.

---

## Credits

**Original 3D Gaussian Splatting**:
- Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, George Drettakis
- [Paper](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/3d_gaussian_splatting_high.pdf) | [Project Page](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)

**Multispectral Extension**:
- Added parallel NIR training branch
- Enhanced data loaders for dual-band imagery
- Compatible with depth regularization and exposure compensation

---

## Citation

If you use this multispectral extension, please cite both the original 3DGS paper and acknowledge the multispectral modifications:

```bibtex
@Article{kerbl3Dgaussians,
  author       = {Kerbl, Bernhard and Kopanas, Georgios and Leimk{\"u}hler, Thomas and Drettakis, George},
  title        = {3D Gaussian Splatting for Real-Time Radiance Field Rendering},
  journal      = {ACM Transactions on Graphics},
  number       = {4},
  volume       = {42},
  month        = {July},
  year         = {2023},
  url          = {https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/}
}
```

---

## License

Same as original 3D Gaussian Splatting: free for non-commercial, research and evaluation use under the terms of the LICENSE.md file.

---

## Troubleshooting

### `FileNotFoundError: .../rgb_input/frame_XXXX.jpg`

- Ensure `--rgb_images rgb_input` is specified
- Check that images exist in `<source_path>/rgb_input/`
- Verify COLMAP `sparse/0/images.bin` references correct filenames

### `RuntimeError: The size of tensor a (1280) must match the size of tensor b (1276)`

- NIR images are automatically resized to match RGB resolution
- If error persists, check that RGB/NIR images are valid (not corrupted)

### Training crashes with "CUDA out of memory"

- Reduce `--densify_grad_threshold` (e.g., `0.0003` → `0.0005`)
- Lower `--densify_until_iter` (e.g., `15000` → `10000`)
- Use `--data_device cpu` to offload images
- Set `--test_iterations -1` to skip evaluation during training

### NIR loss not decreasing

- Check that NIR images are correctly aligned with RGB
- Try increasing `--nir_l1_weight` (e.g., `0.1` → `0.3`)
- Verify NIR images are normalized properly (0-255 range)

### Build errors on Windows (`cl.exe` not found)

- Add Visual Studio to PATH:  
  `C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Tools\MSVC\14.29.30133\bin\Hostx64\x64`
- Restart conda prompt and rebuild:
  ```shell
  pip install submodules/diff-gaussian-rasterization
  pip install submodules/simple-knn
  ```

---

## Support

For issues specific to:
- **Original 3DGS**: See [main repository](https://github.com/graphdeco-inria/gaussian-splatting) issues
- **Multispectral extension**: Check existing issues or open a new one describing:
  - Dataset structure
  - Full command used
  - Error messages (with traceback)
  - Hardware/software specs

---

**Happy Splatting! 🎉**
