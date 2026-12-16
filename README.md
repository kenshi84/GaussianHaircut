# Gaussian Haircut: Human Hair Reconstruction with Strand-Aligned 3D Gaussians

[**Paper**](https://arxiv.org/abs/2409.14778) | [**Project Page**](https://eth-ait.github.io/GaussianHaircut/)

This repository contains an official implementation of Gaussian Haircut, a strand-based hair reconstruction approach for monocular videos.

## Installation for prepared scenes

This environment runs Gaussian fitting and both strand optimization stages on
prepared scenes with calibrated images, masks, hair orientations, and a FLAME head
mesh with scalp data. It requires Linux x86-64, an NVIDIA GPU, the
[CUDA 12.1 toolkit](https://developer.nvidia.com/cuda-12-1-1-download-archive)
with `nvcc`, a [compatible host compiler](https://docs.nvidia.com/cuda/archive/12.1.1/cuda-installation-guide-linux/index.html#system-requirements)
(for example GCC/G++ 11), and Eigen 3
headers for `pysdf` (`libeigen3-dev` on Ubuntu).

Create and activate a fresh venv from the GaussianHaircut root. Use Python 3.9,
which matches the upstream environment and the Kaolin 0.15.0 wheel for CUDA 12.1.
If `.venv` already contains packages from the CUDA 11.8 setup, move it aside
before creating the new venv.
Upgrade pip before installing PyTorch. The pip 23.0.1 bundled with some
Python 3.9 installations rejects the `typing_extensions` wheel and falls back
to a source build whose dependencies are unavailable from the PyTorch index.

```bash
pyenv local 3.9  # assuming Python 3.9 is already installed with pyenv
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip==26.0.1
pip install setuptools==69.5.1 wheel ninja
pip install torch==2.1.1+cu121 torchvision==0.16.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install numpy==1.26.4 scipy==1.13.1 scikit-image==0.24.0 \
    opencv-python-headless==4.10.0.84 Pillow==10.4.0 PyYAML==6.0.2 tqdm==4.66.5 \
    plyfile==0.8.1 trimesh==4.6.12 pysdf==0.1.9 easydict==1.9 icecream==2.1.3 \
    accelerate==0.18.0 einops==0.6.0 jsonmerge==1.9.0 gdown==5.2.0 \
    clean-fid==0.1.35 resize-right==0.0.2 torchdiffeq==0.2.3 torchsde==0.2.6 \
    'git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'
pip install kaolin==0.15.0 --find-links https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.1.1_cu121.html
```

Fetch NeuralHaircut's strand and diffusion code and the sources needed to build
the CUDA extensions. The pinned k-diffusion source is imported directly and
loads Clean-FID and CLIP during initialization.
PyTorch3D v0.7.6 includes the Pulsar fix for ambiguous `make_float3` calls
and supports PyTorch 2.1.1.

```bash
git clone https://github.com/egorzakharov/NeuralHaircut.git ext/NeuralHaircut
git -C ext/NeuralHaircut checkout --detach 424a24ead7f8360b42a8444261945dcdbb6f1fd4
git -C ext/NeuralHaircut submodule update --init -- NeuS k-diffusion
git clone https://github.com/facebookresearch/pytorch3d.git ext/pytorch3d
git -C ext/pytorch3d checkout --detach f34104cf6ebefacd7b7e07955ee7aaa823e616ac  # v0.7.6
git clone https://github.com/camenduru/simple-knn.git ext/simple-knn
git -C ext/simple-knn checkout --detach 60f461f4a56b7967e5d8045bf92f8c33f36976d0
git clone https://github.com/g-truc/glm.git ext/diff_gaussian_rasterization_hair/third_party/glm
git -C ext/diff_gaussian_rasterization_hair/third_party/glm checkout --detach 5c46b9c07008ae65cb81ab79cd677ecc1934b903
```

Build the extensions against the PyTorch installed in the venv. Set `CUDA_HOME`
to your CUDA 12.1 toolkit directory and adjust `TORCH_CUDA_ARCH_LIST` for your GPU
(`7.5` for a T4, `8.0` for an A100, `8.6` for an A2, `8.9` for an L4).
If your system defaults to GCC 13 or newer, select a supported compiler, for
example `export CC=gcc-11 CXX=g++-11` if GCC/G++ 11 is installed. The rasterizer
build explicitly includes `<cstdint>` for the fixed-width integer types it uses.

```bash
export TORCH_CUDA_ARCH_LIST="8.0;8.9"     # Covering A100 and L4
FORCE_CUDA=1 pip install --no-build-isolation ./ext/pytorch3d
pip install --no-build-isolation ./ext/simple-knn
pip install --no-build-isolation ./ext/diff_gaussian_rasterization_hair
```

Download the strand prior and the updated diffusion prior used by the default
reconstruction config:

```bash
prior_dir=ext/NeuralHaircut/pretrained_models
mkdir -p "$prior_dir/strand_prior" "$prior_dir/diffusion_prior"
gdown 1DESwUb-nsmi38VCDvnBwpd9kjcWONNT6 -O "$prior_dir/strand_prior/strand_ckpt.pth"
gdown 1_9EOUXHayKiGH5nkrayncln3d6m1uV7f -O "$prior_dir/diffusion_prior/wo_bug_blender_uv_00130000.pth"
```

Check the installation from the GaussianHaircut root. Run the reconstruction
entry points from `src/` so their relative NeuralHaircut paths resolve.

```bash
pip check
(
    cd src
    python -c 'import numpy as np; import torch; assert torch.version.cuda == "12.1", torch.version.cuda; print(torch.from_numpy(np.zeros(1)).cuda())'
    python train_latent_strands.py --help
)
```

1. **Record a monocular video**

   Use examples on the project page as references and introduce as little motion blur as possible.

2. **Setup a directory for the reconstructed scene**

   Put the video file in it and rename it to raw.mp4

3. **Run the script**

   ```bash
   export PROJECT_DIR="[/path/to/]GaussianHaircut"
   export BLENDER_DIR="[/path/to/blender/folder/]blender"
   DATA_PATH="[path/to/scene/folder]" ./run.sh
   ```

   The script performs data pre-processing, reconstruction, and final visualization using Blender. Use Tensorboard to see intermediate visualizations.

## License

This code is based on the 3D Gaussian Splatting project. For terms and conditions, please refer to LICENSE_3DGS. The rest of the code is distributed under CC BY-NC-SA 4.0.

If this code is helpful in your project, cite the papers below.

## Citation

```
@inproceedings{zakharov2024gh,
   title = {Human Hair Reconstruction with Strand-Aligned 3D Gaussians},
   author = {Zakharov, Egor and Sklyarova, Vanessa and Black, Michael J and Nam, Giljoo and Thies, Justus and Hilliges, Otmar},
   booktitle = {European Conference of Computer Vision (ECCV)},
   year = {2024}
} 
```

## Links

- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)

- [Neural Haircut](https://github.com/SamsungLabs/NeuralHaircut): FLAME fitting pipeline, strand prior and hairstyle diffusion prior

- [HAAR](https://github.com/Vanessik/HAAR): hair upsampling

- [Matte-Anything](https://github.com/hustvl/Matte-Anything): hair and body segmentation

- [PIXIE](https://github.com/yfeng95/PIXIE): initialization for FLAME fitting

- [Face-Alignment](https://github.com/1adrianb/face-alignment), [OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose): keypoints detection for FLAME fitting
