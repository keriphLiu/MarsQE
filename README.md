# **MarsQE: Semantic-Informed Quality Enhancement for Compressed Martian Image**<br>
[arXiv](https://arxiv.org/abs/2404.09433)

MarsQE restores texture in compressed images of the Martian surface using reference patches from similar terrain. This repository provides the **MarsQE-lite** model from the paper, with online reference matching and a **JPEG QF30** configuration.

## Installation

Run all commands from the repository root, where `train.py` and `test.py` are located. Inference supports CPU and CUDA. Training requires CUDA.

Install compatible versions of `torch` and `torchvision` using the [PyTorch installation guide](https://pytorch.org/get-started/locally/). We tested the CPU inference workflow with Python 3.12, PyTorch 2.8.0, and TorchVision 0.23.0.

Install the remaining dependencies for inference and image preparation.

```bash
python -m pip install numpy scipy opencv-python-headless PyYAML tqdm
```

For training, also install TensorBoard and Matplotlib.

```bash
python -m pip install tensorboard matplotlib
```

## Data preparation

Both entry points use the `qf30_SMM_online` case in [opts/MarsQE.yml](opts/MarsQE.yml) by default. All configuration keys below are relative to that case.

### Images and semantic labels

```text
data/MIC/
├── train/
│   ├── raw/                  # Ground-truth color PNGs
│   ├── jpeg/qf30/            # JPEG-decoded color PNGs
│   └── seg/qf30/             # Semantic label PNGs
├── val/                      # Same layout as train/
├── test/                     # Same layout as train/
└── Ref_Dict/
```

If you already have raw PNGs, generate the compressed inputs for the splits you need with the [JPEG script](data_pre_process/main_compress_jpeg.py).

```bash
python data_pre_process/main_compress_jpeg.py MIC/train raw jpeg 30
python data_pre_process/main_compress_jpeg.py MIC/val raw jpeg 30
python data_pre_process/main_compress_jpeg.py MIC/test raw jpeg 30
```

The script encodes each PNG at JPEG quality 30, decodes it, and saves the result as a PNG under `jpeg/qf30/`. 

### Reference dictionary

To build a dictionary, select 128 × 128 color patches from the training images by semantic class. The paper uses **six pairs per class** across sky, sand, soil, and rock. For each raw patch, save its decoded JPEG counterpart under the same class ID and filename, as shown here for class `1`.

```text
data/MIC/Ref_Dict/raw/1/patch_01.png
data/MIC/Ref_Dict/jpeg/qf30/1/patch_01.png
```

The loader uses every pair in each class. All four classes must be nonempty, and the filenames must match within each pair of directories. The reference dictionary is loaded from data/MIC/Ref_Dict by default, as specified in opts/MarsQE.yml. It is not included in the model checkpoint.


## Citation

```bibtex
@article{liu2026marsqe,
  author  = {Liu, Chengfeng and Xu, Mai and Xing, Qunliang and Zou, Xin},
  title   = {{MarsQE}: Semantic-Informed Quality Enhancement for Compressed Martian Image},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology},
  year    = {2026},
  volume  = {36},
  number  = {5},
  pages   = {6646--6660},
  doi     = {10.1109/TCSVT.2025.3643953}
}
```

## Acknowledgements

We thank the authors of [PowerQE](https://github.com/ryanxingql/powerqe) and [PythonUtils](https://github.com/ryanxingql/pythonutils) for the training framework and utilities used in this project.

## License

This code is released under the [Apache License 2.0](LICENSE).
