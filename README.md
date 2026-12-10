# PTFusion

PTFusion fuses registered image pairs for visible–infrared, multi-exposure, and multi-focus image fusion. [Towards Universal Image Fusion: A Cross-Domain Prompt Tuning Framework with Dynamic Dictionary Learning](https://ieeexplore.ieee.org/abstract/document/11810731)

Run the commands below from the repository root with your own image pairs.

Use Python 3.12 and install the PyTorch and torchvision builds for your CPU or CUDA environment. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

## Testing

Download `checkpoint-17-TC_MoA_Base.pth` into `checkpoints/` using extraction code `tcpx`. [PTFusion weights on Baidu Netdisk](https://pan.baidu.com/s/1cKGRc73y2_le3ZwFaUBEcg?pwd=tcpx)

```sh
python -m pip install -r requirements.txt
python main_predict.py --source-a visible.png --source-b infrared.png --vif-color --output results/fused.png
```

For VIF, use the visible image as source A. `--vif-color` combines the fused Y with the visible Cb and Cr. For dataset evaluation, set `datasets` in [config/predict.yaml](config/predict.yaml) and run `python main_predict.py --config config/predict.yaml`.

## Training

Save the [official MAE ViT-L/16 weights](https://dl.fbaipublicfiles.com/mae/visualize/mae_visualize_vit_large_ganloss.pth) in `checkpoints/` and set the training dataset roots in [config/base.yaml](config/base.yaml).

```sh
python -m pip install -r requirements-train.txt
python main_train.py --config config/base.yaml
```

Training saves checkpoints as `output/checkpoint-<epoch>-PTFusion.pth`.

## Acknowledgments and licensing

PTFusion builds on TC-MoA and MAE. The [MIT license](LICENSE) applies to original PTFusion contributions. MAE-derived files retain [CC BY-NC 4.0](licenses/MAE-LICENSE). Redistribution permission for TC-MoA-derived code is pending. [TC-MoA](https://github.com/YangSun22/TC-MoA) · [MAE](https://github.com/facebookresearch/mae)
