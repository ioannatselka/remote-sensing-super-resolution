# Single Image Super Resolution for Remote Sensing Imagery

A PyTorch implementation of Single Image Super-Resolution using multiple SR models adapted for remote sensing imagery. This project compares eight SR architectures — SRCNN, FSRCNN, VDSR, SRResNet, EDSR, RCAN, Real ESRGAN, and HAT — on satellite/aerial RGB images.


<img width="1415" height="497" alt="airplane_416_comparison" src="https://github.com/user-attachments/assets/ec94f74a-2f04-4a4e-845a-5996367d10e3" />
<img width="1415" height="497" alt="dense_residential_221_comparison" src="https://github.com/user-attachments/assets/4930d596-ef2a-47d5-8425-864a7175fbef" />
<img width="1415" height="497" alt="ship_650_comparison" src="https://github.com/user-attachments/assets/b9e3851c-4a28-4130-89a2-fb98596535eb" />
<img width="1415" height="497" alt="harbor_614_comparison" src="https://github.com/user-attachments/assets/5e279f3a-f2e4-4ccd-86f1-75125c5183cc" />
<img width="1415" height="497" alt="dense_residential_621_comparison" src="https://github.com/user-attachments/assets/5e7414a1-73e4-4f23-90f1-79ac251191e9" />
<img width="1415" height="497" alt="dense_residential_441_comparison" src="https://github.com/user-attachments/assets/953f57fb-a004-47ac-b2c1-0f1c23fea371" />





## Dataset
This project uses the NWPU-RESISC45 dataset — 31,500 RGB images (256×256), 45 classes, 700 images per class. Spatial resolution varies from 0.2m to 30m per pixel. You can access dataset [here](https://onedrive.live.com/?redeem=aHR0cHM6Ly8xZHJ2Lm1zL3UvcyFBbWdLWXpBUkJsNWNhM0hOYUhJbHpwX0lYanM&cid=5C5E061130630A68&id=5C5E061130630A68%21107&parId=5C5E061130630A68%21112&o=OneUp).

## Models
| Model | Paper | Upscaling |
|-------|-------|-----------|
| SRCNN | [Dong et al., 2014](https://arxiv.org/abs/1501.00092)  | Bicubic |
| FSRCNN | [Dong et al., 2016](https://arxiv.org/abs/1608.00367)  | Transposed convolution |
| VDSR | [Kim et al., 2016](https://arxiv.org/abs/1511.04587)  | Bicubic pre-upscaling |
| SRResNet | [Ledig et al., 2017](https://arxiv.org/abs/1609.04802)  | Sub-pixel convolution |
| EDSR | [Lim et al., 2017](https://arxiv.org/abs/1707.02921) | Sub-pixel convolution |
| RCAN | [Zhang et a;., 2018](https://arxiv.org/abs/1807.02758) | Sub-pixel convolution |
| Real ESRGAN | [Wang et al., 2021](https://arxiv.org/abs/2107.10833) | Sub-pixel convolution |
| HAT | [Chen et al., 2023](https://arxiv.org/abs/2309.05239) | Sub-pixel convolution |

## Project Structure

Models were trained for 100 epochs, which was sufficient for convergence of shallower models. All models here are trained purely for PSNR/pixel accuracy.

**RealESRGAN**: This uses the RRDBNet backbone architecture from Real-ESRGAN, 
  trained with pixel-wise (MSE) loss on bicubic-downsampled pairs. It does not 
  include the adversarial (GAN) training or real-world degradation modeling from 
  the original Real-ESRGAN paper — for consistency with the other models in this 
  comparison. 

## How to Run


### Acknowledgements

This project is based on sgrvinod/a-PyTorch-Tutorial-to-Super-Resolution, adapted for remote sensing imagery (NWPU-RESISC45 dataset) instead of natural photos (COCO).
The model architectures (SRResNet) are adapted from the original repository (MIT License). The data pipeline, training script, evaluation, and visualization code were rewritten for remote sensing data.
