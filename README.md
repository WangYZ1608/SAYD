# SAYD: A PyTorch Implementation

<div style="text-align:center"><img src="figures/architecture.png" width="98%" ></div>

This is a PyTorch implementation of the paper [Segment Anything In-Context via Visual Demonstrations](https://arxiv.org/abs/2611.29896).

```BibTeX
@inproceedings{wang2027segment,
  title={Segment Anything In-Context via Visual Demonstrations},
  author={Yuzhu Wang and Manni Duan and Hongliang Ye and Shu Kong},
  booktitle={International Conference on Learning Representations},
  year={2027}
}
```

**In-context Segmentation**

<div style="text-align:center"><img src="figures/seg.png" width="98%" ></div>

**PCA**

<div style="text-align:center"><img src="figures/pca.png" width="98%" ></div>

## Requirement

The code requires `python>=3.8`, as well as `pytorch>=1.10` and `timm>=0.6.12`. Please follow the instructions to install both [PyTorch](https://pytorch.org/get-started/locally/) and [Timm](https://github.com/rwightman/pytorch-image-models) dependencies. Installing PyTorch with CUDA support is strongly recommended.

## Datasets

All training and evaluation datasets used in SAYD are publicly available. Please refer to `Table 9` in our paper for the download links and brief descriptions of each dataset.

## Model

The SAYD model architecture is implemented in `models/ICL.py`. It supports various image encoders, which are respectively implemented in `vit.py`, `vit_pe.py`, and `vit_dinov3.py`. Additionally, the Hungarian matching and loss functions are implemented in `matcher.py` and `criterion.py`.

**Pre-trained SAYD** can be downloaded [here](https://drive.google.com/file/d/1DgtdT0WELTWv9P6II_OA2AHOEiHCj-nK/view?usp=sharing).

## Getting Started

### PCA Visualization

Given an arbitrary input image, it is first resized to 512x512 (preferably maintaining the aspect ratio with necessary zero-padding). We then extract the dense features from the SAYD image encoder, project them via PCA, and map them into the RGB space. Please refer to `demo_SAYD_pca.ipynb` for a concrete example.

### Prediction

Given a set of prompt images and their corresponding segmentation masks as visual demonstrations, along with an arbitrary query image, SAYD predicts the segmentation mask for the query image conditioned on the provided visual demos. An example workflow is provided in `demo_SAYD_pred.ipynb`.

### Evaluation

By keeping the prompts fixed, we can iterate over the validation or test set (serving as query images) of a target dataset to evaluate SAYD's performance on that specific dataset. Please check `demo_SAYD_eval.ipynb` for an evaluation example. In this example, we do not pre-compute the class prototypes; instead, we pass the (query, prompts) pair as input during each inference step. While this approach slows down inference, it provides a clearer illustration of SAYD's overall workflow.

## License

The model is licensed under the [MIT license](LICENSE).

## Acknowledgement

The codebase draws inspiration from several amazing projects: [MaskFormer](https://github.com/facebookresearch/MaskFormer), [Mask2Former](https://github.com/facebookresearch/Mask2Former), [SAM](https://github.com/facebookresearch/segment-anything), and [MoCo-v3](https://github.com/facebookresearch/moco-v3).
We thank the authors for making their work publicly available!