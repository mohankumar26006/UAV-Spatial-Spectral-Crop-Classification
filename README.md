# UAV crop classification with HMS3FNet

This PyTorch baseline combines the spectrum of a single pixel with the surrounding field texture to classify hyperspectral UAV patches. It comes from the WHU-Hi-LongKou experiments in the Spatial–Spectral Mamba Crop Classification notebook.

## Run a synthetic example

From the repository root in a fresh Python environment, run

```sh
python -m pip install -r requirements.txt
python smoke_test.py
```

The test uses random inputs and weights. It checks the 72,633 registered parameters and verifies that two input patches produce two sets of nine finite scores. It does not measure classification accuracy.

## Model interface

Pass a float32 tensor shaped (batch, 270, 15, 15) to HMS3FNet(). Keep the spectral bands in acquisition order. The spectral branch processes pixel (7, 7) with a selective state-space model. The convolutional branch reads the full patch. Gates weight each branch before concatenation and classification. Outputs are raw class logits.

The original baseline applies spatial_gate to both branches. The registered spectral_gate is unused. This preserves the original parameter names and forward pass. Changing the gate warrants a separate experiment.

## Research scope

The [research notebook](Spatial_Spectral_Mamba_Crop_Classification.ipynb) contains preprocessing, training, and evaluation experiments. It is a session history with repeated setup steps and alternative model definitions. Run selected sections in Colab. The local workspace at `/content/uav_workspace/project` is temporary. Supply the data and any required checkpoints separately and save your work before disconnecting. The Fold 5 log is historical. Weights and imagery are excluded. For real predictions, train the model with labeled patches and retain the class mapping and normalization statistics. Separate training and evaluation regions before extracting patches to prevent overlapping pixels across splits.

## Dataset and license

The [MIT license](LICENSE) covers the original code and documentation in this repository. It does not cover WHU-Hi-LongKou imagery or labels. This repository does not redistribute the dataset.

The RSIDEA research group at Wuhan University holds the WHU-Hi dataset copyright. The group limits use to academic purposes and requires citation. See the [official WHU-Hi dataset page](https://rsidea.whu.edu.cn/resource_WHUHi_sharing.htm) for access instructions, terms and required references.
