# SAIL-Net

Dataset and MATLAB code of the article:

> **A Digital Twin-Assisted Semantic AI Framework for Indoor Localization Using Ray-Based Distance and Semantic Fusion**

SAIL-Net estimates the 2D position of an agent in a building from eight horizontal rays. Each ray provides a distance and the semantic label of the object that it hits (wall, door, obstacle, etc.). The data were generated in a simulated house in Unity.

## Repository content

| File | Content |
|---|---|
| `run_SAILNet_v3.m` | Complete code: data loading, heading alignment, SAIL-Net, baselines, ablation study, spatially blocked validation, and robustness tests |
| `semantic_localization_dataset.csv` | 1500 samples: position, heading, eight distances, and eight labels |
| `semantic_localization_dataset_meta.csv` | Area of the house and revisit flag of each sample |
| `reported_results/metrics.csv` | Results reported in the article, for each model and each fold |
| `reported_results/robustness.csv` | RMSE with distance noise, wrong or missing labels, and wrong headings |

## Requirements

- MATLAB R2023a or later (`selfAttentionLayer` is used in one ablation variant)
- Deep Learning Toolbox
- Statistics and Machine Learning Toolbox

No GPU is required.

## How to reproduce the results

1. Download the repository and keep the code and the two dataset files in the same folder.
2. In MATLAB, open this folder and run:

```matlab
run_SAILNet_v3
```

3. The script creates a folder `results_v3` that contains:
   - `metrics.csv`, to be compared with `reported_results/metrics.csv`
   - `robustness.csv`, to be compared with `reported_results/robustness.csv`
   - `resume.txt`, a text summary
   - `all_results_v3.mat`, with the predictions, the folds, and the configuration

The full run took about one hour on a desktop CPU. It can be interrupted and restarted: the models that are already trained are read from `results_v3/parts`. If you change a parameter, delete the folder `results_v3` first.

The random seeds are fixed. Small differences may still appear with another MATLAB version or another processor. The inference times depend on the computer.

## Dataset

`semantic_localization_dataset.csv` (1500 rows, 1432 distinct positions):

| Column | Description |
|---|---|
| `time` | Acquisition time (s), not used by the models |
| `gt_x`, `gt_z` | Ground-truth position (m), the target of the regression |
| `yaw` | Heading of the agent: 0, 90, 180, or 270 degrees |
| `d_0` to `d_7` | Distance measured by each ray (m), limited to 10 m |
| `tag_0` to `tag_7` | Label of the object hit by each ray; `None` means that nothing was hit |

Ray `i` is emitted at the azimuth `yaw + 45*i` degrees.

`semantic_localization_dataset_meta.csv` gives, for each row, the name of the RGB frame, the area of the house, and a flag for revisited positions. The RGB frames are not used by the models and are not included.

| Area | Samples |
|---|---|
| Outdoor Patio | 405 |
| Living Room | 335 |
| Kitchen | 270 |
| Master Bedroom | 217 |
| Secondary Bedroom | 165 |
| Bathroom | 108 |

## Method

1. **Input:** 8 distances divided by 10 m and 8 one-hot vectors of 11 classes, i.e., 96 values. `None` is encoded by a zero vector.
2. **Heading alignment:** the rays are reordered with the heading of the agent, so that each input position always corresponds to the same direction in the building. The heading is not an input of the network.
3. **Network:** three parallel fully connected branches (128 units each), projection to 128 units with layer normalization, squeeze-and-excitation block, and regression head (124,562 parameters).
4. **Training:** Adam, 200 epochs, batch size 64, initial learning rate 0.001 multiplied by 0.3 every 50 epochs, dropout 0.3.

## Evaluation protocols

- **Random folds:** five folds grouped by position and stratified by area and heading. Samples recorded at the same position are always in the same fold.
- **Spatially blocked folds:** five folds made of 1 m cells. The test cells contain no training sample.

## Main results

RMSE in meters, with heading alignment (without alignment in parentheses):

| Model | Random folds | Spatially blocked folds |
|---|---|---|
| SAIL-Net | **0.168** (0.633) | 0.571 (1.274) |
| CNN | 0.198 (0.499) | **0.514** (1.126) |
| LSBoost | 0.227 (0.873) | 0.737 (1.655) |
| Random Forest | 0.244 (1.040) | 0.889 (1.753) |
| kNN | 0.254 (0.779) | 0.931 (1.334) |
| LSTM | 0.362 (0.951) | 0.682 (1.390) |

The heading alignment improves all models in both protocols. All data come from one simulated house, so these results do not measure the performance in other buildings or with physical sensors.

## Correspondence with the code

| Part of the article | Function in `run_SAILNet_v3.m` |
|---|---|
| Heading alignment | `prepare` |
| SAIL-Net and ablation variants | `sailGraph` |
| Training parameters | `netOptions` |
| Baselines | `trainModel` |
| Random folds | `makeFolds` |
| Spatially blocked folds | `makeBlockFolds` |
| Noise, label errors, and heading errors | `robustness` |

## Contact

For any question, please open an issue in this repository.
