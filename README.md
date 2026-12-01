# IE 643 Programming Challenge

- **Roll No.:** 24B0067
- **Name:** Stuti Mahajan
- **Kaggle username:** `<gourimahajan>`
- **Best leaderboard score:** 0.6562553 (final submission)

## 1. What this folder contains

```
24B0067_IE643_Programming_Challenge/
├── readme.md                      
├── report.pdf                    
├── requirements.txt              
├── code/
│   └── final_pipeline_1.py          
├── checkpoints/                  
├── submission.csv         
```

## 2. The approach in short

1. Use only the **1284 labeled** training rows. The 792 unlabeled rows were tried (pseudo-labeling) and did not help. The supplementary data was studied but is not used in the final model (it exists only for training samples).
2. Standardize the 768 features (scaler fitted on the training part of each fold only).
3. Train a small **MLP**: 768 → 512 → 256 → 11, with BatchNorm, ReLU and Dropout (0.3).
4. Loss: cross-entropy with **label smoothing (0.1)** and **class weights** (weight = 1 / class count, so rare classes count more).
5. Training: AdamW, 60 epochs, cosine learning-rate schedule, a little random noise added to the inputs (helps with deformed samples).
6. Train **15 models** (3 random seeds × 5 stratified folds) and average their predicted probabilities.
7. Final small step: divide the averaged probabilities by `class_frequency ** 0.5`, then take the largest, which gives rare classes a bit more chance.


## 3. How to run (in this order)

### Step 0: install
Python 3.9 or newer, then:
```
pip install -r requirements.txt
```
(numpy, pandas, scikit-learn, torch). A GPU is not needed, the script runs on CPU in a few minutes.

### Step 1: put the data in a folder
Put the competition files `Train_Data.csv` and `Test_Data.csv` in one folder, for example `data/`.
(`Supplementary_Data.csv` is not needed: the final model does not use it.)

### Step 2: run the final pipeline (data processing + training + checkpoints + submission, all in one script)
```
python code/final_pipeline.py --data_dir data --out_dir final_run
```
On Google Colab (after mounting Drive):
```
!python final_pipeline.py --data_dir "/content/drive/MyDrive/IE643_Challenge/data" --out_dir "/content/drive/MyDrive/IE643_Challenge/final_run"
```
The script does these things in order :
data loading and pre-processing → model and loss definition → training of 15 models → saving checkpoints → validation scores → test prediction and `submission.csv`.

### Step 3: collect the results
The script writes into `final_run/`:
- `submission.csv`: the predictions (`ID,Label`, 490 rows, integer labels)
- `checkpoints/`: the 15 trained models (`mlp_seed{S}_fold{K}.pt`) and their scalers (`scaler_seed{S}_fold{K}.pkl`)
- `oof_probs.npy`, `test_probs.npy`: averaged probabilities (validation and test)

It also prints cross-validation scores, which should be close to:

| | Accuracy | Balanced accuracy |
|---|---|---|
| Without the class-balance step | about 0.78 | about 0.70 |
| With the class-balance step (final) | about 0.73 | about 0.70 |

### How to get predictions from the saved checkpoints without retraining
Each model `mlp_seedS_foldK.pt` is the `state_dict` of the `MLP` class in `final_pipeline.py`, and `scaler_seedS_foldK.pkl` is the matching `StandardScaler`. To predict: scale the test features with the scaler, run the model in `eval()` mode, take the softmax, average over all 15 models, divide by `class_frequency ** 0.5` and take the largest. 

### Settings you can change
`--seeds 0 1 2` (random seeds) and `--adjust_power 0.5` (use `0` to switch the last step off).

## 4. The experiments

The experiments that led to the final model (baseline, pseudo-labeling, first ensemble, class-weight sweep, class-balance sweep) were run in Colab. It is not needed to reproduce the final result. The data checks and the supplementary-data experiments were quick scikit-learn runs.

## 5. Results

| Version | What changed | Kaggle score |
|---|---|---|
| v1 | 15-model ensemble, class weights 1/√count | 0.5942176 |
| v3 | class weights 1/count | 0.6404621 |
| **v4 (final)** | v3 + class-balance step (a = 0.5) | **0.6562553** |
| extra check | same, but a = 0.4 | 0.6562553 |
| extra check | same, but a = 0.6 | 0.6411704 |

## 6. Reproducibility notes

- Random seeds are fixed (0, 1, 2), so a rerun gives almost the same numbers (a rerun on Colab CPU gave the same CV scores and the same test class counts).
- Small differences can still appear on another machine or another PyTorch version, so a few test predictions may change.
- `submission.csv` is the exact file that gave the 0.6562553 score.
