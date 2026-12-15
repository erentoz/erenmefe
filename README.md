# Group 6: Bike Rental Demand Prediction

**Course:** RAI2117307 Deep Learning Applications (Fall 2026–2027)  
**Institution:** Istanbul Medipol University, Vocational School – Robotics and Artificial Intelligence  

## Group Members
* Mehmet Efe GÖRGÜLÜ – VJ250001
* Eren TOZ – VJ250009

## Project Overview
This project predicts hourly bike rental demand (`cnt`) in Washington, D.C. using a PyTorch neural network trained on weather, seasonal, and time features.

## Dataset
* **Source:** Bike Sharing Dataset (Hourly) – UCI Machine Learning Repository (ID: 275)
* **Size:** 17,379 hourly records (2011–2012), 0 missing values
* **Features Used (12):** `season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`
* **Dropped Columns:** `casual` and `registered` (sum up to target `cnt` — dropped to prevent data leakage), `instant` (row ID), and `dteday` (raw date string)
* **Data Split & Scaling:** 70% Train (12,165) / 15% Validation (2,607) / 15% Test (2,607), scaled with `StandardScaler` fit only on the training set.

## Models Compared
* **Baseline Model:** 1 hidden layer (`12 → 32 → 1`) with `ReLU`, trained for 40 epochs using `MSELoss` and `Adam` (`lr = 0.003`).
* **Improved Model:** 3 hidden layers (`12 → 128 → 64 → 32 → 1`) with `BatchNorm1d`, `ReLU`, and `Dropout(0.1)`, trained for 100 epochs using `MSELoss` and `Adam` (`lr = 0.005`).

## Final Results (Unseen Test Set)
| Model | Validation MAE | Validation R² | Test MAE | Test R² |
| :--- | :---: | :---: | :---: | :---: |
| Baseline Model | 102.10 | 0.4160 | 98.50 | 0.4139 |
| **Improved Model** | **40.10** | **0.8772** | **39.17** | **0.8793** |

*The improved model reduced test MAE by ~60% and reached an R² of **0.8793**, surpassing the project guideline of 0.85 without overfitting.*

## Repository Contents
* `Group6_Bike_Sharing.ipynb` – Complete Colab notebook (Steps 1–9, runs top to bottom without errors)
* `Group6_Bike_Sharing_Slides.pdf` – Week 14 presentation slides
* `README.md` – Project summary and final results
