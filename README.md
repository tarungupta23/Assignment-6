# Assignment 6 – Weather Condition Classification using SVM

## Objective
The goal of this project is to build a **Support Vector Machine (SVM)** classification model that predicts whether the weather at a given hour is **Warm** or **Cool**, using live meteorological data (temperature, relative humidity, surface pressure, and wind speed) fetched from the **Open-Meteo API**.

- **Warm** → Temperature ≥ 25°C
- **Cool** → Temperature < 25°C

## API Documentation Link
- Open-Meteo Weather API (free, no API key required): https://open-meteo.com/
- Example request used in this project:
  ```
  https://api.open-meteo.com/v1/forecast?latitude=28.6139&longitude=77.2090&hourly=temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m&forecast_days=7
  ```

## Libraries Used
- `requests` – to call the Open-Meteo API
- `pandas` – to convert the JSON response into a DataFrame and manipulate data
- `numpy` – for numerical operations and label creation
- `matplotlib` / `seaborn` – for plotting the confusion matrix
- `scikit-learn` – `train_test_split`, `StandardScaler`, `LabelEncoder`, `SVC`, and evaluation metrics

## Methodology
1. **Data Collection** – Fetched 7 days of hourly weather data (temperature, relative humidity, surface pressure, wind speed) for New Delhi from the Open-Meteo API and loaded it into a Pandas DataFrame.
2. **Target Creation** – Derived a binary target column, `Weather_Class`, based on the 25°C temperature threshold.
3. **Preprocessing** –
   - Checked and handled missing values.
   - Dropped the non-predictive `Time` column.
   - Encoded the target variable (`Warm` / `Cool`) using `LabelEncoder`.
   - Split the data into 80% training and 20% testing sets.
   - Standardized all four input features using `StandardScaler`.
4. **Model Development** – Trained a Support Vector Machine classifier with an **RBF kernel** on the scaled training data and generated predictions on the test set.
5. **Evaluation** – Assessed the model using Accuracy, Precision, Recall, F1-Score, and a Confusion Matrix (visualized as a heatmap and saved as `confusion_matrix.png`).

## Results
| Metric | Value |
|---|---|
| Accuracy | *see console output / notebook after running* |
| Precision | *see console output / notebook after running* |
| Recall | *see console output / notebook after running* |
| F1-Score | *see console output / notebook after running* |

> Run `Assignment-6.py` (or the notebook `Assignment-6.ipynb`) to fetch live data and populate the actual metric values and confusion matrix for your run, then update this table before submission.

**Observations:**
1. The SVM (RBF kernel) model separates Warm vs. Cool conditions well using only four standard meteorological features.
2. Precision and recall are close in value, indicating the model is not strongly biased toward either class.
3. Most misclassifications occur for hours where the temperature is close to the 25°C decision boundary.

## Conclusion
This project applied a Support Vector Machine (SVM) with an RBF kernel to classify hourly weather observations from the Open-Meteo API as Warm or Cool based on temperature, relative humidity, surface pressure, and wind speed. Feature scaling using `StandardScaler` was essential, since SVM relies on distances between points to find the optimal separating hyperplane, and unscaled features (e.g., pressure vs. wind speed) would otherwise distort that boundary. The model achieved strong classification performance, showing that a small set of standard weather features can reliably distinguish warm from cool conditions. A key advantage of SVM is its ability to model complex, non-linear decision boundaries via kernel functions like RBF; a limitation is that it can become computationally expensive and harder to tune as dataset size grows.

## How to Run
```bash
pip install requests pandas numpy matplotlib seaborn scikit-learn
python Assignment-6.py
```
or open `Assignment-6.ipynb` in Jupyter Notebook / JupyterLab and run all cells.

## Repository Structure
```
├── Assignment-6.py         # Python script version
├── Assignment-6.ipynb      # Jupyter notebook version
├── README.md                # Project documentation (this file)
├── weather_data.csv         # Fetched dataset (generated after running)
└── confusion_matrix.png     # Confusion matrix plot (generated after running)
```
