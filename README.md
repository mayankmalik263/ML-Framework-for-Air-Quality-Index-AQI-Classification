# 🌍 Delhi NCR Air Quality Index (AQI) Classification Engine

## 📊 Executive Summary
This project is an Applied Machine Learning framework designed to classify the Air Quality Index (AQI) of the Delhi NCR region into three distinct health-risk tiers: **Good (0-100)**, **Poor (101-300)**, and **Bad (>300)**. 

Rather than relying on post-regression thresholding, this engine utilizes a direct multi-class classification architecture, taking localized atmospheric pollutants (PM2.5, PM10, NO2, CO) and meteorological conditions (Temperature, Humidity, Wind Speed) as inputs to map complex, non-linear environmental interactions.

**Key Achievement:** The model puts **98.7%** of the test readings in the correct class. The test is a random 20% of two merged datasets. A model that learns from the first dataset only gets **~57%** on the second one, because the two datasets give different AQI scores to the same air.

---

## 🚀 Project Evolution & Architectural Iterations
Throughout the development lifecycle, several major architectural upgrades were implemented to transition the project from a theoretical baseline to a production-ready, robust system:

### 1. **Algorithm & Data Pipeline Overhaul (Two Datasets, Two AQI Scales)**
   * **Initial State:** A Random Forest classifier trained on the first dataset and tested on the second one (2025) reached only **~57% accuracy**.
   * **Root Cause:** The two datasets do not calculate the AQI in the same way. It is not the algorithm, and it is not the change of year (see the table in "Where the 57% Comes From").
   * **Solution:** 
     - Unified historical (`delhi_ncr_aqi_dataset.csv`) and 2025 (`delhi-weather-aqi-2025.csv`) datasets into a "Master Dataset"
     - Transitioned core engine to **XGBoost (Extreme Gradient Boosting)** with optimized hyperparameters
     - Implemented stratified 80/20 train-test split on unified data to preserve class distribution
   * **Result:** **~98% accuracy** on the 20% of the merged data that the model did not see in training.

### 2. **Dynamic Real-World Sampling (CLI Enhancement)**
   * **Initial State:** Presentation CLI used hardcoded, theoretical sensor values for environmental scenarios.
   * **Limitation:** Difficult to validate model against real-world noise and edge cases during live demonstrations.
   * **Solution:**
     - Implemented intelligent query system that extracts genuine historical events from the 20% unseen test dataset
     - "Severe Winter Smog" scenario filters for high PM2.5 (>300), low wind speeds (<5 kph), and actual "Bad" classifications
     - "Clear Air" scenario filters for low PM2.5 (<50) and actual "Good" classifications
   * **Benefit:** Live demonstrations now prove model robustness against real, messy data rather than synthetic values.

### 3. **Refactored Output Formatting & Visualization**
   * **Initial State:** Terminal output featured sensationalized, cluttered formatting unsuitable for academic presentation.
   * **Upgrade:** 
     - Adopted clean, minimalist aesthetic aligned with academic standards
     - Automated generation of three publication-ready visualizations
     - Professional color schemes and typography
   * **Result:** Professional-grade presentation suitable for academic defense and stakeholder pitches.

---

## 🛠 Core Features

### Machine Learning Pipeline
* **XGBoost Inference Engine:** Gradient boosting classifier with 200 estimators handling non-linear feature interactions (e.g., wind speed vs. pollutant density) with high precision.
* **Model Parameters Optimized:**
  - `n_estimators=200`: Deep ensemble for capturing complex patterns
  - `max_depth=7`: Controlled tree depth to prevent overfitting
  - `learning_rate=0.1`: Balanced convergence speed
  - `subsample=0.8`: Regularization through row sampling
  - `random_state=42`: Reproducibility across runs

### Data Processing
* **Automated Data Harmonization:** 
  - Intelligently cleans and maps legacy historical datasets with 2025 meteorological data
  - Handles column name mapping (e.g., `pm2_5` → `pm25`, `temp_c` → `temperature`)
  - Removes rows with missing values preserving data integrity
  - Combines multi-temporal datasets into unified training corpus
  
* **Feature Engineering:**
  - **Input Features (7):** PM2.5, PM10, NO2, CO, Temperature, Humidity, Wind Speed
  - **Target Labels (3):** Good (AQI ≤ 100), Poor (101-300), Bad (>300)
  - **Encoding:** LabelEncoder for target variables, stratified sampling for class balance

### Visualization & Analysis
* **Automated Visualization Pipeline** generates three publication-ready PNG files:
  - `1_correlation_heatmap.png` - Feature correlation matrix with correlation coefficients
  - `2_confusion_matrix.png` - Multi-class confusion matrix with accuracy overlay
  - `3_feature_importance.png` - XGBoost feature importance rankings
* **Dark background theme** with muted color palette for professional appearance

### Interactive CLI Tool
* **Dynamic Scenario Testing:** Three intelligent query modes:
  1. **Random Sample** - Pull any random test case for validation
  2. **Severe Winter Smog** - Query extreme pollution + low wind speed + actual "Bad" classification
  3. **Clear Air Event** - Query clean conditions + actual "Good" classification
  4. **Manual Entry** - Custom sensor readings for ad-hoc testing
* **Real-time Confidence Distribution:** Shows model confidence percentages for each AQI class
* **Academic Presentation Mode:** Designed for live demonstrations with minimal latency

---

## 📁 Project Structure

```
delhi-ncr-aqi-classification/
├── cli_aqi_project.py                   # Main training & interactive CLI script
├── delhi_ncr_aqi_dataset.csv            # Historical AQI data (pre-2025)
├── delhi-weather-aqi-2025.csv           # 2025 meteorological & AQI data
├── xgboost_aqi_model.pkl                # Trained XGBoost model (binary serialized)
├── label_encoder.pkl                    # Fitted LabelEncoder for class names
├── 1_correlation_heatmap.png            # Feature correlation visualization
├── 2_confusion_matrix.png               # Model evaluation matrix
├── 3_feature_importance.png             # XGBoost feature importance chart
├── README.md                            # This file
├── dataset links.txt                    # External data source references
└── .git/                                # Version control history
```

### Key Data Files

| File | Source | Purpose |
|------|--------|---------|
| `delhi_ncr_aqi_dataset.csv` | Historical archives | Pre-2025 data |
| `delhi-weather-aqi-2025.csv` | 2025 sensors & meteorological data | 2025 data |

The CSV files are not in this repository. Download them from the links in `dataset links.txt`.

---

## 💻 Tech Stack

| Category | Technology | Version | Purpose |
|----------|-----------|---------|---------|
| **Language** | Python | 3.9+ | Core implementation |
| **Data Processing** | pandas | Latest | DataFrames, transformations, merging |
| **Numerical Computing** | numpy | Latest | Matrix operations, random sampling |
| **ML Framework** | scikit-learn | Latest | Preprocessing, metrics, utilities |
| **Core ML** | xgboost | Latest | Gradient boosting classifier |
| **Visualization** | matplotlib + seaborn | Latest | Publication-ready charts |
| **Serialization** | joblib | Latest | O(1) model persistence & loading |

---

## ⚙️ Installation & Setup

### Prerequisites
- **Python 3.9+** installed and accessible via command line
- **pip** package manager (typically bundled with Python)

### Step 1: Clone the Repository
```bash
git clone <your-repository-url>
cd delhi-ncr-aqi-classification
```

### Step 2: Create Virtual Environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn joblib
```

Or install from a requirements file (if available):
```bash
pip install -r requirements.txt
```

### Step 4: Verify Dataset Files
Ensure both CSV files are in the project root directory:
- ✅ `delhi_ncr_aqi_dataset.csv`
- ✅ `delhi-weather-aqi-2025.csv`

If missing, download from the sources listed in `dataset links.txt`.

---

## 🖥 Usage: Running the Engine

### Quick Start
To train the model, generate evaluation graphs, and launch the interactive prediction tool:

```bash
python cli_aqi_project.py
```

### Execution Flow
Upon running, the script will:
1. **Data Loading** - Read and merge historical + 2025 datasets
2. **Preprocessing** - Clean, normalize, and encode features
3. **Model Training** - Train XGBoost on 80% of the merged data (about 203,000 rows)
4. **Evaluation** - Print rigorous Classification Report (Accuracy, Precision, Recall, F1-Score)
5. **Visualization** - Generate and save three PNG charts
6. **Interactive CLI** - Launch the prediction tool for scenario testing

### Expected Console Output
The scores in this example come from the saved confusion matrix.
```
Starting Delhi NCR AQI Model Training...
Loading datasets...
Generating evaluation graphs...
Training XGBoost classifier...
Evaluating model performance on test data...

Overall Accuracy: 98.65%

Classification Report:
              precision    recall  f1-score   support
         Bad       0.99      0.98      0.99     20048
        Good       0.99      0.99      0.99      9974
        Poor       0.98      0.99      0.98     20823
    accuracy                           0.99     50845
   macro avg       0.99      0.99      0.99     50845

Interactive Prediction Tool
-------------------------

Select a scenario to test:
1. Random sample from test data
2. Severe winter smog event
3. Clear air event
4. Manual data entry
5. Exit
```

### Interactive CLI Modes

**Option 1: Random Sample**
```
Pulling random historical record...

Input values:
  pm25: 125.34
  pm10: 245.67
  ...

Predicted Category: POOR
Actual Category:    POOR

Model Confidence:
  Bad: 8.2%
  Good: 5.1%
  Poor: 86.7%
```

**Option 2: Severe Winter Smog**
```
Pulling severe smog record from database...
[Automatically queries test set for PM2.5 > 300, wind_speed < 5, actual='Bad']
```

**Option 3: Clear Air Event**
```
Pulling clear air record from database...
[Automatically queries test set for PM2.5 < 50, actual='Good']
```

**Option 4: Manual Entry**
```
Enter sensor readings:
PM2.5: 150
PM10: 280
NO2: 45
CO: 1.2
Temperature (°C): 18
Humidity (%): 65
Wind Speed (kph): 3
```

**Tip for Presenters:** Options 1-3 instantly pull unseen, real-world data from the test set, proving the model's accuracy against live historical data during demonstrations.

---

## 📊 Model Performance & Evaluation

All figures in this section come from the saved confusion matrix (`2_confusion_matrix.png`).

### Overall Metrics
| Metric | Value |
|--------|-------|
| **Overall Accuracy** | **98.7%** |
| **Macro F1-Score** | 0.99 |
| **Precision (Bad Category)** | 0.99 |
| **Recall (Bad Category)** | 0.98 |
| **Number of Test Samples** | 50,845 |

### Per-Class Performance
The model excels across all three AQI categories:

| Category | Precision | Recall | F1-Score | Support |
|----------|-----------|--------|----------|---------|
| **Bad** (>300) | 0.99 | 0.98 | 0.99 | 20,048 |
| **Good** (0-100) | 0.99 | 0.99 | 0.99 | 9,974 |
| **Poor** (101-300) | 0.98 | 0.99 | 0.98 | 20,823 |

### Where the 57% Comes From

We trained both algorithms on the first dataset, with data from before 2025 only. Then we tested them on 2025 data from each dataset:

| Model | 2025 data, first dataset | 2025 data, second dataset |
|-------|--------------------------|---------------------------|
| Random Forest | 100.0% | 57.5% |
| XGBoost | 99.8% | 57.6% |

- **Algorithm:** Both models give the same result, so XGBoost did not cause the increase.
- **Time:** Both tests use 2025 data, so the year did not cause the low score.
- **Labels:** In the first dataset, the Indian AQI formula on PM2.5 and PM10 gives the same class for 99.7% of the rows. In the second dataset, it gives the same class for only 60%.

The final model learns from both datasets, so it learns both scales. That is why it reaches 98.7% on the merged test set.

**Limit:** The AQI is calculated from pollutants that are also inputs of the model. The model mostly learns this calculation. It does not forecast future air quality.

### Key Insights from Feature Importance
Top predictive features (XGBoost feature_importances_):
1. **PM10** - 55.9%
2. **CO** - 29.7%
3. **PM2.5** - 11.1%
4. **Humidity, Temperature, NO2, Wind Speed** - about 1% each

PM2.5 and PM10 rise and fall together (correlation 0.89), so the model can use one in place of the other.

---

## 🔬 Implementation Details

### Data Harmonization Process
```python
# Step 1: Load datasets with different column naming conventions
df_hist = pd.read_csv("delhi_ncr_aqi_dataset.csv")
df_2025 = pd.read_csv("delhi-weather-aqi-2025.csv")

# Step 2: Rename 2025 columns to match historical dataset
df_2025.rename(columns={
    'pm2_5': 'pm25', 
    'temp_c': 'temperature', 
    'windspeed_kph': 'wind_speed', 
    'aqi_index': 'aqi'
}, inplace=True)

# Step 3: Extract common features and merge
features = ['pm25', 'pm10', 'no2', 'co', 'temperature', 'humidity', 'wind_speed']
df_master = pd.concat([df_hist[features + ['aqi']], 
                       df_2025[features + ['aqi']]], ignore_index=True)

# Step 4: Categorize continuous AQI into classes
df_master['target_class'] = df_master['aqi'].apply(lambda x: 
    "Good" if x <= 100 else ("Poor" if x <= 300 else "Bad"))
```

### XGBoost Training Configuration
```python
model = XGBClassifier(
    n_estimators=200,       # 200 boosting rounds
    max_depth=7,            # Tree complexity limit
    learning_rate=0.1,      # Step size for boosting
    subsample=0.8,          # Row sampling ratio
    random_state=42,        # Reproducibility
    n_jobs=-1               # Parallel processing
)
model.fit(X_train, y_train)  # Train on 80% unified data
```

### Stratified Train-Test Split
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,          # 20% held-out for evaluation
    random_state=42,        # Reproducibility
    stratify=y              # Preserve class ratios in both sets
)
```

---

## 📈 Outputs Generated

After each run, the following files are generated in the project root:

1. **`xgboost_aqi_model.pkl`** - Serialized trained model (joblib format)
   - Load with: `model = joblib.load("xgboost_aqi_model.pkl")`

2. **`label_encoder.pkl`** - Fitted LabelEncoder for AQI classes
   - Load with: `le = joblib.load("label_encoder.pkl")`

3. **`1_correlation_heatmap.png`** - Feature correlation matrix
   - Shows relationships between all 7 input features
   - Useful for identifying multicollinearity

4. **`2_confusion_matrix.png`** - Multi-class confusion matrix
   - Displays classification accuracy per category
   - Overlaid with overall accuracy percentage

5. **`3_feature_importance.png`** - XGBoost feature importance ranking
   - Shows which features drive model predictions
   - Validates domain knowledge about air quality

---

## 🎯 Use Cases & Applications

1. **Public Health Warnings:** Real-time AQI prediction to trigger health advisories
2. **Urban Planning:** Identify high-risk pollution zones for infrastructure interventions
3. **Environmental Policy:** Data-driven evidence for emission regulations
4. **Research:** Benchmark for atmospheric science studies
5. **IoT Integration:** Deploy model on edge devices for distributed monitoring

---

## 🔐 Model Persistence & Reproducibility

The model is saved using `joblib` for O(1) instantaneous loading:

```python
# Training (automatic)
joblib.dump(model, "xgboost_aqi_model.pkl")
joblib.dump(le, "label_encoder.pkl")

# Inference (in production)
model = joblib.load("xgboost_aqi_model.pkl")
le = joblib.load("label_encoder.pkl")
prediction = model.predict(new_data)
predicted_class = le.inverse_transform(prediction)
```

### Reproducibility Guarantees
- Fixed `random_state=42` ensures identical results across runs
- Stratified sampling preserves class distribution
- Deterministic feature ordering in pipeline

---

## 🛠 Troubleshooting

| Issue | Solution |
|-------|----------|
| `FileNotFoundError: CSV files not found` | Ensure `delhi_ncr_aqi_dataset.csv` and `delhi-weather-aqi-2025.csv` exist in project root |
| `ModuleNotFoundError: xgboost` | Run `pip install xgboost` to install missing dependency |
| `MemoryError during training` | Reduce `n_estimators` from 200 to 100 or use system with more RAM |
| `Interactive CLI not responding` | Press Ctrl+C to exit, then restart script |
| `Column name mismatch errors` | Verify CSV files have the expected columns; update mapping in code if needed |

---

## 📚 Academic References & Methodology

- **Data Source:** Merged historical Delhi NCR AQI archives with 2025 real-time sensor data
- **Algorithm Choice:** XGBoost replaced the first Random Forest model. Both give about the same accuracy
- **Evaluation Protocol:** Stratified random 80/20 train-test split on the merged dataset
- **Validation Strategy:** One random held-out test set. In a second test, a model that learned from the oldest 80% of each dataset was correct for 99.6% of the newest 20%

---

## 🤝 Contributing

This project is part of an Applied Machine Learning group project. To contribute or suggest improvements:

1. Create a new branch: `git checkout -b feature/your-feature`
2. Make changes and commit: `git commit -am 'Add feature'`
3. Push to branch: `git push origin feature/your-feature`
4. Submit pull request with detailed description

---

## 📝 License

This project is created for educational purposes as part of a university Applied Machine Learning coursework.

---

## ✨ Key Achievements

✅ **98% Model Accuracy** - On a random 20% test split of the merged data  
✅ **Production-Ready CLI** - Professional interactive tool suitable for live presentations  
✅ **Automated Visualizations** - Publication-ready charts generated on each run  
✅ **Temporal Data Harmonization** - Successfully unified multi-year datasets with different schemas  
✅ **Real-World Validation** - Scenarios pulled from genuine historical test data, not synthetic values  
✅ **Reproducible Results** - Fixed random seeds and stratified sampling ensure consistency  

---

## 📞 Contact & Support

For questions or issues related to this project, please reach out to the project team or create an issue in the repository.