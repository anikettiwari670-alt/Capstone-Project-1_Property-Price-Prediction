# Property Price Prediction

A machine-learning project that estimates residential property prices using property characteristics and geographic coordinates. The project combines exploratory data analysis, regression-model comparison, hyperparameter tuning, and a Streamlit interface for interactive predictions.

## Project Overview

The project uses a structured housing dataset with property attributes such as:

- Listing source (owner, dealer, or builder)
- Construction status
- RERA approval status
- Number of BHKs and BHK/RK type
- Built-up area in square feet
- Ready-to-move status
- Resale status
- Longitude and latitude

The target variable in the notebook is `TARGET(PRICE_IN_LACS)`, representing property price in lakhs.

**Dataset note:** The source CSV (`House Price.csv`) is not included in this repository. The notebook currently references a local Windows file path. You will need to obtain the dataset separately and update the path before rerunning the analysis.

## Project Workflow

The Jupyter notebook, `Capstone Project 1.ipynb`, covers the following steps:

1. **Data inspection and cleaning**
   - Review dataset dimensions, data types, unique values, and descriptive statistics.
   - Check missing values and duplicate records.
   - Remove 401 duplicate rows, as recorded in the notebook.

2. **Exploratory data analysis**
   - Explore numerical feature distributions using histograms and boxplots.
   - Examine correlations between numerical variables.
   - Identify potential outliers using the interquartile range (IQR) method.
   - Inspect feature skewness.

3. **Data preprocessing**
   - Apply the Yeo-Johnson Power Transformation to `SQUARE_FT` and `TARGET(PRICE_IN_LACS)`.
   - One-hot encode `POSTED_BY` and `BHK_OR_RK`.
   - Remove the `ADDRESS` column.
   - Split the data into training and testing sets (80:20).
   - Standardize the predictor variables using `StandardScaler`.

4. **Regression model comparison**

   The notebook evaluates:
   - Linear Regression
   - Decision Tree Regressor
   - Random Forest Regressor
   - Support Vector Regressor (SVR)
   - K-Nearest Neighbors Regressor
   - Gradient Boosting Regressor

5. **Model evaluation and tuning**
   - Compare training and testing MSE, RMSE, and R² scores.
   - Use GridSearchCV with 5-fold cross-validation to tune Decision Tree, Random Forest, and Gradient Boosting models.
   - Select the tuned Random Forest model as the final estimator.

6. **Model artifact creation**
   - Save the selected model, fitted scaler, and training feature-column order using Joblib.

## Streamlit Application

The repository includes `app.py`, an interactive Streamlit interface titled **AI Property Price Predictor**.

The app accepts the following inputs:

| Input | Description |
|---|---|
| Posted By | Owner, Dealer, or Builder |
| Under Construction | Whether construction is ongoing |
| RERA Approved | RERA approval status |
| Number of BHK | Number of bedrooms, hall, and kitchen |
| Type | BHK or RK |
| Square Feet | Property area |
| Ready To Move | Whether the property is ready for occupancy |
| Resale | Whether the property is a resale listing |
| Longitude and Latitude | Geographic coordinates |

The application encodes the inputs, aligns them with the model's expected feature columns, scales them with the saved scaler, and passes them to the trained regression model.

The app also contains a separate **Market Insights** tab. Its line chart currently uses randomly generated values; it is a demonstration chart, not verified market data.

## Repository Structure

```text
Capstone-Project-1_Property-Price-Prediction/
├── Capstone Project 1.ipynb
├── app.py
├── Property_Price_Prediction.pkl
├── Model_columns.pkl
├── Scaler.pkl
└── requirements.txt
```

| File | Purpose |
|---|---|
| `Capstone Project 1.ipynb` | Data analysis, preprocessing, model comparison, tuning, and artifact generation |
| `app.py` | Streamlit user interface for property-price predictions |
| `Property_Price_Prediction.pkl` | Serialized trained Random Forest model |
| `Model_columns.pkl` | Feature-column order expected by the model |
| `Scaler.pkl` | Fitted feature scaler |
| `requirements.txt` | Python dependencies for running the app |

## Installation

Clone the repository:

```bash
git clone https://github.com/anikettiwari670-alt/Capstone-Project-1_Property-Price-Prediction.git
cd Capstone-Project-1_Property-Price-Prediction
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\\Scripts\\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

From the repository's root directory, run:

```bash
streamlit run app.py
```

Streamlit will provide a local URL to open the application in your browser.

## Reproducing the Model

To rerun the analysis and regenerate the model artifacts:

1. Obtain the original housing dataset and place it in a local directory.
2. Open `Capstone Project 1.ipynb`.
3. Update the `pd.read_csv(...)` path to the location of your dataset.
4. Install the notebook dependencies if they are not already available:

   ```bash
   pip install matplotlib seaborn plotly
   ```

5. Execute the notebook cells in order. The final cells save the selected model, scaler, and feature-column list.

The notebook and app should use the same preprocessing logic and feature order.

## Important Limitations and Validation Notes

- **Target inverse transformation:** The notebook applies a Yeo-Johnson transformation to `TARGET(PRICE_IN_LACS)` before model training. The current Streamlit app does not apply the inverse transformation to the model prediction before displaying it as a price in lakhs. Therefore, the displayed value should not be treated as a reliable property-price estimate until this is corrected.
- **Displayed accuracy:** The app currently shows a fixed “92% Model Accuracy” value. This is hard-coded in the interface and is not established by the evaluation code as a validated accuracy metric. Regression performance should instead be reported using appropriate measures such as R², MAE, and RMSE, calculated on held-out data.
- **Coordinate input ranges:** The current app's longitude and latitude input bounds appear to be reversed. Validate and correct these ranges before relying on location inputs.
- **Market Insights chart:** The chart uses randomly generated values and does not represent actual real-estate market trends.
- **Dataset availability:** The CSV dataset is not included, so reproducing training requires obtaining the same dataset separately.
- **Serialized model files:** Only load Joblib/pickle artifacts from sources you trust.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Plotly
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

## Author

**Aniket Tiwari**

GitHub: [anikettiwari670-alt](https://github.com/anikettiwari670-alt)
