# PriceWise — California House Price Prediction

PriceWise is a machine learning web application that predicts California house prices using a trained Random Forest Regressor.

The application is built with Python and Streamlit. Users can adjust housing features, get price predictions, visualize the price distribution, and compare two houses side by side.

## Features

- Predict California house prices using a trained Random Forest model.
- Adjust all 8 input features using interactive sliders.
- Compare the predicted prices of two houses side by side.
- Display the price difference between two houses.
- Visualize the California house price distribution with prediction markers.
- Validate user inputs before making predictions.
- Display a warning when bedrooms exceed rooms.
- Handle missing model files with a clear error message.
- Load the trained model efficiently using Streamlit caching.

## Machine Learning Model

**Model:** Random Forest Regressor

**Dataset:** California Housing Dataset

**Target variable:** `MedHouseVal`

The model uses the following 8 features:

| Feature | Description |
|---|---|
| MedInc | Median income in the area |
| HouseAge | Median house age |
| AveRooms | Average number of rooms |
| AveBedrms | Average number of bedrooms |
| Population | Block group population |
| AveOccup | Average number of household members |
| Latitude | Geographic latitude |
| Longitude | Geographic longitude |

The target values are expressed in units of $100,000. Predictions are multiplied by 100,000 to display estimated prices in dollars.

## Model Performance

The Random Forest model achieved the following results:

| Metric | Value |
|---|---:|
| Cross-validation MAE | 0.3480 |
| Test MAE | 0.3459 |

The MAE values are expressed in units of $100,000.

## Project Structure

```text
PriceWise2/
│
├── app.py
├── price_model.joblib
├── requirements.txt
├── README.md
│
├── PriceWise_Week2_Better_Models.ipynb
└── test_saved_model.ipynb
```

## Installation and Usage

1. Clone the repository:

```bash
git clone https://github.com/miiakiim/PriceWise2.git
```

2. Navigate to the project directory:

```bash
cd PriceWise2
```

3. Install the required dependencies:

```bash
py -m pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

5. Open the local URL displayed in your terminal.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit

## Testing

The application was tested with five different input combinations, including typical, low-income, high-income, low-feature-value, and extreme-value scenarios.

| Test | Scenario | Predicted Price |
|---|---|---:|
| 1 | Typical input | $142,820.40 |
| 2 | Low-income area | $53,679.42 |
| 3 | High-income area | $467,310.81 |
| 4 | Low feature values | $278,471.53 |
| 5 | Extreme feature values | $342,527.83 |

Additional tests included:

- Comparing the app's prediction with the saved model's prediction in the original notebook.
- Checking input validation for impossible bedroom-to-room combinations.
- Testing the application when the model file is missing.
- Testing single-house prediction and two-house comparison modes.

## Limitations

- Predictions are estimates based on historical California housing data.
- The model may produce unexpected results for unusual combinations of input features.
- Average room and bedroom features describe geographic block groups, not individual houses.
- The model is intended for educational and demonstration purposes, not real estate valuation.

## Author
GitHub: [@miiakiim](https://github.com/miiakiim)
