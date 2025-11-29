# Predict Customer Churn

- Project **Predict Customer Churn** of ML DevOps Engineer Nanodegree Udacity

## Project Description

This project implements a machine learning pipeline to predict customer churn for a bank. The goal is to identify customers who are likely to close their bank accounts, enabling the business to take proactive retention measures.

The pipeline includes:
1. **Data Import** - Loading customer data from CSV
2. **Exploratory Data Analysis (EDA)** - Generating visualizations for univariate and bivariate analysis
3. **Feature Engineering** - Encoding categorical variables and selecting relevant features
4. **Model Training** - Training both models with cross-validation
5. **Model Evaluation** - Generating classification reports, ROC curves, feature importance plots, and SHAP values
6. **Model Persistence** - Saving trained models for deployment

> Note: the project currently uses two classification models (``Random Forest Classifier`` and ``Logistic Regression``):

## Files and Data Description

The central entrypoint for the project is the `churn_library.py` file that contains all the core library functions for the ML pipeline. It moreover includes a `main()` function that can be executed directly to run the complete workflow.

The `bank_data.csv` contains customer information with the following key features:
- **Target Variable**: `Attrition_Flag` (Existing Customer / Attrited Customer)
- **Categorical Features**: Gender, Education_Level, Marital_Status, Income_Category, Card_Category
- **Quantitative Features**: Customer_Age, Dependent_count, Months_on_book, Total_Relationship_Count, Credit_Limit, Total_Trans_Amt, Total_Trans_Ct, Avg_Utilization_Ratio, and more

The following structure gives an overview and a short description of the additional files included in the project.

```
predict_customer_churn/
├── churn_library.py                   # Main library with all pipeline functions
├── churn_script_logging_and_tests.py  # Test suite
├── requirements.txt                   # Python dependencies
├── data/
│   └── bank_data.csv                  # Customer data (10,127 records)
├── images/                            # All generated visualizations
│   ├── eda/                           # Exploratory data analysis plots (distributions, correlations)
│   └── results/                       # Model evaluation plots (classification reports, ROC curves, feature importance, SHAP)
├── models/                            # Saved trained models (.pkl files)
└── logs/                              # Execution logs with timestamps
```

## Running Files

Please ensure to have a running ``python`` interpreter on your system.

```bash
python --version
```

In order to keep your host system clean, you can create a virtual environment for execution

```bash
python -m venv myvenv
```

Afterwards you can activate the environment

```bash
source myvenv/bin/activate
```

> Note: If you are running on windows you need to call ``myvenv\Scripts\Activate.ps1``

Install the needed dependencies from the requirements.txt file (you can also choose the specific file based on your python version).

```bash
(myvenv) pip install -r requirements.txt
```

> Note: If you are running inside your enterprise environment use the ``--index-url`` flag to determine your enterprise pypi remote

Execute the churn prediction pipeline:

```bash
python churn_library.py
```

The script generated the EDA visualizations under ``images/eda``

   - Churn distribution histogram (univariate quantitative)
   - Customer age distribution (univariate quantitative)
   - Marital status distribution (univariate categorical)
   - Total transaction count distribution (univariate quantitative with KDE)
   - Feature correlation heatmap (bivariate)

It save the model evaluation plots under `images/results/`

   - Classification reports for both models
   - ROC curve comparison
   - Feature importance plot
   - SHAP summary plot (model interpretability)

The trained models are saved under `models/`
   - `rfc_model.pkl` - Random Forest model
   - `logistic_model.pkl` - Logistic Regression model

All execution steps are captured under `logs/` with timestamps

### Running Tests and check code quality

Run pylint to check code quality:

```bash
pylint churn_library.py
```

Format code with autopep8:

```bash
autopep8 --in-place --aggressive --aggressive churn_library.py
```

Run the test suite to validate all functions:

```bash
python churn_script_logging_and_tests.py
```

Alternative, you can also use ``pytest`` for test execution

```bash
pytest churn_script_logging_and_tests.py -v
```

## Author

Julius Pravtchev  
November 2025
