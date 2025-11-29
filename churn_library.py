'''
Customer Churn Prediction Library

This module provides functions for predicting customer churn using machine learning.
It includes data import, exploratory data analysis (EDA), feature engineering,
model training (Random Forest and Logistic Regression), and result visualization.

Author: Julius Pravtchev
Date: November 2025
'''

# import libraries
import os
import sys
import time
import logging
import traceback

import shap
import joblib

import numpy             as np
import pandas            as pd
import seaborn           as sns#; sns.set()
import matplotlib.pyplot as plt

from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble        import RandomForestClassifier
from sklearn.linear_model    import LogisticRegression


# Handle sklearn version compatibility
try:
    from sklearn.metrics import plot_roc_curve, classification_report
    USE_LEGACY_ROC = True
except ImportError:
    from sklearn.metrics import RocCurveDisplay, classification_report
    USE_LEGACY_ROC = False


# set importan environment variables
os.environ['QT_QPA_PLATFORM']='offscreen'

# Global constants
SCRIPT_DIR: str = os.path.dirname(os.path.abspath(__file__))
DATA_DIR: str   = os.path.join(SCRIPT_DIR, 'data')
IMAGE_DIR: str  = os.path.join(SCRIPT_DIR, 'images')
LOG_DIR: str    = os.path.join(SCRIPT_DIR, 'logs')
MODELS_DIR: str = os.path.join(SCRIPT_DIR, 'models')

CAT_COLUMNS: list = [
    'Gender',
    'Education_Level',
    'Marital_Status',
    'Income_Category',
    'Card_Category'                
]

QUANT_COLUMNS: list = [
    'Customer_Age',
    'Dependent_count', 
    'Months_on_book',
    'Total_Relationship_Count', 
    'Months_Inactive_12_mon',
    'Contacts_Count_12_mon', 
    'Credit_Limit', 
    'Total_Revolving_Bal',
    'Avg_Open_To_Buy', 
    'Total_Amt_Chng_Q4_Q1', 
    'Total_Trans_Amt',
    'Total_Trans_Ct', 
    'Total_Ct_Chng_Q4_Q1', 
    'Avg_Utilization_Ratio'
]

# =======================================
# functions

def import_data(pth: str) -> pd.DataFrame:
    '''
    returns dataframe for the csv found at pth

    input:
            pth: a path to the csv
    output:
            df: pandas dataframe
    '''
    # Use absolute path if relative path provided
    if not os.path.isfile(pth):
        raise FileNotFoundError(f"Could not find file '{pth}'.")

    return pd.read_csv(pth)


def perform_eda(
        df: pd.DataFrame,
        logger: logging.Logger = None) -> None:
    '''
    perform eda on df and save figures to images folder
    input:
            df: pandas dataframe

    output:
            None
    '''

    def _save_plot(
            title: str,
            filename: str,
            x_label: str = None,
            y_label: str = None,
            logger: logging.Logger = None):
        '''
        Helper function to save plots with consistent formatting.

        input:
                title: plot title
                filename: path where the plot should be saved
                x_label: x-axis label (optional)
                y_label: y-axis label (optional)
        output:
                None
        '''
        # Check if file already exists and delete it
        if os.path.isfile(filename):
            os.remove(filename)
            if logger:
                logger.warning("File '%s' already existed and was deleted", filename)

        plt.title(title)
        if x_label:
            plt.xlabel(x_label)
        if y_label:
            plt.ylabel(y_label)
        plt.savefig(filename)
        plt.close()

        if logger:
            logger.info("Saved plot: '%s'", filename)
    # variables
    eda_dir: str = os.path.join(IMAGE_DIR, 'eda')

    # Create images directory if it doesn't exist
    os.makedirs(IMAGE_DIR, exist_ok=True)
    os.makedirs(eda_dir, exist_ok=True)

    # Churn distribution
    plt.figure(figsize=(20, 10))
    df['Churn'].hist()
    _save_plot(
        title='Churn Distribution',
        filename=os.path.join(eda_dir, 'churn_distribution.png'),
        x_label='Churn',
        y_label='Frequency',
        logger=logger
    )

    # Customer age distribution
    plt.figure(figsize=(20, 10))
    df['Customer_Age'].hist()
    _save_plot(
        title='Customer Age Distribution',
        filename=os.path.join(eda_dir, 'customer_age_distribution.png'),
        x_label='Age',
        y_label='Frequency',
        logger=logger
    )

    # Marital status distribution
    plt.figure(figsize=(20, 10))
    df.Marital_Status.value_counts(normalize=True).plot(kind='bar')
    _save_plot(
        title='Marital Status Distribution',
        filename=os.path.join(eda_dir, 'marital_status_distribution.png'),
        x_label='Marital Status',
        y_label='Normalized Count',
        logger=logger
    )

    # Total transaction count distribution
    plt.figure(figsize=(20, 10))
    sns.histplot(df['Total_Trans_Ct'], stat='density', kde=True)
    _save_plot(
        title='Total Transaction Count Distribution',
        filename=os.path.join(eda_dir, 'total_transaction_distribution.png'),
        x_label='Total Transaction Count',
        y_label='Density',
        logger=logger
    )

    # Correlation heatmap (only numeric columns)
    plt.figure(figsize=(20, 10))
    sns.heatmap(df.corr(numeric_only=True), annot=False, cmap='Dark2_r', linewidths=2)
    _save_plot(
        title='Feature Correlation Heatmap',
        filename=os.path.join(eda_dir, 'heatmap.png'),
        logger=logger
    )


def encoder_helper(
        df: pd.DataFrame,
        lst_to_encode: list,
        response: str) -> pd.DataFrame:
    '''
    helper function to turn each categorical column into a new column with
    propotion of churn for each category - associated with cell 15 from the notebook

    input:
            df: pandas dataframe
            lst_to_encode: list of columns that should be encoded
            response: string of response name [optional argument that could 
                      be used for naming variables or index y column]

    output:
            df: pandas dataframe with new columns for
    '''

    # Iterate through each categorical column
    for entry in lst_to_encode:
        # Create a list to store encoded values
        encoded_list: list = []

        # Calculate mean of response variable for each category (numeric_only
        # to avoid errors with string columns)
        groups = df.groupby(entry).mean(numeric_only=True)[response]

        # Map each value to its corresponding mean
        for val in df[entry]:
            encoded_list.append(groups.loc[val])

        # Create new column with encoded values
        df[f'{entry}_{response}'] = encoded_list

    return df


def perform_feature_engineering(
        df: pd.DataFrame,
        response: str):
    '''
    Performs feature engineering by selecting relevant columns and splitting data.

    input:
              df: pandas dataframe
              response: string of response name [optional argument 
                        that could be used for naming variables or index y column]

    output:
              X_train: X training data
              X_test: X testing data
              y_train: y training data
              y_test: y testing data
    '''

    # Create target variable
    y: pd.Series = df[response]

    # Create feature matrix
    x_matrix: pd.DataFrame = pd.DataFrame()

    # Define columns to keep for features (quantitative + encoded categorical)
    keep_cols: list = QUANT_COLUMNS + [f'{cat}_Churn' for cat in CAT_COLUMNS]

    # Select features
    x_matrix[keep_cols] = df[keep_cols]

    # Perform train-test split
    x_train, x_test, y_train, y_test = train_test_split(
        x_matrix, y, test_size=0.3, random_state=42
    )

    return x_train, x_test, y_train, y_test

def _save_classification_reports(y_train: pd.Series,
                                y_test: pd.Series,
                                y_train_preds_lr: np.ndarray,
                                y_train_preds_rf: np.ndarray,
                                y_test_preds_lr: np.ndarray,
                                y_test_preds_rf: np.ndarray,
                                logger: logging.Logger):
    '''
    produces classification report for training and testing results and stores report as image
    in images folder
    input:
            y_train: training response values
            y_test:  test response values
            y_train_preds_lr: training predictions from logistic regression
            y_train_preds_rf: training predictions from random forest
            y_test_preds_lr: test predictions from logistic regression
            y_test_preds_rf: test predictions from random forest

    output:
             None
    '''

    def _save_report(model_name: str,
                     y_train,
                     y_test,
                     y_train_preds,
                     y_test_preds,
                     output_file: str):
        '''
        Helper function to create and save classification report image.
        
        input:
                model_name: name of the model (e.g., 'Random Forest', 'Logistic Regression')
                y_train: training response values
                y_test: test response values
                y_train_preds: training predictions
                y_test_preds: test predictions
                output_file: path to save the report image
        output:
                None
        '''
        # Print scores to console
        if logger:
            logger.info("%s Results:", model_name)
            logger.info("Test Results:\n" + classification_report(y_test, y_test_preds))
            logger.info("Train Results:\n" + classification_report(y_train, y_train_preds))
            logger.info("Saving classification report \"%s\".", output_file)

        plt.rc('figure', figsize=(5, 5))
        plt.text(0.01,
                 1.25,
                 str(f'{model_name} Train'),
                 {'fontsize': 10},
                 fontproperties='monospace')
        plt.text(0.01,
                 0.05,
                 str(classification_report(y_test, y_test_preds)),
                 {'fontsize': 10},
                 fontproperties='monospace')
        plt.text(0.01,
                 0.6,
                 str(f'{model_name} Test'),
                 {'fontsize': 10},
                 fontproperties='monospace')
        plt.text(0.01,
                 0.7,
                 str(classification_report(y_train, y_train_preds)),
                 {'fontsize': 10},
                 fontproperties='monospace')
        plt.axis('off')
        plt.savefig(output_file)
        plt.close()

    # Create images directory if it doesn't exist
    results_dir: str = os.path.join(IMAGE_DIR, 'results')
    os.makedirs(results_dir, exist_ok=True)

    # Random Forest classification report
    _save_report(
        'Random Forest',
        y_train,
        y_test,
        y_train_preds_rf,
        y_test_preds_rf,
        os.path.join(results_dir, 'rf_classification_report.png')
    )

    # Logistic Regression classification report
    _save_report(
        'Logistic Regression',
        y_train,
        y_test,
        y_train_preds_lr,
        y_test_preds_lr,
        os.path.join(results_dir, 'lr_classification_report.png')
    )

    if logger:
        logger.info("Classification reports saved to %s", results_dir)


def _save_roc_curves(
        rfc_model,
        lrc_model,
        x_test,
        y_test,
        logger: logging.Logger = None):
    '''
    Creates and saves ROC curve comparison plot for Random Forest and Logistic Regression models.

    input:
            rfc_model: trained Random Forest model
            lrc_model: trained Logistic Regression model
            x_test: test features
            y_test: test response values
            logger: logger instance
    output:
            None
    '''
    results_dir: str = os.path.join(IMAGE_DIR, 'results')
    os.makedirs(results_dir, exist_ok=True)

    plt.figure(figsize=(15, 8))
    ax = plt.gca()

    if USE_LEGACY_ROC:
        # For scikit-learn < 1.2
        plot_roc_curve(rfc_model, x_test, y_test, ax=ax, alpha=0.8)
        plot_roc_curve(lrc_model, x_test, y_test, ax=ax, alpha=0.8)
    else:
        # For scikit-learn >= 1.2
        RocCurveDisplay.from_estimator(
            rfc_model, x_test, y_test, ax=ax, alpha=0.8, name='Random Forest')
        RocCurveDisplay.from_estimator(
            lrc_model, x_test, y_test, ax=ax, alpha=0.8, name='Logistic Regression')

    output_file: str = os.path.join(results_dir, 'roc_curve_comparison.png')
    plt.savefig(output_file)
    plt.close()

    if logger:
        logger.info("ROC curve comparison saved to %s", output_file)


def _feature_importance_plot(
        model,
        x_data,
        output_pth,
        logger: logging.Logger = None):
    '''
    creates and stores the feature importances in pth
    input:
            model: model object containing feature_importances_
            X_data: pandas dataframe of X values
            output_pth: path to store the figure
            logger: logger instance

    output:
             None
    '''

    # Calculate feature importances
    importances = model.feature_importances_

    # Sort feature importances in descending order
    indices = np.argsort(importances)[::-1]

    # Rearrange feature names so they match the sorted feature importances
    names = [x_data.columns[i] for i in indices]

    # Create plot
    plt.figure(figsize=(20, 5))

    # Create plot title
    plt.title("Feature Importance")
    plt.ylabel('Importance')

    # Add bars
    plt.bar(range(x_data.shape[1]), importances[indices])

    # Add feature names as x-axis labels
    plt.xticks(range(x_data.shape[1]), names, rotation=90)

    # Save figure
    plt.savefig(output_pth)
    plt.close()

    if logger:
        logger.info("Feature importance plot saved to %s", output_pth)


def _save_shap_summary(
        model,
        x_data,
        output_pth,
        logger: logging.Logger = None):
    '''
    Creates and stores SHAP summary plot for model interpretability.

    input:
            model: trained model object
            x_data: pandas dataframe of X values for SHAP analysis
            output_pth: path to store the figure
            logger: logger instance

    output:
            None
    '''
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x_data)

    # Create figure with appropriate height to show all features
    plt.figure(figsize=(10, 0.5 * x_data.shape[1]))
    shap.summary_plot(shap_values, x_data, plot_type="bar", show=False, max_display=x_data.shape[1])
    plt.tight_layout()
    plt.savefig(output_pth, bbox_inches='tight', dpi=150)
    plt.close()

    if logger:
        logger.info("SHAP summary plot saved to %s", output_pth)


def train_models(
        x_train: pd.DataFrame,
        x_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        logger: logging.Logger = None):
    '''
    train, store model results: images + scores, and store models
    input:
              x_train: X training data
              x_test: X testing data
              y_train: y training data
              y_test: y testing data
    output:
              None
    '''

    # Create models directory if it doesn't exist
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Initialize models
    rfc: RandomForestClassifier = RandomForestClassifier(random_state=42)
    lrc: LogisticRegression     = LogisticRegression(solver='lbfgs', max_iter=3000)

    # Define parameter grid for Random Forest
    param_grid: dict = {
        'n_estimators': [200, 500],
        'max_features': ['auto', 'sqrt'],
        'max_depth': [4, 5, 100],
        'criterion': ['gini', 'entropy']
    }

    # Perform grid search for Random Forest
    if logger:
        logger.info("Training Random Forest with GridSearchCV (this may take 15-20 minutes)...")

    cv_rfc: GridSearchCV = GridSearchCV(estimator=rfc, param_grid=param_grid, cv=5)
    cv_rfc.fit(x_train, y_train)

    # Train Logistic Regression
    if logger:
        logger.info("Training with GridSearcgCV done. Starting training Logistic Regression...")

    lrc.fit(x_train, y_train)
    if logger:
        logger.info("Training with Logistic Regression done...")

    # Make predictions
    y_train_preds_rf: np.ndarray = cv_rfc.best_estimator_.predict(x_train)
    y_test_preds_rf: np.ndarray  = cv_rfc.best_estimator_.predict(x_test)

    y_train_preds_lr: np.ndarray = lrc.predict(x_train)
    y_test_preds_lr: np.ndarray  = lrc.predict(x_test)
    # Save classification reports as images
    _save_classification_reports(
        y_train=y_train,
        y_test=y_test,
        y_train_preds_lr=y_train_preds_lr,
        y_train_preds_rf=y_train_preds_rf,
        y_test_preds_lr=y_test_preds_lr,
        y_test_preds_rf=y_test_preds_rf,
        logger=logger
    )

    # Save ROC curves
    _save_roc_curves(
        rfc_model=cv_rfc.best_estimator_,
        lrc_model=lrc,
        x_test=x_test,
        y_test=y_test,
        logger=logger
    )

    # Save feature importance plot
    _feature_importance_plot(
        cv_rfc.best_estimator_,
        x_train,
        os.path.join(IMAGE_DIR, 'results', 'feature_importance.png'),
        logger
    )

    # Save SHAP summary plot
    _save_shap_summary(
        cv_rfc.best_estimator_,
        x_test,
        os.path.join(IMAGE_DIR, 'results', 'shap_summary.png'),
        logger
    )

    # Save best models
    rf_model_path: str = os.path.join(MODELS_DIR, 'rfc_model.pkl')
    lr_model_path: str = os.path.join(MODELS_DIR, 'logistic_model.pkl')

    joblib.dump(cv_rfc.best_estimator_, rf_model_path)
    joblib.dump(lrc, lr_model_path)

    if logger:
        logger.info("Models saved to %s", MODELS_DIR)
        logger.info("- Random Forest: %s", rf_model_path)
        logger.info("- Logistic Regression: %s", lr_model_path)


def setup_logger(
        log_dir: str,
        name: str,
        timestamp: str) -> logging.Logger:
    '''
    Sets up a logger with both file and console handlers.

    input:
            log_dir: directory for log files
            name: logger name
            timestamp: timestamp suffix for log files
    output:
            logger: configured logger instance
    '''

    # Create logs directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)

    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    simple_formatter = logging.Formatter('%(levelname)s - %(message)s')

    # File handler for all logs (INFO and above)
    info_file_handler = logging.FileHandler(os.path.join(log_dir, f'{name}_{timestamp}.log'))
    info_file_handler.setLevel(logging.INFO)
    info_file_handler.setFormatter(detailed_formatter)
    logger.addHandler(info_file_handler)

    # File handler for errors only
    error_file_handler = logging.FileHandler(
        os.path.join(log_dir, f'errors_{name}_{timestamp}.log'))
    error_file_handler.setLevel(logging.ERROR)
    error_file_handler.setFormatter(detailed_formatter)
    logger.addHandler(error_file_handler)

    # Console handler for INFO and above
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(simple_formatter)
    logger.addHandler(console_handler)

    return logger


def main():
    '''
    Main execution function for the churn prediction pipeline.
    
    Orchestrates the complete workflow:
    1. Import data
    2. Perform EDA
    3. Encode categorical variables
    4. Perform feature engineering
    5. Train models
    '''


    try:

        # variables
        bank_data: str      = f"{DATA_DIR}/bank_data.csv"
        timestamp: str      = time.strftime('%Y%m%d_%H%M%S')
        churn_variable: str = 'Churn'

        # setup a logger
        logger: logging.Logger = setup_logger(
            log_dir=LOG_DIR, name=__name__, timestamp=timestamp
        )

        # ----------------------------------------
        # 1. Import data
        try:
            logger.info("Loading data '%s'...", bank_data)
            df = import_data(bank_data)
        except FileNotFoundError as e:
            logger.error("File not found: %s", e)
            return 1

        # perform some debug logs
        logger.debug("Head columns:\n%s\n", df.head())
        logger.debug("Shape is: %s", df.shape)
        logger.debug("Check for missing values in each colum:\n%s", df.isnull().sum())
        logger.debug("Data description:\n%s", df.describe())

        # ----------------------------------------
        # 2. Create Churn column (needed for EDA and encoding)
        df[churn_variable] = df['Attrition_Flag'].apply(
            lambda val: 0 if val == "Existing Customer" else 1
        )

        # ----------------------------------------
        # 3. Perform EDA
        try:
            logger.info("Generating EDA plots...")
            perform_eda(df=df, logger=logger)
        except Exception as e:
            logger.error("An error occurred during EDA: %s", e)
            return 1

        # ----------------------------------------
        # 4. Encode categorical variables
        logger.info("Encoding categorical variables: %s...", CAT_COLUMNS)
        df = encoder_helper(df=df, lst_to_encode=CAT_COLUMNS, response=churn_variable)
        logger.info("Encoding of categorial variables done")
        logger.debug("%s", df.head())

        # ----------------------------------------
        # 5. Perform feature engineering
        x_train, x_test, y_train, y_test = perform_feature_engineering(
            df=df, response=churn_variable)

        # ----------------------------------------
        # 6. Train models
        train_models(x_train=x_train, x_test=x_test, y_train=y_train, y_test=y_test, logger=logger)

        logger.info("\nChurn prediction pipeline completed successfully!")
        return 0

    except FileNotFoundError as e:
        logger.error("Error: %s", e)
        return 1
    except Exception as e:
        logger.error("An unexpected error occurred: %s", e)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
