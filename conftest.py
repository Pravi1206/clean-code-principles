"""
Pytest configuration and fixtures for churn_library tests.
"""
import os
import sys
import time
import pytest

# needed in order to fullfill the text execution with pytest and/or directly executing
# the churn_script_logging_and_tests.py
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import churn_library as cls


@pytest.fixture(scope='session', autouse=True)
def setup_logging():
    """Configure logging for all tests using churn_library's setup_logger."""
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    logger = cls.setup_logger(
        log_dir='./logs',
        name='churn_library_tests',
        timestamp=timestamp
    )
    return logger


@pytest.fixture
def import_data():
    """Fixture providing the import_data function."""
    return cls.import_data


@pytest.fixture
def perform_eda():
    """Fixture providing the perform_eda function."""
    return cls.perform_eda


@pytest.fixture
def encoder_helper():
    """Fixture providing the encoder_helper function."""
    return cls.encoder_helper


@pytest.fixture
def perform_feature_engineering():
    """Fixture providing the perform_feature_engineering function."""
    return cls.perform_feature_engineering


@pytest.fixture
def train_models():
    """Fixture providing the train_models function."""
    return cls.train_models


@pytest.fixture
def sample_dataframe():
    """Fixture providing a sample dataframe for testing."""
    df = cls.import_data("./data/bank_data.csv")
    # Add Churn column for tests that need it
    df['Churn'] = df['Attrition_Flag'].apply(
        lambda val: 0 if val == "Existing Customer" else 1
    )
    return df


@pytest.fixture
def expected_images():
    """Fixture providing list of expected EDA image filenames."""
    return [
        'churn_distribution.png',
        'customer_age_distribution.png',
        'marital_status_distribution.png',
        'total_transaction_distribution.png',
        'heatmap.png'
    ]


@pytest.fixture
def cat_columns():
    """Fixture providing list of categorical columns for encoding."""
    return [
        'Gender',
        'Education_Level',
        'Marital_Status',
        'Income_Category',
        'Card_Category'
    ]


@pytest.fixture
def data_path():
    """Fixture providing the path to the bank data CSV file."""
    return "./data/bank_data.csv"


@pytest.fixture
def expected_result_images():
    """Fixture providing list of expected result image filenames from model training."""
    return [
        'rf_classification_report.png',
        'lr_classification_report.png',
        'roc_curve_comparison.png',
        'feature_importance.png',
        'shap_summary.png'
    ]


@pytest.fixture
def model_files():
    """Fixture providing list of expected model filenames."""
    return [
        'rfc_model.pkl',
        'logistic_model.pkl'
    ]


def get_fixtures():
    """
    Helper function to get fixture values for standalone execution.
    Returns a dictionary with all fixture values.
    """
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    logger = cls.setup_logger(
        log_dir='./logs',
        name='churn_library_tests',
        timestamp=timestamp
    )
    
    df = cls.import_data("./data/bank_data.csv")
    df['Churn'] = df['Attrition_Flag'].apply(
        lambda val: 0 if val == "Existing Customer" else 1
    )
    
    return {
        'setup_logging': logger,
        'import_data': cls.import_data,
        'perform_eda': cls.perform_eda,
        'encoder_helper': cls.encoder_helper,
        'perform_feature_engineering': cls.perform_feature_engineering,
        'train_models': cls.train_models,
        'sample_dataframe': df,
        'expected_images': [
            'churn_distribution.png',
            'customer_age_distribution.png',
            'marital_status_distribution.png',
            'total_transaction_distribution.png',
            'heatmap.png'
        ],
        'cat_columns': [
            'Gender',
            'Education_Level',
            'Marital_Status',
            'Income_Category',
            'Card_Category'
        ],
        'data_path': './data/bank_data.csv',
        'expected_result_images': [
            'rf_classification_report.png',
            'lr_classification_report.png',
            'roc_curve_comparison.png',
            'feature_importance.png',
            'shap_summary.png'
        ],
        'model_files': [
            'rfc_model.pkl',
            'logistic_model.pkl'
        ]
    }
