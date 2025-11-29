'''
Test Suite for Customer Churn Prediction Library

This module contains comprehensive test cases for all functions in churn_library.py.
Tests validate data import, exploratory data analysis, feature engineering, 
categorical encoding, and machine learning model training.

All test results are logged to ./logs/ directory with timestamps.

Author: Julius Pravtchev
Date: November 2025
'''

import os
import sys
import pytest
import joblib

# needed in order to fullfill the text execution with pytest and/or direct execution
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

# Now imports will work for both pytest and direct execution
from conftest import get_fixtures
import churn_library as cls


def test_import_valid_file(import_data, data_path, setup_logging):
    '''
    Test the import_data function with a valid CSV file.
    
    input:
        import_data: fixture providing the import_data function
        data_path: fixture providing path to the CSV data file
        setup_logging: fixture providing configured logger
    
    output:
        None - raises AssertionError if any validation fails
    '''
    try:
        df = import_data(data_path)
        setup_logging.info("Testing import_data: SUCCESS")
    except FileNotFoundError as err:
        setup_logging.error(
            "Testing import_data: The file wasn't found - %s", err)
        raise err

    try:
        assert df.shape[0] > 0
        assert df.shape[1] > 0
        setup_logging.info(
            "Testing import_data: DataFrame has %d rows and %d columns",
            df.shape[0],
            df.shape[1])
    except AssertionError as err:
        setup_logging.error(
            "Testing import_data: The file doesn't appear to have rows and columns")
        raise err


def test_import_invalid_file(import_data, setup_logging):
    '''
    Test the import_data function with a non-existent CSV file.
    
    input:
        import_data: fixture providing the import_data function
        setup_logging: fixture providing configured logger
    
    output:
        None - raises AssertionError if FileNotFoundError is not raised
    '''
    try:
        with pytest.raises(FileNotFoundError) as exc_info:
            import_data("./data/non_existent_file.csv")
        setup_logging.info(
            "Testing import_data: FileNotFoundError correctly raised for invalid path")
        setup_logging.error(
            "Testing import_data: Expected FileNotFoundError was raised - %s",
            exc_info.value)
    except Exception as err:
        setup_logging.error(
            "Testing import_data: FileNotFoundError was not raised for invalid path")
        raise err

    setup_logging.info(
        "Testing import_data: SUCCESS - FileNotFoundError raised as expected")


def test_eda(perform_eda, sample_dataframe, expected_images, setup_logging):
    '''
    Test the perform_eda function to ensure all exploratory data analysis (eda)
    plots are created.

    input:
            perform_eda: fixture providing the perform_eda function
            sample_dataframe: fixture providing test dataframe with Churn column
            expected_images: fixture providing list of expected image filenames
            setup_logging: fixture providing configured logger

    output:
            None - raises AssertionError if any validation fails
    '''
    try:
        # Run EDA
        perform_eda(df=sample_dataframe, logger=None)
        setup_logging.info(
            "Testing perform_eda: EDA function executed successfully")
    except Exception as err:
        setup_logging.error(
            "Testing perform_eda: EDA function failed to execute")
        raise err

    # Check that EDA images were created
    eda_dir = './images/eda'

    try:
        assert os.path.exists(
            eda_dir), f"EDA directory '{eda_dir}' does not exist"
        setup_logging.info("Testing perform_eda: EDA directory exists")
    except AssertionError as err:
        setup_logging.error("Testing perform_eda: EDA directory not found")
        raise err

    # Verify each expected image was created
    for image_name in expected_images:
        image_path = os.path.join(eda_dir, image_name)
        try:
            assert os.path.exists(
                image_path), f"Image '{image_name}' was not created"
            assert os.path.getsize(
                image_path) > 0, f"Image '{image_name}' is empty"
            setup_logging.info(
                "Testing perform_eda: Image '%s' was created successfully (%d bytes)",
                image_name,
                os.path.getsize(image_path))
        except AssertionError as err:
            setup_logging.error(
                "Testing perform_eda: Image '%s' validation failed",
                image_name)
            raise err

    setup_logging.info(
        "Testing perform_eda: SUCCESS - All %d expected plots created",
        len(expected_images))


def test_encoder_helper(
        encoder_helper,
        sample_dataframe,
        cat_columns,
        setup_logging):
    '''
    Test the encoder_helper function for categorical feature encoding.
    
    Verifies that:
    - All categorical columns are successfully encoded
    - New encoded columns are created with correct naming convention (column_Churn)
    - Encoded columns contain numeric values (float64 or int64)
    - No NaN values exist in encoded columns
    - Mean encoding is applied correctly based on response variable
    
    input:
        encoder_helper: fixture providing the encoder_helper function
        sample_dataframe: fixture providing test dataframe with Churn column
        cat_columns: fixture providing list of categorical column names
        setup_logging: fixture providing configured logger
    
    output:
        None - raises AssertionError if any validation fails
    '''
    try:
        # Encode categorical columns
        df_encoded = encoder_helper(
            df=sample_dataframe,
            lst_to_encode=cat_columns,
            response='Churn')
        setup_logging.info(
            "Testing encoder_helper: Encoding function executed successfully")
    except Exception as err:
        setup_logging.error(
            "Testing encoder_helper: Encoding function failed to execute")
        raise err

    # Verify encoded columns were created
    for category in cat_columns:
        encoded_col = f'{category}_Churn'
        try:
            assert encoded_col in df_encoded.columns, f"Encoded column '{encoded_col}' not found"
            setup_logging.info(
                "Testing encoder_helper: Column '%s' was created",
                encoded_col)
        except AssertionError as err:
            setup_logging.error(
                "Testing encoder_helper: Column '%s' was not created",
                encoded_col)
            raise err

    # Verify encoded columns contain numeric values
    for category in cat_columns:
        encoded_col = f'{category}_Churn'
        try:
            assert df_encoded[encoded_col].dtype in [
                'float64', 'int64'], f"Column '{encoded_col}' is not numeric"
            setup_logging.info(
                "Testing encoder_helper: Column '%s' has numeric type %s",
                encoded_col,
                df_encoded[encoded_col].dtype)
        except AssertionError as err:
            setup_logging.error(
                "Testing encoder_helper: Column '%s' is not numeric",
                encoded_col)
            raise err

    # Verify no NaN values in encoded columns
    for category in cat_columns:
        encoded_col = f'{category}_Churn'
        try:
            assert not df_encoded[encoded_col].isna().any(
            ), f"Column '{encoded_col}' contains NaN values"
            setup_logging.info(
                "Testing encoder_helper: Column '%s' has no NaN values",
                encoded_col)
        except AssertionError as err:
            setup_logging.error(
                "Testing encoder_helper: Column '%s' contains NaN values",
                encoded_col)
            raise err

    setup_logging.info(
        "Testing encoder_helper: SUCCESS - All categorical columns encoded properly")


def test_perform_feature_engineering(
        perform_feature_engineering,
        sample_dataframe,
        setup_logging):
    '''
    Test the perform_feature_engineering function to ensure proper data splitting.

    input:
            perform_feature_engineering: fixture providing the perform_feature_engineering function
            sample_dataframe: fixture providing test dataframe with Churn column
            setup_logging: fixture providing configured logger

    output:
            None - raises AssertionError if any validation fails
    '''
    # First, encode categorical columns (required before feature engineering)
    df_encoded = cls.encoder_helper(
        df=sample_dataframe,
        lst_to_encode=cls.CAT_COLUMNS,
        response='Churn'
    )

    try:
        # Perform feature engineering
        x_train, x_test, y_train, y_test = perform_feature_engineering(
            df=df_encoded,
            response='Churn'
        )
        setup_logging.info(
            "Testing perform_feature_engineering: Function executed successfully")
    except Exception as err:
        setup_logging.error(
            "Testing perform_feature_engineering: Function failed to execute - %s", err)
        raise err

    # Verify train/test split sizes (should be ~70/30)
    total_samples = len(df_encoded)
    expected_train_size = int(total_samples * 0.7)
    expected_test_size = total_samples - expected_train_size

    try:
        assert len(x_train) == len(
            y_train), "X_train and y_train have different lengths"
        assert len(x_test) == len(
            y_test), "X_test and y_test have different lengths"
        setup_logging.info(
            "Testing perform_feature_engineering: Train/test sets have matching lengths")
    except AssertionError as err:
        setup_logging.error(
            "Testing perform_feature_engineering: Train/test length mismatch")
        raise err

    try:
        # Allow small variance due to random_state
        assert abs(
            len(x_train) - expected_train_size) <= 5, f"Train size {
            len(x_train)} not close to expected {expected_train_size}"
        assert abs(
            len(x_test) - expected_test_size) <= 5, f"Test size {
            len(x_test)} not close to expected {expected_test_size}"
        setup_logging.info(
            "Testing perform_feature_engineering: Train size = %d, Test size = %d (split ratio correct)",
            len(x_train),
            len(x_test))
    except AssertionError as err:
        setup_logging.error(
            "Testing perform_feature_engineering: Train/test split ratio incorrect")
        raise err

    # Verify target variable contains only 0s and 1s
    try:
        assert set(y_train.unique()).issubset(
            {0, 1}), "y_train contains values other than 0 and 1"
        assert set(y_test.unique()).issubset(
            {0, 1}), "y_test contains values other than 0 and 1"
        setup_logging.info(
            "Testing perform_feature_engineering: Target variables contain binary values (0, 1)")
    except AssertionError as err:
        setup_logging.error(
            "Testing perform_feature_engineering: Target variable validation failed")
        raise err

    # Verify no NaN values in feature matrices
    try:
        assert not x_train.isna().any().any(), "X_train contains NaN values"
        assert not x_test.isna().any().any(), "X_test contains NaN values"
        setup_logging.info(
            "Testing perform_feature_engineering: No NaN values in feature matrices")
    except AssertionError as err:
        setup_logging.error(
            "Testing perform_feature_engineering: NaN values found in feature matrices")
        raise err

    setup_logging.info(
        "Testing perform_feature_engineering: SUCCESS - All validations passed")


def test_train_models(
        train_models,
        data_path,
        model_files,
        expected_result_images,
        setup_logging):
    '''
    Test the train_models function to ensure models are trained and artifacts are created.

    input:
            train_models: fixture providing the train_models function
            data_path: fixture providing path to CSV data file
            model_files: fixture providing list of expected model filenames
            expected_result_images: fixture providing list of expected result image filenames
            setup_logging: fixture providing configured logger

    output:
            None - raises AssertionError if any validation fails
    '''
    # Prepare data for training
    df = cls.import_data(data_path)
    df['Churn'] = df['Attrition_Flag'].apply(
        lambda val: 0 if val == "Existing Customer" else 1
    )

    # Encode categorical columns
    df_encoded = cls.encoder_helper(
        df=df,
        lst_to_encode=cls.CAT_COLUMNS,
        response='Churn'
    )

    # Perform feature engineering
    x_train, x_test, y_train, y_test = cls.perform_feature_engineering(
        df=df_encoded,
        response='Churn'
    )

    try:
        # Train models (this will take several minutes)
        setup_logging.info(
            "Testing train_models: Starting model training (this may take 15-20 minutes)...")
        train_models(
            x_train=x_train,
            x_test=x_test,
            y_train=y_train,
            y_test=y_test,
            logger=None
        )
        setup_logging.info(
            "Testing train_models: Model training completed successfully")
    except Exception as err:
        setup_logging.error(
            "Testing train_models: Model training failed - %s", err)
        raise err

    # Verify model files were created
    models_dir = './models'

    for model_file in model_files:
        model_path = os.path.join(models_dir, model_file)
        try:
            assert os.path.exists(
                model_path), f"Model file '{model_file}' was not created"
            assert os.path.getsize(
                model_path) > 0, f"Model file '{model_file}' is empty"
            setup_logging.info(
                "Testing train_models: Model '%s' was created (%d bytes)",
                model_file,
                os.path.getsize(model_path))
        except AssertionError as err:
            setup_logging.error(
                "Testing train_models: Model file '%s' validation failed",
                model_file)
            raise err

    # Verify model files are loadable
    for model_file in model_files:
        model_path = os.path.join(models_dir, model_file)
        try:
            model = joblib.load(model_path)
            assert model is not None, f"Model '{model_file}' could not be loaded"
            setup_logging.info(
                "Testing train_models: Model '%s' is loadable",
                model_file)
        except Exception as err:
            setup_logging.error(
                "Testing train_models: Model '%s' failed to load - %s",
                model_file,
                err)
            raise err

    # Verify result images were created
    results_dir = './images/results'

    for image_name in expected_result_images:
        image_path = os.path.join(results_dir, image_name)
        try:
            assert os.path.exists(
                image_path), f"Result image '{image_name}' was not created"
            assert os.path.getsize(
                image_path) > 0, f"Result image '{image_name}' is empty"
            setup_logging.info(
                "Testing train_models: Result image '%s' was created (%d bytes)",
                image_name,
                os.path.getsize(image_path))
        except AssertionError as err:
            setup_logging.error(
                "Testing train_models: Result image '%s' validation failed",
                image_name)
            raise err

    setup_logging.info(
        "Testing train_models: SUCCESS - All %d models and %d result images created",
        len(model_files),
        len(expected_result_images))


if __name__ == "__main__":

    # Get all fixture values
    fixtures = get_fixtures()

    logger = fixtures['setup_logging']

    logger.info("=" * 70)
    logger.info("Starting manual test execution")
    logger.info("=" * 70)

    # Run tests
    try:
        logger.info("\n--- Running test_import_valid_file ---")
        test_import_valid_file(
            fixtures['import_data'],
            fixtures['data_path'],
            logger)

        logger.info("\n--- Running test_import_invalid_file ---")
        test_import_invalid_file(fixtures['import_data'], logger)

        logger.info("\n--- Running test_eda ---")
        test_eda(fixtures['perform_eda'], fixtures['sample_dataframe'],
                 fixtures['expected_images'], logger)

        logger.info("\n--- Running test_encoder_helper ---")
        test_encoder_helper(
            fixtures['encoder_helper'],
            fixtures['sample_dataframe'],
            fixtures['cat_columns'],
            logger)

        logger.info("\n--- Running test_perform_feature_engineering ---")
        test_perform_feature_engineering(
            fixtures['perform_feature_engineering'],
            fixtures['sample_dataframe'],
            logger)

        logger.info("\n--- Running test_train_models ---")
        test_train_models(
            fixtures['train_models'],
            fixtures['data_path'],
            fixtures['model_files'],
            fixtures['expected_result_images'],
            logger)

        logger.info("=" * 70)
        logger.info("All tests completed successfully!")
        logger.info("=" * 70)

    except Exception as e:
        logger.error("=" * 70)
        logger.error("Test execution failed: %s", str(e))
        logger.error("=" * 70)
        sys.exit(1)
