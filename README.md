# Medical Insurance Cost Predictor

A Django application with five insurance cost regression models: Linear Regression, Decision Tree, Random Forest, Support Vector Regression (SVR), and K-Nearest Neighbors (KNN). Linear Regression remains the default. The website lets you select a model by name to estimate your insurance cost.

## Run the project

Use Python 3.12 or 3.13. From the project root:

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```

On macOS/Linux, activate the environment with `source venv/bin/activate`.

Generate the model and scaler files needed by the website:

```powershell
python ml/save_models.py
```

This command trains all five models, saves them with the scaler, and refreshes `ml/model_metrics.json`.

To explore the training steps, optionally open `ml/train_model.ipynb` in a Jupyter-compatible editor and choose **Run All**. After preparing the data, each model has a training cell with its import, `model = ...`, and `model.fit(X_train, y_train)`. The next cell tests it with `model.predict(X_test)` and shows its scores before moving to the next model. The notebook does not save model files. You can also run it from the terminal:

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 ml/train_model.ipynb
```

Start Django:

```powershell
python manage.py migrate
python manage.py runserver
```

Open http://127.0.0.1:8000/.

## Evaluation and saved files

Every model uses the same 895 training samples and 442 test samples (`test_size=0.33`, `random_state=42`) after duplicate removal. Higher R2 and lower MAE, MSE, and RMSE indicate better test performance.

- `ml/train_model.ipynb`: preprocessing, a train/test pair of cells for each model, and the evaluation table.
- `ml/save_models.py`: trains and saves the models, scaler, and evaluation scores for the website.
- `ml/insurance_model.pkl`: the default Linear Regression model.
- `ml/decision_tree.pkl`, `ml/random_forest.pkl`, `ml/svr.pkl`, and `ml/knn.pkl`: the other trained models.
- `ml/scaler.pkl`: fitted numeric scaler.
- `ml/model_metrics.json`: evaluation scores.

The selector and prediction API use readable names such as `Linear Regression` and `Random Forest`.

The website preserves the existing taka symbol without converting the dataset's charge values. Rerun `python ml/save_models.py` after changing the data or package versions.

Run checks with:

```powershell
python manage.py check
python manage.py test
```
