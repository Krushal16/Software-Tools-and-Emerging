# Screenshots

The assignment asks for screenshots of the MLflow UI. Save them in this folder with **exactly these file names**, so the images in the main README show up automatically.

| # | File name | What it must show |
|---|---|---|
| 1 | `01_s3_bucket.png` | AWS S3 console: your bucket opened at `airbnb/raw_data/` with `listings.csv` visible (name, size, date) |
| 2 | `02_s3_data_loading.png` | Terminal output of `python -m src.data_loader --source s3 --no-fallback` showing "Loaded ... rows ... from s3://..." |
| 3 | `03_mlflow_experiment_runs.png` | MLflow experiment `Airbnb_Price_Prediction` with all 5 runs and the `mae`, `rmse`, `r2` columns |
| 4 | `04_mlflow_compare_runs.png` | The run comparison page (all 5 runs selected → **Compare**) |
| 5 | `05_mlflow_run_params_metrics.png` | One run (the best model) showing its **Parameters** and **Metrics** |
| 6 | `06_mlflow_run_artifacts.png` | The **Artifacts** tab of the best run with a plot open (for example `plots/actual_vs_predicted.png`) |
| 7 | `07_mlflow_logged_model.png` | The logged model of the best run (files such as `MLmodel`, the model file and the input signature) |
| 8 | `08_mlflow_model_registry.png` | **Models** page: `AirbnbPriceModel` with its version(s) and the `@champion` alias |
| 9 | `09_mlflow_model_version.png` | The registered version page with its description, source run and alias |

## How to open the MLflow UI

1. Run the project first (`python -m src.train` and `python -m src.register_model`).
2. Open a terminal **in the project root folder** and activate the virtual environment.
3. Start the UI:
   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
   ```
4. Open **http://127.0.0.1:5000** in your browser. Keep the terminal open while you use the UI (press `Ctrl + C` to stop it).

> If you start `mlflow ui` from another folder, it creates a new, empty database and you will see no runs.

## Where to click (MLflow 3)

Button names can change a little between MLflow versions, but the steps are the same:

- **Screenshot 3:** click **Experiments** → `Airbnb_Price_Prediction`. The runs table opens. If the metric columns are hidden, use the **Columns** button and tick `mae`, `rmse` and `r2`. Sort by `rmse` by clicking its header.
- **Screenshot 4:** tick the checkbox of every run → click **Compare**. Scroll so the metrics table and one chart (for example parallel coordinates or a bar chart of `rmse`) are both visible.
- **Screenshot 5:** click the run name of the best model (for example "Gradient Boosting" - use whichever model won in your run). The **Overview** shows parameters, metrics and tags.
- **Screenshot 6:** in the same run, open the **Artifacts** tab and click `plots/actual_vs_predicted.png` so the preview is visible.
- **Screenshot 7:** in MLflow 3, models are separate from run artifacts. In the run overview, click the model listed under **Logged models** (or open the experiment's **Models** tab) and show its artifacts/files.
- **Screenshot 8:** click **Models** in the main navigation (this is the Model Registry) → `AirbnbPriceModel`.
- **Screenshot 9:** click **Version 1** (or the latest version) to show the description, the source run and the `champion` alias.

## How to take a screenshot

- **Windows:** `Win + Shift + S`, select the area, then paste into Paint and save as PNG (or open the notification and save).
- **macOS:** `Cmd + Shift + 4`, select the area. The file is saved on the Desktop.
- Use a browser window that is wide enough so the table columns are not cut off.
- Do **not** include anything secret in the screenshots (no AWS keys, no Learner Lab credential window).

After saving the files here, they appear in the "Screenshots" section of the main README.
