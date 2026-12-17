# Software Tools & Emerging Technologies – ML projects

Individual projects from **AML 3303 Software Tools and Emerging Technologies** at Lambton College (Fall 2026), by **Krushal Sardhara**. Each project has its own folder and README with the full setup, results and screenshots.

| Project | What it does | Results | Stack |
| --- | --- | --- | --- |
| **[Airbnb price prediction with MLflow and AWS S3](airbnb-price-prediction-mlflow-aws/)** | Predicts the nightly price of Toronto Airbnb listings. Raw data is loaded from AWS S3, prepared in a scikit-learn pipeline, five regression models are compared and tracked in MLflow, and the best one is registered in the MLflow Model Registry. | Gradient Boosting: R² 0.705, MAE $53.55, RMSE $109.69; registered as `AirbnbPriceModel@champion` | Python, scikit-learn, MLflow, AWS S3 (boto3), pandas |
| **[Delivery delay prediction with Slack alerts](maplefreight-delay-prediction/)** | Flags shipments likely to miss their delivery window using only information known at dispatch, and posts the riskiest ones to a Slack channel. | Catches 174 of 247 late test shipments (2× the baseline) at a cost-based threshold of 0.55; test ROC-AUC 0.838 | Python, scikit-learn, pandas, Slack incoming webhooks |

`SDLC_Principles.py` is a short week-1 exercise: the same script written first without structure, then refactored into small, documented functions with error handling.

**More projects:** [github.com/Krushal16](https://github.com/Krushal16) · **Portfolio:** [krushal16.github.io](https://krushal16.github.io/)
