# Agricultural Yield System

Predicting maize yield in Garissa County, Kenya using climate and soil data.

## Overview
This project collects, cleans and analyses rainfall, temperature and soil data
to model maize yield. A trained Ridge regression pipeline is served through a
Streamlit app (`app.py`) for interactive predictions.

![App screenshot](assets/screenshot.png)

## Project structure
- `data/` : raw and processed datasets (FAOSTAT maize, CHIRPS rainfall, weather, soil)
- `src/` : data collection, preprocessing, analysis and model training scripts
- `models/` : trained Ridge climate + soil pipeline and metadata
- `reports/` : figures and analysis outputs
- `assets/` : images used by the app
- `app.py` : Streamlit application entry point

## Tech stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Streamlit

## How to run
```bash
python -m venv venv
source venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
streamlit run app.py
```

## Author
Abdul-Rahman Ahmed, Data Science student at JKUAT & Moringa School
