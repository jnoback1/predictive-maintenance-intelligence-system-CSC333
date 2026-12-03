# Predictive Maintenance Intelligence System

## Project Overview

For my CSC333 Advanced Programming in Python final project, I developed a Python application that explores machine sensor data and attempts to predict potential equipment failures using machine learning.

I used the [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), which contains 10,000 synthetic machine records. It includes air temperature, process temperature, rotational speed, torque, tool wear, product type, and machine failure information.

The goal of this project was to let users explore machine measurements, identify patterns related to failures, and see how well a machine learning model can predict them. I chose this topic because of my experience working with industrial equipment and predictive maintenance during my internship.

The application uses a Jupyter Notebook as its main interface, with interactive charts and a tool for entering custom machine measurements.

**Note:** This project is for educational purposes only. The dataset is synthetic, and the predictions should not be used for actual maintenance or safety decisions.

## Libraries and Dependencies

I used Python 3.12 for development, along with the following libraries and tools:

| Library / Tool | Purpose |
| --- | --- |
| **pandas** | Loads, validates, and prepares machine data. |
| **NumPy** | Supports numerical operations. |
| **scikit-learn** | Trains and evaluates the Random Forest model. |
| **Plotly** | Creates interactive charts and model visualizations. |
| **SciPy** | Smooths the failure rate trends shown in the charts. |
| **ipywidgets** | Provides dropdown menus, input fields, and buttons in the notebook. |
| **pytest** | Runs unit tests for important functions. |
| **pdoc** | Generates documentation from the Python docstrings. |
| **uv** | Manages the Python environment and dependencies. |

The dependencies are listed in `pyproject.toml` and locked in `uv.lock`.

## Technical Design and Code Structure

I used a procedural/functional approach and separated the application into Python modules instead of putting everything in one notebook. This made the code easier to organize, troubleshoot, and test.

```text
predictive-maintenance-intelligence-system-CSC333/
├── README.md
├── INSTALLATION_GUIDE/
│   └── INSTALLATION.md
├── predictive_maintenance.ipynb
├── data_loader.py
├── model.py
├── visualizations.py
├── ai4i2020.csv
├── pyproject.toml
├── uv.lock
├── PredictiveMaintenanceUpdated.drawio.png
├── docs/
│   ├── index.html
│   ├── data_loader.html
│   ├── model.html
│   ├── visualizations.html
│   └── search.js
├── tests/
│   ├── test_data_loader.py
│   ├── test_model.py
│   └── test_visualizations.py
└── unused/
    └── old_content/
        └── PredictiveMaintenance.drawio.png
```

The `.venv` folder and Python cache files are excluded from GitHub using `.gitignore`.

### Main Notebook (`predictive_maintenance.ipynb`)

The notebook brings together the Python modules and serves as the main interface. It has four sections:

1. **Data Loading and Preparation:** Loads and validates the dataset, displays a summary, and prepares the model inputs.
2. **Machine Failure Prediction and Evaluation:** Trains a Random Forest model and displays its evaluation results.
3. **Interactive Data Visualization:** Uses Plotly charts and dropdown menus to explore sensor distributions, failure rates, feature importance, and the confusion matrix.
4. **Machine Failure Prediction Tool:** Accepts user measurements and displays the predicted condition, estimated failure probability, and any input range warnings.

### Data Module (`data_loader.py`)

This module loads and validates the dataset, prepares the input features, and summarizes the records. Its functions are `load_dataset()`, `validate_data()`, `prepare_features()`, `prepare_machine_input()`, `summarize_dataset()`, and `get_range_warnings()`.

I excluded the five failure mode columns (TWF, HDF, PWF, OSF, and RNF) from the model inputs because they could introduce target leakage. The module also converts product types into numeric columns and makes sure user inputs match the model's training features.

### Model Module (`model.py`)

This module uses `train_model()`, `evaluate_model()`, `get_feature_importance()`, and `predict_failure()` to train the Random Forest, evaluate it, identify important features, and make predictions.

I chose Random Forest because it works with numerical measurements and is relatively straightforward to use. The model uses 100 trees, an 80/20 stratified training and testing split, `random_state=42`, and `class_weight="balanced"` to help account for the smaller number of failure records.

I evaluate the model using accuracy, precision, recall, F1 score, and a confusion matrix instead of relying on accuracy alone.

### Visualization Module (`visualizations.py`)

The visualization module contains `plot_sensor_distribution()`, `plot_failure_rates()`, `plot_feature_importance()`, and `plot_confusion_matrix()`.

Plotly makes the charts interactive, while ipywidgets allows users to change sensors, chart types, and product type filters without editing the code. I also used SciPy to add smoothed trend lines to the failure rate charts. The bars show actual observed failure rates, while the lines help show overall patterns and are not additional machine learning predictions.

### Machine Failure Prediction Tool

Users can enter product type, air temperature, process temperature, rotational speed, torque, and tool wear, then click **Predict Machine Failure**.

The tool validates the inputs, prepares them in the same format used for training, and displays either normal operation or potential machine failure with an estimated failure probability. It also warns users if a measurement falls outside the observed dataset range. These warnings do not prevent an educational prediction.

## Installation and Setup

For detailed setup instructions and troubleshooting, see [INSTALLATION.md](INSTALLATION_GUIDE/INSTALLATION.md).

Before starting, install **Python 3.12**, [uv](https://docs.astral.sh/uv/getting-started/installation/), and an environment that can run Jupyter Notebooks. I used [Visual Studio Code](https://code.visualstudio.com/) with the Microsoft Python and Jupyter extensions. Git is needed only if cloning the repository rather than downloading the ZIP file.

### 1. Download the Repository

```sh
git clone https://github.com/jnoback1/predictive-maintenance-intelligence-system-CSC333.git
cd predictive-maintenance-intelligence-system-CSC333
```

You can also download and extract the repository as a ZIP file.

### 2. Install Dependencies

From the main project directory, run:

```sh
uv sync --locked
```

This creates the `.venv` environment and installs the required packages using the lockfile. The `ai4i2020.csv` dataset is already included in the repository.

### 3. Run the Application

Open `predictive_maintenance.ipynb` in VS Code, select the Python kernel from the project's `.venv` environment, and choose **Run All**. The notebook will load the dataset, train and evaluate the model, and display the interactive charts and prediction tool.

## How to Use the Application

After running the notebook, you can:

- Review the dataset summary, including the number of records, failures, failure rate, and average sensor measurements.
- Use the **Sensor**, **Chart**, and **Product Type** dropdowns to explore different measurements and failure rate patterns.
- View the feature importance chart and confusion matrix to understand the model's results.
- Enter custom machine measurements and click **Predict Machine Failure** to see the predicted condition, estimated failure probability, and any range warnings.

## Testing

I used pytest along with manual notebook testing to check the main parts of the application. The project contains **11 unit tests** covering data validation, feature preparation, model training and evaluation, input handling, and the visualization functions.

Run the tests from the main project directory:

```sh
uv run python -m pytest -q
```

All 11 tests passed during my most recent local testing session. Full test coverage was not my goal, but these tests helped me find errors and confirm that important functions behave as expected.

## Autogenerated Documentation

I included function docstrings and type annotations throughout the Python modules. I used pdoc to generate HTML documentation, which can be opened from [docs/index.html](docs/index.html) after downloading the repository.

To regenerate it, run this command from the main project directory:

```sh
uv run pdoc ./data_loader.py ./model.py ./visualizations.py -o docs
```

The command uses relative file paths rather than paths specific to my computer, so the same instructions can be used on Windows, macOS, or Linux with a compatible Python environment.

## Architecture Diagram

The diagram below shows how the Jupyter Notebook connects to the data loading, model, and visualization modules, including the dataset summary, prediction tool, input warnings, and smoothed trends.

![Predictive Maintenance Intelligence System Architecture](PredictiveMaintenanceUpdated.drawio.png)

I created this diagram using [diagrams.net](https://app.diagrams.net/). The older version is also included in the repository.

## Limitations and Future Improvements

The AI4I dataset contains synthetic records rather than real industrial operating data. Machine failures are also uncommon, meaning the model can achieve high accuracy while still missing some failures. This is why I included additional evaluation metrics.

The predictions are estimates based on the available measurements and should not be used for actual maintenance decisions. The SciPy trend lines are only meant to help visualize observed patterns.

If I continued this project, I would be interested in testing real sensor data, comparing additional machine learning models, and possibly creating a standalone interface using Streamlit.

## AI Disclosure

I used ChatGPT as a development assistance tool for writing and improving Python code, troubleshooting errors, creating unit tests, documenting functions, and understanding programming concepts. I also used it to help organize and improve the writing in this README and other documentation.

I reviewed and integrated the code, ran the application and tests, and worked through problems during development. Although AI assistance was used, I understand the importance of being able to explain how my code works. My goal was not only to complete this project, but also to improve my programming skills, learn more about the software development process, and become more Pythonic.

## Dataset Reference

UCI Machine Learning Repository. [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).