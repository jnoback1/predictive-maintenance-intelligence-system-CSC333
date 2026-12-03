
# Predictive Maintenance Intelligence System

## Project Overview

For my CSC333 Advanced Programming in Python final project, I developed a Python application that explores machine sensor data and attempts to predict potential equipment failures using machine learning.

For this project, I used the [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), which contains 10,000 synthetic machine records. The dataset includes measurements such as air temperature, process temperature, rotational speed, torque, and tool wear, along with information about whether a machine failure occurred.

The main goal of this project was to build an application that allows users to explore different machine measurements, identify potential patterns associated with machine failures, and see how well a machine learning model can predict them.

I decided to work on predictive maintenance because of my previous experience with industrial equipment and predictive maintenance during my internship. I thought this would be a good opportunity to apply some of the Python concepts we've learned throughout the semester to something I'm genuinely interested in.

The application uses a Jupyter Notebook as its main interface, along with several Python libraries for handling data, training a machine learning model, and displaying interactive results.

**Note:** This project is intended for educational purposes only. The dataset is synthetic, and the predictions should not be used for actual maintenance or safety decisions.

## Third-Party Libraries and Dependencies

I used several Python libraries throughout this project. Each one serves a different purpose, from working with the dataset to training the machine learning model and displaying the results.

| Library / Tool | Purpose |
| --- | --- |
| **pandas** | Loads the dataset, validates the data, and prepares the machine measurements for analysis. |
| **NumPy** | Supports numerical operations used throughout the project. |
| **scikit-learn** | Trains the Random Forest model, generates predictions, and evaluates model performance. |
| **Plotly** | Creates interactive charts for exploring machine measurements, failure rates, feature importance, and model performance. |
| **SciPy** | Smooths machine failure-rate data using a Gaussian filter to display trend lines alongside the Plotly charts. |
| **ipywidgets** | Adds dropdown menus, input fields, and buttons so users can interact with the application. |
| **pytest** | Tests important functions throughout the project to make sure they work correctly. |
| **pdoc** | Generates documentation for the Python modules using their docstrings. |
| **uv** | Manages the project's Python environment and dependencies. |

I used Python 3.12 for development and organized the project into multiple Python files instead of putting everything inside one notebook.

## Code Structure

I decided to use a procedural/functional programming approach for this project. Rather than writing all the code inside the Jupyter Notebook, I separated the different parts of the application into smaller Python modules.

I felt this was a better approach because it made the code easier to organize, troubleshoot, and test. It also allowed me to work on individual parts of the project without having to constantly make changes to the entire application.

The project is organized as follows:

```text
predictive-maintenance-intelligence-system-CSC333/
├── README.md
├── PredictiveMaintenance.drawio.png
├── predictive_maintenance.ipynb
├── data_loader.py
├── model.py
├── visualizations.py
├── ai4i2020.csv
├── pyproject.toml
├── uv.lock
├── .gitignore
├── docs/
│   ├── data_loader.html
│   ├── model.html
│   └── visualizations.html
└── tests/
    ├── test_data_loader.py
    ├── test_model.py
    └── test_visualizations.py
```

The `docs/` folder contains HTML documentation generated using pdoc. The `.venv` environment and Python cache files are excluded from GitHub using `.gitignore`.

### Main Notebook (`predictive_maintenance.ipynb`)

The Jupyter Notebook serves as the main interface for the application. It brings together the different Python modules, runs the analysis, and displays the results.

I organized the notebook into four main sections:

1. **Data Loading and Preparation:** Loads the dataset, validates the records, displays a dataset summary, and prepares the measurements for machine learning.
2. **Machine Failure Prediction and Evaluation:** Trains the Random Forest model, generates predictions, and evaluates how well the model performs.
3. **Interactive Data Visualization:** Displays interactive Plotly charts, including SciPy-smoothed failure-rate trends, and allows users to explore different measurements using dropdown menus.
4. **Machine Failure Prediction Tool:** Allows users to enter machine measurements, receive a prediction from the trained model, and view warnings for measurements outside observed dataset ranges.

### Data Module (`data_loader.py`)

This module handles loading the dataset, validating machine measurements, preparing the input features, and generating dataset summaries.

The main functions include:

- `load_dataset()` - Reads the AI4I dataset from a CSV file.
- `validate_data()` - Checks for missing values, missing columns, invalid measurements, and other issues with the dataset.
- `prepare_features()` - Selects the measurements used for prediction, converts product types into numerical features, and separates the input features from the failure labels.
- `prepare_machine_input()` - Validates measurements entered by the user and prepares them in the same format used during model training.
- `summarize_dataset()` - Calculates the total number of records, total machine failures, failure rate, and average sensor measurements.
- `get_range_warnings()` - Checks whether user-entered machine measurements fall outside the ranges observed in the dataset.

One important decision I made was to exclude the five failure-mode columns (TWF, HDF, PWF, OSF, and RNF) from the model inputs. These columns indicate specific types of machine failures, so including them could introduce target leakage and make the model's performance appear better than it actually is.

I also added a dataset summary to give users a quick overview of the available records before exploring the individual measurements. The summary includes the number of machine failures, the overall failure rate, and the average values of the five sensor measurements.

### Model Module (`model.py`)

This module handles training the machine learning model, making predictions, and evaluating the results.

I chose to use a Random Forest classifier from scikit-learn because it works well with numerical data, can handle relationships between multiple measurements, and is relatively straightforward to implement.

The main functions include:

- `train_model()` - Splits the dataset into training and testing sets and trains the Random Forest classifier.
- `evaluate_model()` - Calculates accuracy, precision, recall, F1 score, and a confusion matrix.
- `get_feature_importance()` - Determines which input features were most important to the model's predictions.
- `predict_failure()` - Uses the trained Random Forest model to predict whether a machine will fail and returns the estimated failure probability.

I used an 80/20 training and testing split, meaning 80% of the dataset is used to train the model while the remaining 20% is used to evaluate its performance.

I also used stratification when splitting the data so that the proportion of machine failures stays relatively similar between the training and testing sets.

The Random Forest model uses 100 decision trees, `random_state=42` for reproducibility, and `class_weight="balanced"` because machine failures are relatively uncommon in the dataset.

Since the dataset contains significantly more normal operating records than failure records, I decided to evaluate the model using several different metrics instead of relying on accuracy alone.

### Visualization Module (`visualizations.py`)

This module handles the interactive charts and visualizations throughout the application.

I used Plotly because it allows users to interact with the charts rather than simply viewing static images. Users can hover over different parts of the graphs to examine values and better understand the results.

The four main visualization functions include:

- `plot_sensor_distribution()` - Displays the distribution of a selected machine measurement.
- `plot_failure_rates()` - Displays machine failure rates across different measurement ranges, along with a smoothed trend line calculated using SciPy.
- `plot_feature_importance()` - Displays which measurements were most important to the Random Forest model.
- `plot_confusion_matrix()` - Shows how many machine records were classified correctly and incorrectly.

I also added SciPy to help visualize trends in the machine failure-rate charts. The original bars display the observed failure rates, while the smoothed line makes it easier to see the overall pattern across different measurement ranges. The smoothed line is only meant to help visualize trends and does not represent additional predictions from the machine learning model.

I used ipywidgets to create an interactive dashboard in the notebook. Users can select different measurements, switch between chart types, and filter the records by product type.

This allows users to explore the dataset without having to manually change the Python code.

### Machine Failure Prediction Tool

In addition to the visualizations, I created a tool that allows users to enter their own machine operating measurements and generate a prediction using the trained Random Forest model.

Users can enter the following information:

- Product type (L, M, or H)
- Air temperature (K)
- Process temperature (K)
- Rotational speed (rpm)
- Torque (Nm)
- Tool wear (min)

After entering the measurements, users can click **Predict Machine Failure** to generate a prediction.

The application displays whether the model predicts normal operation or a potential machine failure, along with the model's estimated failure probability.

Before generating a prediction, the application validates the entered measurements and prepares them using the same feature structure as the training data.

I also added a feature that checks whether the entered measurements fall outside the ranges observed in the dataset. If a measurement is outside the observed range, the application displays a warning that the prediction may be unreliable. This does not prevent the model from making a prediction, but it helps users understand one of the limitations of entering unusual machine operating conditions.

It is important to note that these results are estimates generated by the machine learning model, not guaranteed predictions of actual equipment failures.

## Testing

Throughout development, I used pytest to test several important parts of the project.

I followed a modified Test-Driven Development approach where practical. For some functions, especially those involving data validation and preparation, I used tests with known expected results to verify that the code behaved correctly.

For other parts of the project, such as the machine learning model and interactive visualizations, I used tests alongside manual testing to check the results.

The project currently contains **11 unit tests** covering:

- Data validation and feature preparation.
- Random Forest training and evaluation.
- Feature importance calculations.
- Plotly visualization functions.
- Validation and preparation of user-entered machine measurements.

For example, one of the tests checks whether the evaluation function calculates the correct classification metrics using a small dataset with known predictions.

Another test checks whether a user-entered machine's product type is encoded correctly and whether the input columns are arranged in the correct order.

I also tested the interactive notebook manually to make sure the dropdown menus, charts, and machine prediction tool worked as expected.

While these tests don't cover every possible situation, they helped me catch errors and verify that the main parts of the application were functioning correctly.

## Installation and Setup

### Requirements

Before running the application, make sure you have the following installed:

- Python 3.12 or newer.
- [uv](https://docs.astral.sh/uv/).
- Visual Studio Code with the Python and Jupyter extensions, or another environment capable of running Jupyter Notebooks.
- Git, if cloning the repository from the command line.

### 1. Download the Repository

Clone the GitHub repository using the following command:

```powershell
git clone https://github.com/jnoback1/predictive-maintenance-intelligence-system-CSC333.git
```

Then navigate into the project directory:

```powershell
cd predictive-maintenance-intelligence-system-CSC333
```

Alternatively, download the repository as a ZIP file from GitHub and extract it.

### 2. Install Dependencies

Run the following command from the main project directory:

```powershell
uv sync --locked
```

This creates the project's virtual environment and installs the dependencies using `pyproject.toml` and `uv.lock`.

The required dataset, `ai4i2020.csv`, is included in the repository, so it does not need to be downloaded separately.

### 3. Open the Jupyter Notebook

Open the project folder in Visual Studio Code.

Next, open `predictive_maintenance.ipynb` and select the Python kernel associated with the project's `.venv` environment.

Once the correct kernel is selected, use **Run All** to execute the notebook.

The notebook will load and validate the dataset, display a dataset summary, train the Random Forest model, display the evaluation results, and initialize the interactive visualizations and prediction tool.

## How to Use the Application

Once the notebook has finished running, users can interact with the different features of the application.

### Dataset Summary

The first section of the notebook displays a summary of the dataset, including the total number of machine records, number of machine failures, overall failure rate, and average sensor measurements.

This provides a basic overview of the dataset before exploring the visualizations or generating predictions.

### Interactive Data Visualization

In the visualization section, users can select a measurement from the **Sensor** dropdown menu.

The **Chart** dropdown allows users to switch between a sensor distribution chart and a machine failure-rate chart.

The **Product Type** dropdown allows users to display records from all product types or filter by L, M, or H.

The charts update automatically when users change their selections.

The failure-rate charts display the observed failure rates alongside a SciPy-smoothed trend line to help users identify patterns across different measurement ranges.

The notebook also displays the Random Forest feature importance chart and confusion matrix.

### Machine Failure Prediction

In the Machine Failure Prediction Tool section, users can enter different machine operating conditions using the provided input fields.

After entering the measurements, click **Predict Machine Failure**.

The application will display the predicted machine condition and estimated failure probability.

If any entered measurements fall outside the ranges observed in the dataset, the application will also display warnings explaining which measurements are outside those ranges.

Users can change the measurements and generate additional predictions to see how the model responds to different operating conditions.

## Running Unit Tests

To run the unit tests, open a terminal in the project's main directory and enter:

```powershell
uv run python -m pytest -q
```

Pytest will automatically discover and run the tests located in the `tests` folder.

The repository currently includes 11 unit tests. All 11 passed during the most recent verified testing session.

## Generating Documentation

I included docstrings and type annotations throughout the Python modules to help document the code and make the functions easier to understand.

I also used pdoc to generate documentation based on these docstrings.

To generate or regenerate the documentation, run:

```powershell
uv run pdoc data_loader model visualizations -o docs
```

This creates a `docs` folder containing HTML documentation for the three main Python modules.

The generated documentation can be opened in a web browser to review the modules, functions, parameters, and return values.

## Architecture Diagram

The diagram below shows how the different parts of the application work together.

The Jupyter Notebook serves as the main interface and communicates with the data processing, machine learning, and visualization modules.

The dataset is loaded and validated before the input features are prepared for model training. The trained model then generates predictions and evaluation results, which are displayed through the notebook alongside the interactive visualizations.

The architecture also includes the dataset summary, custom machine prediction tool, input range warnings, and SciPy-smoothed visualization trends.

![Predictive Maintenance Intelligence System Architecture](PredictiveMaintenanceUpdated.drawio.png)
(Diagram updated 12/2/2026. Older version can be found in repository root.)

I created the architecture diagram using [diagrams.net](https://app.diagrams.net/).

## Limitations and Future Improvements

Although the application demonstrates a complete machine learning workflow, there are some limitations worth mentioning.

One of the biggest limitations is that the AI4I dataset contains synthetic machine records rather than actual operating data collected from industrial equipment.

Another limitation is that machine failures are relatively uncommon in the dataset. Because of this, a model could achieve high overall accuracy while still missing some actual failures. This is why I included precision, recall, F1 score, and a confusion matrix when evaluating the model.

The predictions are also limited to the features available in the dataset and should not be treated as reliable predictions for actual industrial equipment.

The SciPy-smoothed trends are intended only to make patterns easier to visualize. They do not represent future machine behavior or guarantee that a relationship exists between a particular measurement and machine failure.

If I were to continue developing this project, I would be interested in using real machine sensor data, experimenting with additional machine learning algorithms, and possibly creating a standalone interface using Streamlit.

For now, my main goal was to build an application that demonstrates data preparation, machine learning, testing, and interactive visualization while applying the Python concepts covered throughout CSC333.

## AI Disclosure

I used ChatGPT as a development assistance tool throughout this project. This included help with writing and improving Python code, troubleshooting errors, creating and improving unit tests, documenting functions, and better understanding certain programming concepts.

I reviewed and integrated the code into my project, ran the application and tests, and worked through issues that came up during development. I also used ChatGPT to help organize and improve the writing in this README.

## Dataset Reference

UCI Machine Learning Repository. [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).