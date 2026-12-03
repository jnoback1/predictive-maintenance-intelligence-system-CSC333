# Predictive Maintenance Intelligence System Installation Guide

## Overview

This guide explains how to download and run my Predictive Maintenance Intelligence System on another machine. The application uses a Jupyter Notebook as its main interface and requires Python and a few external libraries to function.

I used Python 3.12 and `uv` while developing this project. I recommend using the same Python version and following the steps below to avoid issues with different environments or missing dependencies.

The project files, including the AI4I 2020 dataset, are included in the [GitHub repository](https://github.com/jnoback1/predictive-maintenance-intelligence-system-CSC333). The dataset does not need to be downloaded separately.

**Note:** This application is intended for educational purposes only and should not be used for actual maintenance or safety decisions.

## 1. Requirements

Before installing the application, make sure you have the following:

- **Python 3.12:** [Download Python](https://www.python.org/downloads/). Python 3.12 is the version I used for development.
- **uv:** [Installation instructions](https://docs.astral.sh/uv/getting-started/installation/). This manages the project's virtual environment and required libraries.
- **Visual Studio Code:** [Download VS Code](https://code.visualstudio.com/). I used VS Code to run and work with the notebook.
- **Python and Jupyter extensions for VS Code:** Install the following extensions from the Extensions menu in VS Code.
  - [Python (Microsoft)](https://marketplace.visualstudio.com/items?itemName=ms-python.python) - Provides Python support and allows VS Code to recognize the project's virtual environment.
  - [Jupyter (Microsoft)](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter) - Allows users to open and run the application's Jupyter Notebook.

  These are the only two VS Code extensions needed to run the application. Other supporting extensions may be installed automatically.
- **Git:** [Download Git](https://git-scm.com/downloads) if you want to clone the repository from the terminal. You can also download the files as a ZIP instead.

After installing Python and uv, open a new terminal and check that both are available:

```powershell
python --version
uv --version
```

If either command is not recognized, close and reopen the terminal after installation. The computer may also need to have Python or uv added to its PATH.

## 2. Download the Project

Open PowerShell, Command Prompt, or another terminal and run:

```powershell
git clone https://github.com/jnoback1/predictive-maintenance-intelligence-system-CSC333.git
```

Then enter the project folder:

```powershell
cd predictive-maintenance-intelligence-system-CSC333
```

If you do not have Git installed, you can open the repository on GitHub, select **Code**, and choose **Download ZIP**. Extract the ZIP file and open the extracted project folder instead.

Make sure you are working inside the folder that contains `pyproject.toml`, `uv.lock`, `ai4i2020.csv`, and `predictive_maintenance.ipynb` before continuing.

## 3. Set Up the Python Environment

From the main project folder, run:

```powershell
uv sync --locked --python 3.12
```

This creates a `.venv` virtual environment and installs the libraries needed by the application using the existing dependency lockfile.

The main libraries include pandas, NumPy, scikit-learn, SciPy, Plotly, and ipywidgets. The project also includes pytest for testing and pdoc for generating documentation.

You do not need to install these packages one at a time. `uv` handles them using `pyproject.toml` and `uv.lock`.

**Important:** Run the setup command from the project folder, not from a separate folder that happens to contain the repository.

## 4. Open and Run the Application

1. Open **Visual Studio Code**.
2. Select **File > Open Folder** and open `predictive-maintenance-intelligence-system-CSC333`.
3. Open `predictive_maintenance.ipynb`.
4. In the upper right corner of the notebook, select **Select Kernel**.
5. Choose the Python environment in the project's `.venv` folder. On Windows, the interpreter is usually `.venv\Scripts\python.exe`.
6. Select **Run All** to execute the notebook cells in order.

The notebook should load and validate the dataset, display summary statistics, train the Random Forest model, show the model evaluation results, and display the interactive charts and machine failure prediction tool.

The first full run may take a little longer because the Random Forest model must be trained. After the notebook finishes, you can use the controls without editing the Python files.

## 5. Using the Application

### Dataset Summary

The first section displays the number of records, total machine failures, overall failure rate, and average sensor measurements. This gives users a basic overview of the dataset.

### Interactive Visualizations

Use the **Sensor**, **Chart**, and **Product Type** dropdown menus to explore machine measurements and failure rates. The charts are created with Plotly, and the failure rate charts include a smoothed trend line calculated using SciPy.

The notebook also includes feature importance and confusion matrix charts showing the Random Forest model's results.

### Machine Failure Prediction

Scroll to the **Machine Failure Prediction Tool** section. Enter the product type, air temperature, process temperature, rotational speed, torque, and tool wear.

Select **Predict Machine Failure** to display the predicted machine condition and estimated failure probability.

The tool also checks whether the entered measurements fall outside the ranges observed in the dataset. If they do, a warning is displayed. The prediction is still generated, but it may be less reliable.

## 6. Running the Unit Tests

I included pytest tests to check several important functions in the application. To run them, open a terminal in the main project folder and enter:

```powershell
uv run python -m pytest -q
```

The tests check parts of data validation, feature preparation, model training, model evaluation, and visualization. The repository currently includes 11 unit tests. They do not cover every possible case, but they help verify that the main functions work as expected.

If the tests pass and the notebook runs correctly, the basic setup is working.

## 7. Generating Documentation

The Python modules include docstrings and type annotations. I used pdoc to generate HTML documentation from them.

To generate the documentation, run:

```powershell
uv run pdoc data_loader model visualizations -o docs
```

This creates a `docs` folder containing HTML documentation that can be opened in a browser. You can regenerate these files if the source code changes.

## 8. Common Setup Problems

### The `uv` command is not recognized

Make sure uv is installed using the [official installation instructions](https://docs.astral.sh/uv/getting-started/installation/). After installing it, reopen your terminal and try `uv --version` again.

If you installed uv using pip, you may also be able to run it through the Python installation where it was installed:

```powershell
python -m uv --version
```

If this works, you can use `python -m uv` in place of `uv` for the setup commands. Make sure this Python is the one where uv is installed.

### The notebook cannot find a module

Make sure you ran the environment setup command from the main project folder. Also check that the notebook is using the Python interpreter from the project's `.venv` folder rather than another Python installation.

### The dataset cannot be found

The file `ai4i2020.csv` must be in the same project folder as the notebook and Python modules. The notebook loads the dataset using a relative file path, so opening and running the project from the correct folder is important.

### The charts or dropdown menus do not appear

Make sure the Python and Jupyter extensions are installed in VS Code, select the correct kernel, and use **Restart Kernel** followed by **Run All**. Interactive widgets should appear when the notebook cells finish executing.

### The results are not exactly the same

The model uses a fixed random seed to make training more reproducible. Using the same dataset and locked dependencies should give consistent results, but differences in environments can sometimes affect behavior. The goal is to reproduce the application and its functionality rather than guarantee identical results on every possible computer.

## Final Notes

I included the source code, dataset, dependency files, and README in the repository so that another user can set up the application without needing files from my personal computer.

For a more detailed explanation of the program, its modules, and technical design, see [README.md](../README.md).