
# Federated Learning Simulation on MNIST

A simulation of Federated Learning using the Federated Averaging (FedAvg) algorithm on the MNIST handwritten digit dataset.

## Overview

This project demonstrates how multiple clients can collaboratively train a shared machine learning model without sharing their local training data.

It compares centralized training with federated training under IID and non-IID data distributions. The project uses a Convolutional Neural Network (CNN) and the FedAvg algorithm to aggregate model parameters from participating clients.

This is a single-machine simulation of multiple federated clients.

## Objectives

- Implement a basic federated learning simulation.
- Understand and implement the FedAvg algorithm.
- Compare IID and non-IID data distributions.
- Evaluate federated learning against centralized training.
- Visualize model performance across training rounds.

## Technology Stack

- Python
- PyTorch
- TorchVision
- NumPy
- Pandas
- Streamlit
- Plotly
- Matplotlib

## Project Structure

```text
federated-learning-simulation/
│
├── dashboard/
│   └── app.py
│
├── docs/
│   ├── problem-statement.md
│   ├── srs.md
│   ├── test-plan.md
│   └── experiment-results.md
│
├── fl/
│   ├── model.py
│   ├── data.py
│   ├── client.py
│   ├── server.py
│   ├── federated.py
│   └── centralized.py
│
├── check_data.py
├── check_model.py
├── check_client.py
├── check_all_clients.py
├── check_fedavg.py
├── check_fedavg_cnn.py
├── check_federated.py
├── check_centralized.py
├── requirements.txt
└── README.md
```

## Installation

### Prerequisites

- Python 3.11
- pip
- Git

### 1. Clone the repository

```bash
git clone https://github.com/NyashaChauhan/federated-learning-simulation.git
cd federated-learning-simulation
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\Scripts\activate
```

**Linux/macOS**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

Install the project dependencies using:

```bash
pip install -r requirements.txt
```

The dashboard also uses Streamlit, Pandas, and Plotly.

```bash
pip install streamlit pandas plotly
```

The tested environment used NumPy 1.26.4. Refer to the project test documentation for dependency compatibility notes.

## Usage

### Launch the dashboard

From the project root, run:

```bash
python -m streamlit run dashboard/app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

### Run an experiment

1. Open the Playground page.
2. Select an IID or Non-IID data distribution.
3. Configure the number of communication rounds.
4. Set local epochs, learning rate, and batch size.
5. Start the experiment.
6. Observe training progress and model performance.

The dashboard provides visualizations for training analysis, data distribution, model comparison, and experiment history.

## Results

The simulation was tested using five clients and five communication rounds.

Observed dashboard experiment results:

| Metric | IID | Non-IID |
|---|---:|---:|
| Training Accuracy | 92.14% | 97.73% |
| Test Accuracy | 93.90% | 69.12% |
| Test Loss | 0.1989 | 1.0789 |

The IID experiment achieved 24.78 percentage points higher test accuracy than the Non-IID experiment in the recorded runs.

These values are observed experimental results, not guaranteed outcomes for every run.

For detailed test cases, experimental observations, and limitations, see [Experiment Results](docs/experiment-results.md).

## Contributors

- Nyasha Chauhan

## Development Workflow

This project follows an iterative development approach using GitHub.

- Tasks are tracked using GitHub Issues.
- Features are developed using separate branches.
- Pull requests are used to review and merge changes.
- Progress is tracked through project milestones.
