
# Software Requirements Specification (SRS)
## Federated Learning Simulation on MNIST

### 1. Purpose

The purpose of this system is to simulate a Federated Learning environment using the MNIST handwritten digit dataset. It demonstrates how multiple clients can collaboratively train a shared machine learning model without directly sharing their local training data.

The system uses the Federated Averaging (FedAvg) algorithm to aggregate locally trained model weights and evaluate the performance of federated learning under different data distributions.

### 2. Project Objectives

The primary objectives of the system are:

- To understand and demonstrate the working of Federated Learning.
- To implement the Federated Averaging (FedAvg) algorithm.
- To simulate five clients independently training a shared model.
- To compare IID and non-IID data distributions.
- To evaluate federated learning against centralized training.
- To visualize model accuracy across multiple communication rounds.

### 3. Intended Users

The system is intended for:

- **Students and Learners:** To understand Federated Learning concepts and the FedAvg algorithm through practical simulation.
- **Developers:** To explore the implementation of federated training and client-server model aggregation.
- **Machine Learning Enthusiasts and Researchers:** To experiment with different data distributions and analyse their impact on model performance.

### 4. Functional Requirements

The system shall:

- **FR-01:** Load and preprocess the MNIST handwritten digit dataset.
- **FR-02:** Partition the dataset among five simulated clients.
- **FR-03:** Support IID and non-IID data distributions across clients.
- **FR-04:** Enable each client to independently train a local neural network model using its assigned dataset.
- **FR-05:** Send locally trained model weights to a central server for aggregation.
- **FR-06:** Implement the Federated Averaging (FedAvg) algorithm to generate an updated global model.
- **FR-07:** Repeat the federated training process across multiple communication rounds.
- **FR-08:** Support centralized model training as a baseline for comparison.
- **FR-09:** Evaluate and compare model performance under centralized, IID federated and non-IID federated training.
- **FR-10:** Visualize model accuracy across training rounds.
- **FR-11:** Provide a basic interactive interface for running simulations and viewing results.

### 5. Non-Functional Requirements

- **Performance:** The system should execute local training and model aggregation within a reasonable time.
- **Usability:** The interface should be simple and understandable, allowing users to run simulations and view performance results.
- **Reliability:** The system should execute training rounds and aggregation consistently without unexpected failures.
- **Maintainability:** The codebase should be modular, organized and easy to modify or extend.
- **Reproducibility:** The system should support consistent experimental comparisons under the same configurations.
- **Data Privacy:** Raw client training data should remain local and should not be directly shared with the central server.
- **Compatibility:** The system should be developed using Python and compatible libraries and frameworks, including PyTorch, NumPy, Pandas, FastAPI, Streamlit and Matplotlib.

