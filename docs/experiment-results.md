
# Experiment Results and Analysis

## 1. Introduction

This document presents the experimental observations and validation results for the Federated Learning Simulation on the MNIST handwritten digit dataset.

The experiments evaluate data partitioning, local model training, Federated Averaging (FedAvg), and the performance of federated learning under IID and non-IID data distributions.

## 2. Experimental Environment

The validation was performed using the following environment:

| Component | Details |
|---|---|
| Python | 3.11.9 |
| Deep Learning Framework | PyTorch 2.15.0+cpu |
| TorchVision | 0.29.2+cpu |
| NumPy | 1.26.4 |
| Environment | Python virtual environment |
| Execution Device | CPU |
| Dataset | MNIST |

The dashboard additionally uses Streamlit, Pandas, and Plotly.

**Dependency note:** The tested environment used NumPy 1.26.4. The repository's original `requirements.txt` specifies NumPy 2.5.5. Dependency compatibility should be reviewed to ensure reproducible installation.

## 3. Dataset and Data Partitioning

The MNIST dataset was used for training and evaluation.

| Dataset Split | Number of Samples |
|---|---:|
| Training | 60,000 |
| Testing | 10,000 |

The training dataset was distributed among five simulated clients using two partitioning strategies.

### 3.1 IID Partitioning

In the IID (Independent and Identically Distributed) approach, the training dataset was randomly shuffled and divided among five clients.

Each client received 12,000 samples.

| Client | Number of Samples |
|---|---:|
| Client 0 | 12,000 |
| Client 1 | 12,000 |
| Client 2 | 12,000 |
| Client 3 | 12,000 |
| Client 4 | 12,000 |
| **Total** | **60,000** |

### 3.2 Non-IID Partitioning

In the non-IID approach, each client received samples belonging to two specific digit classes.

| Client | Assigned Digit Classes |
|---|---|
| Client 0 | 0, 1 |
| Client 1 | 2, 3 |
| Client 2 | 4, 5 |
| Client 3 | 6, 7 |
| Client 4 | 8, 9 |

The number of samples per client may vary because MNIST contains different numbers of examples for different digit classes.

### 3.3 Partition Validation

The validation confirmed:

- 60,000 samples were distributed across the clients.
- All 60,000 training samples were uniquely assigned.
- No missing or duplicate sample indices were detected.
- Both IID and non-IID partitioning completed successfully.

## 4. Model Architecture and Training Configuration

A Convolutional Neural Network (CNN) was used for handwritten digit classification.

The model consists of:

1. First convolutional layer: 1 input channel and 32 output channels, with a 3 × 3 kernel.
2. ReLU activation and 2 × 2 max pooling.
3. Second convolutional layer: 32 input channels and 64 output channels, with a 3 × 3 kernel.
4. ReLU activation and 2 × 2 max pooling.
5. Flattening layer.
6. Fully connected layer with 128 hidden units and ReLU activation.
7. Output layer with 10 units corresponding to the digit classes.

### 4.1 Training Configuration

The default federated training configuration is:

| Parameter | Value |
|---|---:|
| Number of clients | 5 |
| Communication rounds | 5 |
| Local epochs | 1 |
| Batch size | 32 |
| Learning rate | 0.01 |
| Optimizer | Stochastic Gradient Descent |
| Loss function | Cross Entropy Loss |

The dashboard allows users to modify the number of rounds, local epochs, learning rate, and batch size.

## 5. Federated Averaging

The FedAvg algorithm is used to aggregate model parameters received from participating clients.

The server calculates a sample-size-weighted average of the client model parameters:

\[
W_{global} = \sum_{k=1}^{K} \frac{n_k}{N} W_k
\]

Where:

- \(K\) represents the number of clients.
- \(n_k\) represents the number of training samples held by client \(k\).
- \(N\) represents the total number of training samples.
- \(W_k\) represents the model parameters from client \(k\).
- \(W_{global}\) represents the aggregated global model parameters.

The validation confirmed that FedAvg successfully aggregated model parameters from five clients using their respective sample sizes.

## 6. Experimental Results

### 6.1 Federated Training Run

A separate basic federated training validation was performed over five communication rounds.

| Metric | Observed Result |
|---|---:|
| Number of communication rounds | 5 |
| Final training accuracy | 97.77% |
| Final test accuracy | 65.85% |
| Final test loss | 1.1410 |

### 6.2 IID and Non-IID Dashboard Experiments

The following results were recorded during dashboard experiments using five clients and five communication rounds.

| Metric | IID | Non-IID |
|---|---:|---:|
| Training Accuracy | 92.14% | 97.73% |
| Test Accuracy | 93.90% | 69.12% |
| Test Loss | 0.1989 | 1.0789 |

### 6.3 Comparison and Observations

The recorded IID experiment achieved a test accuracy of 93.90%, while the non-IID experiment achieved 69.12%.

The difference in test accuracy was 24.78 percentage points.

Observations:

- IID partitioning produced higher test accuracy in the recorded dashboard experiments.
- Non-IID training produced higher training accuracy but lower test accuracy in the recorded runs.
- The non-IID experiment also recorded a higher test loss.
- The results demonstrate how differences in client data distributions can influence federated model performance.

These are observed experimental results. They are not guaranteed outcomes for every execution.

### 6.4 Preliminary Dashboard Comparison

The dashboard Overview page also contains an initial static comparison:

| Approach | Test Accuracy |
|---|---:|
| Centralized | 97.67% |
| Federated IID | 93.58% |
| Federated Non-IID | 72.11% |

These values are displayed as preliminary results in the dashboard source code. They are separate from the observed dashboard runs reported above.

The dashboard indicates that controlled comparisons using fixed random seeds are still pending. The preliminary values should therefore not be treated as results from the same experimental runs.

## 7. Validation and Testing Summary

A total of 15 test cases were executed.

| Test Category | Number of Test Cases |
|---|---:|
| Data Partitioning | 6 |
| Integration | 6 |
| Dashboard | 3 |
| **Total** | **15** |

### 7.1 Test Summary

| Test Status | Count |
|---|---:|
| Passed | 15 |
| Failed | 0 |

All 15 recorded test cases passed.

### 7.2 Key Validation Results

- MNIST dataset loading completed successfully.
- IID and non-IID data partitioning completed successfully.
- CNN forward pass and loss calculation were successful.
- Local training completed successfully for all five clients.
- FedAvg aggregation was validated using test weights and CNN model parameters.
- Five-round federated training completed successfully.
- The Streamlit dashboard launched successfully.
- The Playground and experiment configuration interface were accessible.

## 8. Dashboard

The Streamlit dashboard provides an interactive interface for exploring the federated learning simulation.

The dashboard includes:

- **Playground:** Configure and execute federated learning experiments.
- **Overview:** Display initial model comparison metrics.
- **Data Distribution:** Explore IID and non-IID client distributions.
- **Model Comparison:** Compare model performance.
- **Training Analysis:** Visualize training metrics across rounds.
- **Experiment History:** View experiment history within the current dashboard session.
- **About Project:** Display project information.

The experiment history is maintained in Streamlit session state and is not stored in a persistent database.

## 9. Limitations

The current implementation has the following limitations:

1. The project simulates multiple clients on a single machine rather than deploying them across separate physical devices.
2. The experiments are executed using CPU-based computation in the tested environment.
3. Controlled comparisons using fixed random seeds are still pending.
4. Dashboard experiment history is session-based and is not persisted across sessions.
5. The preliminary comparison metrics displayed on the Overview page are static values.
6. The simulation demonstrates federated training concepts but does not implement a complete production-level privacy or security infrastructure.

## 10. Conclusion

The project successfully demonstrates a basic federated learning workflow using the FedAvg algorithm on the MNIST dataset.

The validation confirmed successful dataset partitioning, local client training, model aggregation, and dashboard execution.

The recorded experiments showed that IID data partitioning achieved higher test accuracy than non-IID partitioning in the observed dashboard runs. This highlights the impact of data distribution on federated learning performance.

The implementation provides a foundation for further experimentation with federated learning algorithms, client configurations, and data distributions.
