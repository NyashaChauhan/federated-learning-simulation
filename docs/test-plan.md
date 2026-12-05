
# MNIST Data Partitioning - Test Plan

## 1. Introduction

### Purpose
This document defines the test cases for validating the MNIST data partitioning module used in the Federated Learning Simulation. The module distributes the MNIST dataset among five clients using IID and non-IID data partitioning strategies.

### Scope
Testing focuses on dataset loading, client-wise data distribution, partitioning correctness, sample assignment, label distribution, CNN model validation, local client training, FedAvg aggregation, federated training and dashboard execution.

## 2. Test Cases

### TC-01: Successful MNIST Dataset Loading

**Test Description:** Verify that the MNIST dataset is loaded successfully and that images and corresponding labels are accessible.

**Expected Result:** The dataset should load without errors. Images and labels should be available and non-empty.

**Actual Result:** PASS. The training dataset loaded successfully with 60,000 samples and the testing dataset loaded with 10,000 samples using `python check_data.py`.

**Execution Steps:**
1. Executed `python check_data.py`.
2. Verified the training and testing dataset sizes.

**Status:** PASS

---

### TC-02: Distribution of Data Among Five Clients

**Test Description:** Verify that the MNIST dataset is distributed among exactly five clients.

**Expected Result:** All five clients should receive their assigned portions of the dataset.

**Actual Result:** PASS. IID partitioning distributed 60,000 samples equally among five clients, with 12,000 samples per client. Non-IID partitioning distributed the samples according to the assigned digit classes.

**Execution Steps:**
1. Executed `python check_data.py`.
2. Checked the sample count of all five clients for IID and non-IID partitioning.

**Status:** PASS

---

### TC-03: IID Data Partitioning

**Test Description:** Verify that the dataset is partitioned among five clients using the IID strategy.

**Expected Result:** Each client should receive a relatively similar distribution of digit labels (0–9).

**Actual Result:** PASS. IID partitioning randomly distributed 60,000 samples among five clients. Each client received 12,000 samples with relatively similar digit label distributions.

**Execution Steps:**
1. Executed `python check_data.py`.
2. Inspected the digit label distribution of each client.

**Status:** PASS

---

### TC-04: Non-IID Data Partitioning

**Test Description:** Verify that the dataset is partitioned among five clients using the non-IID strategy.

**Expected Result:** Clients should receive different and uneven distributions of digit labels according to the selected partitioning strategy.

**Actual Result:** PASS. Each client received two digit classes:
- Client 0: digits 0 and 1
- Client 1: digits 2 and 3
- Client 2: digits 4 and 5
- Client 3: digits 6 and 7
- Client 4: digits 8 and 9

All ten digit classes were covered.

**Execution Steps:**
1. Executed `python check_data.py`.
2. Inspected the label distribution of all five clients.

**Status:** PASS

---

### TC-05: Unique Assignment of Every Sample

**Test Description:** Verify that every sample in the dataset is assigned to exactly one client.

**Expected Result:** Every sample should be assigned exactly once, with no missing or duplicated samples.

**Actual Result:** PASS. The verification confirmed 60,000 total samples and 60,000 unique samples for both IID and non-IID partitioning. No missing or duplicated samples were detected.

**Execution Steps:**
1. Executed `python check_data.py`.
2. Checked the total number of allocated samples.
3. Checked the number of unique samples for both partitioning strategies.

**Status:** PASS

---

### TC-06: Label Distribution Across Clients

**Test Description:** Check the number and distribution of each digit label (0–9) assigned to the five clients.

**Expected Result:** IID partitions should have relatively similar label distributions, while non-IID partitions should show differences.

**Actual Result:** PASS. IID clients showed relatively similar distributions of digit labels, while non-IID clients received only their assigned two digit classes. The distributions matched the implemented partitioning strategy.

**Execution Steps:**
1. Executed `python check_data.py`.
2. Inspected the label distribution for IID and non-IID clients.

**Status:** PASS

---

## 3. Integration Testing

### IT-01: CNN Model Initialization and Forward Pass

**Test Description:** Verify CNN model initialization and forward propagation.

**Execution Steps:**
1. Executed `python check_model.py`.
2. Checked input, label and output tensor shapes.
3. Verified loss calculation.

**Expected Result:** CNN model should initialize successfully and produce an output with ten class scores for each input image.

**Actual Result:** PASS. Input shape was `[32, 1, 28, 28]`, label shape was `[32]`, and output shape was `[32, 10]`. Loss calculation and forward pass completed successfully.

**Status:** PASS

---

### IT-02: Local Client Training

**Test Description:** Verify that individual clients can train their local CNN models.

**Execution Steps:**
1. Executed `python check_all_clients.py`.
2. Verified that all five clients completed one epoch of local training.
3. Executed `python check_client.py` to verify individual client training.

**Expected Result:** Clients should complete local training and calculate training loss and accuracy.

**Actual Result:** PASS. All five clients completed local training successfully. Individual client training also completed, with a recorded training loss of approximately 1.8900 and accuracy of 48.16%.

**Status:** PASS

---

### IT-03: FedAvg Aggregation

**Test Description:** Verify that the server correctly aggregates model weights received from multiple clients using Federated Averaging.

**Execution Steps:**
1. Executed `python check_fedavg.py`.
2. Checked the aggregated global weights.
3. Executed `python check_fedavg_cnn.py` to verify CNN aggregation.

**Expected Result:** The server should aggregate client model weights and update the global model successfully.

**Actual Result:** PASS. FedAvg aggregation produced global weights `[3.6667, 4.6667]`. CNN aggregation also completed successfully with five clients and 60,000 total samples.

**Status:** PASS

---

### IT-04: Multi-Round Federated Training

**Test Description:** Verify federated training across multiple communication rounds involving five clients and a central server.

**Execution Steps:**
1. Executed `python check_federated.py`.
2. Observed five communication rounds.
3. Verified client training and global model updates.
4. Checked final training and testing metrics.

**Expected Result:** All clients should participate in federated training, the server should aggregate model weights after each round, and the global model should be evaluated successfully.

**Actual Result:** PASS. All five communication rounds completed successfully. The global model was updated after every round.

Final training accuracy: 97.77%

Final test accuracy: 65.85%

Final test loss: 1.1410

**Observation:** Training accuracy was higher than test accuracy, indicating a gap between training and generalization performance.

**Status:** PASS

---

### IT-05: Global Model Evaluation

**Test Description:** Verify that the trained global model is evaluated on the MNIST test dataset.

**Execution Steps:**
1. Executed `python check_federated.py`.
2. Observed global test loss and accuracy across all five rounds.

**Expected Result:** The global model should produce test loss and accuracy values after federated training.

**Actual Result:** PASS. Global model evaluation completed successfully. The final test accuracy was 65.85%, and the final test loss was 1.1410.

**Status:** PASS

---

### IT-06: CNN-Based FedAvg Aggregation

**Test Description:** Verify aggregation of CNN model weights from five clients.

**Execution Steps:**
1. Executed `python check_fedavg_cnn.py`.
2. Checked the number of clients and total samples.
3. Verified the global model update.

**Expected Result:** CNN weights from all five clients should be aggregated successfully.

**Actual Result:** PASS. Aggregation completed successfully with five clients and 60,000 total samples. The global model was updated successfully.

**Status:** PASS

---

## 4. Dashboard Testing

### DT-01: Dashboard Execution

**Test Description:** Verify that the Streamlit dashboard launches successfully.

**Execution Steps:**
1. Installed the required dashboard dependencies in the project virtual environment.
2. Executed `python -m streamlit run dashboard/app.py`.
3. Opened the dashboard in the browser.

**Expected Result:** The dashboard should launch and display the experiment configuration and navigation pages.

**Actual Result:** PASS. The FedLab dashboard launched successfully at `localhost:8501`. The Playground and experiment configuration interface were displayed.

**Status:** PASS

---

### DT-02: IID Dashboard Experiment

**Test Description:** Verify federated training using IID data distribution through the dashboard.

**Execution Steps:**
1. Selected IID as the data distribution strategy.
2. Started the federated experiment.
3. Observed all five clients and five communication rounds.
4. Recorded the final global model metrics.

**Expected Result:** All five clients should complete training across five communication rounds, and the dashboard should display global model metrics.

**Actual Result:** PASS. All five communication rounds completed successfully. All five clients completed their local training.

Final global test accuracy: 93.90%

Final global training accuracy: 92.14%

Final global test loss: 0.1989

**Status:** PASS

---

### DT-03: NON-IID Dashboard Experiment

**Test Description:** Verify federated training using NON-IID data distribution through the dashboard.

**Execution Steps:**
1. Selected NON-IID as the data distribution strategy.
2. Started the federated experiment.
3. Observed all five clients and five communication rounds.
4. Recorded the final global model metrics.

**Expected Result:** All five clients should complete training across five communication rounds, and the dashboard should display global model metrics.

**Actual Result:** PASS. All five communication rounds completed successfully. All five clients completed their local training.

Final global test accuracy: 69.12%

Final global training accuracy: 97.73%

Final global test loss: 1.0789

**Status:** PASS

---

## 5. Experiment Comparison

| Metric | IID | NON-IID |
|---|---:|---:|
| Number of clients | 5 | 5 |
| Communication rounds | 5 | 5 |
| Global test accuracy | 93.90% | 69.12% |
| Global training accuracy | 92.14% | 97.73% |
| Global test loss | 0.1989 | 1.0789 |
| Client completion | All completed | All completed |

### Observations

1. Both IID and NON-IID experiments completed all five communication rounds successfully.
2. IID achieved a higher global test accuracy of 93.90%, compared with 69.12% for NON-IID.
3. NON-IID achieved higher training accuracy but lower test accuracy.
4. The difference in test accuracy between IID and NON-IID was 24.78 percentage points.
5. The results show that the data distribution strategy affects global model performance.

---

## 6. Environment and Dependency Observations

1. Python version used: 3.11.9.
2. A project virtual environment (`.venv`) was created and activated.
3. PyTorch 2.15.0+cpu and TorchVision 0.29.2+cpu were installed successfully.
4. NumPy 1.26.4 was used because the NumPy 2.5.5 version specified in `requirements.txt` was incompatible with the Python 3.11 environment.
5. Streamlit, Pandas and Plotly were installed separately to run the dashboard.
6. The original `requirements.txt` does not currently include the dashboard dependencies.

**Dependency issue:** The existing requirements file should be reviewed and updated by the project team to include compatible dependency versions and the dashboard libraries.

---

## 7. Test Execution Summary

| Test Category | Total | Passed | Failed | Not Run |
|---|---:|---:|---:|---:|
| Original data partitioning tests | 6 | 6 | 0 | 0 |
| Integration tests | 6 | 6 | 0 | 0 |
| Dashboard tests | 3 | 3 | 0 | 0 |
| **Total** | **15** | **15** | **0** | **0** |

**Overall Result:** All 15 recorded test cases completed successfully.

**Note:** Results represent the observed execution environment and experiment configurations. The dashboard comparison uses the final metrics displayed during the respective IID and NON-IID runs.
