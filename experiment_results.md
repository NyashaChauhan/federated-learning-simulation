# Federated Learning Experiment Results

## Experiment 1: IID Data Distribution

- Number of clients: 5
- Communication rounds: 5
- Local epochs: 1
- Final training accuracy: 91.52%
- Final test accuracy: 93.58%
- Final test loss: 0.2168

## Experiment 2: Non-IID Data Distribution

- Number of clients: 5
- Communication rounds: 5
- Local epochs: 1
- Non-IID distribution: Two digit classes per client
- Final training accuracy: 97.60%
- Final test accuracy: 72.11%
- Final test loss: 1.0516

## Initial Observation

The IID experiment achieved higher global test accuracy than the Non-IID experiment.

Under Non-IID distribution, clients achieved high local training accuracy but the aggregated global model performed worse on unseen test data. This illustrates the challenges of heterogeneous data distributions in Federated Learning.

*Note: These are initial experimental observations. A controlled comparison with fixed random seeds and consistent data partitions is still required.*

## Experiment 3: Centralized Learning

- Model: CNN
- Dataset: MNIST
- Training samples: 60,000
- Testing samples: 10,000
- Training epochs: 5
- Batch size: 32
- Learning rate: 0.01
- Final training accuracy: 97.77%
- Final test accuracy: 97.67%
- Final test loss: 0.0739

## Overall Comparison

| Approach | Final Test Accuracy |
|---|---:|
| Centralized | 97.67% |
| Federated IID | 93.58% |
| Federated Non-IID | 72.11% |

## Observations

1. Centralized learning achieved the highest test accuracy.
2. Federated IID performed relatively close to centralized learning.
3. Federated Non-IID showed lower global test accuracy due to heterogeneous client data distributions.
4. The results demonstrate the impact of data distribution on federated learning performance.

Note: These are initial experimental results. A controlled comparison using fixed random seeds and consistent experimental settings is still required.