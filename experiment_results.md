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