# MNIST Data Partitioning - Test Plan

## 1. Introduction

### Purpose
This document defines the test cases for validating the MNIST data partitioning module used in the Federated Learning Simulation. The module distributes the MNIST dataset among five clients using IID and non-IID data partitioning strategies.

### Scope
Testing focuses on dataset loading, client-wise data distribution, partitioning correctness, sample assignment and label distribution.

## 2. Test Cases

### TC-01: Successful MNIST Dataset Loading

**Test Description:** Verify that the MNIST dataset is loaded successfully and that images and corresponding labels are accessible.

**Expected Result:** The dataset should load without errors. Images and labels should be available and non-empty.

**Actual Result:** Not Run

### TC-02: Distribution of Data Among Five Clients

**Test Description:** Verify that the MNIST dataset is distributed among exactly five clients.

**Expected Result:** All five clients should receive their assigned portions of the dataset.

**Actual Result:** Not Run

### TC-03: IID Data Partitioning

**Test Description:** Verify that the dataset is partitioned among five clients using the IID strategy.

**Expected Result:** Each client should receive a relatively similar distribution of digit labels (0–9).

**Actual Result:** Not Run

### TC-04: Non-IID Data Partitioning

**Test Description:** Verify that the dataset is partitioned among five clients using the non-IID strategy.

**Expected Result:** Clients should receive different and uneven distributions of digit labels according to the selected partitioning strategy.

**Actual Result:** Not Run

### TC-05: Unique Assignment of Every Sample

**Test Description:** Verify that every sample in the dataset is assigned to exactly one client.

**Expected Result:** Every sample should be assigned exactly once, with no missing or duplicated samples.

**Actual Result:** Not Run

### TC-06: Label Distribution Across Clients

**Test Description:** Check the number and distribution of each digit label (0–9) assigned to the five clients.

**Expected Result:** IID partitions should have relatively similar label distributions, while non-IID partitions should show differences.

**Actual Result:** Not Run

## 3. Test Execution Summary

All test cases are initially marked as Not Run. Actual results will be updated after implementation and testing.

| Total Test Cases | Passed | Failed | Not Run |
|---|---|---|---|
| 6 | 0 | 0 | 6 |