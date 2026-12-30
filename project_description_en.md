# Project 12: Adaptive Selection of Language Model Execution Settings at Each Layer Based on the Request's Latency Budget

**Teaching assistant:** Dr. Daryani

In interactive and real-time applications, a large language model must produce a response within a specified time limit. Performing all computations at the highest possible precision may be unsuitable for requests with strict deadlines. In contrast, using more approximation and approximate methods can reduce output quality.

The goal of this project is to design an adaptive scheduler that receives a specified latency budget for each request and selects computational resources and approximation levels in a way that preserves output quality as much as possible and increases the probability of completing the request on time.

## Proposed Method

At runtime, the system selects the computation level for each layer or stage based on the remaining time, resource availability, and the cost of the remaining computations. The options to investigate include:

- Performing computations at different precisions: FP16, FP6, INT8, and INT4.
- Reducing the cost of attention by limiting its attention window.
- Dropping some tokens early or reducing the number of tokens processed.
- Exiting the model early when a quality criterion is met.

The scheduler must balance two objectives: preserving response quality and increasing the number of requests completed within the specified time limit. Reducing average latency alone is insufficient to demonstrate success; the latency distribution and deadline miss rate must also be reported.

## Baseline Methods

- Execute all requests using the model's default settings.
- Use a single fixed precision level.
- Use a single fixed approximation level for all requests.
- Use the proposed method, with adaptive selection of approximation levels based on the latency budget.

## Evaluation Scenarios and Expected Plots

- Output quality versus latency budget.
- Latency and response-time percentiles.
- Deadline miss rate versus incoming request rate.
- Number of requests completed within the specified deadline.
- Memory and energy consumption versus approximation level.
- Comparison of the proposed method with the baseline methods under different workloads.

## Project Phases

**Phase 1:** Select the model and dataset, define the quality metric, implement the available approximation options, and measure the latency and quality of each option.

**Phase 2:** Design a scheduler that is aware of the latency budget, implement the configuration-selection policy, evaluate it under different workloads, and analyze the relationship between output quality and the probability of successful completion.

## Final Deliverables

An adaptive inference scheduler, a collection of evaluation results, and an analytical report on quality, latency, and resource consumption.
