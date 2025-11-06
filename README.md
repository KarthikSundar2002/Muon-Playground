# Muon Playground

## An Experiment to learn about Muon 

Goal - Train CIFAR10 to get 94% accuracy as fast as possible on a A4000

Reference - [KellerJordan](https://github.com/KellerJordan/cifar10-airbench)

### Current Analysis
The Training is performed on a single A4000 GPU.

Run 1: All Optimizations with Muon Optimizer 
    Takes 8.73 Seconds to train to get a test accuracy of 94.2%

Run 2: All Optimizations with SGD Optimizer (The Optimizations applied are slightly different - Look at the awesome implementation of [KellerJordan](https://github.com/KellerJordan/cifar10-airbench/blob/master/legacy/airbench94_compiled.py))
    Takes 10.6158 Seconds to train and gets a test accuracy of 93.99%