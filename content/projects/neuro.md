---
title: "Neuro — C++ Deep Learning Library"
draft: false
description: "An open-source, GPU-first deep learning library written in C++20, featuring a custom automatic differentiation engine, CPU and CUDA backends, native cuDNN acceleration, residual networks, model serialization, training checkpoints and performance profiling. Achieves 92.50% CIFAR-10 test accuracy using ResNet18."
tags:
  - C++
  - Deep Learning
  - Automatic Differentiation
  - CUDA
  - cuDNN
  - ArrayFire
  - GPU Computing
  - Performance Optimization
  - CMake
  - Software Engineering
  - Docker
---

## Overview

**Neuro** is an open-source, GPU-first deep learning library written in C++20, inspired by the design and usability of PyTorch.

The project started as an exploration of how deep learning frameworks work internally, rather than simply using their existing abstractions to train neural networks.

I developed the main framework components, including tensor abstractions, dynamic computational graphs, reverse-mode automatic differentiation, neural network modules, optimizers, loss functions, data loading and training utilities.

The underlying numerical operations are primarily handled by **ArrayFire**, allowing Neuro to execute computations on both CPU and CUDA-compatible GPUs. An optional native **cuDNN backend** accelerates convolution forward and backward operations.

The latest public release, **v0.4.0 — Model Architecture & Performance**, introduces custom nested neural network architectures, residual connections, model serialization, training checkpoints and GPU performance profiling.

### Project Highlights

| Achievement | Result |
|-------------|--------|
| CIFAR-10 test accuracy | **92.50%** |
| Best validation accuracy | **93.62%** |
| ResNet18 trainable parameters | 11,173,962 |
| Training speedup with native cuDNN | **9.59×** |
| ResNet18 training duration | 1h 34m 40s |
| Computation backends | CPU and CUDA |
| Latest release | v0.4.0 |

The reported speedup was measured in a controlled local ResNet18 profiling experiment. Classification results were obtained from individual training runs.

The project combines deep learning theory with systems programming, GPU interoperability, performance optimization, numerical validation and software engineering.

[View the source code](https://github.com/LiamLeirs/neuro) · [Latest release](https://github.com/LiamLeirs/neuro/releases/tag/v0.4.0)

---

## Project Architecture

The library is organized into several layers of abstraction:

```text
Training API
    │
    ├── Trainer
    ├── Metrics
    ├── DataLoader
    ├── Learning rate schedulers
    ├── Checkpointing
    └── Performance profiling
            │
Neural Network API
    │
    ├── Modules and nested architectures
    ├── Residual networks
    ├── Activation functions
    ├── Loss functions
    ├── Optimizers
    └── Model state management
            │
Tensor and Autograd Engine
    │
    ├── Tensor operations
    ├── Computational graphs
    └── Gradient propagation
            │
Numerical Computation
    │
    ├── ArrayFire
    │   ├── CUDA backend
    │   └── CPU backend
    │
    └── Optional native cuDNN backend
        ├── Convolution forward
        ├── Input gradient computation
        └── Filter gradient computation
```

Each layer builds on the functionality provided by the layers below it.

This separation allows individual components to be used independently. Users can work directly with tensors and automatic differentiation, implement their own training loops, construct custom neural network architectures or use the higher-level Trainer API.

The optional cuDNN implementation is integrated beneath the public tensor API, allowing existing models to benefit from accelerated convolution without architectural changes.

---

## Tensor Engine

The tensor abstraction forms the foundation of the library.

Each tensor wraps an ArrayFire array and maintains the information necessary for automatic differentiation.

The tensor API supports:

- elementwise arithmetic
- broadcasting
- matrix multiplication
- transposition
- reshaping and dimension reordering
- differentiable convolution and pooling
- indexing, slicing, padding, cropping and flipping
- batched cropping with independent sample offsets
- conditional selection and dropout
- tensor stacking
- reductions
- mathematical functions
- activation functions
- gradient tracking

One of the main challenges was designing tensor operations that work consistently across different input shapes while remaining compatible with automatic differentiation.

Broadcasting, for example, requires more than expanding compatible dimensions during the forward pass. During the backward pass, gradients must also be reduced back to the original input shapes.

The tensor engine provides a common abstraction over both computation backends, allowing higher-level neural network components to remain independent of backend-specific implementation details.

---

## Automatic Differentiation

One of the central components of Neuro is its custom **reverse-mode automatic differentiation engine**.

Rather than relying on an existing automatic differentiation library, I implemented a dynamic computational graph that is constructed as tensor operations are executed.

Each differentiable operation records:

- its resulting tensor
- references to its parent tensors
- a backward function describing how gradients propagate through the operation

When backward propagation is requested, the computational graph is traversed in reverse topological order, applying the chain rule and accumulating gradients.

For example:

```cpp
#include <neuro/Tensor.hpp>
#include <iostream>

using namespace neuro;

int main() {
    Tensor x({2.0f}, true);
    Tensor y({3.0f}, true);

    Tensor z = x * y + x;
    z.backward();

    std::cout << z.data().scalar<float>() << '\n';
    std::cout << x.grad().scalar<float>() << '\n';
    std::cout << y.grad().scalar<float>() << '\n';
}
```

The corresponding computational graph is:

```text
x = 2       y = 3
  │           │
  ├─────┬─────┘
  │     ↓
  │  Multiply
  │     │
  │     ↓
  └─── Add
        │
        ↓
      z = 8
```

The resulting value is `8`, with gradients of `4` and `2` with respect to `x` and `y`, respectively.

Because `x` contributes to the result through multiple computational paths, its gradient must accumulate contributions from both paths.

This is one of the important differences between implementing individual derivative functions and implementing a complete automatic differentiation engine.

Gradient accumulation also enables more complex architectures, including residual networks, where activations contribute to the output through multiple computational paths.

### Computational Graph Ownership

Managing the lifetime of computational graphs was another important engineering challenge.

Neuro uses shared ownership of internal tensor implementations so that intermediate tensors remain available during backward propagation, even after their original C++ variables go out of scope.

The graph design also avoids circular ownership references that could prevent intermediate tensors from being released.

This required careful consideration of C++ ownership semantics, smart pointers, lambda captures and object lifetimes.

### Gradient Tracking Control

Neuro provides a mechanism for temporarily disabling gradient tracking.

```cpp
{
    NoGradGuard guard;
    Tensor predictions = model(inputs);
}
```

The guard uses RAII to restore the previous gradient tracking state when it goes out of scope.

Gradient tracking state is thread-local, and nested guards are supported.

This is particularly useful during model evaluation, where constructing computational graphs would introduce unnecessary memory and computational overhead.

---

## CPU and GPU Computation

Neuro delegates most numerical tensor operations to ArrayFire.

The library currently supports two computation backends:

| Backend | Description |
|---------|-------------|
| CUDA | GPU-accelerated computation on NVIDIA GPUs |
| CPU | CPU-based computation without requiring a GPU |

The backend is selected at CMake configuration time:

```bash
cmake -S . -B build -DNEURO_BACKEND=CUDA
```

Or:

```bash
cmake -S . -B build -DNEURO_BACKEND=CPU
```

Both backends expose the same Neuro API.

Using ArrayFire allowed me to focus on framework-level engineering challenges, particularly automatic differentiation, tensor semantics, neural network abstractions and training infrastructure.

The CUDA backend is the default, reflecting the project's GPU-first design.

### Native cuDNN Acceleration

As the framework evolved towards deeper convolutional architectures, the performance of ArrayFire's convolution implementation became a significant bottleneck.

In v0.4.0, I introduced an optional native cuDNN convolution backend that integrates directly with Neuro's tensor and automatic differentiation engine.

The implementation supports:

- FP32 convolution forward operations
- convolution input gradient computation
- convolution filter gradient computation
- heuristic algorithm selection
- convolution algorithm caching
- reusable GPU workspace management
- CUDA device pointer interoperability
- CUDA stream interoperability
- RAII-based resource management

ArrayFire continues to handle tensor storage and general numerical operations, while cuDNN executes supported convolution operations directly on the GPU.

The accelerated backend can be enabled during configuration:

```bash
cmake -S . -B build-cudnn \
    -DNEURO_BACKEND=CUDA \
    -DNEURO_ENABLE_CUDNN=ON \
    -DCMAKE_BUILD_TYPE=Release
```

No changes to the public Tensor or neural network module APIs are required.

When cuDNN is disabled, or when a convolution uses an unsupported data type, Neuro continues to use the standard ArrayFire implementation.

---

## GPU Performance Engineering

One of the most technically interesting parts of v0.4.0 was investigating why training a deeper convolutional network was considerably slower than expected.

Rather than immediately attempting to optimize individual operations, I first introduced profiling infrastructure to identify the dominant execution costs.

### Training Phase Profiling

The Trainer can optionally measure individual phases of the training and evaluation process:

- data loading
- gradient clearing
- forward propagation
- loss computation
- backward propagation
- optimizer updates
- metric computation

Profiling can be enabled through:

```cpp
trainer.setProfiling(true);
```

GPU operations are asynchronous, and ArrayFire also uses deferred expression evaluation.

Consequently, measuring the execution time of a C++ function does not necessarily measure the actual GPU computation associated with that function.

The profiler explicitly materializes relevant expressions and synchronizes GPU execution at measurement boundaries to obtain more meaningful phase-level timings.

Profiling is optional because these synchronization points can influence execution performance.

### Identifying the Convolution Bottleneck

Initial profiling of ResNet18 showed that forward and backward propagation accounted for approximately 97% of measured training time.

I then implemented convolution microbenchmarks to isolate individual operations across representative convolution shapes.

These benchmarks indicated that convolution forward operations and filter gradient computation were particularly expensive in the existing ArrayFire implementation.

This motivated the introduction of a dedicated cuDNN convolution backend rather than attempting to optimize unrelated parts of the framework.

### Integrating ArrayFire and cuDNN

A significant implementation challenge was reconciling Neuro's logical NCHW tensor convention with ArrayFire's column-major memory layout and cuDNN's tensor descriptors.

Neuro represents image batches using the following logical dimensions:

```text
N × C × H × W
```

However, ArrayFire stores arrays in column-major order, while conventional contiguous cuDNN NCHW tensors use a different physical memory ordering.

The integration therefore requires appropriate dimension reordering before passing tensor data to cuDNN.

The implementation also needs to account for the difference between mathematical convolution and the cross-correlation convention commonly used in neural networks.

Other engineering challenges included:

- accessing ArrayFire-managed GPU memory safely
- managing device pointer locks and lifetimes
- executing cuDNN operations on the appropriate CUDA stream
- creating and destroying cuDNN descriptors
- selecting supported convolution algorithms
- limiting and reusing temporary GPU workspace
- preserving gradient accumulation semantics
- maintaining compatibility with the original ArrayFire implementation

These concerns are encapsulated within the internal convolution backend rather than exposed through the public tensor API.

### Convolution Performance Results

I compared the standard ArrayFire convolution implementation with the native cuDNN implementation using the same ResNet18 architecture and profiling workload.

| Parameter | Value |
|-----------|-------|
| GPU | NVIDIA GeForce RTX 3070 (8 GB) |
| Model | ResNet18 |
| Precision | FP32 |
| Training samples | 2,048 |
| Batch size | 64 |
| Batches per epoch | 32 |
| Epochs | 2 |
| Validation | Disabled |
| Profiling | Enabled |

The results were:

| Metric | ArrayFire | Native cuDNN | Speedup |
|--------|----------:|-------------:|--------:|
| Total execution time | 54.516 s | 5.683 s | **9.59×** |
| Mean forward phase per epoch | 15.649 s | 0.866 s | **18.07×** |
| Mean backward phase per epoch | 11.218 s | 1.850 s | **6.06×** |

Native cuDNN acceleration reduced total execution time by approximately **89.6%** in this experiment.

The improvement made training substantially deeper convolutional architectures practical on my existing GPU.

These results describe a controlled local profiling workload rather than a universal speedup guarantee. They are not a performance comparison against PyTorch or another established deep learning framework.

### Optimizer Performance and Deferred Evaluation

A second performance issue became apparent when comparing profiled and non-profiled training.

Unexpectedly, disabling profiling resulted in significantly lower training throughput.

This was particularly interesting because profiling introduces additional synchronization and would ordinarily be expected to reduce performance.

Further investigation showed that explicitly materializing the optimizer state after each Adam or AdamW optimization step substantially improved non-profiled execution.

| Configuration | Execution time | Approximate throughput |
|---------------|---------------:|-----------------------:|
| Original non-profiled execution | 15.170 s | 270 samples/s |
| After optimizer state materialization | 5.925 s | 691 samples/s |

Both measurements used the reduced ResNet18 workload of 2,048 samples over two epochs.

This represents approximately a **2.56× improvement** in non-profiled execution.

The behavior was consistent with a performance issue involving deferred ArrayFire expressions across successive optimization steps, although the exact internal JIT mechanism was not independently established.

Interestingly, materializing intermediate moment expressions too early produced a substantial performance regression. Materializing the complete optimizer state at the end of the optimization step proved considerably more effective.

This investigation highlighted the importance of understanding expression evaluation, execution boundaries and GPU synchronization when working with numerical computation libraries.

---

## Neural Network API

Neuro provides a modular neural network API inspired by PyTorch.

The current implementation includes:

- a common neural network module abstraction
- fully connected linear layers
- 2D convolutional layers
- max, average and global average pooling
- flattening
- BatchNorm1D and BatchNorm2D
- dropout
- training and evaluation modes
- sequential model composition
- custom nested modules
- recursive parameter and buffer registration
- residual blocks
- ResNet18
- hierarchical model summaries
- ReLU and LeakyReLU
- Sigmoid and Tanh
- Softmax and LogSoftmax

Models can be constructed by composing individual modules:

```cpp
nn::Sequential model(
    nn::Linear(784, 128),
    nn::ReLU(),
    nn::Linear(128, 10)
);
```

The individual layers use differentiable tensor operations, allowing gradients to propagate through the complete network without requiring each module to implement a separate backward method.

The model's trainable parameters can be passed directly to an optimizer.

### Custom Model Architectures

Earlier versions of Neuro primarily focused on sequential model composition.

Although sequential models are sufficient for many architectures, they cannot naturally express networks containing branching computation paths, skip connections or more complex module hierarchies.

In v0.4.0, I extended the module system to support custom nested architectures.

The module system now provides:

- recursive parameter collection
- recursive buffer collection
- named parameters and buffers
- submodule registration
- recursive training and evaluation mode propagation
- hierarchical model inspection
- model state extraction and restoration

Parameters represent trainable model values, while buffers store persistent non-trainable state, such as the running statistics used by batch normalization.

This distinction is important because buffers must be preserved during serialization but should not be updated by optimizers.

### Residual Networks

Residual connections provide a practical demonstration of the extended module system and automatic differentiation engine.

A residual block combines a learned transformation with a shortcut connection:

```text
Input
  │
  ├──────────────────────┐
  │                      │
Convolution              │
  │                      │
Batch Normalization      │
  │                      │
ReLU                     │
  │                      │
Convolution              │
  │                      │
Batch Normalization      │
  │                      │
  └──────── Add ─────────┘
             │
            ReLU
             │
           Output
```

When spatial dimensions or channel counts change, the shortcut path can use a projection to make the tensors compatible.

The automatic differentiation engine propagates gradients through both computational paths and accumulates their contributions at shared parent tensors.

Using these building blocks, I implemented ResNet18 with support for a CIFAR-compatible input stem.

```cpp
#include <neuro/models/ResNet.hpp>
#include <neuro/nn/Summary.hpp>

neuro::models::ResNet18 model(
    10,
    neuro::models::ResNetStem::CIFAR
);

neuro::nn::summary(model);
```

The CIFAR-10 configuration contains **11,173,962 trainable parameters** and **9,600 buffer elements**.

This architecture serves as an integration test for many of the framework's capabilities, including nested modules, gradient accumulation, convolution, batch normalization, optimization and model persistence.

### Model Inspection

Neuro supports hierarchical model summaries that provide an overview of registered modules, trainable parameters and persistent buffers.

The summary functionality relies on the same recursive module structure used by parameter collection and model serialization.

This makes it possible to inspect complex architectures without manually traversing every individual layer.

### Optimization and Loss Functions

The current release implements three optimizers:

- Stochastic Gradient Descent (SGD)
- Adam
- AdamW

SGD and Adam support coupled weight decay, while AdamW applies decoupled weight decay.

Learning rates can be adjusted without resetting optimizer state.

Neuro also provides three loss functions:

- Mean Squared Error
- Mean Absolute Error
- Cross-Entropy Loss

These components are integrated with the tensor and automatic differentiation engine, allowing users to implement custom training loops without depending on the higher-level Trainer abstraction.

---

## Model Serialization and Checkpointing

Training larger neural networks introduced the need to preserve model and optimizer state beyond the lifetime of a single training process.

In v0.4.0, I implemented model serialization, optimizer state serialization and training checkpoints.

The model state includes trainable parameters and persistent buffers, identified through hierarchical names.

The framework supports:

- saving and loading model state
- saving and restoring optimizer state
- saving training checkpoints
- restoring compatible training state
- retaining the best model according to a validation metric

An important distinction is that model serialization preserves the state of an existing architecture rather than reconstructing arbitrary C++ model definitions.

### Best-Model Checkpointing

The Trainer can monitor a configurable metric and save the model whenever that metric improves.

For example:

```cpp
ModelCheckpoint checkpoint(
    "best_model.neuro",
    PlateauMode::Max
);

trainer.setCheckpoint(checkpoint, "val_accuracy");

trainer.fit(train_loader, val_loader, 100);

saveCheckpoint(
    trainer.stateDict(),
    "training_checkpoint.neuro"
);

model.loadStateDict(load("best_model.neuro"));

auto results = trainer.evaluate(test_loader);
```

This allows the final training state and the best validation-performing model to be preserved independently.

Best-model checkpointing is particularly useful when training continues after validation performance begins to plateau or when the model starts to overfit.

The ResNet18 experiment demonstrates this behavior: training completed all 100 epochs, but the model from epoch 82 was selected for final evaluation because it achieved the highest validation accuracy.

---

## Dataset and Data Loading

Neuro includes a dataset abstraction and a reusable DataLoader for batched training.

The data loading API supports:

- custom dataset implementations
- tensor-based datasets
- MNIST datasets with flattened and image layouts
- CIFAR-10 datasets
- configurable batch sizes
- optional shuffling
- incomplete final batches
- dataset-specific batch loading

### Optimized MNIST Batch Loading

An important implementation decision was separating dataset storage from the tensors used during training.

Rather than storing the complete MNIST dataset in GPU memory, the dataset stores raw image and label data in CPU memory.

The optimized batch-loading implementation:

- selects the requested samples
- constructs contiguous image and label buffers
- arranges image data according to ArrayFire's column-major layout
- transfers complete batches to the selected computation backend
- converts image values to floating-point tensors
- normalizes pixel values

This avoids constructing and transferring a separate tensor for every individual image when preparing a batch.

The general dataset abstraction also provides a default batching implementation, while specialized datasets can override it when a more efficient approach is available.

### Dataset Transforms and Augmentation

The transform API supports normalization, random horizontal flipping and random cropping, with composable pipelines and separate input and target transformations.

```cpp
TransformDataset train(
    train_dataset,
    Compose(
        RandomCrop(32, 32, 4),
        RandomHorizontalFlip(0.5),
        Normalize(mean, stddev)
    )
);
```

A key engineering challenge was preserving efficient batch loading while supporting transformations that require independent random decisions for each image.

Batched random cropping constructs gather indices for each sample on the computation backend, avoiding a host-side loop over individual images.

TransformDataset uses optimized batch transformations when supported and falls back to sample-wise processing otherwise.

### Debugging a Rare Random Crop Failure

During an extended ResNet18 training run, a random cropping operation unexpectedly produced an out-of-range crop offset.

The failure only appeared after millions of images had been processed, making it difficult to reproduce through ordinary testing.

I isolated the issue by generating and inspecting large numbers of random values using ArrayFire.

The investigation demonstrated that ArrayFire's CUDA random number generator could occasionally return exactly `1.0f`.

The original offset calculation assumed that generated values were strictly below one:

```text
offset = floor(random_value × (maximum_offset + 1))
```

When the random value was exactly one, the calculated offset exceeded the valid range.

The issue was resolved by clamping generated offsets to their maximum valid value.

This was a useful example of how numerical boundary conditions can remain undetected during smaller experiments but become relevant when an operation is executed millions of times.

---

## Training API

After implementing the individual neural network components, I introduced a reusable **Trainer API** to reduce the amount of boilerplate required for training and evaluating models.

The Trainer coordinates:

- forward propagation
- loss computation
- gradient resetting
- backward propagation
- optimizer updates
- metric accumulation
- epoch-level and batch-level reporting
- model evaluation
- training history
- per-epoch validation and learning rate tracking
- learning rate scheduling
- early stopping
- best-model checkpointing
- automatic switching between training and evaluation modes
- execution phase profiling

A complete ResNet18 training configuration can be expressed as:

```cpp
models::ResNet18 model(
    10,
    models::ResNetStem::CIFAR
);

nn::CrossEntropyLoss criterion;

AdamW optimizer(
    model.parameters(),
    0.001,
    0.9,
    0.999,
    1e-8,
    0.0001
);

CosineAnnealingLR scheduler(
    optimizer,
    100,
    1e-5
);

ModelCheckpoint checkpoint(
    "best_model.neuro",
    PlateauMode::Max
);

Trainer trainer(model, optimizer, criterion);

trainer.addMetric<metrics::Accuracy>("accuracy");
trainer.setScheduler(scheduler);
trainer.setCheckpoint(checkpoint, "val_accuracy");
trainer.setVerbosity(Verbosity::Batch);

auto history = trainer.fit(
    train_loader,
    val_loader,
    100
);

model.loadStateDict(load("best_model.neuro"));

auto results = trainer.evaluate(test_loader);
```

The Trainer supports extensible metrics through a common metric interface.

Custom metrics can be registered using a templated API, while their implementation remains independent of the training loop.

This makes the Trainer reusable across different datasets, models, optimizers, loss functions and evaluation requirements.

The scheduling API supports:

- StepLR
- ExponentialLR
- CosineAnnealingLR
- ReduceLROnPlateau

Early stopping and model checkpointing can monitor training or validation metrics independently of the scheduler.

Training and evaluation modes propagate recursively through nested models, allowing dropout and batch normalization to behave appropriately during training and inference.

### Training Progress

For longer training runs, the Trainer provides batch-level progress reporting, including:

- current epoch and batch
- accumulated loss
- sample throughput
- elapsed time
- estimated remaining time

The output can be configured through silent, epoch-level and batch-level verbosity modes.

This functionality became particularly useful when training ResNet18 for 100 epochs.

---

## MNIST Classification

To validate the complete framework, I implemented an end-to-end handwritten digit classification example using MNIST.

The example uses Neuro's own tensor abstraction, automatic differentiation engine, neural network modules, optimizer, loss function, dataset, DataLoader and Trainer.

### Model Architecture

| Layer | Output Features |
|-------|----------------:|
| Input | 784 |
| Linear + ReLU | 128 |
| Linear | 10 |

The network contains **101,770 trainable parameters**.

### Training Configuration

| Parameter | Value |
|-----------|------:|
| Training samples | 60,000 |
| Test samples | 10,000 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Epochs | 10 |
| Loss function | Cross-Entropy Loss |

### Results

| Metric | Result |
|--------|-------:|
| Final training loss | 0.0324 |
| Final training accuracy | 99.11% |
| Test loss | 0.0815 |
| Test accuracy | **97.57%** |

The model correctly classified **9,757 out of 10,000 test images** after 10 training epochs.

Training accuracy was accumulated across batches during the final training epoch, while test accuracy was measured separately using the trained model.

The purpose of this experiment was not to achieve state-of-the-art MNIST accuracy, but to demonstrate that the complete framework could successfully train and evaluate a neural network on a real dataset.

A subsequent convolutional MNIST example achieved **98.82% test accuracy**.

---

## Convolutional Neural Networks

In v0.2.0, I extended the tensor and autograd engine to support 2D convolution, max pooling, average pooling, global average pooling, reshaping and dimension reordering.

One of the main engineering challenges was reconciling Neuro's NCHW tensor convention with ArrayFire's column-major layout and convolution conventions.

The forward and backward operations must preserve the correct spatial and channel ordering, including when padding, stride and dilation are used.

### CIFAR-10: Improving Generalization

The original v0.2.0 CNN reached 73.24% test accuracy and 95.72% online training accuracy.

This motivated the next release, which focused on regularization and training infrastructure.

The v0.3.0 model uses three convolutional blocks with batch normalization, ReLU and max pooling, followed by a fully connected classifier with batch normalization and dropout.

| Parameter | Value |
|-----------|------:|
| Training samples | 40,000 |
| Validation samples | 10,000 |
| Test samples | 10,000 |
| Trainable parameters | 357,514 |
| Optimizer | AdamW |
| Weight decay | 0.0001 |
| Initial learning rate | 0.001 |
| Minimum learning rate | 0.00001 |
| Scheduler | CosineAnnealingLR |
| Batch size | 128 |
| Epochs | 50 |
| Dropout | 0.5 |
| Augmentation | Random crop and horizontal flip |

Training uses four of the original CIFAR-10 training batches, with the fifth reserved for validation.

The official test batch is held out for final evaluation.

Normalization uses reference statistics from the full original training set rather than statistics recomputed from the reduced training split.

The updated model correctly classified 8,409 of the 10,000 test images, achieving **84.09% test accuracy**, an improvement of 10.85 percentage points over the previous release.

Final validation accuracy was 84.70%, with a validation loss of 0.4397.

Training took 27 minutes and 16 seconds on an NVIDIA RTX 3070.

### Historical Training Curves

![CIFAR-10 CNN training and validation accuracy over 50 epochs](/images/neuro/cifar10_accuracy.svg)

*Training and validation accuracy of the v0.3.0 convolutional network.*

![CIFAR-10 CNN training and validation loss over 50 epochs](/images/neuro/cifar10_loss.svg)

*Training and validation cross-entropy loss of the v0.3.0 convolutional network.*

These experiments demonstrated the integration of Neuro's autograd engine, convolutional layers, regularization, augmentation, optimizer and training utilities.

---

## ResNet18 on CIFAR-10

The primary demonstration of v0.4.0 is a ResNet18 implementation trained on CIFAR-10.

This experiment validates the framework's ability to train a substantially deeper architecture containing nested modules, residual connections and millions of trainable parameters.

The network was trained using Neuro's own automatic differentiation engine, neural network components, optimizer, dataset utilities and Trainer, with native cuDNN acceleration for convolution operations.

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Architecture | ResNet18 with CIFAR stem |
| Trainable parameters | 11,173,962 |
| Buffer elements | 9,600 |
| Training samples | 40,000 |
| Validation samples | 10,000 |
| Test samples | 10,000 |
| Optimizer | AdamW |
| Weight decay | 0.0001 |
| Initial learning rate | 0.001 |
| Minimum learning rate | 0.00001 |
| Scheduler | CosineAnnealingLR |
| Batch size | 64 |
| Epochs | 100 |
| Loss function | Cross-Entropy Loss |
| Augmentation | Random crop and horizontal flip |
| Backend | CUDA with native cuDNN |
| GPU | NVIDIA GeForce RTX 3070 (8 GB) |

### Results

| Metric | Result |
|--------|-------:|
| Total training time | 1h 34m 40s |
| Mean time per epoch | 56.80 seconds |
| Best epoch | 82 |
| Best validation accuracy | **93.62%** |
| Validation loss at selected checkpoint | 0.4386 |
| Test accuracy | **92.50%** |
| Test loss | 0.5081 |

The model correctly classified **9,250 out of 10,000 test images**.

### Training and Validation Accuracy

![ResNet18 training and validation accuracy over 100 epochs](/images/neuro/resnet18_accuracy.svg)

*Training and validation accuracy generated directly by Neuro's SVG plotting engine. The highest validation accuracy of 93.62% was achieved at epoch 82.*

Training accuracy approaches 100% as optimization progresses, while validation accuracy gradually stabilizes around 93%.

The increasing difference between training and validation accuracy indicates that the model begins to overfit the training data.

### Training and Validation Loss

![ResNet18 training and validation loss over 100 epochs](/images/neuro/resnet18_loss.svg)

*Cross-entropy loss across 100 training epochs. Training loss continues to decrease, while validation loss increases during the later stages of training.*

Validation loss reaches a minimum earlier in training before gradually increasing, despite continued improvements in validation accuracy.

This behavior is consistent with overfitting and suggests that the model becomes increasingly confident in its predictions, including incorrect predictions on unseen validation samples.

Accuracy and cross-entropy loss capture different aspects of model performance. Accuracy measures whether the predicted class is correct, while cross-entropy also considers the confidence assigned to the correct class.

Consequently, classification accuracy can continue improving even when validation loss increases.

### Checkpoint Selection and Final Evaluation

The training run completed all 100 epochs.

Rather than automatically evaluating the model from the final epoch, Neuro's best-model checkpointing mechanism retained the model with the highest validation accuracy.

The selected checkpoint was obtained at epoch 82, with a validation accuracy of 93.62%.

This checkpoint was reloaded before evaluating the model on the independent test set, resulting in **92.50% test accuracy**.

The test set was not used for training or checkpoint selection.

The checkpoint was selected based on validation accuracy rather than minimum validation loss, reflecting the primary objective of maximizing classification accuracy.

Although checkpointing does not eliminate overfitting, it prevents the final training epoch from automatically determining which model is used for evaluation.

### Learning Rate Schedule

![ResNet18 cosine learning rate schedule](/images/neuro/resnet18_lr.svg)

*Cosine learning rate annealing from an initial learning rate of 0.001 towards a minimum learning rate of 0.00001.*

The learning rate gradually decreases throughout training, allowing larger parameter updates during the early stages of optimization and progressively smaller updates during later stages.

### Classification Performance Across Releases

| Model | Test loss | Test accuracy |
|-------|----------:|--------------:|
| MNIST MLP | 0.0815 | 97.57% |
| MNIST CNN | 0.0351 | 98.82% |
| CIFAR-10 CNN (v0.2.0) | 1.3498 | 73.24% |
| CIFAR-10 CNN (v0.3.0) | 0.4668 | 84.09% |
| CIFAR-10 ResNet18 (v0.4.0) | 0.5081 | **92.50%** |

The ResNet18 experiment improved CIFAR-10 test accuracy by:

- **8.41 percentage points** compared with v0.3.0.
- **19.26 percentage points** compared with v0.2.0.

These results demonstrate the evolution of Neuro from a basic automatic differentiation library into a framework capable of training substantially more complex neural networks.

The experiments are individual local training runs rather than a controlled ablation study.

Architecture, training duration, regularization, batch size and optimization settings differ between releases, so the improvements cannot be attributed to any single feature.

The complete training results and performance measurements are available in the [v0.4.0 release notes](https://github.com/LiamLeirs/neuro/releases/tag/v0.4.0).

---

## Training Visualization and Custom SVG Rendering

All training curves presented on this page were generated directly by Neuro using a plotting engine implemented in C++, rather than an external plotting library.

### How the Plotting Engine Works

I designed the visualization API around two layers:

- a low-level SVG document renderer
- a higher-level plotting abstraction

The renderer generates SVG markup for drawing primitives such as lines, rectangles, polylines, circles and text.

The plotting layer converts numerical series into drawing coordinates and handles axis scaling, tick generation, gridlines, colors, labels and legends.

The API integrates directly with the Trainer's history, so generating a plot requires only a few lines of C++:

```cpp
neuro::viz::Plot plot;

plot.addSeries(history, "loss")
    .addSeries(history, "val_loss")
    .title("Training and Validation Loss")
    .xlabel("Epoch")
    .ylabel("Loss")
    .save("loss.svg");
```

The same API supports accuracy, learning rate and arbitrary numerical series.

Plots can be saved as scalable vector graphics or opened in the default Linux viewer using `show()`.

Implementing this involved coordinate transformations, numerical tick generation, XML escaping and platform-specific display behavior.

The result is a self-contained visualization component that can export training curves without Python, Matplotlib or an additional plotting dependency.

SVG generation does not require a graphical environment, making it suitable for headless training environments.

---

## Testing and Validation

A significant part of the project is dedicated to testing individual framework components.

Neuro uses GoogleTest to validate numerical operations, framework components and their integration.

The test suite has grown substantially since the 992 tests in v0.2.0.

The tests cover:

- tensor arithmetic and broadcasting
- matrix multiplication
- automatic differentiation
- gradient accumulation
- gradient tracking control
- indexing and slicing
- neural network layers
- activation functions
- loss functions
- optimizers
- dataset loading and batching
- metrics
- training and evaluation
- convolution and pooling
- numerical gradient checks
- CIFAR-10 loading and image layouts
- SVG serialization and plotting
- batch normalization and dropout
- dataset transforms and batched augmentation
- weight decay and learning rate schedulers
- early stopping
- validation history
- recursive module registration
- residual connections
- ResNet18
- hierarchical model summaries
- model and optimizer serialization
- training checkpoints
- best-model checkpointing
- training progress and profiling
- native cuDNN convolution
- invalid inputs and error handling

Testing automatic differentiation is particularly important because an incorrect gradient can produce plausible-looking training behavior while silently affecting optimization.

### Numerical Validation

Convolution implementations are validated using reference computations, analytical gradient checks and finite-difference gradient approximations.

The optional cuDNN implementation is also tested against the existing ArrayFire convolution implementation.

Tests cover different convolution configurations, including variations in kernel dimensions, stride, padding and dilation.

Both convolution implementations must preserve the same public tensor semantics and gradient propagation behavior.

### Self-Contained Unit Tests

In v0.4.0, I removed the test suite's dependency on external MNIST and CIFAR-10 datasets.

Dataset-related functionality can now be tested without downloading the complete datasets.

This makes the test suite easier to execute in clean environments and removes unnecessary external data dependencies from continuous integration.

MNIST and CIFAR-10 are only required when executing the corresponding dataset-based training examples and profiling experiments.

### Release Verification

| Configuration | Verification | Status |
|---------------|--------------|--------|
| CPU backend | Automated CI unit tests | Passing |
| CUDA backend | Automated CI compilation | Passing |
| CUDA with ArrayFire convolution | Local unit tests | Passing |
| CUDA with native cuDNN convolution | Local unit tests | Passing |
| Installed CMake package | External consumer project | Passing |
| Installed cuDNN-enabled package | External convolution execution | Passing |

Native cuDNN execution from an independent consumer project was additionally verified using cuDNN API logging.

---

## Continuous Integration

To make the build and testing process reproducible, I created separate Docker environments for CPU and CUDA.

The CI infrastructure separates dependency image construction from regular source code compilation.

### Prebuilt Dependency Images

CPU and CUDA dependency images are hosted on GitHub Container Registry.

| Backend | Base environment | ArrayFire version |
|---------|------------------|-------------------|
| CPU | Ubuntu 24.04 | 3.10.0 |
| CUDA | NVIDIA CUDA 12.8.1 / Ubuntu 24.04 | 3.10.0 |

The CPU dependency image uses a multi-stage Docker build.

ArrayFire is compiled from source in the first stage, with CPU support enabled and unnecessary computation backends and graphical components disabled.

The resulting installation is copied into the final image alongside the required numerical dependencies and build tools.

The CUDA dependency image uses NVIDIA's CUDA development environment and includes a prebuilt ArrayFire installation.

CUDA driver stub configuration allows the project to compile and link on GitHub-hosted runners without requiring a physical NVIDIA GPU.

Neither dependency image downloads external training datasets.

### Dependency Image Workflow

A dedicated, manually triggered GitHub Actions workflow builds and publishes the dependency images independently of regular CI runs.

The CPU and CUDA images can be rebuilt separately or together.

Docker Buildx and GitHub Actions layer caching reduce repeated dependency build work.

This avoids rebuilding ArrayFire or reinstalling system dependencies on every source code change.

### Automated Build and Test Workflow

GitHub Actions runs two independent jobs on pushes and pull requests targeting the main branch:

| CI Job | Purpose |
|--------|---------|
| Linux CUDA Build | Compile the library, examples and tests |
| Linux CPU Tests | Compile the project and execute the unit test suite |

Standard GitHub-hosted runners used by the workflow do not provide the NVIDIA GPU environment required for CUDA runtime testing.

The CPU backend therefore allows the complete applicable test suite to run automatically in continuous integration.

CUDA runtime behavior, including the optional native cuDNN implementation, is validated locally on an NVIDIA GPU.

The automated CUDA build currently verifies the standard ArrayFire CUDA configuration without enabling native cuDNN acceleration.

### Build Optimization

The CI infrastructure incorporates:

- prebuilt dependency images
- Docker Buildx layer caching
- Ninja-based parallel compilation
- persistent ccache compiler caching
- separate CPU and CUDA compiler caches
- compiler cache statistics
- automatic cancellation of superseded CI runs
- direct execution of the GoogleTest test binary

The self-contained unit test suite also removes external dataset downloads from the testing process.

These changes make the build infrastructure more maintainable and reduce repeated dependency installation and compilation work.

---

## Software Packaging and Distribution

An important goal of the project is making Neuro usable as an independent C++ library rather than requiring users to copy source files into their own projects.

The library includes a CMake-based installation and packaging system that exports its public headers, library target, dependency information and version configuration.

After installation, an external CMake project can integrate Neuro using:

```cmake
find_package(Neuro 0.4 CONFIG REQUIRED)

add_executable(my_app main.cpp)

target_link_libraries(my_app PRIVATE Neuro::Neuro)
```

The exported target automatically propagates the required include directories, C++20 compiler requirements and ArrayFire dependency.

For cuDNN-enabled installations, the package configuration also resolves the required CUDA Toolkit and cuDNN dependencies.

This allows external projects to use the accelerated convolution backend without manually configuring its internal dependencies.

Throughout the project's development, I validated:

- building the project from a clean repository clone
- running the complete applicable test suite
- installing the library to a custom location
- discovering the installed package from an independent CMake project
- executing automatic differentiation through the installed library
- training neural networks using the installed library
- using regularization and training utilities from an external project
- executing convolution through a cuDNN-enabled installed package
- verifying native cuDNN execution through API logging

The library is distributed through GitHub under the MIT License.

---

## Limitations

Neuro is an educational and engineering project rather than a replacement for established frameworks such as PyTorch or TensorFlow.

The current release has several limitations:

- platform validation is currently limited to Linux
- recurrent and attention-based layers are not yet implemented
- general numerical computation relies on ArrayFire rather than custom CUDA kernels
- native cuDNN acceleration currently targets FP32 convolution operations
- mixed-precision training is not implemented
- general training callbacks are not yet supported
- early stopping does not automatically restore the best model, although best-model checkpoints can be saved and explicitly reloaded
- native image and feature map visualization are not yet implemented
- gradient-based model interpretation methods are not yet available
- automated CUDA runtime testing is not currently configured
- comprehensive performance comparisons against established frameworks have not been conducted
- the public API remains experimental

GPU execution also does not automatically provide better performance for every workload.

Small tensor operations can be dominated by kernel launch, synchronization and initialization overhead.

The cuDNN integration addresses an identified convolution bottleneck, but further profiling will be necessary to evaluate other parts of the framework and additional neural network architectures.

The CIFAR-10 experiments also demonstrate that increasing model capacity does not eliminate overfitting. Further experiments with regularization, augmentation and checkpoint selection could improve generalization.

---

## What I Would Improve Next

### v0.5.0 — Interpretability & Visualization

The next development milestone focuses on understanding and visualizing neural network behavior.

Rather than treating trained neural networks as black boxes, I want to extend Neuro with tools that expose intermediate representations and explain individual predictions.

Planned improvements include:

- native tensor and image visualization
- optional ArrayFire Forge integration
- feature map visualization
- convolutional filter visualization
- module forward and backward hooks
- intermediate activation and gradient capture
- saliency maps
- Grad-CAM
- Layer-CAM
- class-specific heatmaps
- image overlays and explanation export

This milestone connects with my previous academic research on weakly supervised object localization and class activation mapping techniques.

The trained ResNet18 model provides a practical foundation for demonstrating these methods on a real neural network.

### v0.6.0 — Sequence Modeling & Transformers

The following milestone will extend Neuro beyond fully connected and convolutional architectures.

Planned improvements include:

- additional tensor operations for sequence modeling
- batched matrix multiplication
- embedding layers
- layer normalization
- positional encodings
- scaled dot-product attention
- multi-head attention
- Transformer decoder blocks
- tokenization and sequence datasets
- autoregressive text generation

The primary demonstration of this release will be **NeuroGPT**, a small native C++ language model built and trained using Neuro.

I also plan to explore an interactive demonstration that allows users to generate text and inspect the behavior of the trained model.

### Longer-Term Development

Potential longer-term improvements include:

- generative modeling
- mixed-precision training
- additional GPU acceleration
- computational graph optimization
- reduced CPU-GPU synchronization
- improved memory management
- additional neural network architectures
- more comprehensive API documentation

The long-term goal is to gradually extend Neuro while maintaining a tested, reusable and understandable foundation.

---

## What I Learned

This project has been particularly valuable because it requires understanding deep learning from mathematical, systems programming and software engineering perspectives.

### Deep Learning and Numerical Computation

- implementing reverse-mode automatic differentiation
- constructing and traversing dynamic computational graphs
- understanding gradient accumulation and broadcasting semantics
- implementing differentiable convolution and pooling
- implementing optimization algorithms and loss functions
- implementing regularization and batch normalization
- designing efficient batched image augmentation
- understanding residual connections and branching computational graphs
- evaluating generalization using separate training, validation and test splits
- analyzing overfitting through training and validation metrics
- selecting models independently of the final training epoch

### C++ and Software Architecture

- managing object lifetimes and shared ownership
- applying RAII to gradient tracking and native GPU resources
- designing reusable abstractions using templates and polymorphism
- implementing recursive module hierarchies
- distinguishing trainable parameters from persistent buffers
- designing model and optimizer serialization
- preserving training state across execution boundaries
- maintaining a consistent public API across computation backends
- separating backend-specific implementations from framework abstractions

### GPU Computing and Performance Engineering

- working with GPU-backed numerical arrays
- understanding column-major and row-major memory layouts
- integrating ArrayFire with native cuDNN operations
- managing CUDA device pointers and stream interoperability
- understanding asynchronous GPU execution
- investigating deferred expression evaluation
- implementing meaningful GPU execution profiling
- identifying computational bottlenecks through microbenchmarks
- selecting and caching convolution algorithms
- managing reusable GPU workspace
- debugging rare numerical boundary conditions
- evaluating optimization decisions using controlled measurements

### Testing and Developer Infrastructure

- validating numerical implementations through unit testing
- comparing analytical gradients against numerical approximations
- validating multiple computation backends
- removing external dataset dependencies from unit tests
- configuring reproducible Docker build environments
- creating reusable dependency images
- implementing compiler caching in continuous integration
- packaging and distributing a reusable C++ library
- maintaining documentation, changelogs and versioned releases

The main lesson is that implementing a deep learning framework involves considerably more than implementing the mathematical operations used by neural networks.

The performance investigation in v0.4.0 also demonstrated that optimization decisions should be guided by measurements rather than assumptions.

An apparently straightforward change, such as introducing an evaluation boundary or modifying a GPU operation, can have a substantial and sometimes unexpected effect on execution performance.

**Computational graph correctness, memory ownership, numerical stability, GPU execution, API design, data movement, profiling, testing and software distribution are all essential parts of building a usable deep learning framework.**

---

## Release History

| Release | Focus | Main Achievements |
|---------|-------|-------------------|
| v0.1.0 | Core foundations | Tensor engine, automatic differentiation, neural network modules, MNIST training and CMake packaging |
| v0.2.0 | CNNs & Basic Visualization | Differentiable convolution and pooling, CIFAR-10 support and SVG plotting |
| v0.3.0 | Training & Generalization | Batch normalization, dropout, augmentation, AdamW, scheduling and early stopping |
| v0.4.0 | Model Architecture & Performance | ResNet18, model persistence, checkpointing, native cuDNN acceleration, profiling and improved CI infrastructure |
| v0.5.0 | Interpretability & Visualization | Planned image visualization, feature maps, module hooks and class activation mapping |
| v0.6.0 | Sequence Modeling & Transformers | Planned attention mechanisms, Transformer architectures and NeuroGPT |

---

## Technologies

`C++20` · `ArrayFire` · `CUDA` · `cuDNN` · `GPU Computing` · `Automatic Differentiation` · `Deep Learning` · `Performance Profiling` · `CMake` · `Ninja` · `ccache` · `GoogleTest` · `Docker` · `GitHub Actions` · `GitHub Container Registry` · `Linux`

---

## Links

- [View the source code on GitHub](https://github.com/LiamLeirs/neuro)
- [Neuro v0.4.0 — Model Architecture & Performance](https://github.com/LiamLeirs/neuro/releases/tag/v0.4.0)
- [Neuro v0.3.0 — Training & Generalization](https://github.com/LiamLeirs/neuro/releases/tag/v0.3.0)
- [Neuro v0.2.0 — CNNs & Basic Visualization](https://github.com/LiamLeirs/neuro/releases/tag/v0.2.0)
- [Neuro v0.1.0 — Initial Public Release](https://github.com/LiamLeirs/neuro/releases/tag/v0.1.0)
- [Documentation and getting started](https://github.com/LiamLeirs/neuro#readme)
- [Full changelog](https://github.com/LiamLeirs/neuro/blob/main/CHANGELOG.md)