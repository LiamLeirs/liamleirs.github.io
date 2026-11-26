---
title: "Neuro — C++ Deep Learning Library"
draft: false
description: "A GPU-first deep learning library written in C++20, featuring a custom reverse-mode automatic differentiation engine, CPU and CUDA backends, a neural network training API, convolutional networks, and SVG training visualization."
tags:
  - C++
  - Deep Learning
  - Automatic Differentiation
  - CUDA
  - ArrayFire
  - CMake
  - Software Engineering
  - Docker
---

## Overview

**Neuro** is an open-source, GPU-first deep learning library written in C++20, inspired by the design and usability of PyTorch.

The project started as an exploration of how deep learning frameworks work internally, rather than simply using their existing abstractions to train neural networks.

I implemented the main framework components myself, including tensor abstractions, dynamic computational graphs, reverse-mode automatic differentiation, neural network modules, optimizers, loss functions, data loading, and training utilities.

The underlying numerical operations are handled by **ArrayFire**, allowing Neuro to execute computations on both CPU and CUDA-compatible GPUs without implementing individual CUDA kernels from scratch.

The latest public release, **v0.2.0**, adds convolutional neural networks, CIFAR-10 support and SVG training visualization, with 992 passing tests on both CPU and CUDA.

---

## Project Architecture

The library is organized into several layers of abstraction:

```text
Training API
    │
    ├── Trainer
    ├── Metrics
    └── DataLoader
            │
Neural Network API
    │
    ├── Modules
    ├── Activation functions
    ├── Loss functions
    └── Optimizers
            │
Tensor and Autograd Engine
    │
    ├── Tensor operations
    ├── Computational graphs
    └── Gradient propagation
            │
ArrayFire
    │
    ├── CUDA backend
    └── CPU backend
```

Each layer builds on the functionality provided by the layers below it.

This separation allows individual components to be used independently. Users can work directly with tensors and automatic differentiation, implement their own training loops, or use the higher-level Trainer API.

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
- indexing and slicing
- tensor stacking
- reductions
- mathematical functions
- activation functions
- gradient tracking

One of the main challenges was designing tensor operations that work consistently across different input shapes while remaining compatible with automatic differentiation.

Broadcasting, for example, requires more than expanding compatible dimensions during the forward pass. During the backward pass, gradients must also be reduced back to the original input shapes.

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

### Computational Graph Ownership

Managing the lifetime of computational graphs was another important engineering challenge.

Neuro uses shared ownership of internal tensor implementations so that intermediate tensors remain available during backward propagation, even after their original C++ variables go out of scope.

The graph design also avoids circular ownership references that could prevent intermediate tensors from being released.

This required careful consideration of C++ ownership semantics, smart pointers, lambda captures, and object lifetimes.

### Gradient Tracking Control

Neuro also provides a mechanism for temporarily disabling gradient tracking.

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

Neuro delegates numerical tensor operations to ArrayFire.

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

Using ArrayFire allowed me to focus on the framework-level engineering challenges, particularly automatic differentiation, tensor semantics, neural network abstractions, and training infrastructure.

The CUDA backend is the default, reflecting the project's GPU-first design.

---

## Neural Network API

Neuro provides a modular neural network API inspired by PyTorch.

The current implementation includes:

- a common neural network module abstraction
- fully connected linear layers
- 2D convolutional layers
- max, average and global average pooling
- flattening
- sequential model composition
- parameter registration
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

### Optimization and Loss Functions

The current release implements two optimizers:

- Stochastic Gradient Descent (SGD)
- Adam

It also provides three loss functions:

- Mean Squared Error
- Mean Absolute Error
- Cross-Entropy Loss

These components are integrated with the tensor and automatic differentiation engine, allowing users to implement custom training loops without depending on the higher-level Trainer abstraction.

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
- epoch-level reporting
- model evaluation
- training history

A complete training configuration can be expressed as:

```cpp
nn::Sequential model(
    nn::Linear(784, 128),
    nn::ReLU(),
    nn::Linear(128, 10)
);
nn::CrossEntropyLoss criterion;
Adam optimizer(model.parameters(), 0.001);
Trainer trainer(model, optimizer, criterion);
trainer.addMetric<metrics::Accuracy>("accuracy");
trainer.fit(train_loader, 10);
auto results = trainer.evaluate(test_loader);
```

The Trainer supports extensible metrics through a common metric interface.

Custom metrics can be registered using a templated API, while their implementation remains independent of the training loop.

This made the Trainer reusable across different datasets, models, optimizers, loss functions, and evaluation requirements.

---

## MNIST Classification

To validate the complete framework, I implemented an end-to-end handwritten digit classification example using MNIST.

The example uses Neuro's own tensor abstraction, automatic differentiation engine, neural network modules, optimizer, loss function, dataset, DataLoader, and Trainer.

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
| Final training loss | **0.0324** |
| Final training accuracy | **99.11%** |
| Test loss | **0.0815** |
| Test accuracy | **97.57%** |

The model correctly classified **9,757 out of 10,000 test images** after 10 training epochs.

Training accuracy was accumulated across batches during the final training epoch, while test accuracy was measured separately using the trained model.

The purpose of this experiment was not to achieve state-of-the-art MNIST accuracy, but to demonstrate that the complete framework can successfully train and evaluate a neural network on a real dataset.

---

## Convolutional Neural Networks

In v0.2.0, I extended the tensor and autograd engine to support 2D convolution, max pooling, average pooling, global average pooling, reshaping and dimension reordering.

One of the main engineering challenges was reconciling Neuro's NCHW tensor convention with ArrayFire's column-major layout and convolution conventions. The forward and backward operations must preserve the correct spatial and channel ordering, including when padding, stride and dilation are used.

The CIFAR-10 example combines three convolutional blocks with ReLU and max pooling, followed by a fully connected classifier. It contains 356,810 trainable parameters and was trained for 20 epochs using Adam, a learning rate of 0.001 and a batch size of 128.

| Model | Test loss | Test accuracy |
| --- | ---: | ---: |
| MNIST MLP | 0.0815 | 97.57% |
| MNIST CNN | 0.0351 | 98.82% |
| CIFAR-10 CNN | 1.3498 | 73.24% |

These are individual local training runs, not standardized benchmarks. The CIFAR-10 model reached 95.72% online training accuracy in its final epoch, indicating a substantial generalization gap and motivating the next development milestone.

---

## Training Visualization

I implemented a lightweight SVG rendering layer and a plotting API for inspecting training history without introducing an additional graphics dependency.

```cpp
auto history = trainer.fit(train_loader, 20);

neuro::viz::Plot plot;
plot.addSeries(history, "loss")
    .title("Training Loss")
    .xlabel("Epoch")
    .ylabel("Loss")
    .save("loss.svg");
```

The plotting API supports multiple series, automatic axis scaling, tick generation, gridlines, labels and legends. Plots can be exported as SVG or opened in the default viewer on Linux using `show()`.

Implementing this involved coordinate transformations, numerical tick generation, XML escaping and handling platform-specific display behavior.

---

## Testing and Validation

A significant part of the project was dedicated to testing individual framework components.

Neuro currently contains **992 tests**, implemented using GoogleTest.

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
- convolution and pooling, including numerical gradient checks
- CIFAR-10 loading and image layouts
- SVG serialization and plotting
- invalid inputs and error handling

Testing automatic differentiation was particularly important because an incorrect gradient can produce plausible-looking training behavior while silently affecting optimization.

The complete test suite passes in Release mode on both CPU and CUDA backends.

---

## Continuous Integration

To make the build and testing process reproducible, I created separate Docker environments for CPU and CUDA.

GitHub Actions runs two independent jobs:

| CI Job | Purpose |
|--------|---------|
| Linux CUDA Build | Compile the library, examples, and tests |
| Linux CPU Tests | Compile the project and execute all unit tests |

Standard GitHub-hosted runners do not provide the NVIDIA GPU environment required for CUDA runtime testing.

The CPU backend therefore allows the complete test suite to run automatically in continuous integration, while CUDA runtime behavior is validated locally on an NVIDIA GPU.

The CPU Docker environment also downloads and prepares the MNIST and CIFAR-10 datasets required by the dataset tests.

Docker layer caching is used to reduce repeated dependency installation and improve CI build times.

---

## Software Packaging and Distribution

An important goal of the project was making Neuro usable as an independent C++ library rather than requiring users to copy source files into their own projects.

The library includes a CMake-based installation and packaging system that exports its public headers, library target, dependency information, and version configuration.

After installation, an external CMake project can integrate Neuro using:

```cmake
find_package(Neuro 0.2.0 CONFIG REQUIRED)
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE Neuro::Neuro)
```

The exported target automatically propagates the required include directories, C++20 compiler requirements, and ArrayFire dependency.

Before publishing the first release, I validated:

- building the project from a clean repository clone
- running the complete test suite
- installing the library to a custom location
- discovering the installed package from an independent CMake project
- executing automatic differentiation through the installed library
- training a neural network using the installed library

The library is distributed through GitHub under the MIT License. For v0.2.0, I also verified that an independent CMake consumer could execute convolution and export an SVG plot using the installed package.

---

## Limitations

Neuro is an educational and engineering project rather than a replacement for established frameworks such as PyTorch or TensorFlow.

The current release has several limitations:

- platform validation is currently limited to Linux
- recurrent and attention-based layers are not yet implemented
- numerical computation relies on ArrayFire rather than custom CUDA kernels
- model serialization and checkpointing are not yet supported
- advanced training features such as dropout and batch normalization are not yet available
- formal performance benchmarks against established frameworks have not been conducted
- the public API remains experimental

GPU execution also does not automatically provide better performance for every workload. Small tensor operations can be dominated by kernel launch, synchronization, and initialization overhead.

Further profiling and benchmarking will be necessary to evaluate the framework's performance characteristics.

---

## What I Would Improve Next

The next major development milestone, **v0.3.0 — Training & Generalization**, focuses on improving training stability and reducing overfitting.

Future improvements include:

- training and evaluation modes
- weight decay and AdamW
- dataset transforms and data augmentation
- per-epoch validation
- dropout and batch normalization
- model serialization and model inspection
- training checkpoints
- learning rate schedulers
- additional optimizers
- computational graph optimizations
- reduced CPU-GPU synchronization
- memory management improvements
- performance profiling and benchmarking
- more comprehensive API documentation

The long-term goal is to gradually extend Neuro while maintaining a tested and reusable foundation.

---

## What I Learned

This project was particularly valuable because it required understanding deep learning from both a mathematical and a software engineering perspective.

It involved:

- implementing reverse-mode automatic differentiation
- constructing and traversing dynamic computational graphs
- understanding gradient accumulation and broadcasting semantics
- managing object lifetimes and shared ownership in C++
- applying RAII to gradient tracking
- working with GPU-backed numerical arrays
- understanding column-major memory layouts
- designing reusable neural network abstractions
- implementing optimization algorithms and loss functions
- designing extensible interfaces using templates and polymorphism
- separating data loading from model training
- validating numerical implementations through unit testing
- configuring reproducible Docker build environments
- setting up automated continuous integration
- packaging and releasing a reusable C++ library

The main lesson was that implementing a deep learning framework involves considerably more than implementing the mathematical operations used by neural networks.

**Computational graph correctness, memory ownership, numerical stability, API design, data movement, testing, and software distribution are all essential parts of building a usable framework.**

---

## Technologies

`C++20` · `ArrayFire` · `CUDA` · `Automatic Differentiation` · `CMake` · `Ninja` · `GoogleTest` · `Docker` · `GitHub Actions` · `Linux`

---

## Links

- [View the source code on GitHub](https://github.com/LiamLeirs/neuro)
- [Neuro v0.2.0 — CNNs & Basic Visualization](https://github.com/LiamLeirs/neuro/releases/tag/v0.2.0)
- [Neuro v0.1.0 — Initial Public Release](https://github.com/LiamLeirs/neuro/releases/tag/v0.1.0)
- [Documentation and getting started](https://github.com/LiamLeirs/neuro#readme)
