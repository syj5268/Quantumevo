[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Documentation Status](https://readthedocs.org/projects/cirkit/badge/?version=latest)](http://cirkit.readthedocs.io/en/latest/?badge=latest)

# CirKit

CirKit is a software library and framework for logic synthesis.

## Installation

### 1. Install Dependencies

Install the required packages ([details](https://cirkit.readthedocs.io/en/latest/installation.html#requirements-and-dependencies)):

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential \
  git \
  g++ \
  cmake \
  libboost-all-dev \
  libgmp3-dev \
  libxml2-dev \
  zlib1g-dev \
  liblapack-dev \
  libopenblas-dev \
  libreadline-dev
```

### 2. Build RevKit

Follow the instructions in the `develop` branch:

```bash
git stash && git checkout develop && git submodule update --init --recursive
mkdir build
cd build
cmake -Denable_cirkit-addon-reversible=ON -Denable_cirkit-addon-formal=OFF ..
make revkit
```

RevKit can be executed with:

```bash
build/programs/revkit
```

## Detailed installation and documentation

The documentation can be found at [cirkit.readthedocs.io](https://cirkit.readthedocs.io/en/latest).
