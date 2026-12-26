# peach_math

![Ubuntu](https://img.shields.io/badge/Ubuntu-26.04-E95420?logo=ubuntu&logoColor=white)
![C++](https://img.shields.io/badge/C++-20-00599C?logo=cplusplus&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-13-76B900?logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)

Zero-dependency header-only C++20 / CUDA math library for robotics (`peach::math`).
Provides stack-allocated linear algebra, `SO(3)` rotations and unit quaternions, and 6-D spatial vector
algebra with portable host/device qualifiers (`PEACH_HD`).

| Header                        | Contents                                                                                                       |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `peach_math/math.hpp`         | Umbrella header including all modules                                                                          |
| `peach_math/qualifiers.hpp`   | Portable CUDA / C++ qualifiers (`PEACH_HD`, `PEACH_FORCEINLINE`, `PEACH_UNROLL`, `PEACH_SINCOS*`)              | 
| `peach_math/algebraic.hpp`    | `Algebraic` concept and derived operators (`-`, `+=`, `-=`, scalar `*`)                                        |
| `peach_math/scalar.hpp`       | Scalar utilities (`clamp`)                                                                                     |
| `peach_math/algebra_linear/`  | `Vector3`, `Matrix3`, `Symmetric3` / `Ldl3`, and `Symmetric6` / `Ldl6`                                         |
| `peach_math/algebra_spatial/` | `Spatial6` (`Motion6`, `Force6`) and Plücker transforms (`Transform`, `JointTransform`)                        |
| `peach_math/quaternion.hpp`   | Unit `Quaternion` (exponential map, rotation-matrix conversion, integration)                                   |
| `peach_math/rotation.hpp`     | `Axis`, `AxisRotation`, symmetric congruence transforms, and `SO(3)` maps (`exp`, `log`, `Gamma_1`, `Gamma_2`) |

## License

This library is released under an [MIT license](LICENSE).

Authors : [Marina Nelson](https://github.com/marinarasauced) 
Maintainer : Marina Nelson, marinarasauced@outlook.com

Parts of this library were developed with the assistance of AI coding models.
All AI contributions were reviewed, tested, and applied by the author.

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [References](#references)

## Requirements

| Component                    | Version tested |
| ---------------------------- | -------------- |
| CMake                        | >= 3.28        |
| C++                          | C++20          |
| CUDA (optional, tests)       | 13             |
| GoogleTest (optional, tests) | GTest          |

The library itself compiles as plain C++20 without CUDA; CUDA and GoogleTest are only required when
`BUILD_TESTING=ON`.

## Installation

Clone, configure, and install with CMake:

```zsh
git clone https://github.com/marinarasauced/peach_math.git
cd peach_math
cmake -B build -G Ninja -DBUILD_TESTING=OFF
cmake --install build --prefix ~/.local
```

To build and run the host/device test suite:

```zsh
cmake -B build -G Ninja -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

## Usage

Link against the exported CMake target:

```cmake
find_package(peach_math REQUIRED)
target_link_libraries(my_target PRIVATE peach_math::peach_math)
```

Include either the umbrella header or individual modules:

```cpp
#include <peach_math/math.hpp>
```

## References

- Featherstone, *Rigid Body Dynamics Algorithms*, Springer, 2008.
[doi:10.1007/978-1-4899-7560-7](https://doi.org/10.1007/978-1-4899-7560-7) — spatial vectors
(`spatial6.hpp`, Ch. 2), Plücker transforms (`transform.hpp`, Sec. 2.8), and block `LDLT`
(`symmetric6.hpp`, Sec. 9.3).
- Hartley et al., *Contact-Aided Invariant Extended Kalman Filtering for Robot State Estimation*, IJRR
39(4):402–430, 2020. [doi:10.1177/0278364919894385](https://doi.org/10.1177/0278364919894385) /
[arXiv:1904.09251](https://arxiv.org/abs/1904.09251) — `SO(3)` rotation integrals `Gamma_1`, `Gamma_2`
(`rotation.hpp`).
