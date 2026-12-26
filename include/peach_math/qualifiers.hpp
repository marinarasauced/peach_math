// =================================================================================================
// qualifiers.hpp
//
// Date : 2026-12-19
// Created by : Marina NELSON
//
// This file contains portable CUDA qualifiers.
// All code using these qualifiers is compilable as CUDA C++ with nvcc or as plain C++ otherwise.
//
// =================================================================================================

#pragma once


#ifdef __CUDACC__
#define PEACH_HD __host__ __device__
#define PEACH_FORCEINLINE __forceinline__
#else
#define PEACH_HD
#define PEACH_FORCEINLINE inline
#endif

#ifdef __CUDA_ARCH__
#define PEACH_UNROLL _Pragma("unroll")
#else
#define PEACH_UNROLL
#endif

#if defined(__CUDA_ARCH__) || (defined(__GLIBC__) && defined(_GNU_SOURCE))
#define PEACH_SINCOSF(a, s, c) ::sincosf((a), &(s), &(c))
#define PEACH_SINCOS(a, s, c)  ::sincos((a), &(s), &(c))
#else
#define PEACH_SINCOSF(a, s, c) do { const float _peach_a = (a); (s) = std::sin(_peach_a); (c) = std::cos(_peach_a); } while (0)
#define PEACH_SINCOS(a, s, c)  do { const double _peach_a = (a); (s) = std::sin(_peach_a); (c) = std::cos(_peach_a); } while (0)
#endif
