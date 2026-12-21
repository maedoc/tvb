#pragma once
// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under
// the terms of the GNU General Public License as published by the Free Software
// Foundation, either version 3 of the License, or (at your option) any later
// version.
// This program is distributed in the hope that it will be useful, but WITHOUT
// ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
// FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
// details.
// You should have received a copy of the GNU General Public License along with
// this program.  If not, see <http://www.gnu.org/licenses/>.
//
/// @file tvb_ftz_guard.hpp
/// @brief Portable RAII guard enabling Flush-To-Zero (FTZ) and Denormals-Are-Zero
///        (DAZ) floating-point modes on x86_64 and ARM64 to eliminate IEEE-754
///        float32 subnormal microcode traps in simulation loops.
///
/// Respects the `TVB_STRICT_IEEE_DENORMALS=1` environment variable opt-out
/// (cached once at first query). Safe no-op on WASM and other targets.

#include <cstdint>
#include <cstdlib>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  #if defined(__SSE__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 1)
    #include <xmmintrin.h>
    #if defined(__SSE3__) || defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER)
      #include <pmmintrin.h>
    #endif
    #define TVB_FTZ_X86_SSE 1
  #endif
#elif defined(__aarch64__) || defined(_M_ARM64)
  #if defined(__GNUC__) || defined(__clang__)
    #define TVB_FTZ_ARM64_FPCR 1
  #endif
#endif

namespace tvb::core {

/// @brief Return true if `TVB_STRICT_IEEE_DENORMALS=1` was set in the environment.
///        Result is cached once per process.
inline bool strict_ieee_denormals() noexcept {
  static const bool kStrict = []() noexcept -> bool {
    const char *env = std::getenv("TVB_STRICT_IEEE_DENORMALS");
    return (env != nullptr && env[0] == '1' && env[1] == '\0');
  }();
  return kStrict;
}

/// @brief RAII scope guard that enables FTZ + DAZ for the lifetime of the object
///        and restores the caller's exact MXCSR / FPCR state on destruction.
///
/// Non-copyable and non-movable; intended for stack allocation around worker
/// thread loops and `IrRunner::advance_unlocked`.
class ScopedFtzDaz {
 public:
  /// @brief Construct the guard and enable FTZ/DAZ unless `force_strict` or
  ///        `TVB_STRICT_IEEE_DENORMALS=1` is set.
  explicit ScopedFtzDaz(bool force_strict = false) noexcept
      : active_(!force_strict && !strict_ieee_denormals()) {
    if (!active_) return;
#if defined(TVB_FTZ_X86_SSE)
    saved_mxcsr_ = _mm_getcsr();
    constexpr unsigned int kFtzMask = 0x8000u;  // _MM_FLUSH_ZERO_ON
    constexpr unsigned int kDazMask = 0x0040u;  // _MM_DENORMALS_ZERO_ON
    const unsigned int next = saved_mxcsr_ | kFtzMask | kDazMask;
    if (next != saved_mxcsr_) {
      _mm_setcsr(next);
    } else {
      active_ = false;
    }
#elif defined(TVB_FTZ_ARM64_FPCR)
    uint64_t fpcr = 0;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
    saved_fpcr_ = fpcr;
    constexpr uint64_t kFzBit = (uint64_t{1} << 24);
    const uint64_t next = fpcr | kFzBit;
    if (next != fpcr) {
      __asm__ __volatile__("msr fpcr, %0" : : "r"(next));
    } else {
      active_ = false;
    }
#else
    active_ = false;
#endif
  }

  /// @brief Restore the caller's original MXCSR / FPCR state if modified.
  ~ScopedFtzDaz() noexcept {
    if (!active_) return;
#if defined(TVB_FTZ_X86_SSE)
    _mm_setcsr(saved_mxcsr_);
#elif defined(TVB_FTZ_ARM64_FPCR)
    __asm__ __volatile__("msr fpcr, %0" : : "r"(saved_fpcr_));
#endif
  }

  ScopedFtzDaz(const ScopedFtzDaz &) = delete;
  ScopedFtzDaz &operator=(const ScopedFtzDaz &) = delete;
  ScopedFtzDaz(ScopedFtzDaz &&) = delete;
  ScopedFtzDaz &operator=(ScopedFtzDaz &&) = delete;

  /// @brief Return true if this guard actively altered MXCSR / FPCR flags.
  bool is_active() const noexcept { return active_; }

 private:
  bool active_ = false;
#if defined(TVB_FTZ_X86_SSE)
  unsigned int saved_mxcsr_ = 0u;
#elif defined(TVB_FTZ_ARM64_FPCR)
  uint64_t saved_fpcr_ = 0u;
#endif
};

}  // namespace tvb::core
