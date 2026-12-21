// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <string_view>

#include <tvb/core/tvb_rng.hpp>

namespace tvb_gui {

struct Uuid {
  std::array<uint8_t, 16> bytes{};

  static Uuid null() noexcept { return Uuid{}; }

  bool is_null() const noexcept {
    for (uint8_t b : bytes) {
      if (b != 0u) return false;
    }
    return true;
  }

  static Uuid generate() {
    static std::atomic<uint64_t> counter{1u};
    const uint64_t seq = counter.fetch_add(1u, std::memory_order_relaxed);
    thread_local std::mt19937_64 rng = []() {
      uint64_t seed_val = static_cast<uint64_t>(
          std::chrono::high_resolution_clock::now().time_since_epoch().count());
      try {
        std::random_device rd;
        const uint64_t r0 = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        const uint64_t r1 = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        seed_val ^= tvb::splitmix64_mix(r0) ^ (tvb::splitmix64_mix(r1) << 1);
      } catch (...) {
      }
      const uint64_t tid_mix = static_cast<uint64_t>(
          reinterpret_cast<std::uintptr_t>(&seed_val));
      return std::mt19937_64(tvb::splitmix64_mix(seed_val ^ tid_mix));
    }();
    const uint64_t hi = tvb::splitmix64_mix(rng() ^ seq);
    const uint64_t lo = tvb::splitmix64_mix(rng() ^ (seq * 0x9E3779B97F4A7C15ULL));

    Uuid u;
    for (int i = 0; i < 8; ++i) {
      u.bytes[static_cast<size_t>(i)] = static_cast<uint8_t>((hi >> ((7 - i) * 8)) & 0xFFu);
      u.bytes[static_cast<size_t>(8 + i)] = static_cast<uint8_t>((lo >> ((7 - i) * 8)) & 0xFFu);
    }
    // RFC 4122 v4 variant & version bits.
    u.bytes[6] = static_cast<uint8_t>((u.bytes[6] & 0x0Fu) | 0x40u);
    u.bytes[8] = static_cast<uint8_t>((u.bytes[8] & 0x3Fu) | 0x80u);
    return u;
  }

  std::string to_hex32() const {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(32, '0');
    for (size_t i = 0; i < 16; ++i) {
      out[i * 2] = kHex[(bytes[i] >> 4) & 0x0Fu];
      out[i * 2 + 1] = kHex[bytes[i] & 0x0Fu];
    }
    return out;
  }

  std::string to_hyphenated() const {
    const std::string h = to_hex32();
    return h.substr(0, 8) + "-" + h.substr(8, 4) + "-" + h.substr(12, 4) + "-" +
           h.substr(16, 4) + "-" + h.substr(20, 12);
  }

  std::string to_urn() const { return "urn:uuid:" + to_hyphenated(); }

  std::string str() const { return is_null() ? std::string() : to_hyphenated(); }

  static Uuid from_string(std::string_view sv) {
    return sv.empty() ? Uuid::null() : parse(sv).value_or(Uuid::null());
  }

  static std::optional<Uuid> parse(std::string_view sv) {
    if (sv.size() >= 9 && sv.substr(0, 9) == "urn:uuid:") {
      sv.remove_prefix(9);
    }
    std::string hex;
    hex.reserve(32);
    for (char c : sv) {
      if (c == '-') continue;
      if (c >= '0' && c <= '9') {
        hex.push_back(c);
      } else if (c >= 'a' && c <= 'f') {
        hex.push_back(c);
      } else if (c >= 'A' && c <= 'F') {
        hex.push_back(static_cast<char>(c - 'A' + 'a'));
      } else {
        return std::nullopt;
      }
    }
    if (hex.size() != 32) return std::nullopt;
    auto hex_val = [](char c) -> uint8_t {
      if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
      return static_cast<uint8_t>(c - 'a' + 10);
    };
    Uuid u;
    for (size_t i = 0; i < 16; ++i) {
      u.bytes[i] = static_cast<uint8_t>((hex_val(hex[i * 2]) << 4) | hex_val(hex[i * 2 + 1]));
    }
    return u;
  }

  bool operator==(const Uuid& o) const noexcept { return bytes == o.bytes; }
  bool operator!=(const Uuid& o) const noexcept { return bytes != o.bytes; }
  bool operator<(const Uuid& o) const noexcept { return bytes < o.bytes; }
};

}  // namespace tvb_gui
