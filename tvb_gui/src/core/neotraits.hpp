// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <array>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <functional>
#include <string>
#include <vector>

#include "uuid.hpp"

namespace tvb_gui {

struct Range {
  double lo = 0.0;
  double hi = 1.0;
  double step = 0.01;
  bool has_domain = false;
};

enum class AttrType {
  Bool,
  Int,
  Float,
  String,
  Enum,
  FloatArray,
  IntArray,
  StringList,
  DataTypeRef,
  Json,
};

struct TraitAttr {
  std::string name;
  std::string label;
  std::string doc;
  AttrType type = AttrType::String;
  bool required = true;
  bool is_final = false;
  bool sweepable = false;
  Range domain{};
  std::vector<std::string> choices;
  std::string linked_datatype;

  // Accessor callbacks bound to a concrete HasTraits instance by TraitInspector.
  std::function<std::string()> get_str;
  std::function<void(const std::string&)> set_str;
  std::function<double()> get_num;
  std::function<void(double)> set_num;
  std::function<bool()> get_bool;
  std::function<void(bool)> set_bool;
};

inline std::string now_tvb_datetime() {
  const auto now = std::chrono::system_clock::now();
  const auto us =
      std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()) %
      1000000;
  const std::time_t tt = std::chrono::system_clock::to_time_t(now);
  std::tm tm_val{};
#if defined(_WIN32)
  localtime_s(&tm_val, &tt);
#else
  localtime_r(&tt, &tm_val);
#endif
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d.%06lld",
                tm_val.tm_year + 1900, tm_val.tm_mon + 1, tm_val.tm_mday,
                tm_val.tm_hour, tm_val.tm_min, tm_val.tm_sec,
                static_cast<long long>(us.count()));
  return std::string(buf);
}

inline std::string sanitize_identifier(const std::string& raw, int index) {
  std::string out;
  out.reserve(raw.size() + 4);
  for (char c : raw) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '_') {
      out.push_back(c);
    } else {
      out.push_back('_');
    }
  }
  if (out.empty()) {
    return "subnet_" + std::to_string(index);
  }
  if (out[0] >= '0' && out[0] <= '9') {
    out = "s_" + out;
  }
  return out;
}

struct HasTraits {
  Uuid gid = Uuid::generate();
  std::string title;
  std::string subject = "John Doe";
  std::string state = "RAW_DATA";
  std::array<std::string, 5> user_tags{};
  std::string parent_burst_gid;
  std::string create_date = now_tvb_datetime();
  bool invalid = false;
  bool is_nan = false;
  bool visible = true;

  virtual ~HasTraits() = default;
  virtual std::string type_name() const = 0;
  virtual std::string h5_written_by() const = 0;
  virtual std::string db_index_class() const = 0;
  virtual std::vector<TraitAttr> traits_schema() = 0;
  virtual bool validate(std::string* err = nullptr) const = 0;
};

}  // namespace tvb_gui
