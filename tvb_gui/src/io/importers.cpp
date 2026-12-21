// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "importers.hpp"

#include <miniz.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

#include "../dao/h5_io.hpp"

namespace tvb_gui {
namespace io {

namespace fs = std::filesystem;

namespace {

constexpr size_t kMaxUncompressedBytes = 512ULL * 1024ULL * 1024ULL;  // 512 MiB cap

bool checked_mul_size(size_t a, size_t b, size_t& out) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
  out = a * b;
  return true;
}

uint64_t safe_file_size(const fs::path& p) {
  std::error_code ec;
  if (!fs::exists(p, ec) || ec) return 0;
  const auto sz = fs::file_size(p, ec);
  return ec ? 0 : static_cast<uint64_t>(sz);
}

struct ScopedMzZip {
  mz_zip_archive zip{};
  bool active = false;
  ~ScopedMzZip() {
    if (active) mz_zip_reader_end(&zip);
  }
  bool init_file(const char* path) {
    active = (mz_zip_reader_init_file(&zip, path, 0) != 0);
    return active;
  }
};

struct ScopedMzBuf {
  void* ptr = nullptr;
  ~ScopedMzBuf() {
    if (ptr) mz_free(ptr);
  }
};

std::string to_lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool is_safe_zip_basename(const std::string& base) {
  if (base.empty() || base[0] == '.' || base == "." || base == "..") return false;
  if (base.find("..") != std::string::npos) return false;
  for (unsigned char c : base) {
    if (c == '/' || c == '\\' || c <= 0x1Fu || c == 0x7Fu) return false;
  }
  return true;
}

bool has_h5_suffix(const std::string& lower_name) {
  return lower_name.size() > 3 && lower_name.substr(lower_name.size() - 3) == ".h5";
}

std::string trim(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string* err = nullptr) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    if (err) *err = "Cannot open file: " + path;
    return false;
  }
  const auto sz = ifs.tellg();
  if (sz < 0) return false;
  if (static_cast<uint64_t>(sz) > kMaxUncompressedBytes) {
    if (err) *err = "File exceeds maximum supported import size (512 MiB): " + path;
    return false;
  }
  out.resize(static_cast<size_t>(sz));
  ifs.seekg(0, std::ios::beg);
  if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
    if (err) *err = "Failed reading file: " + path;
    return false;
  }
  return true;
}

bool gunzip_buffer(const uint8_t* src, size_t len, std::vector<uint8_t>& out) {
  out.clear();
  if (len < 18 || src[0] != 0x1F || src[1] != 0x8B || src[2] != 8) return false;
  const uint8_t flg = src[3];
  size_t pos = 10;
  if (flg & 0x04) {
    if (pos + 2 > len - 8) return false;
    const uint16_t xlen = static_cast<uint16_t>(src[pos]) | (static_cast<uint16_t>(src[pos + 1]) << 8);
    pos += 2;
    if (xlen > (len - 8) - pos) return false;
    pos += xlen;
  }
  if (flg & 0x08) {
    while (pos < len - 8 && src[pos] != 0) ++pos;
    if (pos >= len - 8) return false;
    ++pos;
  }
  if (flg & 0x10) {
    while (pos < len - 8 && src[pos] != 0) ++pos;
    if (pos >= len - 8) return false;
    ++pos;
  }
  if (flg & 0x02) {
    if (pos + 2 > len - 8) return false;
    pos += 2;
  }
  if (pos >= len - 8) return false;

  struct GunzipCtx {
    std::vector<uint8_t>* out = nullptr;
    size_t max_bytes = kMaxUncompressedBytes;
    bool overflow = false;
  } ctx{&out, kMaxUncompressedBytes, false};

  auto put_cb = [](const void* buf, int n, void* user) -> int {
    auto* c = static_cast<GunzipCtx*>(user);
    if (n < 0) return 0;
    const size_t add = static_cast<size_t>(n);
    if (add > c->max_bytes - c->out->size()) {
      c->overflow = true;
      return 0;
    }
    const auto* bytes = static_cast<const uint8_t*>(buf);
    c->out->insert(c->out->end(), bytes, bytes + add);
    return 1;
  };

  size_t in_len = len - pos - 8;
  const int ok = tinfl_decompress_mem_to_callback(src + pos, &in_len, put_cb, &ctx, 0);
  if (!ok || ctx.overflow) {
    out.clear();
    return false;
  }
  return true;
}

std::vector<double> parse_numeric_row(const std::string& line) {
  std::vector<double> vals;
  std::string norm = line;
  for (char& c : norm) {
    if (c == ',' || c == ';' || c == '\t') c = ' ';
  }
  std::istringstream iss(norm);
  double v = 0.0;
  while (iss >> v) vals.push_back(v);
  return vals;
}

std::vector<std::vector<double>> parse_numeric_matrix_text(const std::string& text) {
  std::vector<std::vector<double>> rows;
  std::istringstream iss(text);
  std::string line;
  while (std::getline(iss, line)) {
    std::string t = trim(line);
    if (t.empty() || t[0] == '#') continue;
    auto r = parse_numeric_row(t);
    if (!r.empty()) rows.push_back(std::move(r));
  }
  return rows;
}

struct NpyArray {
  bool ok = false;
  bool is_string = false;
  std::string descr;
  bool fortran_order = false;
  std::vector<int64_t> shape;
  std::vector<double> as_double;
  std::vector<std::string> as_string;
};

NpyArray parse_npy_memory(const uint8_t* bytes, size_t len) {
  NpyArray res;
  if (len < 12 || std::memcmp(bytes, "\x93NUMPY", 6) != 0) return res;
  const uint8_t major = bytes[6];
  size_t hdr_len = 0;
  size_t hdr_off = 0;
  if (major == 1) {
    hdr_len = static_cast<size_t>(bytes[8]) | (static_cast<size_t>(bytes[9]) << 8);
    hdr_off = 10;
  } else if (major == 2 || major == 3) {
    if (len < 14) return res;
    hdr_len = static_cast<size_t>(bytes[8]) | (static_cast<size_t>(bytes[9]) << 8) |
              (static_cast<size_t>(bytes[10]) << 16) | (static_cast<size_t>(bytes[11]) << 24);
    hdr_off = 12;
  } else {
    return res;
  }
  if (hdr_off > len || hdr_len > len - hdr_off) return res;
  const std::string hdr(reinterpret_cast<const char*>(bytes + hdr_off), hdr_len);

  auto extract_quoted = [&](const std::string& key) -> std::string {
    size_t k = hdr.find("'" + key + "'");
    if (k == std::string::npos) k = hdr.find("\"" + key + "\"");
    if (k == std::string::npos) return "";
    size_t col = hdr.find(':', k);
    if (col == std::string::npos) return "";
    size_t q1 = hdr.find_first_of("'\"", col);
    if (q1 == std::string::npos) return "";
    char q = hdr[q1];
    size_t q2 = hdr.find(q, q1 + 1);
    if (q2 == std::string::npos) return "";
    return hdr.substr(q1 + 1, q2 - q1 - 1);
  };
  res.descr = extract_quoted("descr");
  {
    size_t fk = hdr.find("'fortran_order'");
    if (fk == std::string::npos) fk = hdr.find("\"fortran_order\"");
    if (fk != std::string::npos) {
      size_t col = hdr.find(':', fk);
      if (col != std::string::npos) {
        size_t pos = col + 1;
        while (pos < hdr.size() && std::isspace(static_cast<unsigned char>(hdr[pos]))) ++pos;
        if (hdr.compare(pos, 4, "True") == 0) {
          const size_t after = pos + 4;
          if (after >= hdr.size() ||
              (!std::isalnum(static_cast<unsigned char>(hdr[after])) && hdr[after] != '_')) {
            res.fortran_order = true;
          }
        }
      }
    }
  }

  size_t sp = hdr.find("'shape'");
  if (sp == std::string::npos) sp = hdr.find("\"shape\"");
  if (sp == std::string::npos) return res;
  size_t scol = hdr.find(':', sp);
  if (scol == std::string::npos) return res;
  size_t p1 = scol + 1;
  while (p1 < hdr.size() && std::isspace(static_cast<unsigned char>(hdr[p1]))) ++p1;
  if (p1 >= hdr.size() || hdr[p1] != '(') return res;
  size_t p2 = hdr.find(')', p1 + 1);
  if (p2 == std::string::npos) return res;

  {
    const std::string inner = trim(hdr.substr(p1 + 1, p2 - p1 - 1));
    if (!inner.empty()) {
      size_t start = 0;
      bool saw_trailing_comma = false;
      while (start <= inner.size()) {
        size_t comma = inner.find(',', start);
        const bool is_last = (comma == std::string::npos);
        const std::string part = trim(is_last ? inner.substr(start) : inner.substr(start, comma - start));
        if (part.empty()) {
          // Allow single trailing comma as in Python 1-tuple "(8,)"
          if (is_last && !res.shape.empty() && !saw_trailing_comma) {
            saw_trailing_comma = true;
            break;
          }
          return res;
        }
        for (char ch : part) {
          if (ch < '0' || ch > '9') return res;
        }
        int64_t d = 0;
        const char* first = part.data();
        const char* last = first + part.size();
        auto fc = std::from_chars(first, last, d);
        if (fc.ec != std::errc{} || fc.ptr != last || d < 0) return res;
        res.shape.push_back(d);
        if (is_last) break;
        start = comma + 1;
      }
    }
  }

  // Detect fixed-width ASCII/UTF-8 byte strings (|S<n>, S<n>) or UCS-4 unicode (<U<n>, >U<n>, =U<n>, U<n>)
  size_t str_chars = 0;
  bool is_ucs4 = false;
  bool is_big_endian_ucs4 = false;
  bool is_str_dtype = false;
  if (res.descr.size() >= 2) {
    const char prefix = res.descr[0];
    const bool has_order = (prefix == '<' || prefix == '|' || prefix == '=' || prefix == '>');
    const size_t pos = has_order ? 1u : 0u;
    if (pos < res.descr.size() && (res.descr[pos] == 'S' || res.descr[pos] == 'U')) {
      is_str_dtype = true;
      is_ucs4 = (res.descr[pos] == 'U');
      is_big_endian_ucs4 = (is_ucs4 && prefix == '>');
      const std::string width_str = res.descr.substr(pos + 1);
      if (width_str.empty()) return res;
      for (char ch : width_str) {
        if (ch < '0' || ch > '9') return res;
      }
      size_t parsed_chars = 0;
      const char* first = width_str.data();
      const char* last = first + width_str.size();
      auto fc = std::from_chars(first, last, parsed_chars);
      if (fc.ec != std::errc{} || fc.ptr != last || parsed_chars == 0 || parsed_chars > 65536u) {
        return res;
      }
      str_chars = parsed_chars;
    }
  }

  size_t elem_size = 0;
  if (is_str_dtype) {
    if (is_ucs4) {
      if (!checked_mul_size(str_chars, 4u, elem_size)) return res;
    } else {
      elem_size = str_chars;
    }
    res.is_string = true;
  } else if (res.descr == "<f8" || res.descr == "f8" || res.descr == "=f8" ||
             res.descr == "<i8" || res.descr == "i8" || res.descr == "=i8" ||
             res.descr == "<u8" || res.descr == "u8" || res.descr == "=u8") {
    elem_size = 8;
  } else if (res.descr == "<f4" || res.descr == "f4" || res.descr == "=f4" ||
             res.descr == "<i4" || res.descr == "i4" || res.descr == "=i4" ||
             res.descr == "<u4" || res.descr == "u4" || res.descr == "=u4") {
    elem_size = 4;
  } else if (res.descr == "<i2" || res.descr == "i2" || res.descr == "=i2" ||
             res.descr == "<u2" || res.descr == "u2" || res.descr == "=u2") {
    elem_size = 2;
  } else if (res.descr == "|u1" || res.descr == "u1" || res.descr == "|i1" ||
             res.descr == "i1" || res.descr == "|b1" || res.descr == "?") {
    elem_size = 1;
  } else {
    return res;
  }

  if (res.fortran_order && (res.shape.size() > 2u || (res.is_string && res.shape.size() == 2u))) {
    return res;
  }

  size_t total = 1;
  for (int64_t d : res.shape) {
    if (d < 0 || static_cast<uint64_t>(d) > std::numeric_limits<size_t>::max()) return res;
    if (!checked_mul_size(total, static_cast<size_t>(d), total)) return res;
  }
  size_t need_bytes = 0;
  if (!checked_mul_size(total, elem_size, need_bytes) || need_bytes > kMaxUncompressedBytes) {
    return res;
  }
  if (res.is_string) {
    size_t str_overhead = 0;
    if (!checked_mul_size(total, sizeof(std::string), str_overhead) ||
        str_overhead > kMaxUncompressedBytes ||
        need_bytes > kMaxUncompressedBytes - str_overhead) {
      return res;
    }
  } else {
    size_t out_bytes = 0;
    if (!checked_mul_size(total, sizeof(double), out_bytes) || out_bytes > kMaxUncompressedBytes) {
      return res;
    }
  }

  const uint8_t* payload = bytes + hdr_off + hdr_len;
  const size_t avail = len - (hdr_off + hdr_len);
  if (avail < need_bytes) return res;

  if (res.is_string) {
    res.as_string.reserve(total);
    for (size_t i = 0; i < total; ++i) {
      const uint8_t* item = payload + i * elem_size;
      std::string s;
      if (is_ucs4) {
        for (size_t c = 0; c < str_chars; ++c) {
          uint32_t cp = 0;
          std::memcpy(&cp, item + c * 4, 4);
          if (is_big_endian_ucs4) {
            cp = ((cp & 0x000000FFu) << 24) |
                 ((cp & 0x0000FF00u) << 8) |
                 ((cp & 0x00FF0000u) >> 8) |
                 ((cp & 0xFF000000u) >> 24);
          }
          if (cp == 0) break;
          if (cp < 0x80u) {
            s.push_back(static_cast<char>(cp));
          } else if (cp < 0x800u) {
            s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
          } else if (cp < 0x10000u) {
            if (cp >= 0xD800u && cp <= 0xDFFFu) {
              s.push_back('?');
            } else {
              s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
              s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
              s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
          } else if (cp <= 0x10FFFFu) {
            s.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
          } else {
            s.push_back('?');
          }
        }
      } else {
        size_t slen = 0;
        while (slen < str_chars && item[slen] != 0) ++slen;
        s.assign(reinterpret_cast<const char*>(item), slen);
      }
      res.as_string.push_back(trim(s));
    }
    res.ok = true;
    return res;
  }

  res.as_double.resize(total);
  if (res.descr == "<f8" || res.descr == "f8" || res.descr == "=f8") {
    for (size_t i = 0; i < total; ++i) {
      double v = 0.0;
      std::memcpy(&v, payload + i * 8, 8);
      res.as_double[i] = v;
    }
  } else if (res.descr == "<f4" || res.descr == "f4" || res.descr == "=f4") {
    for (size_t i = 0; i < total; ++i) {
      float v = 0.0f;
      std::memcpy(&v, payload + i * 4, 4);
      res.as_double[i] = static_cast<double>(v);
    }
  } else if (res.descr == "<i8" || res.descr == "i8" || res.descr == "=i8") {
    for (size_t i = 0; i < total; ++i) {
      int64_t v = 0;
      std::memcpy(&v, payload + i * 8, 8);
      res.as_double[i] = static_cast<double>(v);
    }
  } else if (res.descr == "<u8" || res.descr == "u8" || res.descr == "=u8") {
    for (size_t i = 0; i < total; ++i) {
      uint64_t v = 0;
      std::memcpy(&v, payload + i * 8, 8);
      res.as_double[i] = static_cast<double>(v);
    }
  } else if (res.descr == "<i4" || res.descr == "i4" || res.descr == "=i4") {
    for (size_t i = 0; i < total; ++i) {
      int32_t v = 0;
      std::memcpy(&v, payload + i * 4, 4);
      res.as_double[i] = static_cast<double>(v);
    }
  } else if (res.descr == "<u4" || res.descr == "u4" || res.descr == "=u4") {
    for (size_t i = 0; i < total; ++i) {
      uint32_t v = 0;
      std::memcpy(&v, payload + i * 4, 4);
      res.as_double[i] = static_cast<double>(v);
    }
  } else if (res.descr == "<i2" || res.descr == "i2" || res.descr == "=i2") {
    for (size_t i = 0; i < total; ++i) {
      int16_t v = 0;
      std::memcpy(&v, payload + i * 2, 2);
      res.as_double[i] = static_cast<double>(v);
    }
  } else if (res.descr == "<u2" || res.descr == "u2" || res.descr == "=u2") {
    for (size_t i = 0; i < total; ++i) {
      uint16_t v = 0;
      std::memcpy(&v, payload + i * 2, 2);
      res.as_double[i] = static_cast<double>(v);
    }
  } else if (res.descr == "|i1" || res.descr == "i1") {
    for (size_t i = 0; i < total; ++i) {
      res.as_double[i] = static_cast<double>(static_cast<int8_t>(payload[i]));
    }
  } else if (res.descr == "|u1" || res.descr == "u1" || res.descr == "|b1" || res.descr == "?") {
    for (size_t i = 0; i < total; ++i) {
      res.as_double[i] = static_cast<double>(payload[i]);
    }
  }

  if (res.fortran_order && res.shape.size() == 2) {
    const size_t R = static_cast<size_t>(res.shape[0]);
    const size_t C = static_cast<size_t>(res.shape[1]);
    std::vector<double> tmp(total);
    for (size_t c = 0; c < C; ++c) {
      for (size_t r = 0; r < R; ++r) {
        tmp[r * C + c] = res.as_double[c * R + r];
      }
    }
    res.as_double = std::move(tmp);
    res.fortran_order = false;
  }

  res.ok = true;
  return res;
}

std::string extract_zip_entry_text(mz_zip_archive& zip, int file_idx) {
  if (file_idx < 0) return "";
  mz_zip_archive_file_stat st{};
  if (!mz_zip_reader_file_stat(&zip, static_cast<mz_uint>(file_idx), &st) ||
      st.m_is_directory || st.m_uncomp_size > kMaxUncompressedBytes) {
    return "";
  }
  size_t sz = 0;
  ScopedMzBuf buf{mz_zip_reader_extract_to_heap(&zip, static_cast<mz_uint>(file_idx), &sz, 0)};
  if (!buf.ptr || sz > kMaxUncompressedBytes) return "";
  return std::string(static_cast<const char*>(buf.ptr), sz);
}

}  // namespace

ImportResult import_connectivity_zip(dao::ProjectDao& dao, int64_t project_id,
                                     const std::string& zip_path) {
  ImportResult res;
  res.detected_kind = "Connectivity ZIP";

  ScopedMzZip szip;
  if (!szip.init_file(zip_path.c_str())) {
    res.message = "Failed to open ZIP: " + zip_path;
    return res;
  }

  auto find_entry = [&](const std::string& suffix) -> int {
    const mz_uint n = mz_zip_reader_get_num_files(&szip.zip);
    for (mz_uint i = 0; i < n; ++i) {
      char fname[512]{};
      if (mz_zip_reader_get_filename(&szip.zip, i, fname, sizeof(fname)) == 0) continue;
      fname[sizeof(fname) - 1] = '\0';
      std::string fn = to_lower(fs::path(fname).filename().string());
      if (fn == suffix) return static_cast<int>(i);
    }
    return -1;
  };

  const int idx_w = find_entry("weights.txt");
  if (idx_w < 0) {
    res.message = "Connectivity ZIP missing weights.txt";
    return res;
  }

  ConnectivityData conn;
  conn.title = fs::path(zip_path).stem().string();

  const auto w_rows = parse_numeric_matrix_text(extract_zip_entry_text(szip.zip, idx_w));
  if (w_rows.empty() || w_rows.size() != w_rows[0].size()) {
    res.message = "weights.txt must be a non-empty square matrix.";
    return res;
  }
  const size_t N = w_rows.size();
  for (const auto& r : w_rows) {
    if (r.size() != N) {
      res.message = "weights.txt has inconsistent row widths.";
      return res;
    }
  }
  size_t n2 = 0;
  if (!checked_mul_size(N, N, n2)) {
    res.message = "Connectivity matrix dimensions overflow.";
    return res;
  }
  conn.number_of_regions = static_cast<int64_t>(N);
  conn.weights.resize(n2);
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < N; ++j) {
      conn.weights[i * N + j] = w_rows[i][j];
    }
  }

  if (const int idx_l = find_entry("tract_lengths.txt"); idx_l >= 0) {
    const auto l_rows = parse_numeric_matrix_text(extract_zip_entry_text(szip.zip, idx_l));
    conn.tract_lengths.assign(n2, 0.0);
    for (size_t i = 0; i < std::min(N, l_rows.size()); ++i) {
      for (size_t j = 0; j < std::min(N, l_rows[i].size()); ++j) {
        conn.tract_lengths[i * N + j] = l_rows[i][j];
      }
    }
  }

  if (const int idx_c = find_entry("centres.txt"); idx_c >= 0) {
    std::istringstream iss(extract_zip_entry_text(szip.zip, idx_c));
    std::string line;
    conn.region_labels.clear();
    conn.centres.clear();
    while (std::getline(iss, line)) {
      std::string t = trim(line);
      if (t.empty() || t[0] == '#') continue;
      std::istringstream ls(t);
      std::string lbl;
      double x = 0.0, y = 0.0, z = 0.0;
      if (ls >> lbl >> x >> y >> z) {
        conn.region_labels.push_back(lbl);
        conn.centres.push_back(x);
        conn.centres.push_back(y);
        conn.centres.push_back(z);
      }
    }
  }

  if (const int idx_o = find_entry("orientations.txt"); idx_o >= 0) {
    const auto o_rows = parse_numeric_matrix_text(extract_zip_entry_text(szip.zip, idx_o));
    conn.orientations.clear();
    for (const auto& r : o_rows) {
      if (r.size() >= 3) {
        conn.orientations.push_back(r[0]);
        conn.orientations.push_back(r[1]);
        conn.orientations.push_back(r[2]);
      }
    }
  }

  if (const int idx_a = find_entry("areas.txt"); idx_a >= 0) {
    const auto a_rows = parse_numeric_matrix_text(extract_zip_entry_text(szip.zip, idx_a));
    conn.areas.clear();
    for (const auto& r : a_rows) if (!r.empty()) conn.areas.push_back(r[0]);
  }

  if (const int idx_cort = find_entry("cortical.txt"); idx_cort >= 0) {
    const auto c_rows = parse_numeric_matrix_text(extract_zip_entry_text(szip.zip, idx_cort));
    conn.cortical.clear();
    for (const auto& r : c_rows) if (!r.empty()) conn.cortical.push_back(r[0] != 0.0 ? 1 : 0);
  }

  if (const int idx_hemi = find_entry("hemisphere.txt"); idx_hemi >= 0) {
    const auto h_rows = parse_numeric_matrix_text(extract_zip_entry_text(szip.zip, idx_hemi));
    conn.hemispheres.clear();
    for (const auto& r : h_rows) if (!r.empty()) conn.hemispheres.push_back(r[0] != 0.0 ? 1 : 0);
  }

  conn.configure();
  if (!conn.validate(&res.message)) return res;

  std::string err;
  if (!dao.store_connectivity(project_id, conn, 0, {}, &err)) {
    res.message = err;
    return res;
  }
  res.ok = true;
  res.imported_gids.push_back(conn.gid.str());
  res.imported_types.push_back("Connectivity");
  res.message = "Imported Connectivity (" + std::to_string(conn.number_of_regions) + " regions)";
  return res;
}

ImportResult import_surface_zip(dao::ProjectDao& dao, int64_t project_id,
                                const std::string& zip_path) {
  ImportResult res;
  res.detected_kind = "Surface ZIP";

  ScopedMzZip szip;
  if (!szip.init_file(zip_path.c_str())) {
    res.message = "Failed to open Surface ZIP: " + zip_path;
    return res;
  }

  auto find_entry = [&](const std::string& suffix) -> int {
    const mz_uint n = mz_zip_reader_get_num_files(&szip.zip);
    for (mz_uint i = 0; i < n; ++i) {
      char fname[512]{};
      if (mz_zip_reader_get_filename(&szip.zip, i, fname, sizeof(fname)) == 0) continue;
      fname[sizeof(fname) - 1] = '\0';
      std::string fn = to_lower(fs::path(fname).filename().string());
      if (fn == suffix) return static_cast<int>(i);
    }
    return -1;
  };

  const int idx_v = find_entry("vertices.txt");
  const int idx_t = find_entry("triangles.txt");
  if (idx_v < 0 || idx_t < 0) {
    res.message = "Surface ZIP missing vertices.txt or triangles.txt";
    return res;
  }

  SurfaceData surf;
  surf.title = fs::path(zip_path).stem().string();
  const auto v_rows = parse_numeric_matrix_text(extract_zip_entry_text(szip.zip, idx_v));
  const auto t_rows = parse_numeric_matrix_text(extract_zip_entry_text(szip.zip, idx_t));

  surf.vertices.reserve(v_rows.size() * 3);
  for (const auto& r : v_rows) {
    if (r.size() >= 3) {
      surf.vertices.push_back(r[0]);
      surf.vertices.push_back(r[1]);
      surf.vertices.push_back(r[2]);
    }
  }
  surf.triangles.reserve(t_rows.size() * 3);
  for (const auto& r : t_rows) {
    if (r.size() >= 3) {
      for (int k = 0; k < 3; ++k) {
        if (!std::isfinite(r[k]) || r[k] < 0.0 ||
            r[k] > static_cast<double>(std::numeric_limits<int32_t>::max())) {
          res.message = "Surface triangles contain non-finite or out-of-range vertex index.";
          return res;
        }
        surf.triangles.push_back(static_cast<int64_t>(std::llround(r[k])));
      }
    }
  }
  surf.configure();
  if (!surf.validate(&res.message)) return res;

  std::string err;
  if (!dao.store_surface(project_id, surf, 0, {}, &err)) {
    res.message = err;
    return res;
  }
  res.ok = true;
  res.imported_gids.push_back(surf.gid.str());
  res.imported_types.push_back("Surface");
  res.message = "Imported Surface (" + std::to_string(surf.number_of_vertices) + " vertices)";
  return res;
}

ImportResult import_region_mapping_txt(dao::ProjectDao& dao, int64_t project_id,
                                       const std::string& txt_path,
                                       Uuid conn_gid, Uuid surf_gid) {
  ImportResult res;
  res.detected_kind = "RegionMapping TXT";
  std::ifstream ifs(txt_path);
  if (!ifs) {
    res.message = "Cannot open RegionMapping file: " + txt_path;
    return res;
  }
  RegionMappingData rm;
  rm.title = fs::path(txt_path).stem().string();
  rm.connectivity_gid = conn_gid;
  rm.surface_gid = surf_gid;

  int64_t val = 0;
  std::string tok;
  while (ifs >> tok) {
    try {
      val = std::stoll(tok);
      rm.array_data.push_back(val);
    } catch (...) {
    }
  }
  if (rm.array_data.empty()) {
    res.message = "No integer region indices found in " + txt_path;
    return res;
  }

  std::vector<std::string> inputs;
  if (!conn_gid.is_null()) inputs.push_back(conn_gid.str());
  if (!surf_gid.is_null()) inputs.push_back(surf_gid.str());
  std::string err;
  if (!dao.store_region_mapping(project_id, rm, 0, inputs, &err)) {
    res.message = err;
    return res;
  }
  res.ok = true;
  res.imported_gids.push_back(rm.gid.str());
  res.imported_types.push_back("RegionMapping");
  res.message = "Imported RegionMapping (" + std::to_string(rm.array_data.size()) + " vertices)";
  return res;
}

ImportResult import_sensors_txt(dao::ProjectDao& dao, int64_t project_id,
                                const std::string& txt_path,
                                const std::string& modality) {
  ImportResult res;
  res.detected_kind = "Sensors TXT";
  std::ifstream ifs(txt_path);
  if (!ifs) {
    res.message = "Cannot open Sensors file: " + txt_path;
    return res;
  }

  SensorsData sensors;
  sensors.title = fs::path(txt_path).stem().string();
  const std::string lower_name = to_lower(sensors.title);
  if (!modality.empty()) {
    sensors.sensors_type = modality;
  } else if (lower_name.find("meg") != std::string::npos) {
    sensors.sensors_type = "MEG";
  } else if (lower_name.find("seeg") != std::string::npos ||
             lower_name.find("ieeg") != std::string::npos ||
             lower_name.find("internal") != std::string::npos) {
    sensors.sensors_type = "INTERNAL";
  } else {
    sensors.sensors_type = "EEG";
  }

  std::string line;
  while (std::getline(ifs, line)) {
    std::string t = trim(line);
    if (t.empty() || t[0] == '#') continue;
    for (char& c : t) if (c == ',' || c == '\t') c = ' ';
    std::istringstream ls(t);
    std::vector<std::string> tokens;
    std::string tok;
    while (ls >> tok) tokens.push_back(tok);
    try {
      if (tokens.size() >= 4) {
        const double x = std::stod(tokens[1]);
        const double y = std::stod(tokens[2]);
        const double z = std::stod(tokens[3]);
        double ox = 0.0, oy = 0.0, oz = 0.0;
        const bool has_ori = (tokens.size() >= 7);
        if (has_ori) {
          ox = std::stod(tokens[4]);
          oy = std::stod(tokens[5]);
          oz = std::stod(tokens[6]);
        }
        sensors.labels.push_back(tokens[0]);
        sensors.locations.push_back(x);
        sensors.locations.push_back(y);
        sensors.locations.push_back(z);
        if (has_ori) {
          sensors.has_orientation = true;
          sensors.orientations.push_back(ox);
          sensors.orientations.push_back(oy);
          sensors.orientations.push_back(oz);
        }
      } else if (tokens.size() == 3) {
        const double x = std::stod(tokens[0]);
        const double y = std::stod(tokens[1]);
        const double z = std::stod(tokens[2]);
        sensors.locations.push_back(x);
        sensors.locations.push_back(y);
        sensors.locations.push_back(z);
      }
    } catch (const std::exception&) {
      // Skip non-numeric header or malformed lines cleanly.
      continue;
    }
  }
  sensors.configure();
  if (!sensors.validate(&res.message)) return res;

  std::string err;
  if (!dao.store_sensors(project_id, sensors, 0, {}, &err)) {
    res.message = err;
    return res;
  }
  res.ok = true;
  res.imported_gids.push_back(sensors.gid.str());
  res.imported_types.push_back(sensors.type_name());
  res.message = "Imported " + sensors.type_name() + " (" + std::to_string(sensors.number_of_sensors) + " sensors)";
  return res;
}

ImportResult import_projection_npy(dao::ProjectDao& dao, int64_t project_id,
                                   const std::string& npy_path,
                                   const std::string& proj_type,
                                   Uuid sources_gid, Uuid sensors_gid) {
  ImportResult res;
  res.detected_kind = "NumPy Projection NPY";
  std::vector<uint8_t> bytes;
  if (!read_file_bytes(npy_path, bytes, &res.message)) return res;
  NpyArray arr = parse_npy_memory(bytes.data(), bytes.size());
  if (!arr.ok || arr.is_string || arr.shape.size() != 2) {
    res.message = "Expected 2D numeric NumPy matrix in " + npy_path;
    return res;
  }
  ProjectionMatrixData pm;
  pm.title = fs::path(npy_path).stem().string();
  pm.projection_type = proj_type;
  pm.n_sensors = arr.shape[0];
  pm.n_sources = arr.shape[1];
  pm.projection_data = std::move(arr.as_double);
  pm.sources_gid = sources_gid;
  pm.sensors_gid = sensors_gid;
  if (!pm.validate(&res.message)) return res;

  std::vector<std::string> inputs;
  if (!sources_gid.is_null()) inputs.push_back(sources_gid.str());
  if (!sensors_gid.is_null()) inputs.push_back(sensors_gid.str());
  std::string err;
  if (!dao.store_projection(project_id, pm, 0, inputs, &err)) {
    res.message = err;
    return res;
  }
  res.ok = true;
  res.imported_gids.push_back(pm.gid.str());
  res.imported_types.push_back(pm.type_name());
  res.message = "Imported " + pm.type_name() + " [" + std::to_string(pm.n_sensors) + "x" +
                std::to_string(pm.n_sources) + "]";
  return res;
}

ImportResult import_obj_surface(dao::ProjectDao& dao, int64_t project_id,
                                const std::string& obj_path) {
  ImportResult res;
  res.detected_kind = "Wavefront OBJ Surface";
  std::ifstream ifs(obj_path);
  if (!ifs) {
    res.message = "Cannot open OBJ file: " + obj_path;
    return res;
  }
  SurfaceData surf;
  surf.title = fs::path(obj_path).stem().string();
  std::string line;
  while (std::getline(ifs, line)) {
    std::string t = trim(line);
    if (t.rfind("v ", 0) == 0) {
      std::istringstream ls(t.substr(2));
      double x = 0.0, y = 0.0, z = 0.0;
      if (ls >> x >> y >> z) {
        surf.vertices.push_back(x);
        surf.vertices.push_back(y);
        surf.vertices.push_back(z);
      }
    } else if (t.rfind("f ", 0) == 0) {
      std::istringstream ls(t.substr(2));
      std::string tok;
      std::vector<int64_t> poly;
      const int64_t nv = static_cast<int64_t>(surf.vertices.size() / 3);
      bool face_ok = true;
      while (ls >> tok) {
        size_t sl = tok.find('/');
        const std::string idx_str = (sl == std::string::npos) ? tok : tok.substr(0, sl);
        try {
          const int64_t vi = std::stoll(idx_str);
          if (vi > 0) {
            poly.push_back(vi - 1);
          } else if (vi < 0 && nv + vi >= 0) {
            poly.push_back(nv + vi);
          } else {
            face_ok = false;
            break;
          }
        } catch (const std::exception&) {
          face_ok = false;
          break;
        }
      }
      if (face_ok) {
        for (size_t k = 1; k + 1 < poly.size(); ++k) {
          surf.triangles.push_back(poly[0]);
          surf.triangles.push_back(poly[k]);
          surf.triangles.push_back(poly[k + 1]);
        }
      }
    }
  }
  surf.configure();
  if (!surf.validate(&res.message)) return res;

  std::string err;
  if (!dao.store_surface(project_id, surf, 0, {}, &err)) {
    res.message = err;
    return res;
  }
  res.ok = true;
  res.imported_gids.push_back(surf.gid.str());
  res.imported_types.push_back("Surface");
  res.message = "Imported OBJ Surface (" + std::to_string(surf.number_of_vertices) + " vertices)";
  return res;
}

ImportResult import_nifti_volume(dao::ProjectDao& dao, int64_t project_id,
                                 const std::string& nii_path) {
  ImportResult res;
  res.detected_kind = "NIfTI VolumeMRI";
  std::vector<uint8_t> raw;
  if (!read_file_bytes(nii_path, raw, &res.message)) return res;

  std::vector<uint8_t> nii;
  if (raw.size() >= 2 && raw[0] == 0x1F && raw[1] == 0x8B) {
    if (!gunzip_buffer(raw.data(), raw.size(), nii)) {
      res.message = "Failed to gunzip NIfTI file.";
      return res;
    }
  } else {
    nii = std::move(raw);
  }
  if (nii.size() < 348) {
    res.message = "Invalid NIfTI-1 header (<348 bytes).";
    return res;
  }

  auto read_i16 = [&](size_t off) -> int16_t {
    int16_t v = 0;
    std::memcpy(&v, nii.data() + off, 2);
    return v;
  };
  auto read_i32 = [&](size_t off) -> int32_t {
    int32_t v = 0;
    std::memcpy(&v, nii.data() + off, 4);
    return v;
  };
  auto read_f32 = [&](size_t off) -> float {
    float v = 0.0f;
    std::memcpy(&v, nii.data() + off, 4);
    return v;
  };

  const int32_t sizeof_hdr = read_i32(0);
  if (sizeof_hdr != 348) {
    res.message = "Invalid NIfTI-1 header sizeof_hdr (expected 348, got " +
                  std::to_string(sizeof_hdr) + ").";
    return res;
  }

  const int16_t ndim = read_i16(40);
  if (ndim < 1 || ndim > 7) {
    res.message = "Invalid NIfTI-1 ndim (" + std::to_string(ndim) + ").";
    return res;
  }
  const int16_t dx = read_i16(42);
  const int16_t dy = read_i16(44);
  const int16_t dz = read_i16(46);
  if (dx <= 0 || dy <= 0 || dz <= 0) {
    res.message = "Invalid non-positive NIfTI volume dimensions.";
    return res;
  }
  const int16_t raw_dt = (ndim >= 4) ? read_i16(48) : 1;
  if (ndim >= 4 && raw_dt < 0) {
    res.message = "Invalid negative NIfTI time dimension.";
    return res;
  }
  const int16_t dt_dim = (raw_dt > 0) ? raw_dt : 1;
  const int16_t dtype = read_i16(70);

  size_t elem_size = 0;
  if (dtype == 2) elem_size = 1;
  else if (dtype == 4) elem_size = 2;
  else if (dtype == 8 || dtype == 16) elem_size = 4;
  else if (dtype == 64) elem_size = 8;
  else {
    res.message = "Unsupported NIfTI datatype code " + std::to_string(dtype);
    return res;
  }

  const float vox_off_f = read_f32(108);
  if (!std::isfinite(vox_off_f) || vox_off_f < 0.0f ||
      vox_off_f > static_cast<float>(nii.size())) {
    res.message = "Invalid NIfTI vox_offset.";
    return res;
  }
  const size_t off = (vox_off_f < 348.0f) ? 352u : static_cast<size_t>(vox_off_f);
  if (off > nii.size()) {
    res.message = "NIfTI vox_offset exceeds file size.";
    return res;
  }

  float scl_slope = read_f32(112);
  float scl_inter = read_f32(116);
  if (!std::isfinite(scl_slope) || scl_slope == 0.0f) scl_slope = 1.0f;
  if (!std::isfinite(scl_inter)) scl_inter = 0.0f;

  VolumeMriData vol;
  vol.title = fs::path(nii_path).stem().string();
  vol.dim_x = dx;
  vol.dim_y = dy;
  vol.dim_z = dz;
  vol.dim_t = dt_dim;
  for (int i = 0; i < 3; ++i) {
    const float pd = read_f32(80u + static_cast<size_t>(i) * 4u);
    if (!std::isfinite(pd) || pd <= 0.0f) {
      res.message = "Invalid non-finite or non-positive NIfTI pixdim.";
      return res;
    }
    vol.voxel_size[static_cast<size_t>(i)] = static_cast<double>(pd);
  }

  size_t total = 1;
  size_t payload_bytes = 0;
  size_t out_bytes = 0;
  if (!checked_mul_size(total, static_cast<size_t>(dx), total) ||
      !checked_mul_size(total, static_cast<size_t>(dy), total) ||
      !checked_mul_size(total, static_cast<size_t>(dz), total) ||
      !checked_mul_size(total, static_cast<size_t>(dt_dim), total) ||
      !checked_mul_size(total, elem_size, payload_bytes) ||
      !checked_mul_size(total, sizeof(float), out_bytes) ||
      out_bytes > kMaxUncompressedBytes) {
    res.message = "NIfTI volume dimensions overflow or exceed size cap.";
    return res;
  }
  if (payload_bytes > nii.size() - off) {
    res.message = "Truncated NIfTI payload.";
    return res;
  }

  vol.voxels.resize(total, 0.0f);
  if (dtype == 16) {
    for (size_t i = 0; i < total; ++i) {
      float v = 0.0f;
      std::memcpy(&v, nii.data() + off + i * 4, 4);
      vol.voxels[i] = v * scl_slope + scl_inter;
    }
  } else if (dtype == 64) {
    for (size_t i = 0; i < total; ++i) {
      double v = 0.0;
      std::memcpy(&v, nii.data() + off + i * 8, 8);
      vol.voxels[i] = static_cast<float>(v) * scl_slope + scl_inter;
    }
  } else if (dtype == 4) {
    for (size_t i = 0; i < total; ++i) {
      int16_t v = 0;
      std::memcpy(&v, nii.data() + off + i * 2, 2);
      vol.voxels[i] = static_cast<float>(v) * scl_slope + scl_inter;
    }
  } else if (dtype == 2) {
    for (size_t i = 0; i < total; ++i) {
      vol.voxels[i] = static_cast<float>(nii[off + i]) * scl_slope + scl_inter;
    }
  } else if (dtype == 8) {
    for (size_t i = 0; i < total; ++i) {
      int32_t v = 0;
      std::memcpy(&v, nii.data() + off + i * 4, 4);
      vol.voxels[i] = static_cast<float>(v) * scl_slope + scl_inter;
    }
  }

  std::string err;
  if (!dao.store_volume(project_id, vol, 0, {}, &err)) {
    res.message = err;
    return res;
  }
  res.ok = true;
  res.imported_gids.push_back(vol.gid.str());
  res.imported_types.push_back("StructuralMRI");
  res.message = "Imported NIfTI MRI [" + std::to_string(dx) + "x" + std::to_string(dy) + "x" +
                std::to_string(dz) + "]";
  return res;
}

ImportResult import_npz(dao::ProjectDao& dao, int64_t project_id,
                        const std::string& npz_path) {
  ImportResult res;
  res.detected_kind = "NumPy Archive NPZ";

  ScopedMzZip szip;
  if (!szip.init_file(npz_path.c_str())) {
    res.message = "Failed to open NPZ archive: " + npz_path;
    return res;
  }

  std::unordered_map<std::string, NpyArray> arrays;
  std::vector<std::string> key_order;
  size_t cumulative_bytes = 0;
  const mz_uint n = mz_zip_reader_get_num_files(&szip.zip);
  for (mz_uint i = 0; i < n; ++i) {
    char fname[512]{};
    if (mz_zip_reader_get_filename(&szip.zip, i, fname, sizeof(fname)) == 0) continue;
    fname[sizeof(fname) - 1] = '\0';
    std::string fn = fname;
    if (fn.empty() || fn.back() == '/') continue;
    mz_zip_archive_file_stat st{};
    if (!mz_zip_reader_file_stat(&szip.zip, i, &st) || st.m_is_directory) {
      continue;
    }
    if (st.m_uncomp_size > kMaxUncompressedBytes ||
        st.m_uncomp_size > kMaxUncompressedBytes - cumulative_bytes) {
      res.message = "NPZ archive exceeds maximum uncompressed size limit (512 MiB).";
      return res;
    }

    struct NpzExtractCtx {
      std::vector<uint8_t>* out = nullptr;
      size_t* cumulative = nullptr;
      bool overflow = false;
    };
    std::vector<uint8_t> entry_buf;
    NpzExtractCtx ectx{&entry_buf, &cumulative_bytes, false};
    auto write_cb = [](void* opaque, mz_uint64 /*file_ofs*/, const void* pbuf, size_t nbytes) -> size_t {
      auto* c = static_cast<NpzExtractCtx*>(opaque);
      if (nbytes > kMaxUncompressedBytes - c->out->size() ||
          nbytes > kMaxUncompressedBytes - *c->cumulative) {
        c->overflow = true;
        return 0;
      }
      const auto* b = static_cast<const uint8_t*>(pbuf);
      c->out->insert(c->out->end(), b, b + nbytes);
      *c->cumulative += nbytes;
      return nbytes;
    };
    const mz_bool ok = mz_zip_reader_extract_to_callback(&szip.zip, i, write_cb, &ectx, 0);
    if (ectx.overflow) {
      res.message = "NPZ archive exceeds maximum uncompressed size limit (512 MiB).";
      return res;
    }
    if (!ok || entry_buf.empty()) continue;
    NpyArray arr = parse_npy_memory(entry_buf.data(), entry_buf.size());
    if (!arr.ok) continue;
    std::string stem = to_lower(fs::path(fn).stem().string());
    key_order.push_back(stem);
    arrays.emplace(std::move(stem), std::move(arr));
  }

  if (arrays.empty()) {
    res.message = "NPZ archive contained no readable .npy arrays: " + npz_path;
    return res;
  }

  auto find_first = [&](std::initializer_list<const char*> keys) -> const NpyArray* {
    for (const char* k : keys) {
      auto it = arrays.find(k);
      if (it != arrays.end()) return &it->second;
    }
    return nullptr;
  };

  const std::string base_title = fs::path(npz_path).stem().string();

  // 1. Connectivity NPZ (weights / sc / conn / w, or single square 2D numeric array)
  const NpyArray* w_arr = find_first({"weights", "sc", "connectivity", "conn", "w", "arr_0"});
  if (w_arr && !w_arr->is_string && w_arr->shape.size() == 2 &&
      w_arr->shape[0] == w_arr->shape[1] && w_arr->shape[0] >= 2) {
    const bool explicit_conn_key =
        (arrays.count("weights") || arrays.count("sc") || arrays.count("connectivity") ||
         arrays.count("conn") || arrays.count("tract_lengths") || arrays.count("centres") ||
         arrays.count("centers") || arrays.count("region_labels") || arrays.count("w") ||
         (arrays.size() == 1u && arrays.count("arr_0")));
    if (explicit_conn_key) {
      const size_t N = static_cast<size_t>(w_arr->shape[0]);
      ConnectivityData conn;
      conn.title = base_title;
      conn.number_of_regions = static_cast<int64_t>(N);
      conn.weights = w_arr->as_double;

      if (const NpyArray* tl = find_first({"tract_lengths", "lengths", "delays", "distances", "tracts"})) {
        if (tl->is_string || tl->shape.size() != 2u ||
            static_cast<size_t>(tl->shape[0]) != N || static_cast<size_t>(tl->shape[1]) != N) {
          res.message = "NPZ tract_lengths must have shape [" + std::to_string(N) + ", " +
                        std::to_string(N) + "].";
          return res;
        }
        conn.tract_lengths = tl->as_double;
      }
      if (const NpyArray* c = find_first({"centres", "centers", "positions", "xyz"})) {
        if (c->is_string || c->shape.size() != 2u ||
            static_cast<size_t>(c->shape[0]) != N || c->shape[1] != 3) {
          res.message = "NPZ centres must have shape [" + std::to_string(N) + ", 3].";
          return res;
        }
        conn.centres = c->as_double;
      }
      if (const NpyArray* lbl = find_first({"region_labels", "labels", "names", "regions"})) {
        if (lbl->is_string && lbl->as_string.size() == N) {
          conn.region_labels = lbl->as_string;
        }
      }
      if (const NpyArray* ar = find_first({"areas"})) {
        if (!ar->is_string && ar->as_double.size() == N) conn.areas = ar->as_double;
      }
      if (const NpyArray* co = find_first({"cortical"})) {
        if (!co->is_string && co->as_double.size() == N) {
          conn.cortical.resize(N);
          for (size_t i = 0; i < N; ++i) conn.cortical[i] = (co->as_double[i] != 0.0) ? 1 : 0;
        }
      }
      if (const NpyArray* hm = find_first({"hemispheres", "hemi"})) {
        if (!hm->is_string && hm->as_double.size() == N) {
          conn.hemispheres.resize(N);
          for (size_t i = 0; i < N; ++i) conn.hemispheres[i] = (hm->as_double[i] != 0.0) ? 1 : 0;
        }
      }
      if (const NpyArray* sp = find_first({"speed", "conduction_speed"})) {
        if (!sp->is_string && !sp->as_double.empty() &&
            std::isfinite(sp->as_double[0]) && sp->as_double[0] > 0.0) {
          conn.speed = sp->as_double[0];
        }
      }

      conn.configure();
      if (!conn.validate(&res.message)) return res;
      if (!dao.store_connectivity(project_id, conn, 0, {}, &res.message)) return res;
      res.ok = true;
      res.detected_kind = "NumPy NPZ -> Connectivity";
      res.imported_gids.push_back(conn.gid.str());
      res.imported_types.push_back("Connectivity");
      res.message = "Imported Connectivity (" + std::to_string(N) + "x" + std::to_string(N) + ") from NPZ";
      return res;
    }
  }

  // 2. Surface NPZ (vertices + triangles)
  const NpyArray* v_arr = find_first({"vertices", "verts", "v"});
  const NpyArray* t_arr = find_first({"triangles", "faces", "tris", "f"});
  if (v_arr && t_arr && !v_arr->is_string && !t_arr->is_string &&
      v_arr->shape.size() == 2 && v_arr->shape[1] == 3 &&
      t_arr->shape.size() == 2 && t_arr->shape[1] == 3) {
    SurfaceData surf;
    surf.title = base_title;
    surf.number_of_vertices = v_arr->shape[0];
    surf.number_of_triangles = t_arr->shape[0];
    for (double v : v_arr->as_double) {
      if (!std::isfinite(v)) {
        res.message = "NPZ surface vertices contain non-finite values.";
        return res;
      }
    }
    surf.vertices = v_arr->as_double;
    surf.triangles.resize(t_arr->as_double.size());
    for (size_t i = 0; i < t_arr->as_double.size(); ++i) {
      const double tv = t_arr->as_double[i];
      if (!std::isfinite(tv) || tv < 0.0 ||
          tv > static_cast<double>(std::numeric_limits<int32_t>::max())) {
        res.message = "NPZ surface triangles contain non-finite or out-of-range vertex index.";
        return res;
      }
      surf.triangles[i] = static_cast<int32_t>(std::llround(tv));
    }
    surf.configure();
    if (!surf.validate(&res.message)) return res;
    if (!dao.store_surface(project_id, surf, 0, {}, &res.message)) return res;
    res.ok = true;
    res.detected_kind = "NumPy NPZ -> Surface";
    res.imported_gids.push_back(surf.gid.str());
    res.imported_types.push_back("Surface");
    res.message = "Imported Surface (" + std::to_string(surf.number_of_vertices) + " verts) from NPZ";
    return res;
  }

  // 3. Projection Matrix NPZ (projection / gain / leadfield)
  if (const NpyArray* p_arr = find_first({"projection", "projection_data", "gain", "leadfield"})) {
    if (!p_arr->is_string && p_arr->shape.size() == 2) {
      ProjectionMatrixData pm;
      pm.title = base_title;
      pm.projection_type = "projEEG";
      pm.n_sensors = p_arr->shape[0];
      pm.n_sources = p_arr->shape[1];
      pm.projection_data = p_arr->as_double;
      if (!pm.validate(&res.message)) return res;
      if (!dao.store_projection(project_id, pm, 0, {}, &res.message)) return res;
      res.ok = true;
      res.detected_kind = "NumPy NPZ -> ProjectionMatrix";
      res.imported_gids.push_back(pm.gid.str());
      res.imported_types.push_back("ProjectionMatrix");
      res.message = "Imported ProjectionMatrix [" + std::to_string(pm.n_sensors) + "x" +
                    std::to_string(pm.n_sources) + "] from NPZ";
      return res;
    }
  }

  // 4. TimeSeries NPZ (data / ts / bold / signals / y / arr_0 with 2D..4D numeric array)
  const NpyArray* ts_arr = find_first({"data", "ts", "timeseries", "bold", "signals", "eeg", "y", "arr_0"});
  if (!ts_arr) {
    for (const auto& k : key_order) {
      const auto& a = arrays[k];
      if (!a.is_string && a.shape.size() >= 2 && a.shape.size() <= 4) {
        ts_arr = &a;
        break;
      }
    }
  }
  if (ts_arr && !ts_arr->is_string && ts_arr->shape.size() >= 2 && ts_arr->shape.size() <= 4) {
    TimeSeriesData ts;
    ts.title = base_title;
    if (ts_arr->shape.size() == 2) {
      ts.shape = {ts_arr->shape[0], 1, ts_arr->shape[1], 1};
    } else if (ts_arr->shape.size() == 3) {
      ts.shape = {ts_arr->shape[0], ts_arr->shape[1], ts_arr->shape[2], 1};
    } else {
      ts.shape = {ts_arr->shape[0], ts_arr->shape[1], ts_arr->shape[2], ts_arr->shape[3]};
    }
    ts.data.resize(ts_arr->as_double.size());
    for (size_t i = 0; i < ts_arr->as_double.size(); ++i) {
      const double dv = ts_arr->as_double[i];
      const float fv = static_cast<float>(dv);
      if (!std::isfinite(dv) || !std::isfinite(fv)) {
        res.message = "NPZ TimeSeries contains non-finite values.";
        return res;
      }
      ts.data[i] = fv;
    }
    if (const NpyArray* dt = find_first({"sample_period", "dt", "tr"})) {
      if (!dt->is_string && !dt->as_double.empty() &&
          std::isfinite(dt->as_double[0]) && dt->as_double[0] > 0.0) {
        ts.sample_period = dt->as_double[0];
      }
    }
    ts.configure();
    if (!ts.validate(&res.message)) return res;
    if (!dao.store_timeseries(project_id, ts, 0, {}, &res.message)) return res;
    res.ok = true;
    res.detected_kind = "NumPy NPZ -> TimeSeries";
    res.imported_gids.push_back(ts.gid.str());
    res.imported_types.push_back(ts.type_name());
    res.message = "Imported TimeSeries [" + std::to_string(ts.shape[0]) + "x" +
                  std::to_string(ts.shape[2]) + "] from NPZ";
    return res;
  }

  res.message = "NPZ archive did not match Connectivity, Surface, Projection, or TimeSeries layout: " + npz_path;
  return res;
}

ImportResult import_file_auto(dao::ProjectDao& dao, int64_t project_id,
                              const std::string& path) {
  ImportResult res;
  const std::string ext = to_lower(fs::path(path).extension().string());
  const std::string fname = to_lower(fs::path(path).filename().string());

  if (ext == ".h5" || ext == ".hdf5") {
    res.detected_kind = "HDF5";
    auto hdr = dao::inspect_h5_header(path, &res.message);
    if (!hdr.valid) return res;
    std::string err;
    if (hdr.type_name == "Connectivity") {
      auto dt = dao::read_connectivity_h5(path, &err);
      if (!dt || !dao.store_connectivity(project_id, *dt, 0, {}, &err)) {
        res.message = err.empty() ? "Failed importing Connectivity H5." : err;
        return res;
      }
      res.ok = true;
      res.imported_gids.push_back(dt->gid.str());
      res.imported_types.push_back(dt->type_name());
      res.message = "Imported Connectivity H5";
      return res;
    } else if (hdr.type_name == "Surface") {
      auto dt = dao::read_surface_h5(path, &err);
      if (!dt || !dao.store_surface(project_id, *dt, 0, {}, &err)) {
        res.message = err.empty() ? "Failed importing Surface H5." : err;
        return res;
      }
      res.ok = true;
      res.imported_gids.push_back(dt->gid.str());
      res.imported_types.push_back(dt->type_name());
      res.message = "Imported Surface H5";
      return res;
    } else if (hdr.type_name.rfind("TimeSeries", 0) == 0) {
      auto dt = dao::read_time_series_h5(path, &err);
      if (!dt || !dao.store_timeseries(project_id, *dt, 0, {}, &err)) {
        res.message = err.empty() ? "Failed importing TimeSeries H5." : err;
        return res;
      }
      res.ok = true;
      res.imported_gids.push_back(dt->gid.str());
      res.imported_types.push_back(dt->type_name());
      res.message = "Imported " + dt->type_name() + " H5";
      return res;
    } else if (hdr.type_name == "MosaicNetwork") {
      auto dt = dao::read_mosaic_network_h5(path, &err);
      if (!dt || !dao.store_mosaic(project_id, *dt, nullptr, 0, {}, &err)) {
        res.message = err.empty() ? "Failed importing MosaicNetwork H5." : err;
        return res;
      }
      res.ok = true;
      res.imported_gids.push_back(dt->gid.str());
      res.imported_types.push_back("MosaicNetwork");
      res.message = "Imported MosaicNetwork H5";
      return res;
    } else if (hdr.type_name == "AmortizedPosterior") {
      auto dt = dao::read_amortized_posterior_h5(path, &err);
      if (!dt || !dao.store_posterior(project_id, *dt, 0, {}, &err)) {
        res.message = err.empty() ? "Failed importing AmortizedPosterior H5." : err;
        return res;
      }
      res.ok = true;
      res.imported_gids.push_back(dt->gid.str());
      res.imported_types.push_back("AmortizedPosterior");
      res.message = "Imported AmortizedPosterior H5";
      return res;
    }
    // Generic fallback for other H5 datatypes: copy into project folder & folder sync
    auto pr = dao.get_project(project_id);
    if (pr) {
      const fs::path dst = fs::path(dao.project_folder(pr->name)) / "1" / fs::path(path).filename();
      std::error_code ec;
      fs::create_directories(dst.parent_path(), ec);
      fs::copy_file(path, dst, fs::copy_options::overwrite_existing, ec);
      if (ec) {
        res.message = "Failed copying H5 into project folder: " + ec.message();
        return res;
      }
      const int n = dao.scan_and_sync_project_folder(project_id, &err);
      res.ok = n > 0 || err.empty();
      res.imported_gids.push_back(hdr.gid.str());
      res.imported_types.push_back(hdr.type_name);
      res.message = "Synced H5 (" + hdr.type_name + ")";
      return res;
    }
    res.message = err.empty() ? "Unsupported H5 datatype" : err;
    return res;
  }

  if (ext == ".zip") {
    bool has_weights = false, has_verts = false, has_h5 = false;
    mz_uint n = 0;
    {
      ScopedMzZip szip;
      if (!szip.init_file(path.c_str())) {
        res.message = "Corrupt ZIP file: " + path;
        return res;
      }
      n = mz_zip_reader_get_num_files(&szip.zip);
      for (mz_uint i = 0; i < n; ++i) {
        char fn[512]{};
        if (mz_zip_reader_get_filename(&szip.zip, i, fn, sizeof(fn)) == 0) continue;
        fn[sizeof(fn) - 1] = '\0';
        const std::string lfn = to_lower(fn);
        const std::string lbase = to_lower(fs::path(fn).filename().string());
        if (lbase == "weights.txt") has_weights = true;
        if (lbase == "vertices.txt") has_verts = true;
        if (has_h5_suffix(lfn)) has_h5 = true;
      }
    }
    if (has_weights) return import_connectivity_zip(dao, project_id, path);
    if (has_verts) return import_surface_zip(dao, project_id, path);
    if (has_h5) {
      auto pr = dao.get_project(project_id);
      if (!pr) {
        res.message = "Project not found.";
        return res;
      }
      ScopedMzZip szp;
      if (!szp.init_file(path.c_str())) {
        res.message = "Corrupt ZIP file: " + path;
        return res;
      }
      const fs::path target_dir = fs::path(dao.project_folder(pr->name)) / "1";
      std::error_code ec;
      fs::create_directories(target_dir, ec);
      const mz_uint zp_n = mz_zip_reader_get_num_files(&szp.zip);
      for (mz_uint i = 0; i < zp_n; ++i) {
        char fn[512]{};
        if (mz_zip_reader_get_filename(&szp.zip, i, fn, sizeof(fn)) == 0) continue;
        fn[sizeof(fn) - 1] = '\0';
        const std::string base = fs::path(fn).filename().string();
        if (!has_h5_suffix(to_lower(base)) || !is_safe_zip_basename(base)) continue;

        mz_zip_archive_file_stat st{};
        if (!mz_zip_reader_file_stat(&szp.zip, i, &st) ||
            st.m_is_directory || st.m_uncomp_size > kMaxUncompressedBytes) {
          continue;
        }
        size_t sz = 0;
        ScopedMzBuf buf{mz_zip_reader_extract_to_heap(&szp.zip, i, &sz, 0)};
        if (!buf.ptr || sz > kMaxUncompressedBytes) continue;

        fs::path out_f = target_dir / base;
        if (fs::exists(out_f, ec)) {
          const std::string stem = fs::path(base).stem().string();
          const std::string sfx = fs::path(base).extension().string();
          for (int k = 1; k < 10000; ++k) {
            fs::path cand = target_dir / (stem + "_" + std::to_string(k) + sfx);
            if (!fs::exists(cand, ec)) {
              out_f = std::move(cand);
              break;
            }
          }
        }
        std::ofstream ofs(out_f, std::ios::binary | std::ios::trunc);
        if (ofs.is_open()) {
          ofs.write(static_cast<const char*>(buf.ptr), static_cast<std::streamsize>(sz));
          ofs.flush();
          if (!ofs.good()) {
            ofs.close();
            fs::remove(out_f, ec);
          }
        }
      }
      const int cnt = dao.scan_and_sync_project_folder(project_id);
      res.ok = cnt > 0;
      res.detected_kind = "TVB H5 Bundle ZIP";
      res.message = "Imported " + std::to_string(cnt) + " HDF5 file(s) from ZIP.";
      return res;
    }
    res.message = "Unrecognized TVB ZIP layout.";
    return res;
  }

  if (ext == ".npz") {
    return import_npz(dao, project_id, path);
  }
  if (ext == ".npy") {
    return import_projection_npy(dao, project_id, path);
  }
  if (ext == ".obj") {
    return import_obj_surface(dao, project_id, path);
  }
  if (ext == ".nii" || (fname.size() > 7 && fname.substr(fname.size() - 7) == ".nii.gz")) {
    return import_nifti_volume(dao, project_id, path);
  }

  if (ext == ".csv" || ext == ".tsv" || ext == ".txt") {
    if (fname.find("regionmapping") != std::string::npos) {
      return import_region_mapping_txt(dao, project_id, path);
    }
    if (fname.find("eeg") != std::string::npos || fname.find("meg") != std::string::npos ||
        fname.find("seeg") != std::string::npos || fname.find("sensor") != std::string::npos) {
      return import_sensors_txt(dao, project_id, path);
    }
    std::vector<uint8_t> bytes;
    if (!read_file_bytes(path, bytes, &res.message)) return res;
    const std::string text(bytes.begin(), bytes.end());
    const auto mat = parse_numeric_matrix_text(text);
    if (!mat.empty()) {
      const size_t cols = mat[0].size();
      for (const auto& r : mat) {
        if (r.size() != cols) {
          res.message = "Inconsistent row widths in CSV/TSV file: " + path;
          return res;
        }
      }
    }
    if (!mat.empty() && mat.size() == mat[0].size() && mat.size() >= 2) {
      ConnectivityData conn;
      conn.title = fs::path(path).stem().string();
      const size_t N = mat.size();
      size_t n2 = 0;
      if (!checked_mul_size(N, N, n2)) {
        res.message = "CSV Connectivity dimensions overflow.";
        return res;
      }
      conn.number_of_regions = static_cast<int64_t>(N);
      conn.weights.resize(n2);
      for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) conn.weights[i * N + j] = mat[i][j];
      }
      conn.configure();
      if (!conn.validate(&res.message)) return res;
      if (dao.store_connectivity(project_id, conn, 0, {}, &res.message)) {
        res.ok = true;
        res.detected_kind = "Square Matrix CSV -> Connectivity";
        res.imported_gids.push_back(conn.gid.str());
        res.imported_types.push_back("Connectivity");
        res.message = "Imported Connectivity (" + std::to_string(N) + "x" + std::to_string(N) + ")";
        return res;
      }
      return res;
    } else if (!mat.empty() && mat[0].size() >= 1) {
      if (mat[0].size() == 1 && mat.size() > 16) {
        return import_region_mapping_txt(dao, project_id, path);
      }
      // Generic TimeSeries T x C
      TimeSeriesData ts;
      ts.title = fs::path(path).stem().string();
      const size_t T = mat.size();
      const size_t C = mat[0].size();
      size_t tc = 0;
      if (!checked_mul_size(T, C, tc)) {
        res.message = "CSV TimeSeries dimensions overflow.";
        return res;
      }
      ts.shape = {static_cast<int64_t>(T), 1, static_cast<int64_t>(C), 1};
      ts.data.resize(tc);
      for (size_t t = 0; t < T; ++t) {
        for (size_t c = 0; c < C; ++c) {
          const double dv = mat[t][c];
          const float fv = static_cast<float>(dv);
          if (!std::isfinite(dv) || !std::isfinite(fv)) {
            res.message = "CSV TimeSeries contains non-finite values.";
            return res;
          }
          ts.data[t * C + c] = fv;
        }
      }
      ts.configure();
      if (!ts.validate(&res.message)) return res;
      if (dao.store_timeseries(project_id, ts, 0, {}, &res.message)) {
        res.ok = true;
        res.detected_kind = "CSV -> TimeSeries";
        res.imported_gids.push_back(ts.gid.str());
        res.imported_types.push_back(ts.type_name());
        res.message = "Imported TimeSeries [" + std::to_string(T) + "x" + std::to_string(C) + "]";
        return res;
      }
      return res;
    }
  }

  res.message = "Unsupported or unrecognized file format: " + path;
  return res;
}

std::vector<CohortCandidateFile> scan_cohort_directory(const std::string& root_dir,
                                                       const std::string& fallback_subject) {
  std::vector<CohortCandidateFile> out;
  std::error_code ec;
  const fs::path root(root_dir);
  if (root_dir.empty() || !fs::exists(root, ec) || !fs::is_directory(root, ec)) {
    return out;
  }

  auto is_supported = [](const fs::path& p) -> bool {
    const std::string fn = to_lower(p.filename().string());
    if (fn.size() > 7 && fn.substr(fn.size() - 7) == ".nii.gz") return true;
    const std::string ext = to_lower(p.extension().string());
    return ext == ".h5" || ext == ".zip" || ext == ".npz" || ext == ".csv" || ext == ".tsv" ||
           ext == ".txt" || ext == ".npy" || ext == ".obj" || ext == ".nii";
  };

  auto extract_sub_token = [](const std::string& comp) -> std::string {
    std::string lc = to_lower(comp);
    // Strip compound/single extension if present in leaf filename
    if (lc.size() > 7 && lc.substr(lc.size() - 7) == ".nii.gz") {
      lc = lc.substr(0, lc.size() - 7);
    } else {
      const size_t dot = lc.rfind('.');
      if (dot != std::string::npos && dot > 0) lc = lc.substr(0, dot);
    }
    const std::string orig = comp.substr(0, lc.size());
    if (lc.rfind("sub-", 0) == 0 && lc.size() > 4) {
      const size_t sep = orig.find('_', 4);
      return (sep == std::string::npos) ? orig : orig.substr(0, sep);
    }
    if (lc.rfind("sub_", 0) == 0 && lc.size() > 4) {
      const size_t sep = orig.find('_', 4);
      return (sep == std::string::npos) ? orig : orig.substr(0, sep);
    }
    return "";
  };

  for (auto it = fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied, ec);
       !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
    const fs::path p = it->path();
    const std::string fname = p.filename().string();
    if (!fname.empty() && fname[0] == '.') {
      if (it->is_directory(ec)) it.disable_recursion_pending();
      continue;
    }
    if (!it->is_regular_file(ec) || !is_supported(p)) continue;

    fs::path rel = fs::relative(p, root, ec);
    std::vector<std::string> parts;
    for (const auto& part : rel) {
      const std::string s = part.string();
      if (!s.empty() && s != ".") parts.push_back(s);
    }

    std::string subj;
    for (auto rit = parts.rbegin(); rit != parts.rend(); ++rit) {
      subj = extract_sub_token(*rit);
      if (!subj.empty()) break;
    }
    if (subj.empty()) {
      const fs::path parent = p.parent_path();
      if (!parent.empty() && parent != root && !parent.filename().empty()) {
        subj = parent.filename().string();
      } else {
        subj = fallback_subject.empty() ? "CohortSubject" : fallback_subject;
      }
    }

    CohortCandidateFile cand;
    cand.path = p.string();
    cand.inferred_subject = subj;
    cand.bytes = safe_file_size(p);
    out.push_back(std::move(cand));
  }

  std::sort(out.begin(), out.end(),
            [](const CohortCandidateFile& a, const CohortCandidateFile& b) {
              return a.path < b.path;
            });
  return out;
}

bool load_numeric_vector_file(const std::string& path,
                              std::vector<double>& out_vals,
                              std::string* err) {
  out_vals.clear();
  std::vector<uint8_t> bytes;
  if (!read_file_bytes(path, bytes, err)) return false;
  if (bytes.empty()) {
    if (err) *err = "File is empty: " + path;
    return false;
  }
  std::string ext = fs::path(path).extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  const bool looks_npy = (ext == ".npy") ||
                         (bytes.size() >= 6 && std::memcmp(bytes.data(), "\x93NUMPY", 6) == 0);
  if (looks_npy) {
    NpyArray arr = parse_npy_memory(bytes.data(), bytes.size());
    if (!arr.ok || arr.is_string || arr.as_double.empty()) {
      if (err) *err = "Expected numeric NumPy array in " + path;
      return false;
    }
    out_vals = arr.as_double;
  } else {
    const std::string text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    const auto mat = parse_numeric_matrix_text(text);
    for (const auto& row : mat) {
      for (double v : row) {
        out_vals.push_back(v);
      }
    }
  }
  bool any_finite = false;
  for (double v : out_vals) {
    if (std::isfinite(v)) { any_finite = true; break; }
  }
  if (out_vals.empty() || !any_finite) {
    if (err) *err = "No finite numeric values found in " + path;
    return false;
  }
  return true;
}

}  // namespace io
}  // namespace tvb_gui
