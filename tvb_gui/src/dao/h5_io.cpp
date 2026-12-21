// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "h5_io.hpp"

#include <hdf5.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <sstream>
#include <type_traits>

#include <nlohmann/json.hpp>

#include <tvb/models/tvb_model_registry.hpp>

namespace tvb_gui {
namespace dao {

namespace {

using json = nlohmann::json;

// HDF5 static C library is compiled without HDF5_ENABLE_THREADSAFE.
// Every HDF5 C API entry point must hold this mutex.
std::mutex& h5_mutex() {
  static std::mutex m;
  return m;
}

constexpr size_t kH5AttrMaxBytes = 48u * 1024u;
constexpr size_t kMaxH5AllocBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;  // 2 GiB cap

bool checked_mul_size(size_t a, size_t b, size_t& out) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
  out = a * b;
  return true;
}

bool checked_dims_product(const std::vector<hsize_t>& dims,
                          size_t elem_size,
                          size_t& out_elems,
                          size_t max_bytes = kMaxH5AllocBytes) {
  size_t total = 1;
  constexpr hsize_t kMaxSignedDim =
      static_cast<hsize_t>(std::numeric_limits<int64_t>::max());
  for (hsize_t d : dims) {
    if (d > kMaxSignedDim || d > static_cast<hsize_t>(std::numeric_limits<size_t>::max())) {
      return false;
    }
    if (!checked_mul_size(total, static_cast<size_t>(d), total)) return false;
  }
  size_t bytes = 0;
  if (!checked_mul_size(total, elem_size, bytes)) return false;
  if (bytes > max_bytes) return false;
  out_elems = total;
  return true;
}

struct H5ErrSilence {
  H5E_auto2_t old_func = nullptr;
  void* old_client = nullptr;
  H5ErrSilence() {
    H5Eget_auto2(H5E_DEFAULT, &old_func, &old_client);
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
  }
  ~H5ErrSilence() { H5Eset_auto2(H5E_DEFAULT, old_func, old_client); }
};

// Deletes partial .h5 file on early error return. Must be declared BEFORE ScopedFile
// so ScopedFile closes the file handle before PartialFileGuard removes it.
struct PartialFileGuard {
  std::string path;
  bool committed = false;
  ~PartialFileGuard() {
    if (!committed && !path.empty()) {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  }
};

// Simple RAII wrappers per HDF5 object type
struct ScopedFile {
  hid_t id = -1;
  ~ScopedFile() { if (id >= 0) H5Fclose(id); }
};
struct ScopedGroup {
  hid_t id = -1;
  ~ScopedGroup() { if (id >= 0) H5Gclose(id); }
};
struct ScopedDset {
  hid_t id = -1;
  ~ScopedDset() { if (id >= 0) H5Dclose(id); }
};
struct ScopedSpace {
  hid_t id = -1;
  ~ScopedSpace() { if (id >= 0) H5Sclose(id); }
};
struct ScopedType {
  hid_t id = -1;
  ~ScopedType() { if (id >= 0) H5Tclose(id); }
};
struct ScopedPlist {
  hid_t id = -1;
  ~ScopedPlist() { if (id >= 0) H5Pclose(id); }
};
struct ScopedAttr {
  hid_t id = -1;
  ~ScopedAttr() { if (id >= 0) H5Aclose(id); }
};
struct ScopedH5Mem {
  void* ptr = nullptr;
  ~ScopedH5Mem() { if (ptr) H5free_memory(ptr); }
};
struct ScopedVlenReclaim {
  hid_t mem_type = -1;
  hid_t space = -1;
  void* buf = nullptr;
  bool active = false;
  ~ScopedVlenReclaim() {
    if (active && buf && mem_type >= 0 && space >= 0) {
      H5Dvlen_reclaim(mem_type, space, H5P_DEFAULT, buf);
    }
  }
};

hid_t ensure_group_path(hid_t root, const std::string& rel_path) {
  std::string clean = rel_path;
  while (!clean.empty() && clean.front() == '/') clean.erase(clean.begin());
  while (!clean.empty() && clean.back() == '/') clean.pop_back();
  if (clean.empty()) return -1;

  ScopedPlist gcpl{H5Pcreate(H5P_LINK_CREATE)};
  if (gcpl.id < 0) return -1;
  H5Pset_create_intermediate_group(gcpl.id, 1);
  if (H5Lexists(root, clean.c_str(), H5P_DEFAULT) > 0) {
    return H5Gopen2(root, clean.c_str(), H5P_DEFAULT);
  }
  return H5Gcreate2(root, clean.c_str(), gcpl.id, H5P_DEFAULT, H5P_DEFAULT);
}

bool set_attr_str(hid_t obj, const char* name, const std::string& val) {
  if (H5Aexists(obj, name) > 0) H5Adelete(obj, name);
  ScopedSpace space{H5Screate(H5S_SCALAR)};
  ScopedType tid{H5Tcopy(H5T_C_S1)};
  if (space.id < 0 || tid.id < 0) return false;
  H5Tset_size(tid.id, H5T_VARIABLE);
  H5Tset_cset(tid.id, H5T_CSET_UTF8);
  H5Tset_strpad(tid.id, H5T_STR_NULLTERM);
  ScopedAttr attr{H5Acreate2(obj, name, tid.id, space.id, H5P_DEFAULT, H5P_DEFAULT)};
  if (attr.id < 0) return false;
  const char* ptr = val.c_str();
  return H5Awrite(attr.id, tid.id, &ptr) >= 0;
}

bool set_attr_bool_tvb(hid_t obj, const char* name, bool v) {
  return set_attr_str(obj, name, v ? "bool:True" : "bool:False");
}

bool set_attr_i64(hid_t obj, const char* name, int64_t val) {
  if (H5Aexists(obj, name) > 0) H5Adelete(obj, name);
  ScopedSpace space{H5Screate(H5S_SCALAR)};
  if (space.id < 0) return false;
  ScopedAttr attr{H5Acreate2(obj, name, H5T_NATIVE_INT64, space.id, H5P_DEFAULT, H5P_DEFAULT)};
  if (attr.id < 0) return false;
  return H5Awrite(attr.id, H5T_NATIVE_INT64, &val) >= 0;
}

bool set_attr_f64(hid_t obj, const char* name, double val) {
  if (H5Aexists(obj, name) > 0) H5Adelete(obj, name);
  ScopedSpace space{H5Screate(H5S_SCALAR)};
  if (space.id < 0) return false;
  ScopedAttr attr{H5Acreate2(obj, name, H5T_NATIVE_DOUBLE, space.id, H5P_DEFAULT, H5P_DEFAULT)};
  if (attr.id < 0) return false;
  return H5Awrite(attr.id, H5T_NATIVE_DOUBLE, &val) >= 0;
}

std::optional<std::string> get_attr_str(hid_t obj, const char* name) {
  if (H5Aexists(obj, name) <= 0) return std::nullopt;
  ScopedAttr attr{H5Aopen(obj, name, H5P_DEFAULT)};
  if (attr.id < 0) return std::nullopt;
  ScopedSpace sp{H5Aget_space(attr.id)};
  if (sp.id < 0 || H5Sget_simple_extent_npoints(sp.id) != 1) return std::nullopt;
  ScopedType atype{H5Aget_type(attr.id)};
  if (atype.id < 0 || H5Tget_class(atype.id) != H5T_STRING) return std::nullopt;

  if (H5Tis_variable_str(atype.id) > 0) {
    char* rdata = nullptr;
    ScopedType mem{H5Tcopy(H5T_C_S1)};
    if (mem.id < 0) return std::nullopt;
    H5Tset_size(mem.id, H5T_VARIABLE);
    H5Tset_cset(mem.id, H5T_CSET_UTF8);
    if (H5Aread(attr.id, mem.id, &rdata) < 0) return std::nullopt;
    ScopedH5Mem mem_guard{rdata};
    return rdata ? std::string(rdata) : std::string();
  } else {
    const size_t sz = H5Tget_size(atype.id);
    if (sz > 64u * 1024u * 1024u) return std::nullopt;
    std::string buf(sz, '\0');
    ScopedType mem{H5Tcopy(H5T_C_S1)};
    if (mem.id < 0) return std::nullopt;
    H5Tset_size(mem.id, sz);
    H5Tset_strpad(mem.id, H5T_STR_NULLPAD);
    if (sz > 0 && H5Aread(attr.id, mem.id, buf.data()) < 0) return std::nullopt;
    const size_t nul = buf.find('\0');
    if (nul != std::string::npos) buf.resize(nul);
    return buf;
  }
}

std::optional<int64_t> get_attr_i64(hid_t obj, const char* name) {
  if (H5Aexists(obj, name) <= 0) return std::nullopt;
  ScopedAttr attr{H5Aopen(obj, name, H5P_DEFAULT)};
  if (attr.id < 0) return std::nullopt;
  ScopedSpace sp{H5Aget_space(attr.id)};
  if (sp.id < 0 || H5Sget_simple_extent_npoints(sp.id) != 1) return std::nullopt;
  ScopedType atype{H5Aget_type(attr.id)};
  if (atype.id < 0) return std::nullopt;
  if (H5Tget_class(atype.id) == H5T_STRING) {
    auto s = get_attr_str(obj, name);
    if (!s) return std::nullopt;
    try { return std::stoll(*s); } catch (...) { return std::nullopt; }
  }
  int64_t v = 0;
  if (H5Aread(attr.id, H5T_NATIVE_INT64, &v) < 0) return std::nullopt;
  return v;
}

std::optional<double> get_attr_f64(hid_t obj, const char* name) {
  if (H5Aexists(obj, name) <= 0) return std::nullopt;
  ScopedAttr attr{H5Aopen(obj, name, H5P_DEFAULT)};
  if (attr.id < 0) return std::nullopt;
  ScopedSpace sp{H5Aget_space(attr.id)};
  if (sp.id < 0 || H5Sget_simple_extent_npoints(sp.id) != 1) return std::nullopt;
  ScopedType atype{H5Aget_type(attr.id)};
  if (atype.id < 0) return std::nullopt;
  if (H5Tget_class(atype.id) == H5T_STRING) {
    auto s = get_attr_str(obj, name);
    if (!s) return std::nullopt;
    try { return std::stod(*s); } catch (...) { return std::nullopt; }
  }
  double v = 0.0;
  if (H5Aread(attr.id, H5T_NATIVE_DOUBLE, &v) < 0) return std::nullopt;
  return v;
}

bool get_attr_bool_tvb(hid_t obj, const char* name, bool fallback = false) {
  auto s = get_attr_str(obj, name);
  if (s) {
    return *s == "bool:True" || *s == "True" || *s == "true" || *s == "1";
  }
  auto iv = get_attr_i64(obj, name);
  if (iv) return *iv != 0;
  return fallback;
}

bool write_root_metadata(hid_t root, const HasTraits& dt) {
  bool ok = true;
  ok = ok && set_attr_i64(root, "TVB_Data_version", 5);
  ok = ok && set_attr_str(root, "TVB_gid", dt.gid.to_urn());
  ok = ok && set_attr_str(root, "TVB_written_by", dt.h5_written_by());
  ok = ok && set_attr_str(root, "TVB_type", dt.type_name());
  ok = ok && set_attr_str(root, "TVB_create_date",
                          "datetime:" + (dt.create_date.empty() ? now_tvb_datetime() : dt.create_date));
  ok = ok && set_attr_str(root, "TVB_title", dt.title);
  ok = ok && set_attr_str(root, "TVB_subject", dt.subject);
  ok = ok && set_attr_str(root, "TVB_state", dt.state);
  for (int i = 0; i < 5; ++i) {
    const std::string aname = "TVB_user_tag_" + std::to_string(i + 1);
    ok = ok && set_attr_str(root, aname.c_str(), dt.user_tags[static_cast<size_t>(i)]);
  }
  ok = ok && set_attr_str(root, "TVB_parent_burst", dt.parent_burst_gid);
  ok = ok && set_attr_bool_tvb(root, "TVB_visible", dt.visible);
  ok = ok && set_attr_bool_tvb(root, "TVB_invalid", dt.invalid);
  ok = ok && set_attr_bool_tvb(root, "TVB_is_nan", dt.is_nan);
  return ok;
}

void read_root_metadata(hid_t root, HasTraits& dt) {
  if (auto s = get_attr_str(root, "TVB_gid")) {
    dt.gid = Uuid::from_string(*s);
  }
  if (dt.gid.is_null()) dt.gid = Uuid::generate();
  if (auto s = get_attr_str(root, "TVB_create_date")) {
    if (s->rfind("datetime:", 0) == 0) s->erase(0, 9);
    dt.create_date = *s;
  }
  if (auto s = get_attr_str(root, "TVB_title")) dt.title = *s;
  if (auto s = get_attr_str(root, "TVB_subject")) dt.subject = *s;
  if (auto s = get_attr_str(root, "TVB_state")) dt.state = *s;
  for (int i = 0; i < 5; ++i) {
    const std::string aname = "TVB_user_tag_" + std::to_string(i + 1);
    if (auto s = get_attr_str(root, aname.c_str())) {
      dt.user_tags[static_cast<size_t>(i)] = *s;
    }
  }
  if (auto s = get_attr_str(root, "TVB_parent_burst")) dt.parent_burst_gid = *s;
  dt.visible = get_attr_bool_tvb(root, "TVB_visible", true);
  dt.invalid = get_attr_bool_tvb(root, "TVB_invalid", false);
  dt.is_nan = get_attr_bool_tvb(root, "TVB_is_nan", false);
}

template <typename T>
void compute_array_stats(const std::vector<T>& data,
                         double& out_min, double& out_max, double& out_mean,
                         bool& out_finite) {
  if (data.empty()) {
    out_min = 0.0;
    out_max = 0.0;
    out_mean = 0.0;
    out_finite = true;
    return;
  }
  double mn = 1e300, mx = -1e300, sum = 0.0;
  size_t n_fin = 0;
  out_finite = true;
  for (const T& v : data) {
    const double d = static_cast<double>(v);
    if (!std::isfinite(d)) {
      out_finite = false;
      continue;
    }
    mn = std::min(mn, d);
    mx = std::max(mx, d);
    sum += d;
    ++n_fin;
  }
  if (n_fin == 0) {
    out_min = 0.0;
    out_max = 0.0;
    out_mean = 0.0;
  } else {
    out_min = mn;
    out_max = mx;
    out_mean = sum / static_cast<double>(n_fin);
  }
}

template <typename T>
bool write_numeric_dataset(hid_t loc, const char* name,
                           hid_t h5_type, const std::vector<hsize_t>& dims,
                           const std::vector<T>& data, bool write_stats = true) {
  if (dims.empty()) return false;
  size_t total = 0;
  if (!checked_dims_product(dims, sizeof(T), total)) return false;
  if (data.size() != total) return false;

  const int rank = static_cast<int>(dims.size());
  ScopedSpace space{H5Screate_simple(rank, dims.data(), nullptr)};
  if (space.id < 0) return false;

  ScopedPlist dcpl{H5Pcreate(H5P_DATASET_CREATE)};
  if (dcpl.id < 0) return false;
  size_t total_bytes = 0;
  if (checked_mul_size(total, sizeof(T), total_bytes) && total_bytes >= 4096u && rank > 0 && total > 0) {
    std::vector<hsize_t> chunk = dims;
    if (rank == 4 && dims[0] > 64) chunk[0] = 64;
    if (rank == 1 && dims[0] > 4096) chunk[0] = 4096;
    if (H5Pset_chunk(dcpl.id, rank, chunk.data()) >= 0 &&
        H5Zfilter_avail(H5Z_FILTER_DEFLATE) > 0) {
      H5Pset_deflate(dcpl.id, 4);
    }
  }

  ScopedDset dset{H5Dcreate2(loc, name, h5_type, space.id,
                             H5P_DEFAULT, dcpl.id, H5P_DEFAULT)};
  if (dset.id < 0) return false;
  if (total > 0) {
    if (H5Dwrite(dset.id, h5_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data()) < 0) {
      return false;
    }
  }
  if (write_stats) {
    double mn = 0.0, mx = 0.0, mean = 0.0;
    bool fin = true;
    compute_array_stats(data, mn, mx, mean, fin);
    if (!set_attr_f64(dset.id, "TVB_Minimum", mn) ||
        !set_attr_f64(dset.id, "TVB_Maximum", mx) ||
        !set_attr_f64(dset.id, "TVB_Mean", mean) ||
        !set_attr_bool_tvb(dset.id, "TVB_IsFinite", fin) ||
        !set_attr_bool_tvb(dset.id, "TVB_HasComplex", false)) {
      return false;
    }
  }
  return true;
}

bool write_bool_dataset(hid_t loc, const char* name,
                        const std::vector<hsize_t>& dims,
                        const std::vector<uint8_t>& data) {
  if (dims.empty()) return false;
  size_t total = 0;
  if (!checked_dims_product(dims, sizeof(int8_t), total)) return false;
  if (data.size() != total) return false;

  const int rank = static_cast<int>(dims.size());
  ScopedSpace space{H5Screate_simple(rank, dims.data(), nullptr)};
  if (space.id < 0) return false;
  ScopedType tid{H5Tenum_create(H5T_NATIVE_INT8)};
  if (tid.id < 0) return false;
  const int8_t fval = 0;
  const int8_t tval = 1;
  if (H5Tenum_insert(tid.id, "FALSE", &fval) < 0 ||
      H5Tenum_insert(tid.id, "TRUE", &tval) < 0) {
    return false;
  }

  ScopedDset dset{H5Dcreate2(loc, name, tid.id, space.id,
                             H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)};
  if (dset.id < 0) return false;
  if (total > 0) {
    std::vector<int8_t> raw(total);
    for (size_t i = 0; i < total; ++i) raw[i] = data[i] ? 1 : 0;
    if (H5Dwrite(dset.id, tid.id, H5S_ALL, H5S_ALL, H5P_DEFAULT, raw.data()) < 0) {
      return false;
    }
  }
  return true;
}

template <typename T>
bool read_numeric_dataset(hid_t loc, const char* name,
                          hid_t mem_type,
                          std::vector<T>& out_data,
                          std::vector<hsize_t>* out_dims = nullptr) {
  out_data.clear();
  if (out_dims) out_dims->clear();
  if (H5Lexists(loc, name, H5P_DEFAULT) <= 0) return false;
  ScopedDset dset{H5Dopen2(loc, name, H5P_DEFAULT)};
  if (dset.id < 0) return false;
  ScopedSpace space{H5Dget_space(dset.id)};
  if (space.id < 0) return false;
  if (H5Sget_simple_extent_type(space.id) != H5S_SIMPLE) return false;
  const int rank = H5Sget_simple_extent_ndims(space.id);
  if (rank < 0) return false;
  std::vector<hsize_t> dims(static_cast<size_t>(rank), 0);
  if (rank > 0 && H5Sget_simple_extent_dims(space.id, dims.data(), nullptr) < 0) {
    return false;
  }
  size_t total = 0;
  if (!checked_dims_product(dims, sizeof(T), total)) return false;
  out_data.resize(total);
  if (out_dims) *out_dims = dims;
  if (total == 0) return true;

  ScopedType dt{H5Dget_type(dset.id)};
  if (dt.id < 0) return false;
  if (H5Tget_class(dt.id) == H5T_ENUM && std::is_same<T, uint8_t>::value) {
    // Handle h5py boolean H5T_ENUM cleanly (INT8 underlying type).
    ScopedType nat{H5Tget_native_type(dt.id, H5T_DIR_ASCEND)};
    if (nat.id < 0 || H5Tget_size(nat.id) != 1) return false;
    std::vector<int8_t> raw(total);
    if (H5Dread(dset.id, nat.id, H5S_ALL, H5S_ALL, H5P_DEFAULT, raw.data()) < 0) {
      return false;
    }
    for (size_t i = 0; i < total; ++i) {
      out_data[i] = raw[i] ? 1u : 0u;
    }
    return true;
  }

  return H5Dread(dset.id, mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, out_data.data()) >= 0;
}

bool write_string_array_dataset(hid_t loc, const char* name,
                                const std::vector<std::string>& strs) {
  const hsize_t dim = static_cast<hsize_t>(strs.size());
  ScopedSpace space{H5Screate_simple(1, &dim, nullptr)};
  ScopedType tid{H5Tcopy(H5T_C_S1)};
  if (space.id < 0 || tid.id < 0) return false;
  H5Tset_size(tid.id, H5T_VARIABLE);
  H5Tset_cset(tid.id, H5T_CSET_UTF8);
  H5Tset_strpad(tid.id, H5T_STR_NULLTERM);
  ScopedDset dset{H5Dcreate2(loc, name, tid.id, space.id,
                             H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)};
  if (dset.id < 0) return false;
  if (strs.empty()) return true;
  std::vector<const char*> ptrs(strs.size());
  for (size_t i = 0; i < strs.size(); ++i) ptrs[i] = strs[i].c_str();
  return H5Dwrite(dset.id, tid.id, H5S_ALL, H5S_ALL, H5P_DEFAULT, ptrs.data()) >= 0;
}

bool read_string_array_dataset(hid_t loc, const char* name,
                               std::vector<std::string>& out) {
  out.clear();
  if (H5Lexists(loc, name, H5P_DEFAULT) <= 0) return false;
  ScopedDset dset{H5Dopen2(loc, name, H5P_DEFAULT)};
  if (dset.id < 0) return false;
  ScopedSpace space{H5Dget_space(dset.id)};
  if (space.id < 0) return false;
  if (H5Sget_simple_extent_type(space.id) != H5S_SIMPLE) return false;
  const int rank = H5Sget_simple_extent_ndims(space.id);
  if (rank < 0) return false;
  std::vector<hsize_t> dims(static_cast<size_t>(rank), 0);
  if (rank > 0 && H5Sget_simple_extent_dims(space.id, dims.data(), nullptr) < 0) {
    return false;
  }
  size_t count = 0;
  if (!checked_dims_product(dims, sizeof(char*), count)) return false;
  if (count == 0) return true;

  ScopedType dt{H5Dget_type(dset.id)};
  if (dt.id < 0 || H5Tget_class(dt.id) != H5T_STRING) return false;

  if (H5Tis_variable_str(dt.id) > 0) {
    std::vector<char*> ptrs(count, nullptr);
    ScopedType mem{H5Tcopy(H5T_C_S1)};
    if (mem.id < 0) return false;
    H5Tset_size(mem.id, H5T_VARIABLE);
    H5Tset_cset(mem.id, H5T_CSET_UTF8);
    if (H5Dread(dset.id, mem.id, H5S_ALL, H5S_ALL, H5P_DEFAULT, ptrs.data()) < 0) {
      return false;
    }
    ScopedVlenReclaim reclaim{mem.id, space.id, ptrs.data(), true};
    out.resize(count);
    for (size_t i = 0; i < count; ++i) {
      out[i] = ptrs[i] ? std::string(ptrs[i]) : std::string();
    }
    return true;
  } else {
    const size_t stride = H5Tget_size(dt.id);
    size_t raw_bytes = 0;
    if (!checked_mul_size(count, stride, raw_bytes) || raw_bytes > kMaxH5AllocBytes) {
      return false;
    }
    std::vector<char> raw(raw_bytes, '\0');
    ScopedType mem{H5Tcopy(H5T_C_S1)};
    if (mem.id < 0) return false;
    H5Tset_size(mem.id, stride);
    H5Tset_strpad(mem.id, H5T_STR_NULLPAD);
    if (raw_bytes > 0 && H5Dread(dset.id, mem.id, H5S_ALL, H5S_ALL, H5P_DEFAULT, raw.data()) < 0) {
      return false;
    }
    out.resize(count);
    for (size_t i = 0; i < count; ++i) {
      const char* p = raw.data() + i * stride;
      size_t len = 0;
      while (len < stride && p[len] != '\0') ++len;
      out[i].assign(p, len);
    }
    return true;
  }
}

bool store_overflow_safe_json(hid_t root, const std::string& field_name,
                              const std::string& json_utf8) {
  const std::string dset_name = "_attr_json_" + field_name;
  const std::string attr_name = "TVB_" + field_name;
  if (H5Lexists(root, dset_name.c_str(), H5P_DEFAULT) > 0) {
    H5Ldelete(root, dset_name.c_str(), H5P_DEFAULT);
  }
  if (json_utf8.size() <= kH5AttrMaxBytes) {
    return set_attr_str(root, attr_name.c_str(), json_utf8);
  } else {
    if (H5Aexists(root, attr_name.c_str()) > 0) {
      H5Adelete(root, attr_name.c_str());
    }
    std::vector<uint8_t> bytes(json_utf8.begin(), json_utf8.end());
    return write_numeric_dataset(root, dset_name.c_str(), H5T_NATIVE_UINT8,
                                 {static_cast<hsize_t>(bytes.size())}, bytes, false);
  }
}

std::optional<std::string> load_overflow_safe_json(hid_t root,
                                                   const std::string& field_name) {
  const std::string dset_name = "_attr_json_" + field_name;
  if (H5Lexists(root, dset_name.c_str(), H5P_DEFAULT) > 0) {
    std::vector<uint8_t> bytes;
    if (read_numeric_dataset(root, dset_name.c_str(), H5T_NATIVE_UINT8, bytes)) {
      return std::string(bytes.begin(), bytes.end());
    }
  }
  const std::string attr_name = "TVB_" + field_name;
  return get_attr_str(root, attr_name.c_str());
}

void try_json_get_string_vec(const json& j, std::vector<std::string>& out) {
  if (!j.is_array()) return;
  try {
    out = j.get<std::vector<std::string>>();
  } catch (const json::exception&) {
  }
}

std::pair<std::string, std::string> python_model_module_class(const std::string& name) {
  if (name == "Generic2dOscillator") return {"tvb.simulator.models.oscillator", name};
  if (name == "Kuramoto") return {"tvb.simulator.models.oscillator", name};
  if (name == "SupHopf") return {"tvb.simulator.models.oscillator", name};
  if (name == "JansenRit") return {"tvb.simulator.models.jansen_rit", name};
  if (name == "ZetterbergJansen") return {"tvb.simulator.models.jansen_rit", name};
  if (name == "ReducedWongWang") return {"tvb.simulator.models.wong_wang", name};
  if (name == "ReducedWongWangExcInh") return {"tvb.simulator.models.wong_wang_exc_inh", name};
  if (name == "MontbrioPazoRoxin") return {"tvb.simulator.models.montbrio", name};
  if (name == "CoombesByrne" || name == "CoombesByrne2D") return {"tvb.simulator.models.coombes_byrne", name};
  if (name == "GastSchmidtKnosche_SD" || name == "GastSchmidtKnosche_SF")
    return {"tvb.simulator.models.gast_schmidt_knosche", name};
  if (name == "Epileptor" || name == "Epileptor2D") return {"tvb.simulator.models.epileptor", name};
  if (name == "EpileptorCodim3" || name == "EpileptorCodim3SlowMod")
    return {"tvb.simulator.models.epileptor_codim3", name};
  if (name == "WilsonCowan") return {"tvb.simulator.models.wilson_cowan", name};
  if (name == "Hopfield") return {"tvb.simulator.models.hopfield", name};
  if (name == "Linear") return {"tvb.simulator.models.linear", name};
  if (name == "LarterBreakspear") return {"tvb.simulator.models.larter_breakspear", name};
  if (name == "ReducedSetFitzHughNagumo" || name == "ReducedSetHindmarshRose")
    return {"tvb.simulator.models.stefanescu_jirsa", name};
  if (name == "HindmarshRose") return {"tvb.simulator.models.hindmarsh_rose", name};
  if (name == "ZerlautAdaptationFirstOrder" || name == "ZerlautAdaptationSecondOrder")
    return {"tvb.simulator.models.zerlaut", name};
  if (name == "CerebellarMF") return {"tvb.simulator.models.cerebellar_mf", name};
  if (name == "DumontGutkin") return {"tvb.simulator.models.dumont_gutkin", name};
  return {"tvb.simulator.models.infinite_theta", name};
}

std::string python_coupling_class(tvb::ir::CouplingKind k) {
  using CK = tvb::ir::CouplingKind;
  switch (k) {
    case CK::Scaling: return "Scaling";
    case CK::Sigmoidal: return "Sigmoidal";
    case CK::Difference: return "Difference";
    case CK::Kuramoto: return "Kuramoto";
    case CK::HyperbolicTangent: return "HyperbolicTangent";
    case CK::SigmoidalJansenRit:
    case CK::SigmoidalJansenRitLegacy: return "SigmoidalJansenRit";
    case CK::PreSigmoidal:
    case CK::PreSigmoidalMosaicDynamic:
    case CK::PreSigmoidalClassicDynamic: return "PreSigmoidal";
    default: return "Linear";
  }
}

std::string python_integrator_class(tvb::ir::IntegratorKind k, bool stochastic) {
  using IK = tvb::ir::IntegratorKind;
  switch (k) {
    case IK::Euler:
      return stochastic ? "EulerStochastic" : "EulerDeterministic";
    case IK::EulerStochastic:
      return "EulerStochastic";
    case IK::RK4:
      return "RungeKutta4thOrderDeterministic";
    case IK::Identity:
      return stochastic ? "IdentityStochastic" : "Identity";
    case IK::IdentityStochastic:
      return "IdentityStochastic";
    case IK::HeunStochastic:
      return "HeunStochastic";
    default:
      return stochastic ? "HeunStochastic" : "HeunDeterministic";
  }
}

bool write_csr_group(hid_t parent, const std::string& grp_name,
                     const std::vector<double>& data,
                     const std::vector<int32_t>& indices,
                     const std::vector<int32_t>& indptr,
                     int64_t rows, int64_t cols) {
  ScopedGroup grp{ensure_group_path(parent, grp_name)};
  if (grp.id < 0) return false;
  std::vector<int64_t> shape = {rows, cols};
  return write_numeric_dataset(grp.id, "data", H5T_NATIVE_DOUBLE,
                               {static_cast<hsize_t>(data.size())}, data, false) &&
         write_numeric_dataset(grp.id, "indices", H5T_NATIVE_INT32,
                               {static_cast<hsize_t>(indices.size())}, indices, false) &&
         write_numeric_dataset(grp.id, "indptr", H5T_NATIVE_INT32,
                               {static_cast<hsize_t>(indptr.size())}, indptr, false) &&
         write_numeric_dataset(grp.id, "shape", H5T_NATIVE_INT64, {2}, shape, false);
}

std::string shape_summary_for_dset(hid_t root, const char* name) {
  if (H5Lexists(root, name, H5P_DEFAULT) <= 0) return "";
  ScopedDset dset{H5Dopen2(root, name, H5P_DEFAULT)};
  if (dset.id < 0) return "";
  ScopedSpace sp{H5Dget_space(dset.id)};
  if (sp.id < 0 || H5Sget_simple_extent_type(sp.id) != H5S_SIMPLE) return "";
  const int nd = H5Sget_simple_extent_ndims(sp.id);
  if (nd <= 0) return "";
  std::vector<hsize_t> dims(static_cast<size_t>(nd));
  if (H5Sget_simple_extent_dims(sp.id, dims.data(), nullptr) < 0) return "";
  std::ostringstream oss;
  oss << "[";
  for (int i = 0; i < nd; ++i) {
    if (i > 0) oss << "x";
    oss << dims[static_cast<size_t>(i)];
  }
  oss << "]";
  return oss.str();
}

}  // namespace

H5HeaderInfo inspect_h5_header(const std::string& path, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  H5HeaderInfo info;

  ScopedFile file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Failed to open HDF5 file: " + path;
    return info;
  }

  info.valid = true;
  if (auto dv = get_attr_i64(file.id, "TVB_Data_version")) info.data_version = static_cast<int>(*dv);
  if (auto s = get_attr_str(file.id, "TVB_gid")) info.gid = Uuid::from_string(*s);
  if (auto s = get_attr_str(file.id, "TVB_type")) info.type_name = *s;
  if (auto s = get_attr_str(file.id, "TVB_written_by")) info.written_by = *s;
  if (auto s = get_attr_str(file.id, "TVB_title")) info.title = *s;
  if (auto s = get_attr_str(file.id, "TVB_subject")) info.subject = *s;
  if (auto s = get_attr_str(file.id, "TVB_state")) info.state = *s;
  if (auto s = get_attr_str(file.id, "TVB_create_date")) info.create_date = *s;
  if (auto s = get_attr_str(file.id, "TVB_parent_burst")) info.parent_burst = *s;
  info.visible = get_attr_bool_tvb(file.id, "TVB_visible", true);
  info.invalid = get_attr_bool_tvb(file.id, "TVB_invalid", false);
  info.is_nan = get_attr_bool_tvb(file.id, "TVB_is_nan", false);

  if (info.type_name.empty() && !info.written_by.empty()) {
    if (info.written_by.find("ConnectivityH5") != std::string::npos) info.type_name = "Connectivity";
    else if (info.written_by.find("SurfaceH5") != std::string::npos) info.type_name = "Surface";
    else if (info.written_by.find("TimeSeriesRegionH5") != std::string::npos) info.type_name = "TimeSeriesRegion";
    else if (info.written_by.find("TimeSeriesEEGH5") != std::string::npos) info.type_name = "TimeSeriesEEG";
    else if (info.written_by.find("MosaicNetworkH5") != std::string::npos) info.type_name = "MosaicNetwork";
    else if (info.written_by.find("AmortizedPosteriorH5") != std::string::npos) info.type_name = "AmortizedPosterior";
  }

  for (const char* cand : {"weights", "vertices", "data", "theta", "tvbn_blob",
                           "sbc_ranks", "samples", "array_data", "projection_data", "locations"}) {
    std::string ss = shape_summary_for_dset(file.id, cand);
    if (!ss.empty()) {
      info.shape_summary = ss;
      break;
    }
  }
  if (info.shape_summary.empty() && info.type_name == "MosaicNetwork") {
    if (auto ns = get_attr_i64(file.id, "TVB_number_of_subnets")) {
      info.shape_summary = "[" + std::to_string(*ns) + " subnets]";
    }
  }
  return info;
}

// ---------------------------------------------------------------------------
// ConnectivityH5
// ---------------------------------------------------------------------------

bool write_connectivity_h5(const std::string& path, const ConnectivityData& dt, std::string* err) {
  if (dt.number_of_regions < 0) {
    if (err) *err = "Invalid negative number_of_regions in Connectivity.";
    return false;
  }
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  PartialFileGuard guard{path};
  ScopedFile file{H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot create Connectivity H5: " + path;
    return false;
  }

  const hsize_t n = static_cast<hsize_t>(dt.number_of_regions);
  const std::string saved_sel =
      (dt.saved_selection_json.empty() || dt.saved_selection_json == "{}")
          ? std::string("[]")
          : dt.saved_selection_json;

  bool ok = write_root_metadata(file.id, dt) &&
            set_attr_i64(file.id, "TVB_number_of_regions", dt.number_of_regions) &&
            set_attr_i64(file.id, "TVB_number_of_connections", dt.number_of_connections) &&
            set_attr_bool_tvb(file.id, "TVB_undirected", dt.undirected) &&
            set_attr_f64(file.id, "TVB_speed", dt.speed) &&
            set_attr_str(file.id, "TVB_parent_connectivity", dt.parent_connectivity) &&
            store_overflow_safe_json(file.id, "saved_selection", saved_sel) &&
            write_numeric_dataset(file.id, "weights", H5T_NATIVE_DOUBLE, {n, n}, dt.weights) &&
            write_numeric_dataset(file.id, "tract_lengths", H5T_NATIVE_DOUBLE, {n, n}, dt.tract_lengths) &&
            write_numeric_dataset(file.id, "centres", H5T_NATIVE_DOUBLE, {n, 3}, dt.centres) &&
            write_numeric_dataset(file.id, "orientations", H5T_NATIVE_DOUBLE, {n, 3}, dt.orientations) &&
            write_numeric_dataset(file.id, "areas", H5T_NATIVE_DOUBLE, {n}, dt.areas) &&
            write_bool_dataset(file.id, "cortical", {n}, dt.cortical) &&
            write_bool_dataset(file.id, "hemispheres", {n}, dt.hemispheres) &&
            write_string_array_dataset(file.id, "region_labels", dt.region_labels);
  if (!ok) {
    if (err) *err = "Failed writing Connectivity H5 datasets: " + path;
    return false;
  }
  guard.committed = true;
  return true;
}

std::optional<ConnectivityData> read_connectivity_h5(const std::string& path, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  ScopedFile file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot open Connectivity H5: " + path;
    return std::nullopt;
  }

  ConnectivityData dt;
  read_root_metadata(file.id, dt);
  if (auto s = get_attr_f64(file.id, "TVB_speed")) dt.speed = *s;
  if (auto u = get_attr_str(file.id, "TVB_undirected")) dt.undirected = (*u == "bool:True" || *u == "True");
  if (auto p = get_attr_str(file.id, "TVB_parent_connectivity")) dt.parent_connectivity = *p;
  if (auto j = load_overflow_safe_json(file.id, "saved_selection")) {
    dt.saved_selection_json = (*j == "{}" || j->empty()) ? "[]" : *j;
  } else if (auto j2 = load_overflow_safe_json(file.id, "saved_selection_labels")) {
    dt.saved_selection_json = (*j2 == "{}" || j2->empty()) ? "[]" : *j2;
  }

  std::vector<hsize_t> wdims;
  if (!read_numeric_dataset(file.id, "weights", H5T_NATIVE_DOUBLE, dt.weights, &wdims) ||
      wdims.size() != 2 || wdims[0] != wdims[1]) {
    if (err) *err = "Missing or non-square weights dataset in Connectivity H5.";
    return std::nullopt;
  }
  dt.number_of_regions = static_cast<int64_t>(wdims[0]);
  read_numeric_dataset(file.id, "tract_lengths", H5T_NATIVE_DOUBLE, dt.tract_lengths);
  read_numeric_dataset(file.id, "centres", H5T_NATIVE_DOUBLE, dt.centres);
  read_numeric_dataset(file.id, "orientations", H5T_NATIVE_DOUBLE, dt.orientations);
  read_numeric_dataset(file.id, "areas", H5T_NATIVE_DOUBLE, dt.areas);
  read_numeric_dataset(file.id, "cortical", H5T_NATIVE_UINT8, dt.cortical);
  read_numeric_dataset(file.id, "hemispheres", H5T_NATIVE_UINT8, dt.hemispheres);
  read_string_array_dataset(file.id, "region_labels", dt.region_labels);
  dt.configure();
  return dt;
}

// ---------------------------------------------------------------------------
// SurfaceH5
// ---------------------------------------------------------------------------

bool write_surface_h5(const std::string& path, const SurfaceData& dt, std::string* err) {
  if (dt.number_of_vertices < 0 || dt.number_of_triangles < 0) {
    if (err) *err = "Invalid negative vertex/triangle count in Surface.";
    return false;
  }
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  PartialFileGuard guard{path};
  ScopedFile file{H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot create Surface H5: " + path;
    return false;
  }
  json split_slices;
  split_slices["0"] = {
      {"vertices", {{"start_idx", 0}, {"end_idx", dt.number_of_vertices}}},
      {"triangles", {{"start_idx", 0}, {"end_idx", dt.number_of_triangles}}},
      {"hemisphere", "LEFT"}};

  const hsize_t nv = static_cast<hsize_t>(dt.number_of_vertices);
  const hsize_t nt = static_cast<hsize_t>(dt.number_of_triangles);
  std::vector<int64_t> split_tris;
  bool ok = write_root_metadata(file.id, dt) &&
            set_attr_str(file.id, "TVB_surface_type", dt.surface_type) &&
            set_attr_bool_tvb(file.id, "TVB_zero_based_triangles", dt.zero_based_triangles) &&
            set_attr_bool_tvb(file.id, "TVB_bi_hemispheric", dt.bi_hemispheric) &&
            set_attr_bool_tvb(file.id, "TVB_valid_for_simulations", dt.valid_for_simulations) &&
            set_attr_f64(file.id, "TVB_edge_min_length", dt.edge_min_length) &&
            set_attr_f64(file.id, "TVB_edge_mean_length", dt.edge_mean_length) &&
            set_attr_f64(file.id, "TVB_edge_max_length", dt.edge_max_length) &&
            set_attr_i64(file.id, "TVB_number_of_vertices", dt.number_of_vertices) &&
            set_attr_i64(file.id, "TVB_number_of_triangles", dt.number_of_triangles) &&
            set_attr_i64(file.id, "TVB_number_of_edges", dt.number_of_edges) &&
            set_attr_i64(file.id, "TVB_number_of_split_slices", 1) &&
            set_attr_str(file.id, "TVB_split_slices", split_slices.dump()) &&
            write_numeric_dataset(file.id, "vertices", H5T_NATIVE_DOUBLE, {nv, 3}, dt.vertices) &&
            write_numeric_dataset(file.id, "triangles", H5T_NATIVE_INT64, {nt, 3}, dt.triangles) &&
            write_numeric_dataset(file.id, "vertex_normals", H5T_NATIVE_DOUBLE, {nv, 3}, dt.vertex_normals) &&
            write_numeric_dataset(file.id, "triangle_normals", H5T_NATIVE_DOUBLE, {nt, 3}, dt.triangle_normals) &&
            write_bool_dataset(file.id, "hemisphere_mask", {nv}, dt.hemisphere_mask) &&
            write_numeric_dataset(file.id, "split_triangles", H5T_NATIVE_INT64, {0, 3}, split_tris, false);
  if (!ok) {
    if (err) *err = "Failed writing Surface H5 datasets: " + path;
    return false;
  }
  guard.committed = true;
  return true;
}

std::optional<SurfaceData> read_surface_h5(const std::string& path, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  ScopedFile file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot open Surface H5: " + path;
    return std::nullopt;
  }
  SurfaceData dt;
  read_root_metadata(file.id, dt);
  if (auto s = get_attr_str(file.id, "TVB_surface_type")) dt.surface_type = *s;
  dt.zero_based_triangles = get_attr_bool_tvb(file.id, "TVB_zero_based_triangles", true);
  dt.bi_hemispheric = get_attr_bool_tvb(file.id, "TVB_bi_hemispheric", false);
  dt.valid_for_simulations = get_attr_bool_tvb(file.id, "TVB_valid_for_simulations", true);

  std::vector<hsize_t> vdims, tdims;
  if (!read_numeric_dataset(file.id, "vertices", H5T_NATIVE_DOUBLE, dt.vertices, &vdims) ||
      !read_numeric_dataset(file.id, "triangles", H5T_NATIVE_INT64, dt.triangles, &tdims)) {
    if (err) *err = "Missing vertices/triangles in Surface H5.";
    return std::nullopt;
  }
  read_numeric_dataset(file.id, "vertex_normals", H5T_NATIVE_DOUBLE, dt.vertex_normals);
  read_numeric_dataset(file.id, "triangle_normals", H5T_NATIVE_DOUBLE, dt.triangle_normals);
  read_numeric_dataset(file.id, "hemisphere_mask", H5T_NATIVE_UINT8, dt.hemisphere_mask);
  dt.configure();
  return dt;
}

// ---------------------------------------------------------------------------
// RegionMappingH5, SensorsH5, ProjectionMatrixH5, VolumeMriH5, TractsH5
// ---------------------------------------------------------------------------

bool write_region_mapping_h5(const std::string& path, const RegionMappingData& dt, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  PartialFileGuard guard{path};
  ScopedFile file{H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot create RegionMapping H5.";
    return false;
  }
  bool ok = write_root_metadata(file.id, dt);
  if (ok && !dt.connectivity_gid.is_null())
    ok = set_attr_str(file.id, "TVB_connectivity", dt.connectivity_gid.to_urn());
  if (ok && !dt.surface_gid.is_null())
    ok = set_attr_str(file.id, "TVB_surface", dt.surface_gid.to_urn());
  ok = ok && write_numeric_dataset(file.id, "array_data", H5T_NATIVE_INT64,
                                   {static_cast<hsize_t>(dt.array_data.size())}, dt.array_data);
  if (!ok) {
    if (err) *err = "Failed writing RegionMapping H5 datasets.";
    return false;
  }
  guard.committed = true;
  return true;
}

std::optional<RegionMappingData> read_region_mapping_h5(const std::string& path, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  ScopedFile file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot open RegionMapping H5.";
    return std::nullopt;
  }
  RegionMappingData dt;
  read_root_metadata(file.id, dt);
  if (auto s = get_attr_str(file.id, "TVB_connectivity")) dt.connectivity_gid = Uuid::from_string(*s);
  if (auto s = get_attr_str(file.id, "TVB_surface")) dt.surface_gid = Uuid::from_string(*s);
  if (!read_numeric_dataset(file.id, "array_data", H5T_NATIVE_INT64, dt.array_data)) {
    if (err) *err = "Missing array_data in RegionMapping H5.";
    return std::nullopt;
  }
  return dt;
}

bool write_sensors_h5(const std::string& path, const SensorsData& dt, std::string* err) {
  if (dt.number_of_sensors < 0) {
    if (err) *err = "Invalid negative number_of_sensors in Sensors.";
    return false;
  }
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  PartialFileGuard guard{path};
  ScopedFile file{H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot create Sensors H5.";
    return false;
  }
  const hsize_t ns = static_cast<hsize_t>(dt.number_of_sensors);
  bool ok = write_root_metadata(file.id, dt) &&
            set_attr_str(file.id, "TVB_sensors_type", dt.sensors_type) &&
            set_attr_bool_tvb(file.id, "TVB_has_orientation", dt.has_orientation) &&
            set_attr_i64(file.id, "TVB_number_of_sensors", dt.number_of_sensors) &&
            write_string_array_dataset(file.id, "labels", dt.labels) &&
            write_numeric_dataset(file.id, "locations", H5T_NATIVE_DOUBLE, {ns, 3}, dt.locations);
  if (ok && !dt.orientations.empty()) {
    ok = write_numeric_dataset(file.id, "orientations", H5T_NATIVE_DOUBLE, {ns, 3}, dt.orientations);
  }
  ok = ok && write_bool_dataset(file.id, "usable", {ns}, dt.usable);
  if (!ok) {
    if (err) *err = "Failed writing Sensors H5 datasets.";
    return false;
  }
  guard.committed = true;
  return true;
}

std::optional<SensorsData> read_sensors_h5(const std::string& path, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  ScopedFile file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot open Sensors H5.";
    return std::nullopt;
  }
  SensorsData dt;
  read_root_metadata(file.id, dt);
  if (auto s = get_attr_str(file.id, "TVB_sensors_type")) dt.sensors_type = *s;
  dt.has_orientation = get_attr_bool_tvb(file.id, "TVB_has_orientation", false);
  std::vector<hsize_t> dims;
  if (!read_numeric_dataset(file.id, "locations", H5T_NATIVE_DOUBLE, dt.locations, &dims)) {
    if (err) *err = "Missing locations in Sensors H5.";
    return std::nullopt;
  }
  read_string_array_dataset(file.id, "labels", dt.labels);
  read_numeric_dataset(file.id, "orientations", H5T_NATIVE_DOUBLE, dt.orientations);
  read_numeric_dataset(file.id, "usable", H5T_NATIVE_UINT8, dt.usable);
  dt.configure();
  return dt;
}

bool write_projection_matrix_h5(const std::string& path, const ProjectionMatrixData& dt, std::string* err) {
  if (dt.n_sensors < 0 || dt.n_sources < 0) {
    if (err) *err = "Invalid negative dimensions in ProjectionMatrix.";
    return false;
  }
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  PartialFileGuard guard{path};
  ScopedFile file{H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot create ProjectionMatrix H5.";
    return false;
  }
  bool ok = write_root_metadata(file.id, dt) &&
            set_attr_str(file.id, "TVB_projection_type", dt.projection_type);
  if (ok && !dt.sources_gid.is_null()) ok = set_attr_str(file.id, "TVB_sources", dt.sources_gid.to_urn());
  if (ok && !dt.sensors_gid.is_null()) ok = set_attr_str(file.id, "TVB_sensors", dt.sensors_gid.to_urn());
  ok = ok &&
       set_attr_str(file.id, "TVB_conductances", dt.conductances_json) &&
       write_numeric_dataset(file.id, "projection_data", H5T_NATIVE_DOUBLE,
                             {static_cast<hsize_t>(dt.n_sensors), static_cast<hsize_t>(dt.n_sources)},
                             dt.projection_data);
  if (!ok) {
    if (err) *err = "Failed writing ProjectionMatrix H5 datasets.";
    return false;
  }
  guard.committed = true;
  return true;
}

std::optional<ProjectionMatrixData> read_projection_matrix_h5(const std::string& path, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  ScopedFile file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot open ProjectionMatrix H5.";
    return std::nullopt;
  }
  ProjectionMatrixData dt;
  read_root_metadata(file.id, dt);
  if (auto s = get_attr_str(file.id, "TVB_projection_type")) dt.projection_type = *s;
  if (auto s = get_attr_str(file.id, "TVB_sources")) dt.sources_gid = Uuid::from_string(*s);
  if (auto s = get_attr_str(file.id, "TVB_sensors")) dt.sensors_gid = Uuid::from_string(*s);
  if (auto s = get_attr_str(file.id, "TVB_conductances")) dt.conductances_json = *s;
  std::vector<hsize_t> dims;
  if (!read_numeric_dataset(file.id, "projection_data", H5T_NATIVE_DOUBLE, dt.projection_data, &dims) ||
      dims.size() < 2) {
    if (err) *err = "Missing projection_data in ProjectionMatrix H5.";
    return std::nullopt;
  }
  dt.n_sensors = static_cast<int64_t>(dims[0]);
  dt.n_sources = static_cast<int64_t>(dims[1]);
  return dt;
}

bool write_volume_mri_h5(const std::string& path, const VolumeMriData& dt, std::string* err) {
  if (dt.dim_x < 0 || dt.dim_y < 0 || dt.dim_z < 0 || dt.dim_t < 0) {
    if (err) *err = "Invalid negative dimensions in VolumeMRI.";
    return false;
  }
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  PartialFileGuard guard{path};
  ScopedFile file{H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot create VolumeMRI H5.";
    return false;
  }
  std::vector<hsize_t> dims = {
      static_cast<hsize_t>(dt.dim_x),
      static_cast<hsize_t>(dt.dim_y),
      static_cast<hsize_t>(dt.dim_z),
  };
  if (dt.dim_t > 1) dims.push_back(static_cast<hsize_t>(dt.dim_t));
  bool ok = write_root_metadata(file.id, dt) &&
            set_attr_str(file.id, "TVB_weighting", dt.weighting) &&
            set_attr_str(file.id, "TVB_voxel_unit", dt.voxel_unit) &&
            set_attr_str(file.id, "TVB_origin",
                         json({dt.origin[0], dt.origin[1], dt.origin[2]}).dump()) &&
            set_attr_str(file.id, "TVB_voxel_size",
                         json({dt.voxel_size[0], dt.voxel_size[1], dt.voxel_size[2]}).dump()) &&
            write_numeric_dataset(file.id, "array_data", H5T_NATIVE_FLOAT, dims, dt.voxels);
  if (!ok) {
    if (err) *err = "Failed writing VolumeMRI H5 datasets.";
    return false;
  }
  guard.committed = true;
  return true;
}

std::optional<VolumeMriData> read_volume_mri_h5(const std::string& path, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  ScopedFile file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot open VolumeMRI H5.";
    return std::nullopt;
  }
  VolumeMriData dt;
  read_root_metadata(file.id, dt);
  if (auto s = get_attr_str(file.id, "TVB_weighting")) dt.weighting = *s;
  if (auto s = get_attr_str(file.id, "TVB_voxel_unit")) dt.voxel_unit = *s;
  if (auto s = get_attr_str(file.id, "TVB_origin")) {
    json j = json::parse(*s, nullptr, false);
    if (j.is_array() && j.size() == 3) {
      try {
        dt.origin = {j[0].get<double>(), j[1].get<double>(), j[2].get<double>()};
      } catch (const json::exception&) {
      }
    }
  }
  if (auto s = get_attr_str(file.id, "TVB_voxel_size")) {
    json j = json::parse(*s, nullptr, false);
    if (j.is_array() && j.size() == 3) {
      try {
        dt.voxel_size = {j[0].get<double>(), j[1].get<double>(), j[2].get<double>()};
      } catch (const json::exception&) {
      }
    }
  }
  std::vector<hsize_t> dims;
  if (!read_numeric_dataset(file.id, "array_data", H5T_NATIVE_FLOAT, dt.voxels, &dims) ||
      dims.size() < 3) {
    if (err) *err = "Missing array_data in VolumeMRI H5.";
    return std::nullopt;
  }
  dt.dim_x = static_cast<int64_t>(dims[0]);
  dt.dim_y = static_cast<int64_t>(dims[1]);
  dt.dim_z = static_cast<int64_t>(dims[2]);
  dt.dim_t = dims.size() >= 4 ? static_cast<int64_t>(dims[3]) : 1;
  return dt;
}

bool write_tracts_h5(const std::string& path, const TractsData& dt, std::string* err) {
  if (dt.vertices.size() % 3 != 0) {
    if (err) *err = "Tracts vertices length must be divisible by 3.";
    return false;
  }
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  PartialFileGuard guard{path};
  ScopedFile file{H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot create Tracts H5.";
    return false;
  }
  bool ok = write_root_metadata(file.id, dt) &&
            write_numeric_dataset(file.id, "vertices", H5T_NATIVE_FLOAT,
                                  {static_cast<hsize_t>(dt.vertices.size() / 3), 3}, dt.vertices) &&
            write_numeric_dataset(file.id, "tract_start_idx", H5T_NATIVE_UINT64,
                                  {static_cast<hsize_t>(dt.tract_start_idx.size())}, dt.tract_start_idx, false) &&
            write_numeric_dataset(file.id, "tract_region", H5T_NATIVE_INT16,
                                  {static_cast<hsize_t>(dt.tract_region.size())}, dt.tract_region, false);
  if (!ok) {
    if (err) *err = "Failed writing Tracts H5 datasets.";
    return false;
  }
  guard.committed = true;
  return true;
}

std::optional<TractsData> read_tracts_h5(const std::string& path, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  ScopedFile file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot open Tracts H5.";
    return std::nullopt;
  }
  TractsData dt;
  read_root_metadata(file.id, dt);
  if (!read_numeric_dataset(file.id, "vertices", H5T_NATIVE_FLOAT, dt.vertices)) {
    if (err) *err = "Missing vertices in Tracts H5.";
    return std::nullopt;
  }
  read_numeric_dataset(file.id, "tract_start_idx", H5T_NATIVE_UINT64, dt.tract_start_idx);
  read_numeric_dataset(file.id, "tract_region", H5T_NATIVE_INT16, dt.tract_region);
  return dt;
}

// ---------------------------------------------------------------------------
// TimeSeriesH5
// ---------------------------------------------------------------------------

bool write_time_series_h5(const std::string& path, const TimeSeriesData& dt, std::string* err) {
  if (dt.shape[0] < 0 || dt.shape[1] < 0 || dt.shape[2] < 0 || dt.shape[3] < 0) {
    if (err) *err = "Invalid negative shape dimension in TimeSeries.";
    return false;
  }
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  PartialFileGuard guard{path};
  ScopedFile file{H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot create TimeSeries H5: " + path;
    return false;
  }
  bool ok = write_root_metadata(file.id, dt) &&
            set_attr_f64(file.id, "TVB_start_time", dt.start_time) &&
            set_attr_f64(file.id, "TVB_sample_period", dt.sample_period) &&
            set_attr_str(file.id, "TVB_sample_period_unit", dt.sample_period_unit) &&
            set_attr_i64(file.id, "TVB_nr_dimensions", 4) &&
            set_attr_i64(file.id, "TVB_length_1d", dt.shape[0]) &&
            set_attr_i64(file.id, "TVB_length_2d", dt.shape[1]) &&
            set_attr_i64(file.id, "TVB_length_3d", dt.shape[2]) &&
            set_attr_i64(file.id, "TVB_length_4d", dt.shape[3]) &&
            set_attr_str(file.id, "TVB_labels_ordering", json(dt.labels_ordering).dump()) &&
            set_attr_str(file.id, "TVB_labels_dimensions",
                         dt.labels_dimensions_json.empty() ? "{}" : dt.labels_dimensions_json);

  if (ok && !dt.connectivity_gid.is_null()) ok = set_attr_str(file.id, "TVB_connectivity", dt.connectivity_gid.to_urn());
  if (ok && !dt.region_mapping_gid.is_null()) ok = set_attr_str(file.id, "TVB_region_mapping", dt.region_mapping_gid.to_urn());
  if (ok && !dt.region_mapping_volume_gid.is_null()) ok = set_attr_str(file.id, "TVB_region_mapping_volume", dt.region_mapping_volume_gid.to_urn());
  if (ok && !dt.surface_gid.is_null()) ok = set_attr_str(file.id, "TVB_surface", dt.surface_gid.to_urn());
  if (ok && !dt.sensors_gid.is_null()) ok = set_attr_str(file.id, "TVB_sensors", dt.sensors_gid.to_urn());
  if (ok && !dt.space_labels.empty()) ok = write_string_array_dataset(file.id, "space_labels", dt.space_labels);
  if (ok && !dt.svar_labels.empty()) ok = write_string_array_dataset(file.id, "svar_labels", dt.svar_labels);

  ok = ok &&
       write_numeric_dataset(file.id, "data", H5T_NATIVE_FLOAT,
                             {static_cast<hsize_t>(dt.shape[0]), static_cast<hsize_t>(dt.shape[1]),
                              static_cast<hsize_t>(dt.shape[2]), static_cast<hsize_t>(dt.shape[3])},
                             dt.data) &&
       write_numeric_dataset(file.id, "time", H5T_NATIVE_DOUBLE,
                             {static_cast<hsize_t>(dt.time.size())}, dt.time);
  if (!ok) {
    if (err) *err = "Failed writing TimeSeries H5 datasets: " + path;
    return false;
  }
  guard.committed = true;
  return true;
}

static void read_ts_attrs(hid_t root, TimeSeriesData& dt) {
  read_root_metadata(root, dt);
  if (auto s = get_attr_str(root, "TVB_type")) {
    if (!s->empty()) dt.time_series_type = *s;
  }
  if (auto v = get_attr_f64(root, "TVB_start_time")) dt.start_time = *v;
  if (auto v = get_attr_f64(root, "TVB_sample_period")) dt.sample_period = *v;
  if (auto s = get_attr_str(root, "TVB_sample_period_unit")) dt.sample_period_unit = *s;
  if (auto s = get_attr_str(root, "TVB_labels_ordering")) {
    json j = json::parse(*s, nullptr, false);
    try_json_get_string_vec(j, dt.labels_ordering);
  }
  if (auto s = get_attr_str(root, "TVB_labels_dimensions")) dt.labels_dimensions_json = *s;
  if (auto s = get_attr_str(root, "TVB_connectivity")) dt.connectivity_gid = Uuid::from_string(*s);
  if (auto s = get_attr_str(root, "TVB_region_mapping")) dt.region_mapping_gid = Uuid::from_string(*s);
  if (auto s = get_attr_str(root, "TVB_region_mapping_volume")) dt.region_mapping_volume_gid = Uuid::from_string(*s);
  if (auto s = get_attr_str(root, "TVB_surface")) dt.surface_gid = Uuid::from_string(*s);
  if (auto s = get_attr_str(root, "TVB_sensors")) dt.sensors_gid = Uuid::from_string(*s);
  read_string_array_dataset(root, "space_labels", dt.space_labels);
  read_string_array_dataset(root, "svar_labels", dt.svar_labels);
}

std::optional<TimeSeriesData> read_time_series_h5(const std::string& path, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  ScopedFile file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot open TimeSeries H5: " + path;
    return std::nullopt;
  }
  TimeSeriesData dt;
  read_ts_attrs(file.id, dt);
  std::vector<hsize_t> dims;
  if (!read_numeric_dataset(file.id, "data", H5T_NATIVE_FLOAT, dt.data, &dims)) {
    if (err) *err = "Missing data dataset in TimeSeries H5.";
    return std::nullopt;
  }
  dt.shape = {1, 1, 1, 1};
  for (size_t i = 0; i < std::min<size_t>(4, dims.size()); ++i) {
    dt.shape[i] = static_cast<int64_t>(dims[i]);
  }
  read_numeric_dataset(file.id, "time", H5T_NATIVE_DOUBLE, dt.time);
  dt.configure();
  return dt;
}

std::optional<TimeSeriesData> read_time_series_hyperslab_h5(
    const std::string& path, int64_t t_start, int64_t t_count, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  ScopedFile file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot open TimeSeries H5.";
    return std::nullopt;
  }
  TimeSeriesData dt;
  read_ts_attrs(file.id, dt);
  ScopedDset dset{H5Dopen2(file.id, "data", H5P_DEFAULT)};
  if (dset.id < 0) return std::nullopt;
  ScopedSpace fspace{H5Dget_space(dset.id)};
  if (fspace.id < 0 || H5Sget_simple_extent_type(fspace.id) != H5S_SIMPLE) return std::nullopt;
  const int nd = H5Sget_simple_extent_ndims(fspace.id);
  if (nd < 1 || nd > 4) return std::nullopt;
  std::vector<hsize_t> dims(static_cast<size_t>(nd));
  if (H5Sget_simple_extent_dims(fspace.id, dims.data(), nullptr) < 0) return std::nullopt;
  if (dims[0] > static_cast<hsize_t>(std::numeric_limits<int64_t>::max())) return std::nullopt;

  const int64_t total_t = static_cast<int64_t>(dims[0]);
  const int64_t clamped_start = std::clamp<int64_t>(t_start, 0, total_t);
  const int64_t clamped_count = std::clamp<int64_t>(t_count, 0, total_t - clamped_start);

  std::vector<hsize_t> start(static_cast<size_t>(nd), 0);
  std::vector<hsize_t> count = dims;
  start[0] = static_cast<hsize_t>(clamped_start);
  count[0] = static_cast<hsize_t>(clamped_count);

  size_t elems = 0;
  if (!checked_dims_product(count, sizeof(float), elems)) {
    if (err) *err = "TimeSeries hyperslab exceeds maximum allocation size.";
    return std::nullopt;
  }
  if (H5Sselect_hyperslab(fspace.id, H5S_SELECT_SET, start.data(), nullptr, count.data(), nullptr) < 0) {
    return std::nullopt;
  }
  ScopedSpace mspace{H5Screate_simple(nd, count.data(), nullptr)};
  if (mspace.id < 0) return std::nullopt;

  dt.data.resize(elems);
  if (elems > 0) {
    if (H5Dread(dset.id, H5T_NATIVE_FLOAT, mspace.id, fspace.id, H5P_DEFAULT, dt.data.data()) < 0) {
      return std::nullopt;
    }
  }
  dt.shape = {clamped_count, 1, 1, 1};
  for (size_t i = 1; i < std::min<size_t>(4, count.size()); ++i) {
    dt.shape[i] = static_cast<int64_t>(count[i]);
  }
  dt.start_time += static_cast<double>(clamped_start) * dt.sample_period;
  dt.configure();
  return dt;
}

// ---------------------------------------------------------------------------
// MosaicNetworkH5 (Python tvb.adapters.datatypes.h5.mosaic_network_h5 compat)
// ---------------------------------------------------------------------------

bool write_mosaic_network_h5(const std::string& path, const MosaicConfigData& dt,
                               const ConnectivityData* conn, std::string* err) {
  if (dt.subnets.empty() && !dt.inter_projections.empty()) {
    if (err) *err = "MosaicNetwork has inter_projections but no subnets.";
    return false;
  }
  for (const auto& ip : dt.inter_projections) {
    if (ip.src_subnet < 0 || ip.src_subnet >= static_cast<int>(dt.subnets.size()) ||
        ip.tgt_subnet < 0 || ip.tgt_subnet >= static_cast<int>(dt.subnets.size())) {
      if (err) *err = "MosaicNetwork inter_projection subnet index out of range.";
      return false;
    }
  }
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  PartialFileGuard guard{path};
  ScopedFile file{H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot create MosaicNetwork H5: " + path;
    return false;
  }

  int64_t total_nodes = 0;
  bool stochastic = false;
  std::vector<std::string> subnet_names;
  for (const auto& sn : dt.subnets) {
    total_nodes += static_cast<int64_t>(sn.node_indices.size());
    if (sn.noise_nsig > 0.0 ||
        sn.integrator == tvb::ir::IntegratorKind::EulerStochastic ||
        sn.integrator == tvb::ir::IntegratorKind::HeunStochastic ||
        sn.integrator == tvb::ir::IntegratorKind::IdentityStochastic) {
      stochastic = true;
    }
    subnet_names.push_back(sn.name);
  }

  bool ok = write_root_metadata(file.id, dt) &&
            set_attr_i64(file.id, "TVB_number_of_subnets", static_cast<int64_t>(dt.subnets.size())) &&
            set_attr_i64(file.id, "TVB_number_of_nodes", total_nodes) &&
            set_attr_i64(file.id, "TVB_number_of_inter_projections",
                         static_cast<int64_t>(dt.inter_projections.size())) &&
            set_attr_bool_tvb(file.id, "TVB_has_stochastic", stochastic);
  if (ok && !dt.connectivity_gid.is_null()) {
    ok = set_attr_str(file.id, "TVB_connectivity", dt.connectivity_gid.to_urn());
  }
  ok = ok && store_overflow_safe_json(file.id, "subnet_names", json(subnet_names).dump());
  if (!ok) {
    if (err) *err = "Failed writing MosaicNetwork H5 metadata.";
    return false;
  }

  // Build CSR helper when connectivity is available
  auto extract_submatrix_csr = [&](const std::vector<int32_t>& tgt_nodes,
                                   const std::vector<int32_t>& src_nodes,
                                   double src_dt,
                                   std::vector<double>& out_data,
                                   std::vector<double>& out_len,
                                   std::vector<int32_t>& out_idx,
                                   std::vector<int32_t>& out_ptr,
                                   std::vector<int64_t>& out_idelays) {
    const size_t R = tgt_nodes.size();
    const size_t C = src_nodes.size();
    out_ptr.assign(R + 1, 0);
    if (!conn || conn->weights.empty() || conn->number_of_regions <= 0) return;
    const size_t N = static_cast<size_t>(conn->number_of_regions);
    size_t n2 = 0;
    if (!checked_mul_size(N, N, n2) || conn->weights.size() < n2) return;
    const bool has_tracts = conn->tract_lengths.size() >= n2;
    const double safe_speed =
        (std::isfinite(dt.conduction_speed) && dt.conduction_speed > 0.05) ? dt.conduction_speed : 0.05;
    const double safe_dt = (std::isfinite(src_dt) && src_dt > 1e-4) ? src_dt : 1e-4;
    for (size_t r = 0; r < R; ++r) {
      if (tgt_nodes[r] >= 0) {
        const size_t gr = static_cast<size_t>(tgt_nodes[r]);
        if (gr < N) {
          for (size_t c = 0; c < C; ++c) {
            if (src_nodes[c] < 0) continue;
            const size_t gc = static_cast<size_t>(src_nodes[c]);
            if (gc >= N) continue;
            const double w = conn->weights[gr * N + gc];
            if (!std::isfinite(w) || std::fabs(w) <= 0.0) continue;
            const double raw_len = has_tracts ? conn->tract_lengths[gr * N + gc] : 0.0;
            const double len = (std::isfinite(raw_len) && raw_len >= 0.0) ? raw_len : 0.0;
            const int64_t id = std::max<int64_t>(
                0, static_cast<int64_t>(std::llround((len / safe_speed) / safe_dt)));
            out_data.push_back(w);
            out_len.push_back(len);
            out_idx.push_back(static_cast<int32_t>(c));
            out_idelays.push_back(id);
          }
        }
      }
      out_ptr[r + 1] = static_cast<int32_t>(out_idx.size());
    }
  };

  json subnet_specs = json::array();
  for (size_t s = 0; s < dt.subnets.size(); ++s) {
    const auto& sn = dt.subnets[s];
    const std::string where = "/subnets/s_" + std::to_string(s);
    ScopedGroup sg{ensure_group_path(file.id, where)};
    if (sg.id < 0) {
      if (err) *err = "Failed creating MosaicNetwork subnet group.";
      return false;
    }
    std::vector<int64_t> nidx64(sn.node_indices.begin(), sn.node_indices.end());
    if (!write_numeric_dataset(sg.id, "node_indices", H5T_NATIVE_INT64,
                               {static_cast<hsize_t>(nidx64.size())}, nidx64, false)) {
      if (err) *err = "Failed writing MosaicNetwork subnet node_indices.";
      return false;
    }

    std::vector<double> wdata, ldata;
    std::vector<int32_t> idx, ptr;
    std::vector<int64_t> idelays;
    extract_submatrix_csr(sn.node_indices, sn.node_indices, sn.dt,
                          wdata, ldata, idx, ptr, idelays);
    const int64_t nn = static_cast<int64_t>(sn.node_indices.size());
    if (!write_csr_group(sg.id, "weights", wdata, idx, ptr, nn, nn) ||
        !write_csr_group(sg.id, "lengths", ldata, idx, ptr, nn, nn) ||
        !write_numeric_dataset(sg.id, "idelays", H5T_NATIVE_INT64,
                               {static_cast<hsize_t>(idelays.size())}, idelays, false)) {
      if (err) *err = "Failed writing MosaicNetwork subnet CSR datasets.";
      return false;
    }

    auto [mod_name, cls_name] = python_model_module_class(sn.model_name);
    const bool sn_stoch = (sn.noise_nsig > 0.0 ||
                           sn.integrator == tvb::ir::IntegratorKind::EulerStochastic ||
                           sn.integrator == tvb::ir::IntegratorKind::HeunStochastic ||
                           sn.integrator == tvb::ir::IntegratorKind::IdentityStochastic);
    json scheme_j = {
        {"module", "tvb.simulator.integrators"},
        {"class", python_integrator_class(sn.integrator, sn_stoch)},
        {"dt", sn.dt},
        {"noise", nullptr},
    };
    if (sn_stoch) {
      scheme_j["noise"] = {
          {"module", "tvb.simulator.noise"},
          {"class", "Additive"},
          {"nsig", json::array({sn.noise_nsig})},
          {"ntau", sn.ntau},
          {"init_seed", nullptr},
      };
    }

    const auto* cat = find_model_catalog_entry(sn.model_name);
    json mparams = json::object();
    for (const auto& [k, v] : sn.model_params) {
      const size_t colon = k.find(':');
      if (colon == std::string::npos) mparams[k] = json::array({v});
    }
    int64_t max_del = 2;
    for (int64_t d : idelays) max_del = std::max(max_del, d + 1);
    const int c0 = (cat && !cat->cvar_indices.empty()) ? cat->cvar_indices[0] : 0;

    json intra_j = {
        {"source_cvar", json::array({c0})},
        {"target_cvar", json::array({0})},
        {"scale", sn.intra_scale},
        {"target_scales", nullptr},
        {"cv", dt.conduction_speed},
        {"dt", sn.dt},
        {"max_delay", max_del},
        {"cfun", {
            {"module", "tvb.simulator.coupling"},
            {"class", python_coupling_class(sn.intra_coupling_kind)},
            {"params", {{"a", json::array({sn.intra_a})}, {"b", json::array({sn.intra_b})}}},
        }},
        {"weights_dtype", "float64"},
        {"lengths_dtype", "float64"},
        {"has_lengths", true},
        {"has_idelays", true},
        {"where_suffix", ""},
    };

    json sn_spec = {
        {"name", sn.name},
        {"nnodes", nn},
        {"has_node_indices", true},
        {"has_surface_region_mapping", false},
        {"local_connectivity", nullptr},
        {"n_rois", 0},
        {"n_vertices", 0},
        {"model", {{"module", mod_name}, {"class", cls_name}, {"params", mparams}}},
        {"scheme", scheme_j},
        {"intra_projections", json::array({intra_j})},
        {"stimuli", json::array()},
        {"monitors", json::array()},
    };
    subnet_specs.push_back(std::move(sn_spec));
  }

  json proj_specs = json::array();
  for (size_t j = 0; j < dt.inter_projections.size(); ++j) {
    const auto& ip = dt.inter_projections[j];
    const std::string pwhere = "/projections/p_" + std::to_string(j);
    ScopedGroup pg{ensure_group_path(file.id, pwhere)};
    if (pg.id < 0) {
      if (err) *err = "Failed creating MosaicNetwork projection group.";
      return false;
    }
    const auto& src_sn = dt.subnets[static_cast<size_t>(ip.src_subnet)];
    const auto& tgt_sn = dt.subnets[static_cast<size_t>(ip.tgt_subnet)];

    std::vector<double> wdata, ldata;
    std::vector<int32_t> idx, ptr;
    std::vector<int64_t> idelays;
    extract_submatrix_csr(tgt_sn.node_indices, src_sn.node_indices, src_sn.dt,
                          wdata, ldata, idx, ptr, idelays);
    const int64_t nr = static_cast<int64_t>(tgt_sn.node_indices.size());
    const int64_t nc = static_cast<int64_t>(src_sn.node_indices.size());
    std::vector<int64_t> sc = {ip.src_cvar};
    std::vector<int64_t> tc = {ip.tgt_cvar};
    if (!write_csr_group(pg.id, "weights", wdata, idx, ptr, nr, nc) ||
        !write_csr_group(pg.id, "lengths", ldata, idx, ptr, nr, nc) ||
        !write_numeric_dataset(pg.id, "idelays", H5T_NATIVE_INT64,
                               {static_cast<hsize_t>(idelays.size())}, idelays, false) ||
        !write_numeric_dataset(pg.id, "source_cvar", H5T_NATIVE_INT64, {1}, sc, false) ||
        !write_numeric_dataset(pg.id, "target_cvar", H5T_NATIVE_INT64, {1}, tc, false)) {
      if (err) *err = "Failed writing MosaicNetwork projection datasets.";
      return false;
    }

    int64_t max_del = 2;
    for (int64_t d : idelays) max_del = std::max(max_del, d + 1);
    proj_specs.push_back({
        {"source_idx", ip.src_subnet},
        {"target_idx", ip.tgt_subnet},
        {"has_mode_map", false},
        {"source_cvar", sc},
        {"target_cvar", tc},
        {"scale", ip.scale},
        {"target_scales", nullptr},
        {"cv", dt.conduction_speed},
        {"dt", src_sn.dt},
        {"max_delay", max_del},
        {"cfun", {
            {"module", "tvb.simulator.coupling"},
            {"class", python_coupling_class(ip.coupling_kind)},
            {"params", {{"a", json::array({ip.coupling_a})}, {"b", json::array({ip.coupling_b})}}},
        }},
        {"weights_dtype", "float64"},
        {"lengths_dtype", "float64"},
        {"has_lengths", true},
        {"has_idelays", true},
    });
  }

  json studio_spec = json::parse(dt.to_json_spec(), nullptr, false);
  if (studio_spec.is_discarded()) studio_spec = json::object();
  json net_spec = {
      {"subnets", subnet_specs},
      {"projections", proj_specs},
      {"tvb_studio_spec", studio_spec},
  };
  if (!store_overflow_safe_json(file.id, "network_spec", net_spec.dump())) {
    if (err) *err = "Failed writing MosaicNetwork network_spec.";
    return false;
  }
  guard.committed = true;
  return true;
}

std::optional<MosaicConfigData> read_mosaic_network_h5(const std::string& path, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  ScopedFile file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot open MosaicNetwork H5: " + path;
    return std::nullopt;
  }

  auto spec_str = load_overflow_safe_json(file.id, "network_spec");
  if (!spec_str) {
    if (err) *err = "Missing network_spec in MosaicNetwork H5.";
    return std::nullopt;
  }
  json spec = json::parse(*spec_str, nullptr, false);
  if (spec.is_discarded()) {
    if (err) *err = "Corrupt network_spec JSON in MosaicNetwork H5.";
    return std::nullopt;
  }

  if (spec.contains("tvb_studio_spec") && spec["tvb_studio_spec"].is_object()) {
    MosaicConfigData dt = MosaicConfigData::from_json_spec(spec["tvb_studio_spec"].dump());
    read_root_metadata(file.id, dt);
    return dt;
  }

  // Fallback reconstruction from pure Python-written MosaicNetworkH5
  MosaicConfigData dt;
  read_root_metadata(file.id, dt);
  if (auto s = get_attr_str(file.id, "TVB_connectivity")) dt.connectivity_gid = Uuid::from_string(*s);
  if (spec.contains("subnets") && spec["subnets"].is_array()) {
    for (size_t s = 0; s < spec["subnets"].size(); ++s) {
      const auto& sj = spec["subnets"][s];
      if (!sj.is_object()) continue;
      SubnetworkConfig sn;
      try {
        sn.name = sj.value("name", "Subnetwork_" + std::to_string(s));
      } catch (const json::exception&) {
        sn.name = "Subnetwork_" + std::to_string(s);
      }
      const std::string grp_path = "/subnets/s_" + std::to_string(s);
      if (H5Lexists(file.id, (grp_path + "/node_indices").c_str(), H5P_DEFAULT) > 0) {
        std::vector<int64_t> n64;
        if (read_numeric_dataset(file.id, (grp_path + "/node_indices").c_str(), H5T_NATIVE_INT64, n64)) {
          sn.node_indices.assign(n64.begin(), n64.end());
        }
      }
      if (sj.contains("model") && sj["model"].is_object()) {
        try {
          sn.apply_model_defaults(sj["model"].value("class", "Generic2dOscillator"));
        } catch (const json::exception&) {
          sn.apply_model_defaults("Generic2dOscillator");
        }
      }
      if (sj.contains("scheme") && sj["scheme"].is_object()) {
        try {
          sn.dt = sj["scheme"].value("dt", 0.5);
          if (sj["scheme"].contains("noise") && sj["scheme"]["noise"].is_object()) {
            sn.integrator = tvb::ir::IntegratorKind::HeunStochastic;
            const auto& nj = sj["scheme"]["noise"];
            if (nj.contains("nsig") && nj["nsig"].is_array() && !nj["nsig"].empty() &&
                nj["nsig"][0].is_number()) {
              sn.noise_nsig = nj["nsig"][0].get<double>();
            }
            sn.ntau = nj.value("ntau", 0.0);
          }
        } catch (const json::exception&) {
        }
      }
      dt.subnets.push_back(std::move(sn));
    }
  }
  return dt;
}

// ---------------------------------------------------------------------------
// SBI / CDE Datatypes (tvb/adapters/datatypes/h5/inference_h5.py)
// ---------------------------------------------------------------------------

bool write_simulation_bank_h5(const std::string& path, const SimulationBankData& dt, std::string* err) {
  if (dt.n_valid < 0 || dt.param_dim < 0 || dt.feature_dim < 0) {
    if (err) *err = "Invalid negative dimensions in SimulationBank.";
    return false;
  }
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  PartialFileGuard guard{path};
  ScopedFile file{H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot create SimulationBank H5.";
    return false;
  }
  const hsize_t nv = static_cast<hsize_t>(dt.n_valid);
  const hsize_t pd = static_cast<hsize_t>(std::max<int64_t>(1, dt.param_dim));
  const hsize_t fd = static_cast<hsize_t>(std::max<int64_t>(1, dt.feature_dim));
  bool ok = write_root_metadata(file.id, dt) &&
            set_attr_i64(file.id, "TVB_n_sims", dt.n_sims) &&
            set_attr_i64(file.id, "TVB_n_valid", dt.n_valid) &&
            set_attr_i64(file.id, "TVB_seed", static_cast<int64_t>(dt.seed)) &&
            set_attr_str(file.id, "TVB_simulator_gid", dt.simulator_gid) &&
            store_overflow_safe_json(file.id, "param_names", json(dt.param_names).dump()) &&
            store_overflow_safe_json(file.id, "feature_names", json(dt.feature_names).dump()) &&
            store_overflow_safe_json(file.id, "prior_spec", dt.prior_spec_json.empty() ? "{}" : dt.prior_spec_json) &&
            store_overflow_safe_json(file.id, "feature_config", dt.feature_config_json.empty() ? "{}" : dt.feature_config_json) &&
            write_numeric_dataset(file.id, "theta", H5T_NATIVE_FLOAT, {nv, pd}, dt.theta) &&
            write_numeric_dataset(file.id, "features", H5T_NATIVE_FLOAT, {nv, fd}, dt.features) &&
            write_bool_dataset(file.id, "valid_mask",
                               {static_cast<hsize_t>(dt.valid_mask.size())}, dt.valid_mask);
  if (!ok) {
    if (err) *err = "Failed writing SimulationBank H5 datasets.";
    return false;
  }
  guard.committed = true;
  return true;
}

std::optional<SimulationBankData> read_simulation_bank_h5(const std::string& path, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  ScopedFile file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot open SimulationBank H5.";
    return std::nullopt;
  }
  SimulationBankData dt;
  read_root_metadata(file.id, dt);
  if (auto v = get_attr_i64(file.id, "TVB_n_sims")) dt.n_sims = *v;
  if (auto v = get_attr_i64(file.id, "TVB_n_valid")) dt.n_valid = *v;
  if (auto v = get_attr_i64(file.id, "TVB_seed")) dt.seed = static_cast<uint64_t>(*v);
  if (auto s = get_attr_str(file.id, "TVB_simulator_gid")) dt.simulator_gid = *s;
  if (auto s = load_overflow_safe_json(file.id, "param_names")) {
    json j = json::parse(*s, nullptr, false);
    try_json_get_string_vec(j, dt.param_names);
  }
  if (auto s = load_overflow_safe_json(file.id, "feature_names")) {
    json j = json::parse(*s, nullptr, false);
    try_json_get_string_vec(j, dt.feature_names);
  }
  if (auto s = load_overflow_safe_json(file.id, "prior_spec")) dt.prior_spec_json = *s;
  if (auto s = load_overflow_safe_json(file.id, "feature_config")) dt.feature_config_json = *s;

  std::vector<hsize_t> tdims, fdims;
  if (!read_numeric_dataset(file.id, "theta", H5T_NATIVE_FLOAT, dt.theta, &tdims) ||
      !read_numeric_dataset(file.id, "features", H5T_NATIVE_FLOAT, dt.features, &fdims)) {
    if (err) *err = "Missing theta/features in SimulationBank H5.";
    return std::nullopt;
  }
  if (tdims.size() >= 2) {
    dt.n_valid = static_cast<int64_t>(tdims[0]);
    dt.param_dim = static_cast<int64_t>(tdims[1]);
  }
  if (fdims.size() >= 2) dt.feature_dim = static_cast<int64_t>(fdims[1]);
  read_numeric_dataset(file.id, "valid_mask", H5T_NATIVE_UINT8, dt.valid_mask);
  return dt;
}

bool write_amortized_posterior_h5(const std::string& path, const AmortizedPosteriorData& dt, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  PartialFileGuard guard{path};
  ScopedFile file{H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot create AmortizedPosterior H5.";
    return false;
  }
  bool ok = write_root_metadata(file.id, dt) &&
            set_attr_str(file.id, "TVB_estimator_kind", dt.estimator_kind) &&
            set_attr_i64(file.id, "TVB_ensemble_size", dt.ensemble_size) &&
            set_attr_str(file.id, "TVB_backend_kind", dt.backend_kind) &&
            store_overflow_safe_json(file.id, "param_names", json(dt.param_names).dump()) &&
            store_overflow_safe_json(file.id, "feature_names", json(dt.feature_names).dump()) &&
            store_overflow_safe_json(file.id, "prior_spec", dt.prior_spec_json.empty() ? "{}" : dt.prior_spec_json) &&
            store_overflow_safe_json(file.id, "feature_config", dt.feature_config_json.empty() ? "{}" : dt.feature_config_json) &&
            store_overflow_safe_json(file.id, "training_metadata", dt.training_metadata_json.empty() ? "{}" : dt.training_metadata_json) &&
            write_numeric_dataset(file.id, "tvbn_blob", H5T_NATIVE_UINT8,
                                  {static_cast<hsize_t>(dt.tvbn_blob.size())}, dt.tvbn_blob, false) &&
            write_numeric_dataset(file.id, "loss_history", H5T_NATIVE_DOUBLE,
                                  {static_cast<hsize_t>(dt.loss_history.size())}, dt.loss_history) &&
            write_numeric_dataset(file.id, "val_loss_history", H5T_NATIVE_DOUBLE,
                                  {static_cast<hsize_t>(dt.val_loss_history.size())}, dt.val_loss_history);
  if (!ok) {
    if (err) *err = "Failed writing AmortizedPosterior H5 datasets.";
    return false;
  }
  guard.committed = true;
  return true;
}

std::optional<AmortizedPosteriorData> read_amortized_posterior_h5(const std::string& path, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  ScopedFile file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot open AmortizedPosterior H5.";
    return std::nullopt;
  }
  AmortizedPosteriorData dt;
  read_root_metadata(file.id, dt);
  if (auto s = get_attr_str(file.id, "TVB_estimator_kind")) dt.estimator_kind = *s;
  if (auto v = get_attr_i64(file.id, "TVB_ensemble_size")) dt.ensemble_size = *v;
  if (auto s = get_attr_str(file.id, "TVB_backend_kind")) dt.backend_kind = *s;
  if (auto s = load_overflow_safe_json(file.id, "param_names")) {
    json j = json::parse(*s, nullptr, false);
    try_json_get_string_vec(j, dt.param_names);
  }
  if (auto s = load_overflow_safe_json(file.id, "feature_names")) {
    json j = json::parse(*s, nullptr, false);
    try_json_get_string_vec(j, dt.feature_names);
  }
  if (auto s = load_overflow_safe_json(file.id, "prior_spec")) dt.prior_spec_json = *s;
  if (auto s = load_overflow_safe_json(file.id, "feature_config")) dt.feature_config_json = *s;
  if (auto s = load_overflow_safe_json(file.id, "training_metadata")) dt.training_metadata_json = *s;

  if (!read_numeric_dataset(file.id, "tvbn_blob", H5T_NATIVE_UINT8, dt.tvbn_blob)) {
    if (err) *err = "Missing tvbn_blob in AmortizedPosterior H5.";
    return std::nullopt;
  }
  read_numeric_dataset(file.id, "loss_history", H5T_NATIVE_DOUBLE, dt.loss_history);
  read_numeric_dataset(file.id, "val_loss_history", H5T_NATIVE_DOUBLE, dt.val_loss_history);
  dt.ensure_hydrated();
  return dt;
}

bool write_posterior_calibration_h5(const std::string& path, const PosteriorCalibrationData& dt, std::string* err) {
  if (dt.n_calibration < 0 || dt.param_dim < 0) {
    if (err) *err = "Invalid negative dimensions in PosteriorCalibrationReport.";
    return false;
  }
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  PartialFileGuard guard{path};
  ScopedFile file{H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot create PosteriorCalibrationReport H5.";
    return false;
  }
  const hsize_t nc = static_cast<hsize_t>(dt.n_calibration);
  const hsize_t pd = static_cast<hsize_t>(std::max<int64_t>(1, dt.param_dim));
  const hsize_t nl = static_cast<hsize_t>(dt.coverage_levels.size());
  bool ok = write_root_metadata(file.id, dt) &&
            set_attr_i64(file.id, "TVB_n_calibration", dt.n_calibration) &&
            set_attr_i64(file.id, "TVB_n_posterior_samples", dt.n_posterior_samples) &&
            store_overflow_safe_json(file.id, "param_names", json(dt.param_names).dump()) &&
            write_numeric_dataset(file.id, "sbc_ranks", H5T_NATIVE_INT64, {nc, pd}, dt.sbc_ranks) &&
            write_numeric_dataset(file.id, "coverage_levels", H5T_NATIVE_DOUBLE, {nl}, dt.coverage_levels);
  if (ok && (!dt.central_coverage.empty() || nl == 0)) {
    ok = write_numeric_dataset(file.id, "central_coverage", H5T_NATIVE_DOUBLE, {nl, pd}, dt.central_coverage);
  }
  if (ok && (!dt.hpd_coverage.empty() || nl == 0)) {
    ok = write_numeric_dataset(file.id, "hpd_coverage", H5T_NATIVE_DOUBLE, {nl}, dt.hpd_coverage);
  }
  if (ok && (!dt.shrinkage.empty() || nc == 0)) {
    ok = write_numeric_dataset(file.id, "shrinkage", H5T_NATIVE_DOUBLE, {nc, pd}, dt.shrinkage);
  }
  if (ok && (!dt.zscore.empty() || nc == 0)) {
    ok = write_numeric_dataset(file.id, "zscore", H5T_NATIVE_DOUBLE, {nc, pd}, dt.zscore);
  }
  if (ok && !dt.ks_pvalues.empty()) {
    ok = write_numeric_dataset(file.id, "ks_pvalues", H5T_NATIVE_DOUBLE, {pd}, dt.ks_pvalues);
  }
  if (!ok) {
    if (err) *err = "Failed writing PosteriorCalibrationReport H5 datasets.";
    return false;
  }
  guard.committed = true;
  return true;
}

std::optional<PosteriorCalibrationData> read_posterior_calibration_h5(const std::string& path, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  ScopedFile file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot open PosteriorCalibrationReport H5.";
    return std::nullopt;
  }
  PosteriorCalibrationData dt;
  read_root_metadata(file.id, dt);
  if (auto v = get_attr_i64(file.id, "TVB_n_calibration")) dt.n_calibration = *v;
  if (auto v = get_attr_i64(file.id, "TVB_n_posterior_samples")) dt.n_posterior_samples = *v;
  if (auto s = load_overflow_safe_json(file.id, "param_names")) {
    json j = json::parse(*s, nullptr, false);
    try_json_get_string_vec(j, dt.param_names);
  }
  std::vector<hsize_t> dims;
  if (!read_numeric_dataset(file.id, "sbc_ranks", H5T_NATIVE_INT64, dt.sbc_ranks, &dims)) {
    if (err) *err = "Missing sbc_ranks in PosteriorCalibrationReport H5.";
    return std::nullopt;
  }
  if (dims.size() >= 2) {
    dt.n_calibration = static_cast<int64_t>(dims[0]);
    dt.param_dim = static_cast<int64_t>(dims[1]);
  }
  read_numeric_dataset(file.id, "coverage_levels", H5T_NATIVE_DOUBLE, dt.coverage_levels);
  read_numeric_dataset(file.id, "central_coverage", H5T_NATIVE_DOUBLE, dt.central_coverage);
  read_numeric_dataset(file.id, "hpd_coverage", H5T_NATIVE_DOUBLE, dt.hpd_coverage);
  read_numeric_dataset(file.id, "shrinkage", H5T_NATIVE_DOUBLE, dt.shrinkage);
  read_numeric_dataset(file.id, "zscore", H5T_NATIVE_DOUBLE, dt.zscore);
  read_numeric_dataset(file.id, "ks_pvalues", H5T_NATIVE_DOUBLE, dt.ks_pvalues);
  dt.min_ks_pvalue = dt.ks_pvalues.empty() ? 1.0
      : *std::min_element(dt.ks_pvalues.begin(), dt.ks_pvalues.end());
  return dt;
}

bool write_posterior_result_h5(const std::string& path, const PosteriorResultData& dt, std::string* err) {
  if (dt.n_samples < 0 || dt.param_dim < 0) {
    if (err) *err = "Invalid negative dimensions in PosteriorResult.";
    return false;
  }
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  PartialFileGuard guard{path};
  ScopedFile file{H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot create PosteriorResult H5.";
    return false;
  }
  const hsize_t ns = static_cast<hsize_t>(dt.n_samples);
  const hsize_t pd = static_cast<hsize_t>(std::max<int64_t>(1, dt.param_dim));
  bool ok = write_root_metadata(file.id, dt) &&
            set_attr_str(file.id, "TVB_simulator_gid", dt.simulator_gid) &&
            store_overflow_safe_json(file.id, "param_names", json(dt.param_names).dump()) &&
            write_numeric_dataset(file.id, "samples", H5T_NATIVE_DOUBLE, {ns, pd}, dt.samples);
  if (ok && (!dt.log_prob.empty() || ns == 0))
    ok = write_numeric_dataset(file.id, "log_prob", H5T_NATIVE_DOUBLE, {ns}, dt.log_prob);
  if (ok && !dt.map_estimate.empty())
    ok = write_numeric_dataset(file.id, "map_estimate", H5T_NATIVE_DOUBLE, {pd}, dt.map_estimate);
  if (ok && !dt.posterior_mean.empty())
    ok = write_numeric_dataset(file.id, "posterior_mean", H5T_NATIVE_DOUBLE, {pd}, dt.posterior_mean);
  if (ok && !dt.posterior_std.empty())
    ok = write_numeric_dataset(file.id, "posterior_std", H5T_NATIVE_DOUBLE, {pd}, dt.posterior_std);
  if (ok && !dt.posterior_q05.empty())
    ok = write_numeric_dataset(file.id, "posterior_q05", H5T_NATIVE_DOUBLE, {pd}, dt.posterior_q05);
  if (ok && !dt.posterior_q50.empty())
    ok = write_numeric_dataset(file.id, "posterior_q50", H5T_NATIVE_DOUBLE, {pd}, dt.posterior_q50);
  if (ok && !dt.posterior_q95.empty())
    ok = write_numeric_dataset(file.id, "posterior_q95", H5T_NATIVE_DOUBLE, {pd}, dt.posterior_q95);
  if (ok && !dt.active_eigenvalues.empty())
    ok = write_numeric_dataset(file.id, "active_eigenvalues", H5T_NATIVE_DOUBLE, {pd}, dt.active_eigenvalues);
  if (ok && !dt.active_eigenvectors.empty())
    ok = write_numeric_dataset(file.id, "active_eigenvectors", H5T_NATIVE_DOUBLE, {pd, pd}, dt.active_eigenvectors);
  ok = ok && write_numeric_dataset(file.id, "x_obs", H5T_NATIVE_DOUBLE,
                                   {static_cast<hsize_t>(dt.x_obs.size())}, dt.x_obs);
  if (ok && !dt.ground_truth_theta.empty()) {
    ok = write_numeric_dataset(file.id, "ground_truth_theta", H5T_NATIVE_DOUBLE,
                               {static_cast<hsize_t>(dt.ground_truth_theta.size())}, dt.ground_truth_theta);
  }
  if (!ok) {
    if (err) *err = "Failed writing PosteriorResult H5 datasets.";
    return false;
  }
  guard.committed = true;
  return true;
}

std::optional<PosteriorResultData> read_posterior_result_h5(const std::string& path, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  ScopedFile file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot open PosteriorResult H5.";
    return std::nullopt;
  }
  PosteriorResultData dt;
  read_root_metadata(file.id, dt);
  if (auto s = get_attr_str(file.id, "TVB_simulator_gid")) dt.simulator_gid = *s;
  if (auto s = load_overflow_safe_json(file.id, "param_names")) {
    json j = json::parse(*s, nullptr, false);
    try_json_get_string_vec(j, dt.param_names);
  }
  std::vector<hsize_t> dims;
  if (!read_numeric_dataset(file.id, "samples", H5T_NATIVE_DOUBLE, dt.samples, &dims) || dims.size() < 2) {
    if (err) *err = "Missing samples in PosteriorResult H5.";
    return std::nullopt;
  }
  dt.n_samples = static_cast<int64_t>(dims[0]);
  dt.param_dim = static_cast<int64_t>(dims[1]);
  read_numeric_dataset(file.id, "log_prob", H5T_NATIVE_DOUBLE, dt.log_prob);
  read_numeric_dataset(file.id, "map_estimate", H5T_NATIVE_DOUBLE, dt.map_estimate);
  read_numeric_dataset(file.id, "posterior_mean", H5T_NATIVE_DOUBLE, dt.posterior_mean);
  read_numeric_dataset(file.id, "posterior_std", H5T_NATIVE_DOUBLE, dt.posterior_std);
  read_numeric_dataset(file.id, "posterior_q05", H5T_NATIVE_DOUBLE, dt.posterior_q05);
  read_numeric_dataset(file.id, "posterior_q50", H5T_NATIVE_DOUBLE, dt.posterior_q50);
  read_numeric_dataset(file.id, "posterior_q95", H5T_NATIVE_DOUBLE, dt.posterior_q95);
  read_numeric_dataset(file.id, "active_eigenvalues", H5T_NATIVE_DOUBLE, dt.active_eigenvalues);
  read_numeric_dataset(file.id, "active_eigenvectors", H5T_NATIVE_DOUBLE, dt.active_eigenvectors);
  read_numeric_dataset(file.id, "x_obs", H5T_NATIVE_DOUBLE, dt.x_obs);
  read_numeric_dataset(file.id, "ground_truth_theta", H5T_NATIVE_DOUBLE, dt.ground_truth_theta);
  return dt;
}

// ---------------------------------------------------------------------------
// MatrixAnalysisH5 & PseSweepGroupH5
// ---------------------------------------------------------------------------

bool write_matrix_analysis_h5(const std::string& path, const MatrixAnalysisData& dt, std::string* err) {
  std::vector<hsize_t> hdims;
  for (int64_t d : dt.shape) {
    if (d < 0) {
      if (err) *err = "Invalid negative shape dimension in MatrixAnalysis.";
      return false;
    }
    hdims.push_back(static_cast<hsize_t>(d));
  }
  if (hdims.empty()) hdims = {static_cast<hsize_t>(dt.array_data.size())};

  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  PartialFileGuard guard{path};
  ScopedFile file{H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot create MatrixAnalysis H5.";
    return false;
  }
  bool ok = write_root_metadata(file.id, dt) &&
            set_attr_str(file.id, "TVB_analysis_kind", dt.analysis_kind);
  if (ok && !dt.source_gid.is_null()) ok = set_attr_str(file.id, "TVB_source", dt.source_gid.to_urn());
  if (ok && !dt.connectivity_gid.is_null()) ok = set_attr_str(file.id, "TVB_connectivity", dt.connectivity_gid.to_urn());
  ok = ok &&
       set_attr_f64(file.id, "TVB_segment_length", dt.segment_length) &&
       set_attr_f64(file.id, "TVB_sample_period", dt.sample_period) &&
       set_attr_f64(file.id, "TVB_freq_step", dt.freq_step) &&
       set_attr_f64(file.id, "TVB_max_freq", dt.max_freq) &&
       set_attr_str(file.id, "TVB_windowing_function", dt.windowing_function);
  if (ok && !dt.labels.empty()) ok = store_overflow_safe_json(file.id, "labels_info", json(dt.labels).dump());

  ok = ok && write_numeric_dataset(file.id, "array_data", H5T_NATIVE_DOUBLE, hdims, dt.array_data);
  if (ok && !dt.imag_data.empty()) {
    ok = write_numeric_dataset(file.id, "imag_data", H5T_NATIVE_DOUBLE, hdims, dt.imag_data);
  }
  if (ok && !dt.frequencies.empty()) {
    ok = write_numeric_dataset(file.id, "frequencies", H5T_NATIVE_DOUBLE,
                               {static_cast<hsize_t>(dt.frequencies.size())}, dt.frequencies);
  }
  if (ok && !dt.time_axis.empty()) {
    ok = write_numeric_dataset(file.id, "time", H5T_NATIVE_DOUBLE,
                               {static_cast<hsize_t>(dt.time_axis.size())}, dt.time_axis);
  }
  if (!ok) {
    if (err) *err = "Failed writing MatrixAnalysis H5 datasets.";
    return false;
  }
  guard.committed = true;
  return true;
}

std::optional<MatrixAnalysisData> read_matrix_analysis_h5(const std::string& path, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  ScopedFile file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot open MatrixAnalysis H5.";
    return std::nullopt;
  }
  MatrixAnalysisData dt;
  read_root_metadata(file.id, dt);
  if (auto s = get_attr_str(file.id, "TVB_analysis_kind")) dt.analysis_kind = *s;
  else if (auto t = get_attr_str(file.id, "TVB_type")) dt.analysis_kind = *t;
  if (auto s = get_attr_str(file.id, "TVB_source")) dt.source_gid = Uuid::from_string(*s);
  if (auto s = get_attr_str(file.id, "TVB_connectivity")) dt.connectivity_gid = Uuid::from_string(*s);
  if (auto v = get_attr_f64(file.id, "TVB_segment_length")) dt.segment_length = *v;
  if (auto v = get_attr_f64(file.id, "TVB_sample_period")) dt.sample_period = *v;
  if (auto v = get_attr_f64(file.id, "TVB_freq_step")) dt.freq_step = *v;
  if (auto v = get_attr_f64(file.id, "TVB_max_freq")) dt.max_freq = *v;
  if (auto s = get_attr_str(file.id, "TVB_windowing_function")) dt.windowing_function = *s;
  if (auto s = load_overflow_safe_json(file.id, "labels_info")) {
    json j = json::parse(*s, nullptr, false);
    try_json_get_string_vec(j, dt.labels);
  }
  std::vector<hsize_t> dims;
  if (!read_numeric_dataset(file.id, "array_data", H5T_NATIVE_DOUBLE, dt.array_data, &dims)) {
    if (err) *err = "Missing array_data in MatrixAnalysis H5.";
    return std::nullopt;
  }
  for (hsize_t d : dims) dt.shape.push_back(static_cast<int64_t>(d));
  read_numeric_dataset(file.id, "imag_data", H5T_NATIVE_DOUBLE, dt.imag_data);
  read_numeric_dataset(file.id, "frequencies", H5T_NATIVE_DOUBLE, dt.frequencies);
  read_numeric_dataset(file.id, "time", H5T_NATIVE_DOUBLE, dt.time_axis);
  return dt;
}

bool write_pse_group_h5(const std::string& path, const PseSweepGroupData& dt, std::string* err) {
  if (dt.n_points < 0) {
    if (err) *err = "Invalid negative n_points in PSE Group.";
    return false;
  }
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  PartialFileGuard guard{path};
  ScopedFile file{H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot create PSE Group H5.";
    return false;
  }
  bool ok = write_root_metadata(file.id, dt) &&
            set_attr_i64(file.id, "TVB_n_points", dt.n_points) &&
            set_attr_bool_tvb(file.id, "TVB_is_grid", dt.is_grid);
  if (ok && !dt.mosaic_gid.is_null()) ok = set_attr_str(file.id, "TVB_analyzed_datatype", dt.mosaic_gid.to_urn());

  json jaxes = json::array();
  for (const auto& ax : dt.axes) {
    jaxes.push_back({{"name", ax.name}, {"values", ax.values}});
  }
  json jmetrics = json::object();
  if (dt.n_points > 0 && !dt.metric_names.empty() && !dt.metric_values.empty()) {
    jmetrics[dt.metric_names[0]] = dt.metric_values[0];
  }
  ok = ok &&
       store_overflow_safe_json(file.id, "axes_spec", jaxes.dump()) &&
       store_overflow_safe_json(file.id, "metric_names", json(dt.metric_names).dump()) &&
       set_attr_str(file.id, "TVB_metrics", jmetrics.dump()) &&
       write_numeric_dataset(file.id, "metric_values", H5T_NATIVE_DOUBLE,
                             {static_cast<hsize_t>(dt.n_points),
                              static_cast<hsize_t>(std::max<size_t>(1, dt.metric_names.size()))},
                             dt.metric_values) &&
       write_bool_dataset(file.id, "valid_mask",
                          {static_cast<hsize_t>(dt.valid_mask.size())}, dt.valid_mask);
  if (!ok) {
    if (err) *err = "Failed writing PSE Group H5 datasets.";
    return false;
  }
  guard.committed = true;
  return true;
}

std::optional<PseSweepGroupData> read_pse_group_h5(const std::string& path, std::string* err) {
  std::lock_guard<std::mutex> lock(h5_mutex());
  H5ErrSilence sil;
  ScopedFile file{H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
  if (file.id < 0) {
    if (err) *err = "Cannot open PSE Group H5.";
    return std::nullopt;
  }
  PseSweepGroupData dt;
  read_root_metadata(file.id, dt);
  if (auto v = get_attr_i64(file.id, "TVB_n_points")) dt.n_points = *v;
  dt.is_grid = get_attr_bool_tvb(file.id, "TVB_is_grid", true);
  if (auto s = get_attr_str(file.id, "TVB_analyzed_datatype")) dt.mosaic_gid = Uuid::from_string(*s);
  if (auto s = load_overflow_safe_json(file.id, "axes_spec")) {
    json j = json::parse(*s, nullptr, false);
    if (j.is_array()) {
      for (const auto& ja : j) {
        if (!ja.is_object()) continue;
        PseSweepAxis ax;
        try {
          ax.name = ja.value("name", "axis");
          if (ja.contains("values") && ja["values"].is_array()) {
            ax.values = ja["values"].get<std::vector<double>>();
          }
        } catch (const json::exception&) {
        }
        dt.axes.push_back(std::move(ax));
      }
    }
  }
  if (auto s = load_overflow_safe_json(file.id, "metric_names")) {
    json j = json::parse(*s, nullptr, false);
    try_json_get_string_vec(j, dt.metric_names);
  }
  read_numeric_dataset(file.id, "metric_values", H5T_NATIVE_DOUBLE, dt.metric_values);
  read_numeric_dataset(file.id, "valid_mask", H5T_NATIVE_UINT8, dt.valid_mask);
  return dt;
}

}  // namespace dao
}  // namespace tvb_gui
