/// @file tvb_sweep_vulkan.hpp
/// @brief Vulkan 1.1 SPIR-V compute backend for batched parameter sweeps and DL tapes.
#ifndef TVB_SWEEP_VULKAN_BASE_HPP
#define TVB_SWEEP_VULKAN_BASE_HPP 1

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#include <cerrno>
#include <cstdio>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "tvb_compiled_network.hpp"
#include "../gpu/gpu_context.hpp"
#include "../gpu/tvb_dl_vk_spv.hpp"
#include "tvb_gpu_device_types.hpp"
#include "tvb_gpu_sweep_plan.hpp"
#include "../gpu/tvb_sweep_vk_spv.hpp"
#include "tvb_sweep_types.hpp"
#include "../gpu/tvb_vk_api.hpp"

namespace tvb::ir {

inline std::string find_naga_executable() {
#if defined(_WIN32) || defined(__EMSCRIPTEN__)
  return {};
#else
  auto is_exec_file = [](const std::string &p) -> bool {
    struct stat st{};
    return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
           (::access(p.c_str(), X_OK) == 0);
  };
  if (const char *env_dir = std::getenv("TVB_WGSL_TOOLS_BIN")) {
    std::string cand = std::string(env_dir) + "/naga";
    if (is_exec_file(cand)) return cand;
  }
  if (const char *path_env = std::getenv("PATH")) {
    std::stringstream ss(path_env);
    std::string dir;
    while (std::getline(ss, dir, ':')) {
      std::string cand = dir + "/naga";
      if (is_exec_file(cand)) return cand;
    }
  }
  if (const char *home = std::getenv("HOME")) {
    std::string cand =
        std::string(home) + "/.local/share/mamba/envs/toolchain/bin/naga";
    if (is_exec_file(cand)) return cand;
  }
  return {};
#endif
}

inline std::vector<uint32_t> strip_workgroup_array_stride_spv(
    std::vector<uint32_t> words) {
  constexpr uint32_t kSpvMagic = 0x07230203u;
  constexpr uint32_t kOpTypeArray = 28u;
  constexpr uint32_t kOpTypeStruct = 30u;
  constexpr uint32_t kOpTypePointer = 32u;
  constexpr uint32_t kOpDecorate = 71u;
  constexpr uint32_t kDecArrayStride = 6u;
  constexpr uint32_t kScUniform = 2u;
  constexpr uint32_t kScWorkgroup = 4u;
  constexpr uint32_t kScPushConstant = 9u;
  constexpr uint32_t kScStorageBuffer = 12u;
  constexpr uint32_t kScPhysStorageBuffer = 5349u;
  if (words.size() < 5u || words[0] != kSpvMagic) return words;
  std::unordered_set<uint32_t> wg_roots;
  std::unordered_set<uint32_t> exp_roots;
  std::unordered_map<uint32_t, std::vector<uint32_t>> children;
  for (size_t idx = 5u; idx < words.size();) {
    const uint32_t wc = words[idx] >> 16u;
    const uint32_t op = words[idx] & 0xFFFFu;
    if (wc == 0u || idx + wc > words.size()) return words;
    if (op == kOpTypePointer && wc >= 4u) {
      const uint32_t sc = words[idx + 2u];
      const uint32_t pt = words[idx + 3u];
      if (sc == kScWorkgroup) {
        wg_roots.insert(pt);
      } else if (sc == kScUniform || sc == kScPushConstant ||
                 sc == kScStorageBuffer || sc == kScPhysStorageBuffer) {
        exp_roots.insert(pt);
      }
    } else if (op == kOpTypeArray && wc >= 3u) {
      children[words[idx + 1u]] = {words[idx + 2u]};
    } else if (op == kOpTypeStruct && wc >= 2u) {
      children[words[idx + 1u]].assign(words.begin() + static_cast<std::ptrdiff_t>(idx + 2u),
                                       words.begin() + static_cast<std::ptrdiff_t>(idx + wc));
    }
    idx += wc;
  }
  if (wg_roots.empty()) return words;
  auto collect = [&](const std::unordered_set<uint32_t> &roots) {
    std::unordered_set<uint32_t> seen = roots;
    std::vector<uint32_t> stack(roots.begin(), roots.end());
    while (!stack.empty()) {
      const uint32_t tid = stack.back();
      stack.pop_back();
      auto it = children.find(tid);
      if (it == children.end()) continue;
      for (uint32_t ch : it->second) {
        if (seen.insert(ch).second) stack.push_back(ch);
      }
    }
    return seen;
  };
  const auto wg_all = collect(wg_roots);
  const auto exp_all = collect(exp_roots);
  std::vector<uint32_t> out;
  out.reserve(words.size());
  for (size_t i = 0u; i < 5u; ++i) out.push_back(words[i]);
  for (size_t idx = 5u; idx < words.size();) {
    const uint32_t wc = words[idx] >> 16u;
    const uint32_t op = words[idx] & 0xFFFFu;
    bool skip = false;
    if (op == kOpDecorate && wc >= 3u && words[idx + 2u] == kDecArrayStride) {
      const uint32_t target = words[idx + 1u];
      if (wg_all.count(target) > 0u && exp_all.count(target) == 0u) {
        skip = true;
      }
    }
    if (!skip) {
      out.insert(out.end(), words.begin() + static_cast<std::ptrdiff_t>(idx),
                 words.begin() + static_cast<std::ptrdiff_t>(idx + wc));
    }
    idx += wc;
  }
  return out;
}

/// @brief Safely inject `OpCapability FloatControls` and `OpExecutionMode DenormFlushToZero 32`
///        into a validated GLCompute SPIR-V module when not already present.
inline std::vector<uint32_t> inject_denorm_ftz_f32_spv(
    const uint32_t *words, size_t word_count, bool &injected_out) {
  injected_out = false;
  constexpr uint32_t kSpvMagic = 0x07230203u;
  constexpr uint32_t kOpCapability = 17u;
  constexpr uint32_t kCapFloatControls = 4467u;
  constexpr uint32_t kOpEntryPoint = 15u;
  constexpr uint32_t kExecModelGLCompute = 5u;
  constexpr uint32_t kOpExecutionMode = 16u;
  constexpr uint32_t kExecModeDenormFTZ = 4459u;
  if (words == nullptr || word_count < 5u || words[0] != kSpvMagic) return {};

  size_t cap_end = 5u;
  bool seen_non_cap = false;
  bool has_ftz_cap = false;
  size_t ep_end = 0u;
  uint32_t compute_entry_id = 0u;
  bool has_compute_ep = false;
  bool has_denorm_ftz32 = false;
  size_t exec_mode_pos = 0u;

  for (size_t idx = 5u; idx < word_count;) {
    const uint32_t wc = words[idx] >> 16u;
    const uint32_t op = words[idx] & 0xFFFFu;
    if (wc == 0u || idx + wc > word_count) return {};
    if (op == kOpCapability) {
      if (seen_non_cap) return {};
      if (wc >= 2u && words[idx + 1u] == kCapFloatControls) has_ftz_cap = true;
      cap_end = idx + wc;
    } else {
      seen_non_cap = true;
    }
    if (op == kOpEntryPoint && wc >= 4u) {
      if (words[idx + 1u] == kExecModelGLCompute) {
        if (has_compute_ep) return {};  // Skip multi-entry compute modules safely.
        has_compute_ep = true;
        compute_entry_id = words[idx + 2u];
      }
      ep_end = idx + wc;
    } else if (op == kOpExecutionMode && wc >= 4u &&
               has_compute_ep && words[idx + 1u] == compute_entry_id &&
               words[idx + 2u] == kExecModeDenormFTZ && words[idx + 3u] == 32u) {
      has_denorm_ftz32 = true;
    }
    if (exec_mode_pos == 0u && op == kOpExecutionMode) exec_mode_pos = idx;
    idx += wc;
  }
  if (!has_compute_ep || has_denorm_ftz32 || ep_end == 0u) return {};
  const size_t mode_insert = (exec_mode_pos != 0u) ? exec_mode_pos : ep_end;
  if (mode_insert < cap_end) return {};

  std::vector<uint32_t> out;
  out.reserve(word_count + (has_ftz_cap ? 0u : 2u) + 4u);
  out.insert(out.end(), words, words + static_cast<long>(cap_end));
  if (!has_ftz_cap) {
    out.push_back((2u << 16u) | kOpCapability);
    out.push_back(kCapFloatControls);
  }
  out.insert(out.end(), words + static_cast<long>(cap_end),
             words + static_cast<long>(mode_insert));
  out.push_back((4u << 16u) | kOpExecutionMode);
  out.push_back(compute_entry_id);
  out.push_back(kExecModeDenormFTZ);
  out.push_back(32u);
  out.insert(out.end(), words + static_cast<long>(mode_insert),
             words + static_cast<long>(word_count));
  injected_out = true;
  return out;
}

inline std::string tvb_shader_cache_dir() {
#if defined(_WIN32) || defined(__EMSCRIPTEN__)
  return {};
#else
  if (const char *dis = std::getenv("TVB_DISABLE_SHADER_CACHE")) {
    if (dis[0] == '1' && dis[1] == '\0') return {};
  }
  const char *xdg = std::getenv("XDG_CACHE_HOME");
  if (xdg != nullptr && xdg[0] != '\0') {
    return std::string(xdg) + "/tvb";
  }
  const char *home = std::getenv("HOME");
  if (home != nullptr && home[0] != '\0') {
    return std::string(home) + "/.cache/tvb";
  }
  return {};
#endif
}

inline bool tvb_mkdir_p(const std::string &dir) {
#if defined(_WIN32) || defined(__EMSCRIPTEN__)
  (void)dir;
  return false;
#else
  if (dir.empty()) return false;
  std::string cur;
  cur.reserve(dir.size());
  for (size_t i = 0; i < dir.size(); ++i) {
    const char ch = dir[i];
    cur.push_back(ch);
    if (ch == '/' && cur.size() > 1u) {
      if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
        return false;
      }
    }
  }
  if (::mkdir(dir.c_str(), 0755) != 0 && errno != EEXIST) {
    return false;
  }
  struct stat st{};
  return ::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

inline bool tvb_atomic_write_file(const std::string &path, const void *data,
                                  size_t bytes) {
#if defined(_WIN32) || defined(__EMSCRIPTEN__)
  (void)path;
  (void)data;
  (void)bytes;
  return false;
#else
  if (path.empty()) return false;
  static std::atomic<uint64_t> tmp_seq{0u};
  const uint64_t id = tmp_seq.fetch_add(1u, std::memory_order_relaxed);
  const std::string tmp = path + ".tmp." + std::to_string(::getpid()) + "." +
                          std::to_string(id);
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    if (bytes > 0u) {
      ofs.write(static_cast<const char *>(data),
                static_cast<std::streamsize>(bytes));
    }
    ofs.flush();
    if (!ofs) {
      ::unlink(tmp.c_str());
      return false;
    }
  }
  if (::rename(tmp.c_str(), path.c_str()) != 0) {
    ::unlink(tmp.c_str());
    return false;
  }
  return true;
#endif
}

inline std::pair<uint64_t, uint64_t> tvb_dual_fnv_hash(const void *data,
                                                        size_t n_bytes,
                                                        const char *tag,
                                                        size_t tag_len) {
  // Dual independent 64-bit FNV-1a-style hashes + length for 128-bit content key.
  uint64_t h1 = 14695981039346656037ULL;
  uint64_t h2 = 0x9e3779b97f4a7c15ULL;
  for (size_t i = 0; i < tag_len; ++i) {
    const uint64_t b = static_cast<uint8_t>(tag[i]);
    h1 = (h1 ^ b) * 1099511628211ULL;
    h2 ^= b + 0x9e3779b97f4a7c15ULL + (h2 << 6) + (h2 >> 2);
  }
  const auto *bytes = static_cast<const unsigned char *>(data);
  for (size_t i = 0; i < n_bytes; ++i) {
    const uint64_t b = static_cast<uint64_t>(bytes[i]);
    h1 = (h1 ^ b) * 1099511628211ULL;
    h2 ^= b + 0x9e3779b97f4a7c15ULL + (h2 << 6) + (h2 >> 2);
  }
  h2 ^= static_cast<uint64_t>(n_bytes) * 0xff51afd7ed558ccdULL;
  return {h1, h2};
}

inline std::array<uint8_t, 32> tvb_sha256(const void *data, size_t n_bytes,
                                          const char *tag, size_t tag_len) {
  static constexpr uint32_t kRound[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
      0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
      0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
      0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
      0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
      0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
      0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
      0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
      0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
      0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
      0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
      0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
  auto rotr = [](uint32_t x, uint32_t n) noexcept -> uint32_t {
    return (x >> n) | (x << (32u - n));
  };
  uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  auto compress = [&](const uint8_t blk[64]) noexcept {
    uint32_t w[64];
    for (size_t i = 0u; i < 16u; ++i) {
      w[i] = (static_cast<uint32_t>(blk[i * 4u + 0u]) << 24) |
             (static_cast<uint32_t>(blk[i * 4u + 1u]) << 16) |
             (static_cast<uint32_t>(blk[i * 4u + 2u]) << 8) |
             static_cast<uint32_t>(blk[i * 4u + 3u]);
    }
    for (size_t i = 16u; i < 64u; ++i) {
      const uint32_t s0 =
          rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
      const uint32_t s1 =
          rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
      w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (size_t i = 0u; i < 64u; ++i) {
      const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = hh + S1 + ch + kRound[i] + w[i];
      const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  };
  uint8_t buf[64]{};
  size_t buf_len = 0u;
  uint64_t total_bytes = 0u;
  auto update = [&](const uint8_t *p, size_t len) noexcept {
    total_bytes += static_cast<uint64_t>(len);
    if (buf_len > 0u && len > 0u) {
      const size_t take = std::min<size_t>(64u - buf_len, len);
      std::memcpy(buf + buf_len, p, take);
      buf_len += take;
      p += take;
      len -= take;
      if (buf_len == 64u) {
        compress(buf);
        buf_len = 0u;
      }
    }
    while (len >= 64u) {
      compress(p);
      p += 64u;
      len -= 64u;
    }
    if (len > 0u) {
      std::memcpy(buf, p, len);
      buf_len = len;
    }
  };
  if (tag != nullptr && tag_len > 0u) {
    update(reinterpret_cast<const uint8_t *>(tag), tag_len);
  }
  if (data != nullptr && n_bytes > 0u) {
    update(static_cast<const uint8_t *>(data), n_bytes);
  }
  const uint64_t bit_len = total_bytes * 8u;
  buf[buf_len++] = 0x80u;
  if (buf_len > 56u) {
    std::memset(buf + buf_len, 0, 64u - buf_len);
    compress(buf);
    buf_len = 0u;
  }
  std::memset(buf + buf_len, 0, 56u - buf_len);
  for (int i = 0; i < 8; ++i) {
    buf[56 + i] = static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFu);
  }
  compress(buf);
  std::array<uint8_t, 32> out{};
  for (size_t i = 0u; i < 8u; ++i) {
    out[i * 4u + 0u] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
    out[i * 4u + 1u] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
    out[i * 4u + 2u] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
    out[i * 4u + 3u] = static_cast<uint8_t>(h[i] & 0xFFu);
  }
  return out;
}

inline std::string tvb_wgsl_content_hash_hex(const std::string &wgsl_src) {
  static constexpr char kTag[] = "spirv11_compact_v1:";
  const auto [h1, h2] = tvb_dual_fnv_hash(wgsl_src.data(), wgsl_src.size(),
                                          kTag, sizeof(kTag) - 1u);
  std::ostringstream oss;
  oss << std::hex << std::setfill('0') << std::setw(16) << h1 << std::setw(16)
      << h2;
  return oss.str();
}

inline std::vector<uint32_t> compile_wgsl_to_spv_via_naga(
    const std::string &wgsl_src, uint64_t tag_hash) {
#if defined(_WIN32) || defined(__EMSCRIPTEN__)
  (void)wgsl_src;
  (void)tag_hash;
  throw std::runtime_error("runtime naga WGSL compilation unavailable on this platform");
#else
  constexpr uint32_t kSpvMagic = 0x07230203u;
  const std::string base_cache = tvb_shader_cache_dir();
  const std::string spv_cache_dir =
      base_cache.empty() ? std::string() : (base_cache + "/wgsl_spv_cache");
  const std::string spv_cache_path =
      spv_cache_dir.empty()
          ? std::string()
          : (spv_cache_dir + "/" + tvb_wgsl_content_hash_hex(wgsl_src) +
             ".spv");
  if (!spv_cache_path.empty()) {
    std::ifstream ifs(spv_cache_path, std::ios::binary | std::ios::ate);
    if (ifs) {
      const std::streamsize fsize = ifs.tellg();
      if (fsize >= 20 && (fsize % 4) == 0) {
        std::vector<uint32_t> cached(static_cast<size_t>(fsize) / 4u);
        ifs.seekg(0, std::ios::beg);
        if (ifs.read(reinterpret_cast<char *>(cached.data()), fsize) &&
            cached[0] == kSpvMagic) {
          return cached;
        }
      }
    }
  }

  const std::string naga = find_naga_executable();
  if (naga.empty()) {
    throw std::runtime_error(
        "Vulkan runtime ExprVm requires 'naga' CLI in PATH or TVB_WGSL_TOOLS_BIN");
  }
  const char *val_env = std::getenv("TVB_VALIDATE_WGSL");
  const bool do_validate =
      (val_env != nullptr && val_env[0] == '1' && val_env[1] == '\0');
  const char *tmp_env = std::getenv("TMPDIR");
  const std::string tmp_root = (tmp_env != nullptr && tmp_env[0] != '\0')
                                   ? std::string(tmp_env)
                                   : std::string("/tmp");
  std::string dir_tmpl = tmp_root + "/tvb_vk_expr_XXXXXX";
  std::vector<char> dir_buf(dir_tmpl.begin(), dir_tmpl.end());
  dir_buf.push_back('\0');
  const char *made_dir = ::mkdtemp(dir_buf.data());
  if (made_dir == nullptr) {
    throw std::runtime_error("mkdtemp() failed while compiling runtime ExprVm WGSL kernel");
  }
  const std::string tmp_dir(made_dir);
  const std::string base = tmp_dir + "/expr_" + std::to_string(tag_hash);
  const std::string wgsl_path = base + ".wgsl";
  const std::string spv_path = base + ".spv";
  auto cleanup = [&]() {
    ::unlink(wgsl_path.c_str());
    ::unlink(spv_path.c_str());
    ::rmdir(tmp_dir.c_str());
  };
  {
    std::ofstream ofs(wgsl_path, std::ios::binary);
    if (!ofs) {
      cleanup();
      throw std::runtime_error("failed to write temp WGSL file");
    }
    ofs.write(wgsl_src.data(), static_cast<std::streamsize>(wgsl_src.size()));
    if (!ofs) {
      cleanup();
      throw std::runtime_error("failed to flush temp WGSL file");
    }
  }
  const pid_t pid = ::fork();
  if (pid == 0) {
    if (do_validate) {
      ::execl(naga.c_str(), naga.c_str(), "--validate", "63", "--compact",
              "--spirv-version", "1.1", wgsl_path.c_str(), spv_path.c_str(),
              static_cast<char *>(nullptr));
    } else {
      ::execl(naga.c_str(), naga.c_str(), "--compact", "--spirv-version", "1.1",
              wgsl_path.c_str(), spv_path.c_str(),
              static_cast<char *>(nullptr));
    }
    ::_exit(127);
  }
  if (pid < 0) {
    cleanup();
    throw std::runtime_error("fork() failed while launching naga");
  }
  int status = 0;
  pid_t wret = -1;
  while ((wret = ::waitpid(pid, &status, 0)) < 0 && errno == EINTR) {}
  if (wret != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    cleanup();
    throw std::runtime_error("naga failed to compile runtime ExprVm WGSL kernel");
  }
  std::ifstream ifs(spv_path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    cleanup();
    throw std::runtime_error("failed to read compiled SPIR-V output from naga");
  }
  const std::streamsize fsize = ifs.tellg();
  ifs.seekg(0, std::ios::beg);
  if (fsize <= 0 || (fsize % 4) != 0) {
    cleanup();
    throw std::runtime_error("invalid SPIR-V byte size from naga");
  }
  std::vector<uint32_t> words(static_cast<size_t>(fsize) / 4u);
  ifs.read(reinterpret_cast<char *>(words.data()), fsize);
  cleanup();
  words = strip_workgroup_array_stride_spv(std::move(words));
  if (!spv_cache_path.empty() && words.size() >= 5u && words[0] == kSpvMagic) {
    if (tvb_mkdir_p(spv_cache_dir)) {
      (void)tvb_atomic_write_file(
          spv_cache_path, words.data(), words.size() * sizeof(uint32_t));
    }
  }
  return words;
#endif
}

/// @brief Check whether @p net is supported on the Vulkan 1.1 SPIR-V sweep backend.
/// @ingroup tvb_sim
inline bool vulkan_supports_network(const CompiledNetwork &net,
                                    tvb::gpu::GpuContext &gpu_ctx,
                                    std::string *reason_out = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (reason_out) *reason_out = msg;
    return false;
  };
#if defined(__EMSCRIPTEN__)
  (void)net;
  (void)gpu_ctx;
  return fail("core sweep SPIR-V shaders unavailable");
#else
  const bool have_naga = !find_naga_executable().empty();
  for (size_t s = 0; s < net.subnets.size(); ++s) {
    const auto &sn = net.subnets[s];
    if (sn.has_neural_ode) {
      return fail("subnet '" + sn.name +
                  "' uses a neural ODE (not supported on Vulkan GPU sweep)");
    }
    if (sn.custom_kernel != nullptr) {
      return fail("subnet '" + sn.name +
                  "' uses a custom C++/Python kernel");
    }
    if (sn.model_id >= kFirstDynamicCustomModelId) {
      if (sn.expr_program != nullptr ||
          ModelRegistry::instance().find_expr_program(sn.model_id) != nullptr) {
        if (!have_naga) {
          return fail(
              "Vulkan sweep requires 'naga' CLI in PATH (or TVB_WGSL_TOOLS_BIN) "
              "to compile runtime ExprVm models");
        }
        continue;
      }
    }
  }
  auto arch = gpu_ctx.try_shader_archive_ptr();
  if (arch == nullptr || !arch->has_core_sweep_spv()) {
    return fail("core sweep SPIR-V shaders unavailable");
  }
  for (size_t s = 0; s < net.subnets.size(); ++s) {
    const auto &sn = net.subnets[s];
    if (sn.model_id >= kFirstDynamicCustomModelId &&
        (sn.expr_program != nullptr ||
         ModelRegistry::instance().find_expr_program(sn.model_id) != nullptr)) {
      continue;
    }
    if (!arch->has_model_shader_spv(sn.model_id) ||
        tvb::sweep_vk::sweep_model_id_to_pid(sn.model_id) < 0) {
      return fail("no SPIR-V shader for model_id " +
                  std::to_string(sn.model_id) + " on subnet '" + sn.name + "'");
    }
  }
  return true;
#endif
}

/// @brief Check whether @p net is supported on the Vulkan 1.1 SPIR-V sweep backend using the default GPU context.
/// @ingroup tvb_sim
inline bool vulkan_supports_network(const CompiledNetwork &net,
                                    std::string *reason_out = nullptr) {
  return vulkan_supports_network(net, tvb::gpu::GpuContext::default_context(),
                                 reason_out);
}

}  // namespace tvb::ir

#endif  // TVB_SWEEP_VULKAN_BASE_HPP

#if defined(TVB_SWEEP_HAS_PRECOMPUTED) && \
    !defined(TVB_SWEEP_VULKAN_PRECOMPUTED_HPP)
#define TVB_SWEEP_VULKAN_PRECOMPUTED_HPP 1

#include "tvb_gpu_sweep_plan.hpp"

namespace tvb::ir {

/// @brief Check whether @p net and @p cfg can execute on Vulkan using @p gpu_ctx.
/// @ingroup tvb_sim
inline bool vulkan_supports_sweep(const CompiledNetwork &net,
                                  const SweepConfig & /*cfg*/,
                                  tvb::gpu::GpuContext &gpu_ctx,
                                  std::string *reason_out = nullptr) {
  return vulkan_supports_network(net, gpu_ctx, reason_out);
}

/// @brief Check whether @p net and @p cfg can execute on Vulkan using the default GPU context.
/// @ingroup tvb_sim
inline bool vulkan_supports_sweep(const CompiledNetwork &net,
                                  const SweepConfig & /*cfg*/,
                                  std::string *reason_out = nullptr) {
  return vulkan_supports_network(net, reason_out);
}

namespace vulkan_detail {

using ArenaPlan = gpu_sweep::ArenaPlan;

inline constexpr uint32_t kPcStrideBytes = 256u;
inline constexpr uint32_t kUboBytes = 128u;
inline constexpr uint32_t kPcWindowBytes = 64u;
inline constexpr size_t kMinBufferBytes = 64u;
inline constexpr sweep_vk::VkDescriptorType kVkDescriptorTypeUniformBufferDynamic =
    static_cast<sweep_vk::VkDescriptorType>(8);
inline constexpr sweep_vk::VkStructureType kVkStructureTypePipelineCacheCreateInfo =
    static_cast<sweep_vk::VkStructureType>(17);

struct VkPipelineCacheCreateInfoLocal {
  sweep_vk::VkStructureType sType;
  const void *pNext;
  uint32_t flags;
  size_t initialDataSize;
  const void *pInitialData;
};

using PFN_vkCreatePipelineCacheLocal = sweep_vk::VkResult(TVB_SWEEP_VK_PTR *)(
    sweep_vk::VkDevice, const VkPipelineCacheCreateInfoLocal *,
    const sweep_vk::VkAllocationCallbacks *, sweep_vk::VkPipelineCache *);
using PFN_vkDestroyPipelineCacheLocal = void(TVB_SWEEP_VK_PTR *)(
    sweep_vk::VkDevice, sweep_vk::VkPipelineCache,
    const sweep_vk::VkAllocationCallbacks *);
using PFN_vkGetPipelineCacheDataLocal = sweep_vk::VkResult(TVB_SWEEP_VK_PTR *)(
    sweep_vk::VkDevice, sweep_vk::VkPipelineCache, size_t *, void *);

struct VulkanBuffer {
  sweep_vk::VkBuffer buf{};
  sweep_vk::VkDeviceMemory mem{};
  sweep_vk::VkDeviceSize size = 0u;
  bool host_visible = false;
  bool host_coherent = false;
  void *mapped = nullptr;
};

struct VkDeviceFns {
  sweep_vk::PFN_vkDestroyDevice DestroyDevice = nullptr;
  sweep_vk::PFN_vkGetDeviceQueue GetDeviceQueue = nullptr;
  sweep_vk::PFN_vkDeviceWaitIdle DeviceWaitIdle = nullptr;
  sweep_vk::PFN_vkCreateBuffer CreateBuffer = nullptr;
  sweep_vk::PFN_vkDestroyBuffer DestroyBuffer = nullptr;
  sweep_vk::PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements =
      nullptr;
  sweep_vk::PFN_vkAllocateMemory AllocateMemory = nullptr;
  sweep_vk::PFN_vkFreeMemory FreeMemory = nullptr;
  sweep_vk::PFN_vkBindBufferMemory BindBufferMemory = nullptr;
  sweep_vk::PFN_vkMapMemory MapMemory = nullptr;
  sweep_vk::PFN_vkUnmapMemory UnmapMemory = nullptr;
  sweep_vk::PFN_vkFlushMappedMemoryRanges FlushMappedMemoryRanges = nullptr;
  sweep_vk::PFN_vkInvalidateMappedMemoryRanges InvalidateMappedMemoryRanges =
      nullptr;
  sweep_vk::PFN_vkCreateShaderModule CreateShaderModule = nullptr;
  sweep_vk::PFN_vkDestroyShaderModule DestroyShaderModule = nullptr;
  sweep_vk::PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout = nullptr;
  sweep_vk::PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout =
      nullptr;
  sweep_vk::PFN_vkCreatePipelineLayout CreatePipelineLayout = nullptr;
  sweep_vk::PFN_vkDestroyPipelineLayout DestroyPipelineLayout = nullptr;
  sweep_vk::PFN_vkCreateComputePipelines CreateComputePipelines = nullptr;
  sweep_vk::PFN_vkDestroyPipeline DestroyPipeline = nullptr;
  PFN_vkCreatePipelineCacheLocal CreatePipelineCache = nullptr;
  PFN_vkDestroyPipelineCacheLocal DestroyPipelineCache = nullptr;
  PFN_vkGetPipelineCacheDataLocal GetPipelineCacheData = nullptr;
  sweep_vk::PFN_vkCreateDescriptorPool CreateDescriptorPool = nullptr;
  sweep_vk::PFN_vkDestroyDescriptorPool DestroyDescriptorPool = nullptr;
  sweep_vk::PFN_vkAllocateDescriptorSets AllocateDescriptorSets = nullptr;
  sweep_vk::PFN_vkUpdateDescriptorSets UpdateDescriptorSets = nullptr;
  sweep_vk::PFN_vkCreateCommandPool CreateCommandPool = nullptr;
  sweep_vk::PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
  sweep_vk::PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
  sweep_vk::PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
  sweep_vk::PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
  sweep_vk::PFN_vkResetCommandBuffer ResetCommandBuffer = nullptr;
  sweep_vk::PFN_vkCmdBindPipeline CmdBindPipeline = nullptr;
  sweep_vk::PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets = nullptr;
  sweep_vk::PFN_vkCmdDispatch CmdDispatch = nullptr;
  sweep_vk::PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
  sweep_vk::PFN_vkCmdCopyBuffer CmdCopyBuffer = nullptr;
  sweep_vk::PFN_vkCmdFillBuffer CmdFillBuffer = nullptr;
  sweep_vk::PFN_vkCreateFence CreateFence = nullptr;
  sweep_vk::PFN_vkDestroyFence DestroyFence = nullptr;
  sweep_vk::PFN_vkResetFences ResetFences = nullptr;
  sweep_vk::PFN_vkWaitForFences WaitForFences = nullptr;
  sweep_vk::PFN_vkQueueSubmit QueueSubmit = nullptr;

  void load(sweep_vk::PFN_vkGetDeviceProcAddr gdpa, sweep_vk::VkDevice dev) {
    auto get = [&](auto &dst, const char *name) {
      using FnT = std::remove_reference_t<decltype(dst)>;
      dst = reinterpret_cast<FnT>(gdpa(dev, name));
      if (dst == nullptr) {
        throw std::runtime_error(std::string("missing Vulkan device proc ") +
                                 name);
      }
    };
    get(DestroyDevice, "vkDestroyDevice");
    get(GetDeviceQueue, "vkGetDeviceQueue");
    get(DeviceWaitIdle, "vkDeviceWaitIdle");
    get(CreateBuffer, "vkCreateBuffer");
    get(DestroyBuffer, "vkDestroyBuffer");
    get(GetBufferMemoryRequirements, "vkGetBufferMemoryRequirements");
    get(AllocateMemory, "vkAllocateMemory");
    get(FreeMemory, "vkFreeMemory");
    get(BindBufferMemory, "vkBindBufferMemory");
    get(MapMemory, "vkMapMemory");
    get(UnmapMemory, "vkUnmapMemory");
    get(FlushMappedMemoryRanges, "vkFlushMappedMemoryRanges");
    get(InvalidateMappedMemoryRanges, "vkInvalidateMappedMemoryRanges");
    get(CreateShaderModule, "vkCreateShaderModule");
    get(DestroyShaderModule, "vkDestroyShaderModule");
    get(CreateDescriptorSetLayout, "vkCreateDescriptorSetLayout");
    get(DestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout");
    get(CreatePipelineLayout, "vkCreatePipelineLayout");
    get(DestroyPipelineLayout, "vkDestroyPipelineLayout");
    get(CreateComputePipelines, "vkCreateComputePipelines");
    get(DestroyPipeline, "vkDestroyPipeline");
    CreatePipelineCache = reinterpret_cast<PFN_vkCreatePipelineCacheLocal>(
        gdpa(dev, "vkCreatePipelineCache"));
    DestroyPipelineCache = reinterpret_cast<PFN_vkDestroyPipelineCacheLocal>(
        gdpa(dev, "vkDestroyPipelineCache"));
    GetPipelineCacheData = reinterpret_cast<PFN_vkGetPipelineCacheDataLocal>(
        gdpa(dev, "vkGetPipelineCacheData"));
    get(CreateDescriptorPool, "vkCreateDescriptorPool");
    get(DestroyDescriptorPool, "vkDestroyDescriptorPool");
    get(AllocateDescriptorSets, "vkAllocateDescriptorSets");
    get(UpdateDescriptorSets, "vkUpdateDescriptorSets");
    get(CreateCommandPool, "vkCreateCommandPool");
    get(DestroyCommandPool, "vkDestroyCommandPool");
    get(AllocateCommandBuffers, "vkAllocateCommandBuffers");
    get(BeginCommandBuffer, "vkBeginCommandBuffer");
    get(EndCommandBuffer, "vkEndCommandBuffer");
    get(ResetCommandBuffer, "vkResetCommandBuffer");
    get(CmdBindPipeline, "vkCmdBindPipeline");
    get(CmdBindDescriptorSets, "vkCmdBindDescriptorSets");
    get(CmdDispatch, "vkCmdDispatch");
    get(CmdPipelineBarrier, "vkCmdPipelineBarrier");
    get(CmdCopyBuffer, "vkCmdCopyBuffer");
    get(CmdFillBuffer, "vkCmdFillBuffer");
    get(CreateFence, "vkCreateFence");
    get(DestroyFence, "vkDestroyFence");
    get(ResetFences, "vkResetFences");
    get(WaitForFences, "vkWaitForFences");
    get(QueueSubmit, "vkQueueSubmit");
  }
};

struct VkDeviceContext;
class VulkanSweepSession;

struct VkDeviceContext {
  sweep_vk::VkInstance instance = nullptr;
  sweep_vk::VkPhysicalDevice phys = nullptr;
  sweep_vk::VkDevice device = nullptr;
  uint32_t queue_family = 0u;
  sweep_vk::VkQueue queue = nullptr;
  sweep_vk::VkDescriptorSetLayout dsl{};
  sweep_vk::VkPipelineLayout pipe_layout{};
  sweep_vk::VkPipelineCache pipe_cache{};
  std::string pipe_cache_path;
  mutable bool pipe_cache_dirty_ = false;
  std::array<sweep_vk::VkPipeline, gpu_sweep::kNumSweepPipelines> pipelines{};
  std::array<sweep_vk::VkPipeline, tvb::dl_vk::kNumDlPipelines> dl_pipelines{};
  static constexpr size_t kMaxDynVkPipelines = 64u;
  struct DynPipeEntry {
    sweep_vk::VkPipeline pipe{};
    std::list<std::string>::iterator lru_it;
  };
  std::unordered_map<std::string, DynPipeEntry> dyn_pipelines;
  std::list<std::string> dyn_lru;
  mutable std::mutex pipeline_mu;
  std::mutex exec_mu;

  sweep_vk::VkPhysicalDeviceProperties props{};
  sweep_vk::VkPhysicalDeviceMemoryProperties mem_props{};
  bool supports_denorm_ftz_f32 = false;
  sweep_vk::VkLibrary *vk_lib = nullptr;
  VkDeviceFns vk{};
  std::shared_ptr<tvb::gpu::ShaderArchive> shader_archive;
  std::unique_ptr<VulkanSweepSession> sweep_session_;
  std::unique_ptr<VulkanSweepSession> dl_session_;

  sweep_vk::PFN_vkDestroyInstance pfnDestroyInstance = nullptr;
  sweep_vk::PFN_vkEnumeratePhysicalDevices pfnEnumeratePhysicalDevices =
      nullptr;
  sweep_vk::PFN_vkGetPhysicalDeviceProperties pfnGetPhysicalDeviceProperties =
      nullptr;
  sweep_vk::PFN_vkGetPhysicalDeviceMemoryProperties
      pfnGetPhysicalDeviceMemoryProperties = nullptr;
  sweep_vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties
      pfnGetPhysicalDeviceQueueFamilyProperties = nullptr;
  sweep_vk::PFN_vkCreateDevice pfnCreateDevice = nullptr;
  sweep_vk::PFN_vkGetDeviceProcAddr pfnGetDeviceProcAddr = nullptr;

  VkDeviceContext() = default;
  VkDeviceContext(const VkDeviceContext &) = delete;
  VkDeviceContext &operator=(const VkDeviceContext &) = delete;

  inline ~VkDeviceContext();

  // Caller must hold `exec_mu`.
  inline VulkanSweepSession &get_or_create_sweep_session();
  inline VulkanSweepSession &get_or_create_dl_session();

  template <typename Fn>
  Fn load_inst_fn(const char *name) const {
    return reinterpret_cast<Fn>(vk_lib->vkGetInstanceProcAddr(instance, name));
  }

  void init(int device_index,
            std::shared_ptr<tvb::gpu::ShaderArchive> arch = nullptr) {
    shader_archive = std::move(arch);
    vk_lib = &sweep_vk::global_vk_lib();
    if (!vk_lib->load()) {
      throw std::runtime_error("Vulkan loader library not available");
    }
    instance = sweep_vk::create_vk_instance(vk_lib->vkGetInstanceProcAddr);
    if (instance == nullptr) {
      throw std::runtime_error("failed to create Vulkan instance");
    }

    pfnDestroyInstance =
        load_inst_fn<sweep_vk::PFN_vkDestroyInstance>("vkDestroyInstance");
    pfnEnumeratePhysicalDevices =
        load_inst_fn<sweep_vk::PFN_vkEnumeratePhysicalDevices>(
            "vkEnumeratePhysicalDevices");
    pfnGetPhysicalDeviceProperties =
        load_inst_fn<sweep_vk::PFN_vkGetPhysicalDeviceProperties>(
            "vkGetPhysicalDeviceProperties");
    pfnGetPhysicalDeviceMemoryProperties =
        load_inst_fn<sweep_vk::PFN_vkGetPhysicalDeviceMemoryProperties>(
            "vkGetPhysicalDeviceMemoryProperties");
    pfnGetPhysicalDeviceQueueFamilyProperties =
        load_inst_fn<sweep_vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            "vkGetPhysicalDeviceQueueFamilyProperties");
    pfnCreateDevice =
        load_inst_fn<sweep_vk::PFN_vkCreateDevice>("vkCreateDevice");
    pfnGetDeviceProcAddr =
        load_inst_fn<sweep_vk::PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");

    if (!pfnEnumeratePhysicalDevices || !pfnGetPhysicalDeviceProperties ||
        !pfnGetPhysicalDeviceMemoryProperties ||
        !pfnGetPhysicalDeviceQueueFamilyProperties || !pfnCreateDevice ||
        !pfnGetDeviceProcAddr) {
      throw std::runtime_error(
          "Vulkan instance missing required physical device entry points");
    }

    uint32_t dev_count = 0u;
    sweep_vk::check_vk(
        pfnEnumeratePhysicalDevices(instance, &dev_count, nullptr),
        "vkEnumeratePhysicalDevices(count)");
    if (dev_count == 0u) {
      throw std::runtime_error("no Vulkan physical devices found");
    }
    if (device_index < 0 || static_cast<uint32_t>(device_index) >= dev_count) {
      throw std::runtime_error("invalid Vulkan physical device index " +
                               std::to_string(device_index));
    }
    std::vector<sweep_vk::VkPhysicalDevice> phys_list(dev_count);
    sweep_vk::check_vk(
        pfnEnumeratePhysicalDevices(instance, &dev_count, phys_list.data()),
        "vkEnumeratePhysicalDevices(list)");
    phys = phys_list[static_cast<size_t>(device_index)];

    pfnGetPhysicalDeviceProperties(phys, &props);
    pfnGetPhysicalDeviceMemoryProperties(phys, &mem_props);

    // Query Vulkan 1.2 shaderDenormFlushToZeroFloat32 via vkGetPhysicalDeviceProperties2.
    supports_denorm_ftz_f32 = false;
    if (props.apiVersion >= ((1u << 22u) | (2u << 12u))) {
      auto pfnProps2 = load_inst_fn<sweep_vk::PFN_vkGetPhysicalDeviceProperties2>(
          "vkGetPhysicalDeviceProperties2");
      if (pfnProps2 != nullptr) {
        struct LocalFloatControlsProps {
          uint32_t sType;
          void *pNext;
          uint32_t denormBehaviorIndependence;
          uint32_t roundingModeIndependence;
          uint32_t shaderSignedZeroInfNanPreserveFloat16;
          uint32_t shaderSignedZeroInfNanPreserveFloat32;
          uint32_t shaderSignedZeroInfNanPreserveFloat64;
          uint32_t shaderDenormPreserveFloat16;
          uint32_t shaderDenormPreserveFloat32;
          uint32_t shaderDenormPreserveFloat64;
          uint32_t shaderDenormFlushToZeroFloat16;
          uint32_t shaderDenormFlushToZeroFloat32;
          uint32_t shaderDenormFlushToZeroFloat64;
          uint32_t shaderRoundingModeRTEFloat16;
          uint32_t shaderRoundingModeRTEFloat32;
          uint32_t shaderRoundingModeRTEFloat64;
          uint32_t shaderRoundingModeRTZFloat16;
          uint32_t shaderRoundingModeRTZFloat32;
          uint32_t shaderRoundingModeRTZFloat64;
        };
        constexpr uint32_t kSTypeFloatControls = 1000197000u;
        constexpr uint32_t kSTypeProps2 = 1000059001u;
        LocalFloatControlsProps fc{};
        fc.sType = kSTypeFloatControls;
        sweep_vk::VkPhysicalDeviceProperties2 p2{};
        p2.sType = static_cast<decltype(p2.sType)>(kSTypeProps2);
        p2.pNext = &fc;
        pfnProps2(phys, &p2);
        supports_denorm_ftz_f32 = (fc.shaderDenormFlushToZeroFloat32 != 0u);
      }
    }

    if (props.limits.minUniformBufferOffsetAlignment > kPcStrideBytes) {
      throw std::runtime_error(
          "Vulkan device '" + std::string(props.deviceName) +
          "' minUniformBufferOffsetAlignment (" +
          std::to_string(props.limits.minUniformBufferOffsetAlignment) +
          ") exceeds 256-byte dynamic PushConstants stride");
    }

    uint32_t qf_count = 0u;
    pfnGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
    std::vector<sweep_vk::VkQueueFamilyProperties> qfs(qf_count);
    pfnGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
    bool found_qf = false;
    for (uint32_t i = 0u; i < qf_count; ++i) {
      if (qfs[i].queueCount > 0u &&
          (qfs[i].queueFlags & sweep_vk::VK_QUEUE_COMPUTE_BIT) != 0u) {
        queue_family = i;
        found_qf = true;
        break;
      }
    }
    if (!found_qf) {
      throw std::runtime_error(
          "Vulkan device has no compute-capable queue family");
    }

    const float q_prio = 1.0f;
    sweep_vk::VkDeviceQueueCreateInfo qci{};
    qci.sType = sweep_vk::VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queue_family;
    qci.queueCount = 1u;
    qci.pQueuePriorities = &q_prio;

    sweep_vk::VkPhysicalDeviceFeatures enabled_feats{};
    sweep_vk::VkDeviceCreateInfo dci{};
    dci.sType = sweep_vk::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &qci;
    dci.pEnabledFeatures = &enabled_feats;

    sweep_vk::check_vk(pfnCreateDevice(phys, &dci, nullptr, &device),
                       "vkCreateDevice");
    vk.load(pfnGetDeviceProcAddr, device);

    vk.GetDeviceQueue(device, queue_family, 0u, &queue);

    // 7-binding ABI matching tvb_arena.wgsl:
    //   0..4: STORAGE_BUFFER (static, sim, mf, out, flags)
    //   5:    UNIFORM_BUFFER (DirectoryUbo, 128 B)
    //   6:    UNIFORM_BUFFER_DYNAMIC (PushConstants, 64 B window at 256 B slots)
    std::array<sweep_vk::VkDescriptorSetLayoutBinding, 7> bindings{};
    for (uint32_t b = 0u; b < 5u; ++b) {
      bindings[b].binding = b;
      bindings[b].descriptorType = sweep_vk::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bindings[b].descriptorCount = 1u;
      bindings[b].stageFlags = sweep_vk::VK_SHADER_STAGE_COMPUTE_BIT;
    }
    bindings[5].binding = 5u;
    bindings[5].descriptorType = sweep_vk::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[5].descriptorCount = 1u;
    bindings[5].stageFlags = sweep_vk::VK_SHADER_STAGE_COMPUTE_BIT;

    bindings[6].binding = 6u;
    bindings[6].descriptorType = kVkDescriptorTypeUniformBufferDynamic;
    bindings[6].descriptorCount = 1u;
    bindings[6].stageFlags = sweep_vk::VK_SHADER_STAGE_COMPUTE_BIT;

    sweep_vk::VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType =
        sweep_vk::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = static_cast<uint32_t>(bindings.size());
    dslci.pBindings = bindings.data();
    sweep_vk::check_vk(
        vk.CreateDescriptorSetLayout(device, &dslci, nullptr, &dsl),
        "vkCreateDescriptorSetLayout");

    sweep_vk::VkPipelineLayoutCreateInfo plci{};
    plci.sType = sweep_vk::VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 0u;
    plci.pPushConstantRanges = nullptr;
    sweep_vk::check_vk(
        vk.CreatePipelineLayout(device, &plci, nullptr, &pipe_layout),
        "vkCreatePipelineLayout");

    load_pipeline_cache();
  }

  void load_pipeline_cache() {
    if (!vk.CreatePipelineCache) return;
    const std::string base_dir = tvb_shader_cache_dir();
    std::vector<uint8_t> init_data;
    if (!base_dir.empty()) {
      std::ostringstream oss;
      oss << base_dir << "/vk_pipeline_cache_" << std::hex << std::setfill('0')
          << std::setw(8) << props.vendorID << "_" << std::setw(8)
          << props.deviceID << ".bin";
      pipe_cache_path = oss.str();
      std::ifstream ifs(pipe_cache_path, std::ios::binary | std::ios::ate);
      if (ifs) {
        const std::streamsize fsize = ifs.tellg();
        if (fsize >= 32) {
          std::vector<uint8_t> blob(static_cast<size_t>(fsize));
          ifs.seekg(0, std::ios::beg);
          if (ifs.read(reinterpret_cast<char *>(blob.data()), fsize)) {
            uint32_t hdr_size = 0u, hdr_ver = 0u, vid = 0u, did = 0u;
            std::memcpy(&hdr_size, blob.data() + 0u, 4u);
            std::memcpy(&hdr_ver, blob.data() + 4u, 4u);
            std::memcpy(&vid, blob.data() + 8u, 4u);
            std::memcpy(&did, blob.data() + 12u, 4u);
            if (hdr_size >= 32u && hdr_ver == 1u && vid == props.vendorID &&
                did == props.deviceID &&
                std::memcmp(blob.data() + 16u, props.pipelineCacheUUID,
                            sweep_vk::kUuidSize) == 0) {
              init_data = std::move(blob);
            }
          }
        }
      }
    }
    VkPipelineCacheCreateInfoLocal pcci{};
    pcci.sType = kVkStructureTypePipelineCacheCreateInfo;
    pcci.initialDataSize = init_data.size();
    pcci.pInitialData = init_data.empty() ? nullptr : init_data.data();
    if (vk.CreatePipelineCache(device, &pcci, nullptr, &pipe_cache) !=
        sweep_vk::VK_SUCCESS) {
      // Retry empty cache if driver rejected stale binary blob.
      pipe_cache = sweep_vk::VkPipelineCache{};
      if (!init_data.empty()) {
        pcci.initialDataSize = 0u;
        pcci.pInitialData = nullptr;
        (void)vk.CreatePipelineCache(device, &pcci, nullptr, &pipe_cache);
      }
    }
  }

  // Caller should hold `pipeline_mu`.
  void save_pipeline_cache_locked() const {
    if (pipe_cache == sweep_vk::VkPipelineCache{} || !vk.GetPipelineCacheData ||
        pipe_cache_path.empty()) {
      return;
    }
    size_t sz = 0u;
    if (vk.GetPipelineCacheData(device, pipe_cache, &sz, nullptr) !=
            sweep_vk::VK_SUCCESS ||
        sz < 32u) {
      return;
    }
    std::vector<uint8_t> blob(sz);
    if (vk.GetPipelineCacheData(device, pipe_cache, &sz, blob.data()) !=
            sweep_vk::VK_SUCCESS ||
        sz < 32u) {
      return;
    }
    const std::string base_dir = tvb_shader_cache_dir();
    if (base_dir.empty() || !tvb_mkdir_p(base_dir)) return;
    (void)tvb_atomic_write_file(pipe_cache_path, blob.data(), sz);
    pipe_cache_dirty_ = false;
  }

  void flush_pipeline_cache_if_dirty() const {
    std::lock_guard<std::mutex> lk(pipeline_mu);
    if (pipe_cache_dirty_) {
      save_pipeline_cache_locked();
    }
  }

  uint32_t find_memory_type(uint32_t type_bits,
                            sweep_vk::VkMemoryPropertyFlags required,
                            sweep_vk::VkMemoryPropertyFlags preferred) const {
    uint32_t fallback = UINT32_MAX;
    const sweep_vk::VkMemoryPropertyFlags both = required | preferred;
    for (uint32_t i = 0u; i < mem_props.memoryTypeCount; ++i) {
      if ((type_bits & (1u << i)) == 0u) continue;
      const auto flags = mem_props.memoryTypes[i].propertyFlags;
      if ((flags & both) == both) return i;
      if (fallback == UINT32_MAX && (flags & required) == required) {
        fallback = i;
      }
    }
    return fallback;
  }

  VulkanBuffer create_buffer(sweep_vk::VkDeviceSize bytes,
                             sweep_vk::VkBufferUsageFlags usage,
                             sweep_vk::VkMemoryPropertyFlags req_props,
                             sweep_vk::VkMemoryPropertyFlags pref_props,
                             bool map_persistent) const {
    const sweep_vk::VkDeviceSize alloc_bytes =
        std::max<sweep_vk::VkDeviceSize>(bytes, kMinBufferBytes);

    VulkanBuffer out{};
    out.size = alloc_bytes;

    sweep_vk::VkBufferCreateInfo bci{};
    bci.sType = sweep_vk::VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = alloc_bytes;
    bci.usage = usage;
    bci.sharingMode = sweep_vk::VK_SHARING_MODE_EXCLUSIVE;
    sweep_vk::check_vk(vk.CreateBuffer(device, &bci, nullptr, &out.buf),
                       "vkCreateBuffer");

    sweep_vk::VkMemoryRequirements mem_req{};
    vk.GetBufferMemoryRequirements(device, out.buf, &mem_req);
    const uint32_t mem_idx =
        find_memory_type(mem_req.memoryTypeBits, req_props, pref_props);
    if (mem_idx == UINT32_MAX) {
      vk.DestroyBuffer(device, out.buf, nullptr);
      throw std::runtime_error("no suitable Vulkan memory type for buffer");
    }
    const auto chosen_flags = mem_props.memoryTypes[mem_idx].propertyFlags;
    out.host_visible =
        (chosen_flags & sweep_vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u;
    out.host_coherent =
        (chosen_flags & sweep_vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0u;

    sweep_vk::VkMemoryAllocateInfo mai{};
    mai.sType = sweep_vk::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mem_req.size;
    mai.memoryTypeIndex = mem_idx;
    if (vk.AllocateMemory(device, &mai, nullptr, &out.mem) !=
        sweep_vk::VK_SUCCESS) {
      vk.DestroyBuffer(device, out.buf, nullptr);
      throw std::runtime_error("vkAllocateMemory failed (" +
                               std::to_string(mem_req.size) + " bytes)");
    }
    if (vk.BindBufferMemory(device, out.buf, out.mem, 0u) !=
        sweep_vk::VK_SUCCESS) {
      vk.FreeMemory(device, out.mem, nullptr);
      vk.DestroyBuffer(device, out.buf, nullptr);
      throw std::runtime_error("vkBindBufferMemory failed");
    }
    if (map_persistent && out.host_visible) {
      const sweep_vk::VkResult mr = vk.MapMemory(
          device, out.mem, 0u, sweep_vk::kWholeSize, 0u, &out.mapped);
      if (mr != sweep_vk::VK_SUCCESS) {
        out.mapped = nullptr;
        destroy_buffer(out);
        sweep_vk::check_vk(mr, "vkMapMemory");
      }
    }
    return out;
  }

  void destroy_buffer(VulkanBuffer &b) const {
    if (b.mapped != nullptr && b.mem != sweep_vk::VkDeviceMemory{}) {
      vk.UnmapMemory(device, b.mem);
      b.mapped = nullptr;
    }
    if (b.buf != sweep_vk::VkBuffer{}) {
      vk.DestroyBuffer(device, b.buf, nullptr);
      b.buf = sweep_vk::VkBuffer{};
    }
    if (b.mem != sweep_vk::VkDeviceMemory{}) {
      vk.FreeMemory(device, b.mem, nullptr);
      b.mem = sweep_vk::VkDeviceMemory{};
    }
    b.size = 0u;
    b.host_visible = false;
    b.host_coherent = false;
  }

  void flush_buffer(const VulkanBuffer &b) const {
    if (!b.host_visible || b.host_coherent || b.mapped == nullptr) return;
    sweep_vk::VkMappedMemoryRange rng{};
    rng.sType = sweep_vk::VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    rng.memory = b.mem;
    rng.offset = 0u;
    rng.size = sweep_vk::kWholeSize;
    sweep_vk::check_vk(vk.FlushMappedMemoryRanges(device, 1u, &rng),
                       "vkFlushMappedMemoryRanges");
  }

  void invalidate_buffer(const VulkanBuffer &b) const {
    if (!b.host_visible || b.host_coherent || b.mapped == nullptr) return;
    sweep_vk::VkMappedMemoryRange rng{};
    rng.sType = sweep_vk::VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    rng.memory = b.mem;
    rng.offset = 0u;
    rng.size = sweep_vk::kWholeSize;
    sweep_vk::check_vk(vk.InvalidateMappedMemoryRanges(device, 1u, &rng),
                       "vkInvalidateMappedMemoryRanges");
  }

  template <typename SpanT>
  sweep_vk::VkPipeline compile_compute_pipeline(const SpanT &spv,
                                                const char *kind,
                                                uint32_t pid) {
    if (spv.words == nullptr || spv.word_count == 0u) {
      throw std::runtime_error(std::string("missing SPIR-V blob for ") + kind +
                               " pipeline pid " + std::to_string(pid));
    }

    std::vector<uint32_t> ftz_patched;
    const uint32_t *code_words = spv.words;
    size_t code_count = spv.word_count;
    if (supports_denorm_ftz_f32) {
      bool injected = false;
      ftz_patched = inject_denorm_ftz_f32_spv(spv.words, spv.word_count, injected);
      if (injected && !ftz_patched.empty()) {
        code_words = ftz_patched.data();
        code_count = ftz_patched.size();
      }
    }

    sweep_vk::VkShaderModuleCreateInfo smci{};
    smci.sType = sweep_vk::VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = code_count * sizeof(uint32_t);
    smci.pCode = code_words;
    sweep_vk::VkShaderModule mod{};
    sweep_vk::check_vk(vk.CreateShaderModule(device, &smci, nullptr, &mod),
                       "vkCreateShaderModule");

    sweep_vk::VkComputePipelineCreateInfo cpci{};
    cpci.sType = sweep_vk::VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType =
        sweep_vk::VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = sweep_vk::VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName = "main";
    cpci.layout = pipe_layout;

    sweep_vk::VkPipeline pipe{};
    const sweep_vk::VkResult pr =
        vk.CreateComputePipelines(device, pipe_cache, 1u, &cpci, nullptr, &pipe);
    vk.DestroyShaderModule(device, mod, nullptr);
    sweep_vk::check_vk(pr, "vkCreateComputePipelines");
    return pipe;
  }

  void ensure_pipelines(uint64_t used_pids_mask) {
    std::lock_guard<std::mutex> lk(pipeline_mu);
    std::shared_ptr<tvb::gpu::ShaderArchive> arch = shader_archive;
    bool compiled_any = false;
    for (uint32_t pid = 0u; pid < gpu_sweep::kNumSweepPipelines; ++pid) {
      if (((used_pids_mask >> pid) & 1ULL) == 0ULL) continue;
      if (pipelines[pid] != sweep_vk::VkPipeline{}) continue;
      if (arch == nullptr) {
        arch = tvb::gpu::ShaderArchive::try_default_archive();
      }
      const tvb::gpu::ArchiveSpvSpan spv =
          (arch != nullptr) ? arch->lookup_sweep_spv(pid)
                            : tvb::gpu::ArchiveSpvSpan{};
      pipelines[pid] = compile_compute_pipeline(spv, "sweep", pid);
      compiled_any = true;
    }
    if (compiled_any) pipe_cache_dirty_ = true;
  }

  void ensure_dynamic_pipelines(
      const std::vector<gpu_sweep::DynamicExprModelInfo> &dyn_models,
      std::vector<sweep_vk::VkPipeline> &dyn_pipes_out) {
    dyn_pipes_out.clear();
    if (dyn_models.empty()) return;
    std::lock_guard<std::mutex> lk(pipeline_mu);
    auto make_key = [](const gpu_sweep::DynamicExprModelInfo &dm) {
      return std::to_string(dm.n_svar) + ":" + std::to_string(dm.n_cvar) + ":" +
             std::to_string(dm.n_parm) + ":" + std::to_string(dm.n_lc_channels) +
             ":" + std::to_string(dm.program_hash) + ":" +
             (dm.use_ds64 ? "ds64" : "f32");
    };
    std::unordered_set<std::string> in_batch;
    in_batch.reserve(dyn_models.size());
    for (const auto &dm : dyn_models) in_batch.insert(make_key(dm));

    bool compiled_any = false;
    for (const auto &dm : dyn_models) {
      if (dm.pid < gpu_sweep::kNumSweepPipelines) {
        throw std::runtime_error("invalid dynamic ExprVm Vulkan pipeline pid " +
                                 std::to_string(dm.pid));
      }
      const size_t dyn_idx =
          static_cast<size_t>(dm.pid - gpu_sweep::kNumSweepPipelines);
      if (dyn_idx >= dyn_pipes_out.size()) {
        dyn_pipes_out.resize(dyn_idx + 1u, sweep_vk::VkPipeline{});
      }
      // Content-addressed key (independent of registry model_id counter).
      const std::string key = make_key(dm);
      auto it = dyn_pipelines.find(key);
      if (it == dyn_pipelines.end() ||
          it->second.pipe == sweep_vk::VkPipeline{}) {
        const auto expr_prog =
            dm.expr_program
                ? dm.expr_program
                : ModelRegistry::instance().find_expr_program(dm.model_id);
        if (expr_prog == nullptr) {
          throw std::runtime_error("dynamic ExprVm model_id " +
                                   std::to_string(dm.model_id) +
                                   " missing ExprProgram for Vulkan compilation");
        }
        const std::string wgsl_src = expr_prog->emit_wgsl_sweep_kernel(
            dm.n_svar, dm.n_cvar, dm.n_parm, dm.n_lc_channels, dm.use_ds64);
        const std::vector<uint32_t> spv_words =
            compile_wgsl_to_spv_via_naga(wgsl_src, dm.program_hash);
        tvb::gpu::ArchiveSpvSpan span{spv_words.data(), spv_words.size()};
        sweep_vk::VkPipeline pipe =
            compile_compute_pipeline(span, "dynamic_expr_sweep", dm.pid);
        compiled_any = true;
        if (it != dyn_pipelines.end()) {
          it->second.pipe = pipe;
          dyn_lru.splice(dyn_lru.end(), dyn_lru, it->second.lru_it);
        } else {
          // Evict only entries NOT needed by the active batch to prevent UAF.
          if (dyn_pipelines.size() >= kMaxDynVkPipelines) {
            for (auto lru_it = dyn_lru.begin(); lru_it != dyn_lru.end();) {
              if (in_batch.count(*lru_it) > 0u) {
                ++lru_it;
                continue;
              }
              auto old_it = dyn_pipelines.find(*lru_it);
              if (old_it != dyn_pipelines.end()) {
                if (old_it->second.pipe != sweep_vk::VkPipeline{} &&
                    vk.DestroyPipeline) {
                  vk.DestroyPipeline(device, old_it->second.pipe, nullptr);
                }
                dyn_pipelines.erase(old_it);
              }
              lru_it = dyn_lru.erase(lru_it);
              if (dyn_pipelines.size() < kMaxDynVkPipelines) break;
            }
          }
          dyn_lru.push_back(key);
          auto lru_it = std::prev(dyn_lru.end());
          it = dyn_pipelines.emplace(key, DynPipeEntry{pipe, lru_it}).first;
        }
      } else {
        // Touch LRU entry on cache hit.
        dyn_lru.splice(dyn_lru.end(), dyn_lru, it->second.lru_it);
      }
      dyn_pipes_out[dyn_idx] = it->second.pipe;
    }
    if (compiled_any) pipe_cache_dirty_ = true;
  }

  void ensure_dl_pipelines(uint32_t used_dl_mask) {
    std::lock_guard<std::mutex> lk(pipeline_mu);
    std::shared_ptr<tvb::gpu::ShaderArchive> arch = shader_archive;
    bool compiled_any = false;
    for (uint32_t pid = 0u; pid < tvb::dl_vk::kNumDlPipelines; ++pid) {
      if (((used_dl_mask >> pid) & 1u) == 0u) continue;
      if (dl_pipelines[pid] != sweep_vk::VkPipeline{}) continue;
      if (arch == nullptr) {
        arch = tvb::gpu::ShaderArchive::try_default_archive();
      }
      const tvb::gpu::ArchiveSpvSpan spv =
          (arch != nullptr) ? arch->lookup_dl_spv(pid)
                            : tvb::gpu::ArchiveSpvSpan{};
      dl_pipelines[pid] = compile_compute_pipeline(spv, "DL", pid);
      compiled_any = true;
    }
    if (compiled_any) pipe_cache_dirty_ = true;
  }

  uint64_t device_local_bytes() const {
    uint64_t total = 0u;
    for (uint32_t i = 0u; i < mem_props.memoryHeapCount; ++i) {
      if ((mem_props.memoryHeaps[i].flags &
           sweep_vk::VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0u) {
        total += static_cast<uint64_t>(mem_props.memoryHeaps[i].size);
      }
    }
    return total;
  }

  uint64_t max_ssbo_range() const {
    return static_cast<uint64_t>(props.limits.maxStorageBufferRange);
  }

  uint64_t max_alloc_size() const {
    const uint64_t dl = device_local_bytes();
    return dl > 0u ? dl : max_ssbo_range();
  }
};

class VulkanSweepSession {
 public:
  explicit VulkanSweepSession(VkDeviceContext &ctx) : ctx_(ctx) { init(); }

  explicit VulkanSweepSession(std::shared_ptr<VkDeviceContext> ctx_owner)
      : ctx_owner_(std::move(ctx_owner)), ctx_(*ctx_owner_) {
    init();
  }

 private:
  static constexpr size_t kMaxInFlight = 3u;

  void init() {
    try {
      sweep_vk::VkDescriptorPoolSize pool_sizes[3]{};
      pool_sizes[0].type = sweep_vk::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      pool_sizes[0].descriptorCount = static_cast<uint32_t>(5u * kMaxInFlight);
      pool_sizes[1].type = sweep_vk::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
      pool_sizes[1].descriptorCount = static_cast<uint32_t>(kMaxInFlight);
      pool_sizes[2].type = kVkDescriptorTypeUniformBufferDynamic;
      pool_sizes[2].descriptorCount = static_cast<uint32_t>(kMaxInFlight);

      sweep_vk::VkDescriptorPoolCreateInfo dpci{};
      dpci.sType = sweep_vk::VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
      dpci.maxSets = static_cast<uint32_t>(kMaxInFlight);
      dpci.poolSizeCount = 3u;
      dpci.pPoolSizes = pool_sizes;
      sweep_vk::check_vk(
          ctx_.vk.CreateDescriptorPool(ctx_.device, &dpci, nullptr, &desc_pool_),
          "vkCreateDescriptorPool");

      std::array<sweep_vk::VkDescriptorSetLayout, kMaxInFlight> dsls{};
      dsls.fill(ctx_.dsl);
      sweep_vk::VkDescriptorSetAllocateInfo dsai{};
      dsai.sType = sweep_vk::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
      dsai.descriptorPool = desc_pool_;
      dsai.descriptorSetCount = static_cast<uint32_t>(kMaxInFlight);
      dsai.pSetLayouts = dsls.data();
      sweep_vk::check_vk(ctx_.vk.AllocateDescriptorSets(ctx_.device, &dsai,
                                                        desc_sets_.data()),
                         "vkAllocateDescriptorSets");

      sweep_vk::VkCommandPoolCreateInfo cpci{};
      cpci.sType = sweep_vk::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
      cpci.flags = sweep_vk::VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
      cpci.queueFamilyIndex = ctx_.queue_family;
      sweep_vk::check_vk(
          ctx_.vk.CreateCommandPool(ctx_.device, &cpci, nullptr, &cmd_pool_),
          "vkCreateCommandPool");

      sweep_vk::VkCommandBufferAllocateInfo cbai{};
      cbai.sType = sweep_vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
      cbai.commandPool = cmd_pool_;
      cbai.level = sweep_vk::VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cbai.commandBufferCount = static_cast<uint32_t>(kMaxInFlight);
      sweep_vk::check_vk(ctx_.vk.AllocateCommandBuffers(ctx_.device, &cbai,
                                                        cmd_bufs_.data()),
                         "vkAllocateCommandBuffers");

      sweep_vk::VkFenceCreateInfo fci{};
      fci.sType = sweep_vk::VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
      for (size_t s = 0u; s < kMaxInFlight; ++s) {
        sweep_vk::check_vk(
            ctx_.vk.CreateFence(ctx_.device, &fci, nullptr, &fences_[s]),
            "vkCreateFence");
      }

      ubo_dev_ = ctx_.create_buffer(
          kUboBytes,
          sweep_vk::VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
              sweep_vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          sweep_vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, false);

      const sweep_vk::VkDeviceSize pc_bytes =
          static_cast<sweep_vk::VkDeviceSize>(gpu_sweep::kMaxCmdsPerChunk) *
          kPcStrideBytes;
      const sweep_vk::VkBufferUsageFlags pc_usage =
          sweep_vk::VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
          sweep_vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      for (size_t s = 0u; s < kMaxInFlight; ++s) {
        try {
          pc_devs_[s] = ctx_.create_buffer(
              pc_bytes, pc_usage,
              sweep_vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                  sweep_vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
              sweep_vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        } catch (const std::exception &) {
          pc_devs_[s] = ctx_.create_buffer(
              pc_bytes, pc_usage, sweep_vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
              0u, false);
          pc_stages_[s] = ctx_.create_buffer(
              pc_bytes, sweep_vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
              sweep_vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                  sweep_vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
              0u, true);
        }
      }
    } catch (...) {
      cleanup();
      throw;
    }
  }

 public:
  VulkanSweepSession(const VulkanSweepSession &) = delete;
  VulkanSweepSession &operator=(const VulkanSweepSession &) = delete;

  void cleanup() noexcept {
    if (ctx_.device != nullptr) {
      if (ctx_.vk.DeviceWaitIdle) ctx_.vk.DeviceWaitIdle(ctx_.device);
      for (size_t s = 0u; s < kMaxInFlight; ++s) {
        if (fences_[s] != sweep_vk::VkFence{} && ctx_.vk.DestroyFence) {
          ctx_.vk.DestroyFence(ctx_.device, fences_[s], nullptr);
          fences_[s] = sweep_vk::VkFence{};
        }
        inflight_[s] = false;
      }
      if (desc_pool_ != sweep_vk::VkDescriptorPool{} &&
          ctx_.vk.DestroyDescriptorPool) {
        ctx_.vk.DestroyDescriptorPool(ctx_.device, desc_pool_, nullptr);
        desc_pool_ = sweep_vk::VkDescriptorPool{};
      }
      if (cmd_pool_ != sweep_vk::VkCommandPool{} &&
          ctx_.vk.DestroyCommandPool) {
        ctx_.vk.DestroyCommandPool(ctx_.device, cmd_pool_, nullptr);
        cmd_pool_ = sweep_vk::VkCommandPool{};
        cmd_bufs_.fill(nullptr);
      }
      ctx_.destroy_buffer(static_dev_);
      ctx_.destroy_buffer(sim_dev_);
      ctx_.destroy_buffer(mf_dev_);
      ctx_.destroy_buffer(out_dev_);
      ctx_.destroy_buffer(flags_dev_);
      ctx_.destroy_buffer(ubo_dev_);
      for (size_t s = 0u; s < kMaxInFlight; ++s) {
        ctx_.destroy_buffer(pc_devs_[s]);
        ctx_.destroy_buffer(pc_stages_[s]);
      }
      ctx_.destroy_buffer(upload_stage_);
      ctx_.destroy_buffer(read_stage_[0]);
      ctx_.destroy_buffer(read_stage_[1]);
    }
  }

  ~VulkanSweepSession() { cleanup(); }

  void run_batch(const gpu_sweep::ArenaPlan &ap,
                 const gpu_sweep::GpuPreparedBatchPlan &bp,
                 uint32_t *out_dst, uint32_t *flags_dst, uint32_t *mf_dst,
                 const std::function<void()> &check_interrupt_cb,
                 bool is_dl = false, uint32_t used_dl_mask = 0u) {
    run_batch_impl(ap, bp, out_dst, flags_dst, mf_dst, {},
                   check_interrupt_cb, is_dl, used_dl_mask);
  }

  using DirectScatterFn = std::function<void(
      const uint32_t *out_src, const uint32_t *flags_src,
      const uint32_t *mf_src, size_t mf_src_base_word)>;

  struct DeferredReadback {
    size_t rslot = 0u;
    size_t read_out_off = 0u;
    size_t out_bytes = 0u;
    size_t read_flags_off = 0u;
    size_t flags_read_bytes = 0u;
    size_t read_mf_off = 0u;
    size_t mf_read_bytes = 0u;
    size_t mf_read_off_words = 0u;
    bool valid = false;
  };

  void run_batch_and_scatter(const gpu_sweep::ArenaPlan &ap,
                             const gpu_sweep::GpuPreparedBatchPlan &bp,
                             const DirectScatterFn &scatter_fn,
                             const std::function<void()> &check_interrupt_cb) {
    run_batch_impl(ap, bp, nullptr, nullptr, nullptr, scatter_fn,
                   check_interrupt_cb, /*is_dl=*/false, /*used_dl_mask=*/0u);
  }

  /// @brief Submit a batch asynchronously targeting the next ping-pong read staging slot.
  /// Waits for any prior in-flight GPU work before reusing device buffers, so the
  /// caller may safely read the *previously* returned `DeferredReadback`'s staging slot
  /// on CPU concurrently while this batch executes on the GPU.
  DeferredReadback submit_batch_async_readback(
      const gpu_sweep::ArenaPlan &ap,
      const gpu_sweep::GpuPreparedBatchPlan &bp,
      const std::function<void()> &check_interrupt_cb) {
    wait_all_inflight();
    const size_t rslot = active_read_slot_;
    active_read_slot_ ^= 1u;
    DeferredReadback rb{};
    if (bp.chunks.empty()) {
      return rb;
    }
    rb = submit_batch_chunks(ap, bp, /*out_dst=*/nullptr, /*flags_dst=*/nullptr,
                             /*want_flags=*/true, /*is_dl=*/false,
                             /*used_dl_mask=*/0u, rslot, check_interrupt_cb);
    ctx_.flush_pipeline_cache_if_dirty();
    return rb;
  }

  /// @brief Wait for the batch owning @p rb (when @p wait_inflight is true)
  /// and scatter directly from its staging slot.
  /// Pass @p wait_inflight = false only immediately after
  /// submit_batch_async_readback() has synchronized prior work before
  /// dispatching the next batch into the alternate staging slot.
  void finish_deferred_readback(const DeferredReadback &rb,
                                const DirectScatterFn &scatter_fn,
                                bool wait_inflight = true) {
    if (!rb.valid) {
      if (scatter_fn) scatter_fn(nullptr, nullptr, nullptr, 0u);
      return;
    }
    if (wait_inflight) wait_all_inflight();
    ctx_.invalidate_buffer(read_stage_[rb.rslot]);
    const auto *rd_ptr = static_cast<const uint8_t *>(read_stage_[rb.rslot].mapped);
    if (scatter_fn) {
      const uint32_t *out_src =
          (rb.out_bytes > 0u)
              ? reinterpret_cast<const uint32_t *>(rd_ptr + rb.read_out_off)
              : nullptr;
      const uint32_t *flags_src =
          (rb.flags_read_bytes > 0u)
              ? reinterpret_cast<const uint32_t *>(rd_ptr + rb.read_flags_off)
              : nullptr;
      const uint32_t *mf_src =
          (rb.mf_read_bytes > 0u)
              ? reinterpret_cast<const uint32_t *>(rd_ptr + rb.read_mf_off)
              : nullptr;
      scatter_fn(out_src, flags_src, mf_src, rb.mf_read_off_words);
    }
  }

  /// @brief Block until all in-flight command buffers finish without throwing.
  void wait_all_inflight_nothrow() noexcept {
    for (size_t s = 0u; s < kMaxInFlight; ++s) {
      if (inflight_[s] && ctx_.vk.WaitForFences) {
        (void)ctx_.vk.WaitForFences(ctx_.device, 1u, &fences_[s],
                                    sweep_vk::kTrue,
                                    (std::numeric_limits<uint64_t>::max)());
        inflight_[s] = false;
      }
    }
  }

 private:
  struct StaticWordsKey {
    // 256-bit cryptographic SHA-256 digest + byte length avoids retaining a
    // duplicate host copy of static_words while eliminating practical collisions.
    std::array<uint8_t, 32> digest{};
    size_t byte_len = 0u;
    bool operator==(const StaticWordsKey &o) const noexcept {
      return byte_len == o.byte_len && digest == o.digest;
    }
  };

  static StaticWordsKey compute_static_key(const std::vector<uint32_t> &words) {
    static constexpr char kTag[] = "vk_static_sha256_v1:";
    const size_t n_bytes = words.size() * sizeof(uint32_t);
    const std::array<uint8_t, 32> digest =
        tvb_sha256(n_bytes > 0u ? static_cast<const void *>(words.data()) : nullptr,
                   n_bytes, kTag, sizeof(kTag) - 1u);
    return StaticWordsKey{digest, n_bytes};
  }

  DeferredReadback submit_batch_chunks(
      const gpu_sweep::ArenaPlan &ap,
      const gpu_sweep::GpuPreparedBatchPlan &bp, uint32_t * /*out_dst*/,
      uint32_t * /*flags_dst*/, bool want_flags, bool is_dl,
      uint32_t used_dl_mask, size_t rslot,
      const std::function<void()> &check_interrupt_cb) {
    if (bp.ubo_words.size() * sizeof(uint32_t) != kUboBytes) {
      throw std::runtime_error("unexpected DirectoryUbo size");
    }
    if (bp.sim_init_words.size() > bp.sim_total_words) {
      throw std::invalid_argument(
          "Vulkan plan sim_init_words exceeds sim_total_words");
    }
    if (bp.mf_init_words.size() > bp.mf_total_words) {
      throw std::invalid_argument(
          "Vulkan plan mf_init_words exceeds mf_total_words");
    }

    std::vector<sweep_vk::VkPipeline> dyn_pipes;
    if (is_dl) {
      ctx_.ensure_dl_pipelines(used_dl_mask);
    } else {
      ctx_.ensure_pipelines(bp.used_pids_mask);
      ctx_.ensure_dynamic_pipelines(bp.dynamic_expr_models, dyn_pipes);
    }

    const sweep_vk::VkDeviceSize max_ssbo = ctx_.max_ssbo_range();
    auto check_ssbo_limit = [&](const char *label,
                                sweep_vk::VkDeviceSize req_bytes) {
      if (max_ssbo > 0u && req_bytes > max_ssbo) {
        throw std::runtime_error(
            std::string("Vulkan storage buffer '") + label + "' (" +
            std::to_string(req_bytes) +
            " B) exceeds maxStorageBufferRange (" +
            std::to_string(max_ssbo) + " B)");
      }
    };

    const sweep_vk::VkDeviceSize static_bytes =
        std::max<sweep_vk::VkDeviceSize>(
            bp.static_words.size() * sizeof(uint32_t), kMinBufferBytes);
    check_ssbo_limit("static", static_bytes);
    if (static_dev_.buf == sweep_vk::VkBuffer{} ||
        static_dev_.size < static_bytes) {
      ctx_.destroy_buffer(static_dev_);
      static_dev_ = ctx_.create_buffer(
          static_bytes,
          sweep_vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
              sweep_vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          sweep_vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, false);
      static_uploaded_ = false;
      desc_dirty_ = true;
    }
    const StaticWordsKey st_key = compute_static_key(bp.static_words);
    if (!static_uploaded_ || !(uploaded_static_key_ == st_key)) {
      if (!bp.static_words.empty()) {
        upload_sync(static_dev_, bp.static_words.data(),
                    bp.static_words.size() * sizeof(uint32_t));
      }
      uploaded_static_key_ = st_key;
      static_uploaded_ = true;
    }

    auto ensure_ssbo = [&](const char *label, VulkanBuffer &buf,
                           size_t req_words,
                           sweep_vk::VkBufferUsageFlags extra_usage) {
      const sweep_vk::VkDeviceSize req_bytes =
          std::max<sweep_vk::VkDeviceSize>(req_words * sizeof(uint32_t),
                                           kMinBufferBytes);
      check_ssbo_limit(label, req_bytes);
      if (buf.buf == sweep_vk::VkBuffer{} || buf.size < req_bytes) {
        ctx_.destroy_buffer(buf);
        buf = ctx_.create_buffer(
            req_bytes,
            sweep_vk::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                sweep_vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT | extra_usage,
            sweep_vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, false);
        desc_dirty_ = true;
      }
    };

    ensure_ssbo("sim", sim_dev_, bp.sim_total_words, 0u);
    ensure_ssbo("mf", mf_dev_, bp.mf_total_words,
                sweep_vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    ensure_ssbo("out", out_dev_, bp.out_total_words,
                sweep_vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    ensure_ssbo("flags", flags_dev_, bp.flags_total_words,
                sweep_vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT);

    if (desc_dirty_) {
      update_descriptor_sets();
      desc_dirty_ = false;
    }

    const size_t ubo_off = 0u;
    const size_t sim_off = align_up(ubo_off + kUboBytes, 256u);
    const size_t sim_bytes = bp.sim_init_words.size() * sizeof(uint32_t);
    const size_t mf_off = align_up(sim_off + sim_bytes, 256u);
    const size_t mf_init_bytes = bp.mf_init_words.size() * sizeof(uint32_t);
    const size_t upload_total = std::max<size_t>(mf_off + mf_init_bytes, 256u);
    ensure_upload_stage(upload_total);

    if (bp.ubo_words.size() * sizeof(uint32_t) != kUboBytes) {
      throw std::runtime_error("unexpected DirectoryUbo size");
    }
    auto *up_ptr = static_cast<uint8_t *>(upload_stage_.mapped);
    std::memcpy(up_ptr + ubo_off, bp.ubo_words.data(), kUboBytes);
    if (sim_bytes > 0u) {
      std::memcpy(up_ptr + sim_off, bp.sim_init_words.data(), sim_bytes);
    }
    if (mf_init_bytes > 0u) {
      std::memcpy(up_ptr + mf_off, bp.mf_init_words.data(), mf_init_bytes);
    }
    ctx_.flush_buffer(upload_stage_);

    const size_t out_bytes = bp.out_total_words * sizeof(uint32_t);
    const size_t flags_read_words =
        want_flags ? std::min<size_t>(bp.b_stride, bp.flags_total_words) : 0u;
    const size_t flags_read_bytes = flags_read_words * sizeof(uint32_t);

    // Slice-only hybrid MonFeatArena readback over the tight [mf_read_off_words, mf_read_end_words) span.
    size_t mf_read_off_words = 0u;
    size_t mf_read_words = 0u;
    if (bp.need_hybrid_host_mf_readback) {
      size_t min_off = std::numeric_limits<size_t>::max();
      size_t max_end = 0u;
      const size_t B_batch = static_cast<size_t>(bp.n_sweep_rows);
      for (const auto &fsl : ap.fslots) {
        if (fsl.need_hybrid_host && fsl.mf_ts_off != 0xFFFFFFFFu &&
            fsl.w_len > 0u) {
          const size_t start = static_cast<size_t>(fsl.mf_ts_off);
          const size_t len = B_batch * static_cast<size_t>(fsl.n_series) *
                             static_cast<size_t>(fsl.w_len);
          const size_t end = std::min<size_t>(start + len, bp.mf_total_words);
          if (start < bp.mf_total_words && end > start) {
            min_off = std::min(min_off, start);
            max_end = std::max(max_end, end);
          }
        }
      }
      if (min_off < max_end) {
        mf_read_off_words = min_off;
        mf_read_words = max_end - min_off;
      } else {
        mf_read_off_words = 0u;
        mf_read_words = bp.mf_total_words;
      }
    }
    const size_t mf_read_bytes = mf_read_words * sizeof(uint32_t);

    const size_t read_out_off = 0u;
    const size_t read_flags_off = align_up(read_out_off + out_bytes, 256u);
    const size_t read_mf_off =
        align_up(read_flags_off + flags_read_bytes, 256u);
    const size_t read_total =
        std::max<size_t>(read_mf_off + mf_read_bytes, 256u);
    ensure_read_stage(rslot, read_total);

    for (size_t c = 0u; c < bp.chunks.size(); ++c) {
      const size_t slot = c % kMaxInFlight;
      if (inflight_[slot]) {
        wait_slot(slot);
        if (check_interrupt_cb) check_interrupt_cb();
      }

      const auto &chunk = bp.chunks[c];
      if (chunk.n_cmds > gpu_sweep::kMaxCmdsPerChunk) {
        throw std::runtime_error("chunk command count exceeds kMaxCmdsPerChunk");
      }
      if ((chunk.cmd_meta.size() % 4u) != 0u ||
          chunk.cmd_meta.size() < static_cast<size_t>(chunk.n_cmds) * 4u) {
        throw std::runtime_error("Vulkan chunk cmd_meta malformed or truncated");
      }
      if (chunk.pc_words.size() < static_cast<size_t>(chunk.n_cmds) * 16u) {
        throw std::runtime_error("Vulkan chunk pc_words truncated");
      }

      VulkanBuffer &pc_dev = pc_devs_[slot];
      VulkanBuffer &pc_stage = pc_stages_[slot];
      if (chunk.n_cmds > 0u) {
        VulkanBuffer &pc_host = pc_dev.host_visible ? pc_dev : pc_stage;
        auto *pc_ptr = static_cast<uint8_t *>(pc_host.mapped);
        for (uint32_t i = 0u; i < chunk.n_cmds; ++i) {
          std::memcpy(pc_ptr + static_cast<size_t>(i) * kPcStrideBytes,
                      &chunk.pc_words[static_cast<size_t>(i) * 16u],
                      kPcWindowBytes);
        }
        ctx_.flush_buffer(pc_host);
      }

      sweep_vk::VkCommandBuffer cb = cmd_bufs_[slot];
      sweep_vk::check_vk(ctx_.vk.ResetCommandBuffer(cb, 0u),
                         "vkResetCommandBuffer");
      sweep_vk::VkCommandBufferBeginInfo cbbi{};
      cbbi.sType = sweep_vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
      cbbi.flags = sweep_vk::VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
      sweep_vk::check_vk(ctx_.vk.BeginCommandBuffer(cb, &cbbi),
                         "vkBeginCommandBuffer");

      bool need_transfer_to_compute = false;
      if (c == 0u) {
        auto copy_stage = [&](sweep_vk::VkBuffer dst, size_t src_off,
                              size_t bytes) {
          if (bytes == 0u) return;
          sweep_vk::VkBufferCopy reg{};
          reg.srcOffset = static_cast<sweep_vk::VkDeviceSize>(src_off);
          reg.dstOffset = 0u;
          reg.size = static_cast<sweep_vk::VkDeviceSize>(bytes);
          ctx_.vk.CmdCopyBuffer(cb, upload_stage_.buf, dst, 1u, &reg);
        };
        copy_stage(ubo_dev_.buf, ubo_off, kUboBytes);
        copy_stage(sim_dev_.buf, sim_off, sim_bytes);
        const size_t sim_total_bytes = bp.sim_total_words * sizeof(uint32_t);
        if (sim_total_bytes > sim_bytes) {
          ctx_.vk.CmdFillBuffer(
              cb, sim_dev_.buf,
              static_cast<sweep_vk::VkDeviceSize>(sim_bytes),
              static_cast<sweep_vk::VkDeviceSize>(sim_total_bytes - sim_bytes),
              0u);
        }
        copy_stage(mf_dev_.buf, mf_off, mf_init_bytes);

        const size_t mf_total_bytes = bp.mf_total_words * sizeof(uint32_t);
        if (mf_total_bytes > mf_init_bytes) {
          ctx_.vk.CmdFillBuffer(
              cb, mf_dev_.buf,
              static_cast<sweep_vk::VkDeviceSize>(mf_init_bytes),
              static_cast<sweep_vk::VkDeviceSize>(mf_total_bytes -
                                                  mf_init_bytes),
              0u);
        }
        if (out_bytes > 0u && ap.needs_out_zero) {
          ctx_.vk.CmdFillBuffer(
              cb, out_dev_.buf, 0u,
              static_cast<sweep_vk::VkDeviceSize>(out_bytes), 0u);
        }
        const size_t flags_total_bytes =
            bp.flags_total_words * sizeof(uint32_t);
        if (flags_total_bytes > 0u) {
          ctx_.vk.CmdFillBuffer(
              cb, flags_dev_.buf, 0u,
              static_cast<sweep_vk::VkDeviceSize>(flags_total_bytes), 0u);
        }
        need_transfer_to_compute = true;
      }

      if (!pc_dev.host_visible && chunk.n_cmds > 0u) {
        sweep_vk::VkBufferCopy pc_copy{};
        pc_copy.srcOffset = 0u;
        pc_copy.dstOffset = 0u;
        pc_copy.size = static_cast<sweep_vk::VkDeviceSize>(chunk.n_cmds) *
                       kPcStrideBytes;
        ctx_.vk.CmdCopyBuffer(cb, pc_stage.buf, pc_dev.buf, 1u, &pc_copy);
        need_transfer_to_compute = true;
      }

      if (need_transfer_to_compute && c > 0u) {
        // Order both staging transfer writes and prior chunk compute writes.
        emit_memory_barrier(
            cb,
            sweep_vk::VK_PIPELINE_STAGE_TRANSFER_BIT |
                sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            sweep_vk::VK_ACCESS_TRANSFER_WRITE_BIT |
                sweep_vk::VK_ACCESS_SHADER_WRITE_BIT,
            sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            sweep_vk::VK_ACCESS_SHADER_READ_BIT |
                sweep_vk::VK_ACCESS_SHADER_WRITE_BIT |
                sweep_vk::VK_ACCESS_UNIFORM_READ_BIT);
      } else if (need_transfer_to_compute) {
        emit_memory_barrier(
            cb,
            sweep_vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            sweep_vk::VK_ACCESS_TRANSFER_WRITE_BIT,
            sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            sweep_vk::VK_ACCESS_SHADER_READ_BIT |
                sweep_vk::VK_ACCESS_SHADER_WRITE_BIT |
                sweep_vk::VK_ACCESS_UNIFORM_READ_BIT);
      } else if (c > 0u) {
        // Order compute writes from the prior queued chunk before reads in this chunk.
        emit_memory_barrier(
            cb,
            sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            sweep_vk::VK_ACCESS_SHADER_WRITE_BIT,
            sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            sweep_vk::VK_ACCESS_SHADER_READ_BIT |
                sweep_vk::VK_ACCESS_SHADER_WRITE_BIT);
      }

      uint32_t bound_pid = UINT32_MAX;
      sweep_vk::VkDescriptorSet ds = desc_sets_[slot];
      for (uint32_t i = 0u; i < chunk.n_cmds; ++i) {
        const size_t mbase = static_cast<size_t>(i) * 4u;
        const uint32_t pid = chunk.cmd_meta[mbase + 0u];
        const uint32_t wg_x = chunk.cmd_meta[mbase + 1u];
        const uint32_t cmd_slot = chunk.cmd_meta[mbase + 2u];
        const uint32_t flags = chunk.cmd_meta[mbase + 3u];
        if ((flags & gpu_sweep::kCmdBarrierBefore) != 0u) {
          emit_memory_barrier(cb,
                              sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              sweep_vk::VK_ACCESS_SHADER_WRITE_BIT,
                              sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              sweep_vk::VK_ACCESS_SHADER_READ_BIT |
                                  sweep_vk::VK_ACCESS_SHADER_WRITE_BIT);
        }
        if (wg_x == 0u) continue;
        if (cmd_slot >= gpu_sweep::kMaxCmdsPerChunk) {
          throw std::runtime_error(
              "Vulkan command slot exceeds kMaxCmdsPerChunk");
        }
        if (pid != bound_pid) {
          sweep_vk::VkPipeline target_pipe{};
          if (is_dl) {
            if (pid >= tvb::dl_vk::kNumDlPipelines ||
                ctx_.dl_pipelines[pid] == sweep_vk::VkPipeline{}) {
              throw std::runtime_error("DL pipeline pid " + std::to_string(pid) +
                                       " not initialized");
            }
            target_pipe = ctx_.dl_pipelines[pid];
          } else if (pid < gpu_sweep::kNumSweepPipelines) {
            if (ctx_.pipelines[pid] == sweep_vk::VkPipeline{}) {
              throw std::runtime_error("Sweep pipeline pid " +
                                       std::to_string(pid) + " not initialized");
            }
            target_pipe = ctx_.pipelines[pid];
          } else {
            const size_t dyn_idx =
                static_cast<size_t>(pid - gpu_sweep::kNumSweepPipelines);
            if (dyn_idx >= dyn_pipes.size() ||
                dyn_pipes[dyn_idx] == sweep_vk::VkPipeline{}) {
              throw std::runtime_error("Dynamic ExprVm pipeline pid " +
                                       std::to_string(pid) + " not initialized");
            }
            target_pipe = dyn_pipes[dyn_idx];
          }
          ctx_.vk.CmdBindPipeline(
              cb, sweep_vk::VK_PIPELINE_BIND_POINT_COMPUTE, target_pipe);
          bound_pid = pid;
        }
        const uint32_t dyn_off = cmd_slot * kPcStrideBytes;
        ctx_.vk.CmdBindDescriptorSets(
            cb, sweep_vk::VK_PIPELINE_BIND_POINT_COMPUTE, ctx_.pipe_layout, 0u,
            1u, &ds, 1u, &dyn_off);
        ctx_.vk.CmdDispatch(cb, wg_x, 1u, 1u);
      }

      const bool last_chunk = (c + 1u == bp.chunks.size());
      if (last_chunk) {
        emit_memory_barrier(cb,
                            sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            sweep_vk::VK_ACCESS_SHADER_WRITE_BIT,
                            sweep_vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                            sweep_vk::VK_ACCESS_TRANSFER_READ_BIT);
        auto copy_read = [&](sweep_vk::VkBuffer src, size_t src_off,
                             size_t dst_off, size_t bytes) {
          if (bytes == 0u) return;
          sweep_vk::VkBufferCopy reg{};
          reg.srcOffset = static_cast<sweep_vk::VkDeviceSize>(src_off);
          reg.dstOffset = static_cast<sweep_vk::VkDeviceSize>(dst_off);
          reg.size = static_cast<sweep_vk::VkDeviceSize>(bytes);
          ctx_.vk.CmdCopyBuffer(cb, src, read_stage_[rslot].buf, 1u, &reg);
        };
        copy_read(out_dev_.buf, 0u, read_out_off, out_bytes);
        copy_read(flags_dev_.buf, 0u, read_flags_off, flags_read_bytes);
        copy_read(mf_dev_.buf, mf_read_off_words * sizeof(uint32_t),
                  read_mf_off, mf_read_bytes);

        emit_memory_barrier(cb,
                            sweep_vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                            sweep_vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                            sweep_vk::VK_PIPELINE_STAGE_HOST_BIT,
                            sweep_vk::VK_ACCESS_HOST_READ_BIT);
      }

      sweep_vk::check_vk(ctx_.vk.EndCommandBuffer(cb), "vkEndCommandBuffer");
      submit_slot(slot);
    }

    DeferredReadback rb{};
    rb.rslot = rslot;
    rb.read_out_off = read_out_off;
    rb.out_bytes = out_bytes;
    rb.read_flags_off = read_flags_off;
    rb.flags_read_bytes = flags_read_bytes;
    rb.read_mf_off = read_mf_off;
    rb.mf_read_bytes = mf_read_bytes;
    rb.mf_read_off_words = mf_read_off_words;
    rb.valid = true;
    return rb;
  }

  void run_batch_impl(const gpu_sweep::ArenaPlan &ap,
                      const gpu_sweep::GpuPreparedBatchPlan &bp,
                      uint32_t *out_dst, uint32_t *flags_dst, uint32_t *mf_dst,
                      const DirectScatterFn &scatter_fn,
                      const std::function<void()> &check_interrupt_cb,
                      bool is_dl, uint32_t used_dl_mask) {
    if (bp.chunks.empty()) {
      if (scatter_fn) {
        scatter_fn(nullptr, nullptr, nullptr, 0u);
      } else {
        if (out_dst != nullptr && bp.out_total_words > 0u) {
          std::memset(out_dst, 0, bp.out_total_words * sizeof(uint32_t));
        }
        if (flags_dst != nullptr && bp.flags_total_words > 0u) {
          std::memset(flags_dst, 0, bp.flags_total_words * sizeof(uint32_t));
        }
        if (mf_dst != nullptr && bp.mf_total_words > 0u) {
          std::memset(mf_dst, 0, bp.mf_total_words * sizeof(uint32_t));
        }
      }
      return;
    }

    const bool want_flags = static_cast<bool>(scatter_fn) || (flags_dst != nullptr);
    const size_t flags_read_words =
        want_flags ? std::min<size_t>(bp.b_stride, bp.flags_total_words) : 0u;

    struct InFlightGuard {
      VulkanSweepSession *self;
      ~InFlightGuard() { self->wait_all_inflight_nothrow(); }
    } guard{this};

    const DeferredReadback rb = submit_batch_chunks(
        ap, bp, out_dst, flags_dst, want_flags, is_dl, used_dl_mask,
        /*rslot=*/0u, check_interrupt_cb);
    // Coalesce disk cache flush while the GPU executes the submitted batch.
    ctx_.flush_pipeline_cache_if_dirty();

    wait_all_inflight();
    ctx_.invalidate_buffer(read_stage_[rb.rslot]);
    const auto *rd_ptr =
        static_cast<const uint8_t *>(read_stage_[rb.rslot].mapped);
    if (scatter_fn) {
      const uint32_t *out_src =
          (rb.out_bytes > 0u)
              ? reinterpret_cast<const uint32_t *>(rd_ptr + rb.read_out_off)
              : nullptr;
      const uint32_t *flags_src =
          (rb.flags_read_bytes > 0u)
              ? reinterpret_cast<const uint32_t *>(rd_ptr + rb.read_flags_off)
              : nullptr;
      const uint32_t *mf_src =
          (rb.mf_read_bytes > 0u)
              ? reinterpret_cast<const uint32_t *>(rd_ptr + rb.read_mf_off)
              : nullptr;
      scatter_fn(out_src, flags_src, mf_src, rb.mf_read_off_words);
    } else {
      if (out_dst != nullptr && rb.out_bytes > 0u) {
        std::memcpy(out_dst, rd_ptr + rb.read_out_off, rb.out_bytes);
      }
      if (flags_dst != nullptr) {
        if (rb.flags_read_bytes > 0u) {
          std::memcpy(flags_dst, rd_ptr + rb.read_flags_off,
                      rb.flags_read_bytes);
        }
        if (bp.flags_total_words > flags_read_words) {
          std::fill(flags_dst + flags_read_words,
                    flags_dst + bp.flags_total_words, 0u);
        }
      }
      if (mf_dst != nullptr && rb.mf_read_bytes > 0u) {
        std::memcpy(mf_dst + rb.mf_read_off_words, rd_ptr + rb.read_mf_off,
                    rb.mf_read_bytes);
      }
    }
  }

  static size_t align_up(size_t v, size_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
  }

  void ensure_upload_stage(size_t req_bytes) {
    const sweep_vk::VkDeviceSize bytes =
        std::max<sweep_vk::VkDeviceSize>(req_bytes, kMinBufferBytes);
    if (upload_stage_.size >= bytes) return;
    ctx_.destroy_buffer(upload_stage_);
    upload_stage_ = ctx_.create_buffer(
        bytes, sweep_vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        sweep_vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            sweep_vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0u, true);
  }

  void ensure_read_stage(size_t rslot, size_t req_bytes) {
    const sweep_vk::VkDeviceSize bytes =
        std::max<sweep_vk::VkDeviceSize>(req_bytes, kMinBufferBytes);
    if (read_stage_[rslot].size >= bytes) return;
    ctx_.destroy_buffer(read_stage_[rslot]);
    read_stage_[rslot] = ctx_.create_buffer(
        bytes, sweep_vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        sweep_vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        sweep_vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
            sweep_vk::VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        true);
  }

  void upload_sync(VulkanBuffer &dst, const void *src, size_t bytes) {
    if (bytes == 0u) return;
    if (inflight_[0]) wait_slot(0u);
    ensure_upload_stage(bytes);
    std::memcpy(upload_stage_.mapped, src, bytes);
    ctx_.flush_buffer(upload_stage_);

    sweep_vk::VkCommandBuffer cb = cmd_bufs_[0];
    sweep_vk::check_vk(ctx_.vk.ResetCommandBuffer(cb, 0u),
                       "vkResetCommandBuffer(static)");
    sweep_vk::VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = sweep_vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = sweep_vk::VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    sweep_vk::check_vk(ctx_.vk.BeginCommandBuffer(cb, &cbbi),
                       "vkBeginCommandBuffer(static)");
    sweep_vk::VkBufferCopy reg{};
    reg.srcOffset = 0u;
    reg.dstOffset = 0u;
    reg.size = static_cast<sweep_vk::VkDeviceSize>(bytes);
    ctx_.vk.CmdCopyBuffer(cb, upload_stage_.buf, dst.buf, 1u, &reg);
    emit_memory_barrier(cb, sweep_vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                        sweep_vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                        sweep_vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        sweep_vk::VK_ACCESS_SHADER_READ_BIT);
    sweep_vk::check_vk(ctx_.vk.EndCommandBuffer(cb),
                       "vkEndCommandBuffer(static)");
    submit_slot(0u);
    wait_slot(0u);
  }

  void emit_memory_barrier(sweep_vk::VkCommandBuffer cb,
                           sweep_vk::VkPipelineStageFlags src_stage,
                           sweep_vk::VkAccessFlags src_access,
                           sweep_vk::VkPipelineStageFlags dst_stage,
                           sweep_vk::VkAccessFlags dst_access) const {
    sweep_vk::VkMemoryBarrier mb{};
    mb.sType = sweep_vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = src_access;
    mb.dstAccessMask = dst_access;
    ctx_.vk.CmdPipelineBarrier(cb, src_stage, dst_stage, 0u, 1u, &mb, 0u,
                               nullptr, 0u, nullptr);
  }

  void submit_slot(size_t slot) {
    sweep_vk::check_vk(ctx_.vk.ResetFences(ctx_.device, 1u, &fences_[slot]),
                       "vkResetFences");
    sweep_vk::VkSubmitInfo si{};
    si.sType = sweep_vk::VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &cmd_bufs_[slot];
    sweep_vk::check_vk(ctx_.vk.QueueSubmit(ctx_.queue, 1u, &si, fences_[slot]),
                       "vkQueueSubmit");
    inflight_[slot] = true;
  }

  void wait_slot(size_t slot) {
    if (!inflight_[slot]) return;
    sweep_vk::check_vk(
        ctx_.vk.WaitForFences(ctx_.device, 1u, &fences_[slot], sweep_vk::kTrue,
                              (std::numeric_limits<uint64_t>::max)()),
        "vkWaitForFences");
    inflight_[slot] = false;
  }

  void wait_all_inflight() {
    for (size_t s = 0u; s < kMaxInFlight; ++s) {
      if (inflight_[s]) wait_slot(s);
    }
  }

  void update_descriptor_sets() const {
    for (size_t s = 0u; s < kMaxInFlight; ++s) {
      std::array<sweep_vk::VkDescriptorBufferInfo, 7> infos{};
      infos[0].buffer = static_dev_.buf;
      infos[0].offset = 0u;
      infos[0].range = sweep_vk::kWholeSize;

      infos[1].buffer = sim_dev_.buf;
      infos[1].offset = 0u;
      infos[1].range = sweep_vk::kWholeSize;

      infos[2].buffer = mf_dev_.buf;
      infos[2].offset = 0u;
      infos[2].range = sweep_vk::kWholeSize;

      infos[3].buffer = out_dev_.buf;
      infos[3].offset = 0u;
      infos[3].range = sweep_vk::kWholeSize;

      infos[4].buffer = flags_dev_.buf;
      infos[4].offset = 0u;
      infos[4].range = sweep_vk::kWholeSize;

      infos[5].buffer = ubo_dev_.buf;
      infos[5].offset = 0u;
      infos[5].range = kUboBytes;

      infos[6].buffer = pc_devs_[s].buf;
      infos[6].offset = 0u;
      infos[6].range = kPcWindowBytes;

      std::array<sweep_vk::VkWriteDescriptorSet, 7> writes{};
      for (uint32_t i = 0u; i < 7u; ++i) {
        writes[i].sType = sweep_vk::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = desc_sets_[s];
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1u;
        if (i < 5u) {
          writes[i].descriptorType = sweep_vk::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        } else if (i == 5u) {
          writes[i].descriptorType = sweep_vk::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        } else {
          writes[i].descriptorType = kVkDescriptorTypeUniformBufferDynamic;
        }
        writes[i].pBufferInfo = &infos[i];
      }
      ctx_.vk.UpdateDescriptorSets(ctx_.device,
                                   static_cast<uint32_t>(writes.size()),
                                   writes.data(), 0u, nullptr);
    }
  }

  std::shared_ptr<VkDeviceContext> ctx_owner_;
  VkDeviceContext &ctx_;
  sweep_vk::VkDescriptorPool desc_pool_{};
  std::array<sweep_vk::VkDescriptorSet, kMaxInFlight> desc_sets_{};
  sweep_vk::VkCommandPool cmd_pool_{};
  std::array<sweep_vk::VkCommandBuffer, kMaxInFlight> cmd_bufs_{};
  std::array<sweep_vk::VkFence, kMaxInFlight> fences_{};
  std::array<bool, kMaxInFlight> inflight_{};

  VulkanBuffer static_dev_{};
  VulkanBuffer sim_dev_{};
  VulkanBuffer mf_dev_{};
  VulkanBuffer out_dev_{};
  VulkanBuffer flags_dev_{};
  VulkanBuffer ubo_dev_{};
  std::array<VulkanBuffer, kMaxInFlight> pc_devs_{};
  std::array<VulkanBuffer, kMaxInFlight> pc_stages_{};
  VulkanBuffer upload_stage_{};
  std::array<VulkanBuffer, 2> read_stage_{};
  size_t active_read_slot_ = 0u;

  StaticWordsKey uploaded_static_key_{};
  bool static_uploaded_ = false;
  bool desc_dirty_ = true;
};

inline VkDeviceContext::~VkDeviceContext() {
  // Destroy pooled sessions cleanly before vkDestroyDevice.
  sweep_session_.reset();
  dl_session_.reset();
  if (device != nullptr) {
    if (vk.DeviceWaitIdle) vk.DeviceWaitIdle(device);
    for (auto &p : pipelines) {
      if (p != sweep_vk::VkPipeline{} && vk.DestroyPipeline) {
        vk.DestroyPipeline(device, p, nullptr);
        p = sweep_vk::VkPipeline{};
      }
    }
    for (auto &kv : dyn_pipelines) {
      if (kv.second.pipe != sweep_vk::VkPipeline{} && vk.DestroyPipeline) {
        vk.DestroyPipeline(device, kv.second.pipe, nullptr);
        kv.second.pipe = sweep_vk::VkPipeline{};
      }
    }
    dyn_pipelines.clear();
    dyn_lru.clear();
    for (auto &p : dl_pipelines) {
      if (p != sweep_vk::VkPipeline{} && vk.DestroyPipeline) {
        vk.DestroyPipeline(device, p, nullptr);
        p = sweep_vk::VkPipeline{};
      }
    }
    if (pipe_cache != sweep_vk::VkPipelineCache{} && vk.DestroyPipelineCache) {
      flush_pipeline_cache_if_dirty();
      vk.DestroyPipelineCache(device, pipe_cache, nullptr);
      pipe_cache = sweep_vk::VkPipelineCache{};
    }
    if (pipe_layout != sweep_vk::VkPipelineLayout{} &&
        vk.DestroyPipelineLayout) {
      vk.DestroyPipelineLayout(device, pipe_layout, nullptr);
      pipe_layout = sweep_vk::VkPipelineLayout{};
    }
    if (dsl != sweep_vk::VkDescriptorSetLayout{} &&
        vk.DestroyDescriptorSetLayout) {
      vk.DestroyDescriptorSetLayout(device, dsl, nullptr);
      dsl = sweep_vk::VkDescriptorSetLayout{};
    }
    if (vk.DestroyDevice) {
      vk.DestroyDevice(device, nullptr);
    }
    device = nullptr;
  }
  if (instance != nullptr && pfnDestroyInstance != nullptr) {
    pfnDestroyInstance(instance, nullptr);
    instance = nullptr;
  }
}

inline VulkanSweepSession &VkDeviceContext::get_or_create_sweep_session() {
  if (!sweep_session_) {
    sweep_session_ = std::make_unique<VulkanSweepSession>(*this);
  }
  return *sweep_session_;
}

inline VulkanSweepSession &VkDeviceContext::get_or_create_dl_session() {
  if (!dl_session_) {
    dl_session_ = std::make_unique<VulkanSweepSession>(*this);
  }
  return *dl_session_;
}

class VulkanContextCache {
 public:
  explicit VulkanContextCache(
      std::shared_ptr<tvb::gpu::ShaderArchive> archive = nullptr)
      : archive_(std::move(archive)) {}

  std::shared_ptr<VkDeviceContext> get_or_create(int device_index) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = contexts_.find(device_index);
    if (it != contexts_.end()) return it->second;
    auto ctx = std::make_shared<VkDeviceContext>();
    ctx->init(device_index, archive_);
    contexts_.emplace(device_index, ctx);
    return ctx;
  }

 private:
  std::mutex mu_;
  std::shared_ptr<tvb::gpu::ShaderArchive> archive_;
  std::unordered_map<int, std::shared_ptr<VkDeviceContext>> contexts_;
};

inline std::shared_ptr<VulkanContextCache> vulkan_context_cache(
    tvb::gpu::GpuContext &gpu_ctx = tvb::gpu::GpuContext::default_context()) {
  // Attach to GpuContext (whose default_context() is heap-allocated for
  // process lifetime): vendor ICDs dlopen()'d inside vkCreateInstance register
  // __cxa_atexit destructors that run LIFO *before* static destructors,
  // making vkDestroyDevice/vkDestroyInstance unsafe during process exit.
  // Per-sweep buffers/pools/fences are freed synchronously by VulkanSweepSession.
  (void)sweep_vk::global_vk_lib();
  return gpu_ctx.get_or_create_vulkan_cache([&]() {
    return std::make_shared<VulkanContextCache>(
        gpu_ctx.try_shader_archive_ptr());
  });
}

}  // namespace vulkan_detail

/// @brief Execute a batch of sweep groups on Vulkan using @p gpu_ctx.
/// @ingroup tvb_sim
inline void execute_vulkan_groups(
    tvb::gpu::GpuContext &gpu_ctx, const CompiledNetwork &net,
    const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre,
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<size_t> &groups_to_run,
    std::vector<uint8_t> &completed_groups, SweepResult &result,
    const std::function<void()> &check_interrupt_cb) {
  if (groups_to_run.empty()) return;

  const int dev_idx = resolved_dev.device.device_index;
  if (dev_idx < 0) {
    throw std::runtime_error("no Vulkan device resolved for sweep execution");
  }
  auto ctx =
      vulkan_detail::vulkan_context_cache(gpu_ctx)->get_or_create(dev_idx);

  const uint64_t max_ssbo = ctx->max_ssbo_range();
  const uint64_t dev_local =
      resolved_dev.device.device_local_bytes > 0u
          ? resolved_dev.device.device_local_bytes
          : ctx->device_local_bytes();
  const uint64_t max_alloc =
      resolved_dev.device.max_memory_alloc_size > 0u
          ? resolved_dev.device.max_memory_alloc_size
          : ctx->max_alloc_size();
  const uint32_t max_wg_x =
      ctx->props.limits.maxComputeWorkGroupCount[0] > 0u
          ? ctx->props.limits.maxComputeWorkGroupCount[0]
          : 65535u;

  const bool is_unified =
      (ctx->props.deviceType ==
           sweep_vk::VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
       ctx->props.deviceType == sweep_vk::VK_PHYSICAL_DEVICE_TYPE_CPU);
  std::lock_guard<std::mutex> exec_lk(ctx->exec_mu);
  vulkan_detail::VulkanSweepSession &session =
      ctx->get_or_create_sweep_session();

  // Check if double-buffered cross-batch read_stage_[2] ping-pong applies:
  // multi-group sweeps with hybrid host features benefit by overlapping batch k's
  // CPU scatter with batch k+1's GPU command execution.
  gpu_sweep::ArenaPlan prebuilt_ap;
  prebuilt_ap.build_static(net, plan, cfg, pre);
  const bool use_ping_pong =
      (prebuilt_ap.has_hybrid_host_feats && groups_to_run.size() > 1u);

  if (!use_ping_pong) {
    gpu_sweep::execute_gpu_groups_with_direct_runner(
        net, plan, cfg, pre, max_ssbo, max_alloc, dev_local, max_wg_x,
        groups_to_run, completed_groups, result, check_interrupt_cb,
        [&](const gpu_sweep::ArenaPlan &ap,
            const gpu_sweep::GpuPreparedBatchPlan &bp,
            const gpu_sweep::DirectScatterCallback &scatter_cb) {
          session.run_batch_and_scatter(ap, bp, scatter_cb, check_interrupt_cb);
        },
        /*override_b_cap=*/0u,
        /*prebuilt_ap=*/&prebuilt_ap,
        /*force_ds64=*/resolved_dev.force_ds64,
        /*is_unified_memory=*/is_unified);
    return;
  }

  // Ping-pong path: defer each batch's CPU scatter until after the next batch
  // is submitted on the GPU so host feature extraction overlaps device compute.
  struct PendingBatch {
    vulkan_detail::VulkanSweepSession::DeferredReadback rb{};
    gpu_sweep::ArenaPlan ap;
    std::vector<size_t> batch_rows;
    std::vector<std::pair<size_t, size_t>> finished_groups;
    bool active = false;
  };
  PendingBatch pending;
  struct PendingCleanup {
    vulkan_detail::VulkanSweepSession *session = nullptr;
    ~PendingCleanup() {
      if (session != nullptr) {
        session->wait_all_inflight_nothrow();
      }
    }
  } pending_guard{&session};
  auto commit_finished_groups =
      [&](const std::vector<std::pair<size_t, size_t>> &fg_list) {
        for (const auto &[group_idx, n_rows] : fg_list) {
          completed_groups[group_idx] = 1u;
          result.n_completed += static_cast<int>(n_rows);
        }
      };
  auto flush_pending = [&]() {
    if (!pending.active) return;
    const auto rb = pending.rb;
    auto ap_copy = std::move(pending.ap);
    auto rows_copy = std::move(pending.batch_rows);
    auto finished_copy = std::move(pending.finished_groups);
    pending.active = false;
    session.finish_deferred_readback(
        rb,
        [&](const uint32_t *out_src, const uint32_t *flags_src,
            const uint32_t *mf_src, size_t mf_src_base_word) {
          if (check_interrupt_cb) check_interrupt_cb();
          gpu_sweep::scatter_results(net, plan, cfg, pre, ap_copy, rows_copy,
                                     out_src, flags_src, mf_src, result,
                                     mf_src_base_word);
        },
        /*wait_inflight=*/true);
    commit_finished_groups(finished_copy);
  };

  struct GroupSlice {
    size_t group_idx = 0u;
    std::vector<size_t> rows;
  };
  std::vector<GroupSlice> g_slices;
  g_slices.reserve(groups_to_run.size());
  size_t total_rows = 0u;
  for (size_t g : groups_to_run) {
    const size_t base = g * static_cast<size_t>(cfg.width);
    const size_t rem = static_cast<size_t>(cfg.n_sweep) - base;
    const size_t active =
        std::min<size_t>(static_cast<size_t>(cfg.width), rem);
    GroupSlice gs;
    gs.group_idx = g;
    gs.rows.resize(active);
    for (size_t l = 0u; l < active; ++l) gs.rows[l] = base + l;
    total_rows += active;
    g_slices.push_back(std::move(gs));
  }
  if (total_rows == 0u) return;

  uint32_t b_cap = 0u;
  uint32_t b_stride_dummy = 16u;
  gpu_sweep::compute_auto_batch_cap(
      net, plan, cfg, pre, prebuilt_ap,
      static_cast<uint32_t>(std::min<size_t>(total_rows, 4096u)),
      max_ssbo, max_alloc, dev_local, b_cap, b_stride_dummy, is_unified);
  result.gpu_batch_size = static_cast<int>(b_cap);
  result.gpu_hybrid_feature_readback = prebuilt_ap.has_hybrid_host_feats;

  const uint64_t min_sb_limit =
      std::min(max_ssbo > 0u ? max_ssbo : UINT64_MAX,
               max_alloc > 0u ? max_alloc : UINT64_MAX);
  auto check_plan_storage_fits = [&](const gpu_sweep::GpuPreparedBatchPlan &bp) {
    if (min_sb_limit == UINT64_MAX) return;
    auto check_arena = [&](const char *label, size_t words) {
      const uint64_t bytes =
          static_cast<uint64_t>(words) * static_cast<uint64_t>(sizeof(uint32_t));
      if (bytes > min_sb_limit) {
        throw std::runtime_error(
            std::string("GPU sweep arena '") + label + "' (" +
            std::to_string(bytes) + " B) exceeds device storage buffer limit (" +
            std::to_string(min_sb_limit) + " B) even at B_batch=" +
            std::to_string(bp.batch_rows.size()));
      }
    };
    check_arena("static", bp.static_words.size());
    check_arena("sim", bp.sim_total_words);
    check_arena("mf", bp.mf_total_words);
    check_arena("out", bp.out_total_words);
    check_arena("flags", bp.flags_total_words);
  };

  size_t gi = 0u;
  size_t row_off_in_group = 0u;
  while (gi < g_slices.size()) {
    std::vector<size_t> batch_rows;
    std::vector<size_t> finished_groups_in_batch;
    while (gi < g_slices.size()) {
      const GroupSlice &gs = g_slices[gi];
      const size_t rem_in_g = gs.rows.size() - row_off_in_group;
      if (!batch_rows.empty() &&
          batch_rows.size() + rem_in_g > static_cast<size_t>(b_cap)) {
        break;
      }
      const size_t take = std::min<size_t>(
          rem_in_g, static_cast<size_t>(b_cap) - batch_rows.size());
      for (size_t k = 0u; k < take; ++k) {
        batch_rows.push_back(gs.rows[row_off_in_group + k]);
      }
      row_off_in_group += take;
      if (row_off_in_group >= gs.rows.size()) {
        finished_groups_in_batch.push_back(gi);
        ++gi;
        row_off_in_group = 0u;
      } else {
        break;
      }
    }

    gpu_sweep::ArenaPlan batch_ap = prebuilt_ap;
    gpu_sweep::GpuPreparedBatchPlan batch_plan =
        gpu_sweep::prepare_gpu_batch_plan(
            net, plan, cfg, pre, batch_ap, batch_rows, /*b_stride=*/0u,
            max_wg_x, resolved_dev.force_ds64);
    check_plan_storage_fits(batch_plan);

    PendingBatch prev = std::move(pending);
    pending.active = false;

    const auto next_rb = session.submit_batch_async_readback(
        batch_ap, batch_plan, check_interrupt_cb);
    pending.rb = next_rb;
    pending.ap = std::move(batch_ap);
    pending.batch_rows = std::move(batch_plan.batch_rows);
    pending.finished_groups.clear();
    pending.finished_groups.reserve(finished_groups_in_batch.size());
    for (size_t fg : finished_groups_in_batch) {
      const GroupSlice &gs = g_slices[fg];
      pending.finished_groups.emplace_back(gs.group_idx, gs.rows.size());
    }
    pending.active = true;

    if (prev.active) {
      // submit_batch_async_readback() already waited on prev's GPU work before
      // submitting pending into the alternate staging slot, so scatter prev
      // without waiting for pending (enabling CPU/GPU ping-pong overlap).
      session.finish_deferred_readback(
          prev.rb,
          [&](const uint32_t *out_src, const uint32_t *flags_src,
              const uint32_t *mf_src, size_t mf_src_base_word) {
            if (check_interrupt_cb) check_interrupt_cb();
            gpu_sweep::scatter_results(net, plan, cfg, pre, prev.ap,
                                       prev.batch_rows, out_src, flags_src,
                                       mf_src, result, mf_src_base_word);
          },
          /*wait_inflight=*/false);
      commit_finished_groups(prev.finished_groups);
    }
  }
  flush_pending();
  pending_guard.session = nullptr;
}

/// @brief Execute a batch of sweep groups on Vulkan using the default GPU context.
/// @ingroup tvb_sim
inline void execute_vulkan_groups(
    const CompiledNetwork &net, const MonitorPlan &plan,
    const SweepConfig &cfg, const sweep_detail::SweepPrecomputed &pre,
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<size_t> &groups_to_run,
    std::vector<uint8_t> &completed_groups, SweepResult &result,
    const std::function<void()> &check_interrupt_cb) {
  execute_vulkan_groups(tvb::gpu::GpuContext::default_context(), net, plan, cfg,
                        pre, resolved_dev, groups_to_run, completed_groups,
                        result, check_interrupt_cb);
}

/// @brief Execute a generic 20-op DL forward/backward command tape on Vulkan using @p gpu_ctx.
/// @ingroup tvb_sim
/// @param gpu_ctx GPU context owning the shader archive and device caches.
/// @param resolved_dev Target resolved Vulkan device.
/// @param static_words Packed static arena words.
/// @param sim_init_words Initial simulation arena words.
/// @param mf_init_words Initial monitor/feature arena words.
/// @param cmd_meta_ptr Pointer to command metadata `[pid, wg_x, cmd_idx, flags]` tuples.
/// @param n_cmds Number of commands in the tape.
/// @param pc_words_ptr Pointer to 16-word push-constant blocks per command.
/// @param sim_total_words Total size of SimArena in 32-bit words.
/// @param mf_total_words Total size of MonFeatArena in 32-bit words.
/// @param out_total_words Total size of OutArena in 32-bit words.
/// @param flags_total_words Total size of FlagsArena in 32-bit words.
/// @param out_dst Host output float buffer of length `out_total_words` (or `nullptr`).
/// @param check_interrupt_cb Optional cancellation callback.
/// @throws std::runtime_error If DL SPIR-V shaders or Vulkan device are unavailable.
inline void execute_vulkan_dl_tape(
    tvb::gpu::GpuContext &gpu_ctx, const ResolvedSweepDevice &resolved_dev,
    const std::vector<uint32_t> &static_words,
    const std::vector<uint32_t> &sim_init_words,
    const std::vector<uint32_t> &mf_init_words, const uint32_t *cmd_meta_ptr,
    size_t n_cmds, const uint32_t *pc_words_ptr, uint32_t sim_total_words,
    uint32_t mf_total_words, uint32_t out_total_words,
    uint32_t flags_total_words, float *out_dst,
    const std::function<void()> &check_interrupt_cb = {}) {
  auto arch = gpu_ctx.try_shader_archive_ptr();
  if (arch == nullptr || !arch->has_all_dl_spv()) {
    throw std::runtime_error("DL SPIR-V shaders unavailable");
  }
  const int dev_idx = resolved_dev.device.device_index;
  if (dev_idx < 0) {
    throw std::runtime_error("no Vulkan device resolved for DL tape execution");
  }
  auto ctx =
      vulkan_detail::vulkan_context_cache(gpu_ctx)->get_or_create(dev_idx);
  const uint32_t max_wg_x =
      ctx->props.limits.maxComputeWorkGroupCount[0] > 0u
          ? ctx->props.limits.maxComputeWorkGroupCount[0]
          : 65535u;

  gpu_sweep::GpuPreparedBatchPlan bp;
  const uint32_t used_dl_mask = gpu_sweep::build_dl_tape_batch_plan(
      static_words, sim_init_words, mf_init_words, cmd_meta_ptr, n_cmds,
      pc_words_ptr, sim_total_words, mf_total_words, out_total_words,
      flags_total_words, max_wg_x, /*insert_barriers=*/true, bp);

  uint32_t *out_u32 =
      (out_dst != nullptr && out_total_words > 0u)
          ? reinterpret_cast<uint32_t *>(out_dst)
          : nullptr;
  gpu_sweep::ArenaPlan dummy_ap;
  std::lock_guard<std::mutex> exec_lk(ctx->exec_mu);
  vulkan_detail::VulkanSweepSession &session = ctx->get_or_create_dl_session();
  session.run_batch(dummy_ap, bp, out_u32, nullptr, nullptr, check_interrupt_cb,
                    /*is_dl=*/true, used_dl_mask);
}

/// @brief Execute a generic 20-op DL forward/backward command tape on Vulkan using the default GPU context.
/// @ingroup tvb_sim
/// @param resolved_dev Target resolved Vulkan device.
/// @param static_words Packed static arena words.
/// @param sim_init_words Initial simulation arena words.
/// @param mf_init_words Initial monitor/feature arena words.
/// @param cmd_meta_ptr Pointer to command metadata `[pid, wg_x, cmd_idx, flags]` tuples.
/// @param n_cmds Number of commands in the tape.
/// @param pc_words_ptr Pointer to 16-word push-constant blocks per command.
/// @param sim_total_words Total size of SimArena in 32-bit words.
/// @param mf_total_words Total size of MonFeatArena in 32-bit words.
/// @param out_total_words Total size of OutArena in 32-bit words.
/// @param flags_total_words Total size of FlagsArena in 32-bit words.
/// @param out_dst Host output float buffer of length `out_total_words` (or `nullptr`).
/// @param check_interrupt_cb Optional cancellation callback.
/// @throws std::runtime_error If DL SPIR-V shaders or Vulkan device are unavailable.
inline void execute_vulkan_dl_tape(
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<uint32_t> &static_words,
    const std::vector<uint32_t> &sim_init_words,
    const std::vector<uint32_t> &mf_init_words, const uint32_t *cmd_meta_ptr,
    size_t n_cmds, const uint32_t *pc_words_ptr, uint32_t sim_total_words,
    uint32_t mf_total_words, uint32_t out_total_words,
    uint32_t flags_total_words, float *out_dst,
    const std::function<void()> &check_interrupt_cb = {}) {
  execute_vulkan_dl_tape(tvb::gpu::GpuContext::default_context(), resolved_dev,
                         static_words, sim_init_words, mf_init_words,
                         cmd_meta_ptr, n_cmds, pc_words_ptr, sim_total_words,
                         mf_total_words, out_total_words, flags_total_words,
                         out_dst, check_interrupt_cb);
}

}  // namespace tvb::ir

#endif  // TVB_SWEEP_HAS_PRECOMPUTED && !TVB_SWEEP_VULKAN_PRECOMPUTED_HPP
