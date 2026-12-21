// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio") — Localhost Live Copilot IPC Server & Client.
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "copilot_server.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <random>
#include <sstream>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#if !defined(__EMSCRIPTEN__) && !defined(__ANDROID__) && \
    !(defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE) && \
    !defined(_WIN32)
#define TVB_COPILOT_POSIX 1
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace tvb_gui {
namespace copilot {

namespace {

int64_t now_epoch_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::string generate_hex_token() {
  std::random_device rd;
  std::ostringstream oss;
  oss << std::hex << std::setfill('0');
  for (int i = 0; i < 4; ++i) {
    oss << std::setw(8) << rd();
  }
  return oss.str();
}

#ifdef TVB_COPILOT_POSIX

bool send_all(int fd, const char* data, size_t len) {
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::send(fd, data + off, len - off,
#ifdef MSG_NOSIGNAL
                             MSG_NOSIGNAL
#else
                             0
#endif
    );
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

std::string recv_line(int fd, size_t max_bytes, int timeout_ms, bool* ok) {
  if (ok) *ok = false;
  std::string buf;
  buf.reserve(512);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  char ch = '\0';
  while (buf.size() < max_bytes) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return {};
    const int rem_ms = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    const int pr = ::poll(&pfd, 1, std::max(1, rem_ms));
    if (pr < 0) {
      if (errno == EINTR) continue;
      return {};
    }
    if (pr == 0) return {};
    const ssize_t n = ::recv(fd, &ch, 1, 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return {};
    }
    if (ch == '\n') {
      if (ok) *ok = true;
      return buf;
    }
    if (ch != '\r') buf.push_back(ch);
  }
  return {};
}

bool constant_time_equal(const std::string& a, const std::string& b) {
  if (a.size() != b.size()) return false;
  unsigned char diff = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    diff |= static_cast<unsigned char>(a[i] ^ b[i]);
  }
  return diff == 0;
}

#endif  // TVB_COPILOT_POSIX

}  // namespace

std::string base64_encode(const uint8_t* data, size_t len) {
  static constexpr char kTable[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2u) / 3u) * 4u);
  for (size_t i = 0; i < len; i += 3u) {
    const uint32_t b0 = data[i];
    const uint32_t b1 = (i + 1u < len) ? data[i + 1u] : 0u;
    const uint32_t b2 = (i + 2u < len) ? data[i + 2u] : 0u;
    const uint32_t triple = (b0 << 16u) | (b1 << 8u) | b2;
    out.push_back(kTable[(triple >> 18u) & 0x3fu]);
    out.push_back(kTable[(triple >> 12u) & 0x3fu]);
    out.push_back((i + 1u < len) ? kTable[(triple >> 6u) & 0x3fu] : '=');
    out.push_back((i + 2u < len) ? kTable[triple & 0x3fu] : '=');
  }
  return out;
}

std::string strip_ansi_escapes(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c == 0x1b && i + 1u < s.size() && s[i + 1u] == '[') {
      i += 2u;
      while (i < s.size()) {
        const unsigned char t = static_cast<unsigned char>(s[i]);
        ++i;
        if (t >= 0x40 && t <= 0x7e) break;
      }
      continue;
    }
    if (c == 0x1b && i + 1u < s.size() && s[i + 1u] == ']') {
      // OSC sequence
      i += 2u;
      while (i < s.size()) {
        if (s[i] == 0x07) {
          ++i;
          break;
        }
        if (s[i] == 0x1b && i + 1u < s.size() && s[i + 1u] == '\\') {
          i += 2u;
          break;
        }
        ++i;
      }
      continue;
    }
    out.push_back(s[i]);
    ++i;
  }
  return out;
}

std::string CopilotClient::discovery_file_for_storage(const std::string& storage_root) {
  return (fs::path(storage_root) / "copilot.json").string();
}

std::optional<CopilotDiscoveryInfo> CopilotClient::read_discovery(const std::string& storage_root) {
  const std::string path = discovery_file_for_storage(storage_root);
  std::ifstream ifs(path);
  if (!ifs) return std::nullopt;
  nlohmann::json j;
  try {
    ifs >> j;
  } catch (...) {
    return std::nullopt;
  }
  if (!j.is_object()) return std::nullopt;
  CopilotDiscoveryInfo info;
  info.pid = j.value("pid", int64_t{0});
  info.surface = j.value("surface", std::string{});
  info.host = j.value("host", std::string("127.0.0.1"));
  info.port = j.value("port", 0);
  info.token = j.value("token", std::string{});
  info.storage_root = j.value("storage_root", std::string{});
  info.session_id = j.value("session_id", std::string{});
  if (info.port <= 0 || info.port > 65535 || info.token.empty()) return std::nullopt;
  // Restrict strictly to loopback for safety.
  if (info.host != "127.0.0.1" && info.host != "localhost") return std::nullopt;
  return info;
}

std::optional<nlohmann::json> CopilotClient::call(const CopilotDiscoveryInfo& info,
                                                  const std::string& method,
                                                  const nlohmann::json& params,
                                                  int timeout_ms,
                                                  std::string* err) {
#ifdef TVB_COPILOT_POSIX
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    if (err) *err = std::strerror(errno);
    return std::nullopt;
  }
  struct sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(info.port));
  if (::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) != 1) {
    ::close(fd);
    if (err) *err = "Invalid loopback address.";
    return std::nullopt;
  }
  if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    if (err) *err = std::strerror(errno);
    ::close(fd);
    return std::nullopt;
  }

  nlohmann::json req = {
      {"token", info.token},
      {"method", method},
      {"params", params.is_object() ? params : nlohmann::json::object()},
  };
  std::string line = req.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
  line.push_back('\n');
  if (!send_all(fd, line.data(), line.size())) {
    if (err) *err = "Failed sending request to copilot server.";
    ::close(fd);
    return std::nullopt;
  }

  bool read_ok = false;
  // Allow up to 64 MB for high-DPI PNG screenshot responses.
  const std::string resp_line = recv_line(fd, 64u * 1024u * 1024u, timeout_ms, &read_ok);
  ::close(fd);
  if (!read_ok || resp_line.empty()) {
    if (err) *err = "Timed out or closed waiting for copilot response.";
    return std::nullopt;
  }
  try {
    return nlohmann::json::parse(resp_line);
  } catch (const std::exception& e) {
    if (err) *err = std::string("Malformed copilot response JSON: ") + e.what();
    return std::nullopt;
  }
#else
  (void)info;
  (void)method;
  (void)params;
  (void)timeout_ms;
  if (err) *err = "Copilot IPC is unavailable on this platform.";
  return std::nullopt;
#endif
}

std::optional<CopilotDiscoveryInfo> CopilotClient::probe_live(const std::string& storage_root,
                                                              int timeout_ms) {
  auto info = read_discovery(storage_root);
  if (!info) return std::nullopt;
  std::string err;
  auto resp = call(*info, "copilot.ping", nlohmann::json::object(), timeout_ms, &err);
  if (!resp || !resp->is_object() || !resp->value("ok", false)) return std::nullopt;
  if (resp->contains("result") && (*resp)["result"].is_object()) {
    const auto& r = (*resp)["result"];
    if (r.contains("session_id") && r["session_id"].is_string()) {
      info->session_id = r["session_id"].get<std::string>();
    }
    if (r.contains("surface") && r["surface"].is_string()) {
      info->surface = r["surface"].get<std::string>();
    }
  }
  return info;
}

CopilotServer::~CopilotServer() {
  stop();
}

bool CopilotServer::start(const std::string& storage_root,
                          const std::string& surface,
                          const std::string& session_id,
                          int requested_port,
                          std::function<void()> on_wakeup,
                          std::string* err) {
#ifdef TVB_COPILOT_POSIX
  stop();
  {
    std::lock_guard<std::mutex> lk(meta_mtx_);
    storage_root_ = storage_root;
    surface_ = surface;
    session_id_ = session_id;
    token_ = generate_hex_token();
    discovery_path_ = CopilotClient::discovery_file_for_storage(storage_root);
  }
  on_wakeup_ = std::move(on_wakeup);

  std::error_code ec;
  fs::create_directories(storage_root, ec);

  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    if (err) *err = std::strerror(errno);
    return false;
  }
  int reuse = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
#ifdef SO_NOSIGPIPE
  int nosig = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif

  struct sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(std::clamp(requested_port, 0, 65535)));
  if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    if (err) *err = std::string("copilot bind failed: ") + std::strerror(errno);
    ::close(fd);
    return false;
  }
  if (::listen(fd, 16) != 0) {
    if (err) *err = std::string("copilot listen failed: ") + std::strerror(errno);
    ::close(fd);
    return false;
  }

  socklen_t len = sizeof(addr);
  if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&addr), &len) != 0) {
    if (err) *err = std::string("copilot getsockname failed: ") + std::strerror(errno);
    ::close(fd);
    return false;
  }
  listen_fd_ = fd;
  port_ = ntohs(addr.sin_port);

  if (!write_discovery_file(err)) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    port_ = 0;
    return false;
  }

  running_.store(true, std::memory_order_release);
  accept_thread_ = std::thread(&CopilotServer::accept_loop, this);
  return true;
#else
  (void)storage_root;
  (void)surface;
  (void)session_id;
  (void)requested_port;
  (void)on_wakeup;
  (void)err;
  return false;
#endif
}

void CopilotServer::stop() {
#ifdef TVB_COPILOT_POSIX
  const bool was_running = running_.exchange(false, std::memory_order_acq_rel);
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (was_running && accept_thread_.joinable()) {
    accept_thread_.join();
  }
  // Fail any pending requests cleanly so no caller hangs during shutdown.
  std::queue<PendingRequest> leftover;
  {
    std::lock_guard<std::mutex> lk(queue_mtx_);
    std::swap(leftover, pending_queue_);
  }
  while (!leftover.empty()) {
    leftover.front().deferred->send({{"ok", false}, {"error", "Copilot server shutting down."}});
    leftover.pop();
  }
  remove_discovery_file();
  port_ = 0;
#endif
}

void CopilotServer::update_session_id(const std::string& session_id) {
#ifdef TVB_COPILOT_POSIX
  {
    std::lock_guard<std::mutex> lk(meta_mtx_);
    if (session_id_ == session_id) return;
    session_id_ = session_id;
  }
  if (running_.load(std::memory_order_acquire)) {
    std::string ignored;
    write_discovery_file(&ignored);
  }
#else
  (void)session_id;
#endif
}

bool CopilotServer::client_recently_active(double within_seconds) const {
  const int64_t last = last_client_epoch_ms_.load(std::memory_order_acquire);
  if (last <= 0) return false;
  return (now_epoch_ms() - last) <= static_cast<int64_t>(within_seconds * 1000.0);
}

size_t CopilotServer::drain_on_main_thread(const CopilotRequestHandler& handler) {
  std::queue<PendingRequest> batch;
  {
    std::lock_guard<std::mutex> lk(queue_mtx_);
    if (pending_queue_.empty()) return 0u;
    std::swap(batch, pending_queue_);
  }
  size_t count = 0;
  while (!batch.empty()) {
    PendingRequest req = std::move(batch.front());
    batch.pop();
    ++count;
    try {
      auto maybe_resp = handler(req.method, req.params, req.deferred);
      if (maybe_resp.has_value()) {
        req.deferred->send(*maybe_resp);
      }
    } catch (const std::exception& e) {
      req.deferred->send({{"ok", false}, {"error", e.what()}});
    } catch (...) {
      req.deferred->send({{"ok", false}, {"error", "Unhandled exception in copilot handler."}});
    }
  }
  return count;
}

bool CopilotServer::write_discovery_file(std::string* err) {
#ifdef TVB_COPILOT_POSIX
  nlohmann::json j;
  std::string path;
  {
    std::lock_guard<std::mutex> lk(meta_mtx_);
    path = discovery_path_;
    j = {
        {"pid", static_cast<int64_t>(::getpid())},
        {"surface", surface_},
        {"host", "127.0.0.1"},
        {"port", port_},
        {"token", token_},
        {"storage_root", storage_root_},
        {"session_id", session_id_},
    };
  }
  if (path.empty()) return false;
  const std::string tmp_path = path + ".tmp." + std::to_string(::getpid());
  const std::string body = j.dump(2) + "\n";
  const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) {
    if (err) *err = std::strerror(errno);
    return false;
  }
  ::fchmod(fd, 0600);
  size_t off = 0;
  bool ok = true;
  while (off < body.size()) {
    const ssize_t n = ::write(fd, body.data() + off, body.size() - off);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      ok = false;
      break;
    }
    off += static_cast<size_t>(n);
  }
  ::close(fd);
  if (!ok) {
    ::unlink(tmp_path.c_str());
    if (err) *err = "Failed writing copilot discovery file.";
    return false;
  }
  if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
    if (err) *err = std::strerror(errno);
    ::unlink(tmp_path.c_str());
    return false;
  }
  return true;
#else
  (void)err;
  return false;
#endif
}

void CopilotServer::remove_discovery_file() {
#ifdef TVB_COPILOT_POSIX
  std::string path;
  {
    std::lock_guard<std::mutex> lk(meta_mtx_);
    path = discovery_path_;
  }
  if (path.empty()) return;
  auto existing = CopilotClient::read_discovery(fs::path(path).parent_path().string());
  if (existing && existing->pid == static_cast<int64_t>(::getpid())) {
    std::error_code ec;
    fs::remove(path, ec);
  }
#endif
}

void CopilotServer::accept_loop() {
#ifdef TVB_COPILOT_POSIX
  while (running_.load(std::memory_order_acquire)) {
    struct pollfd pfd{};
    pfd.fd = listen_fd_;
    pfd.events = POLLIN;
    const int pr = ::poll(&pfd, 1, 100);
    if (pr < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (pr == 0) continue;
    struct sockaddr_in cli_addr{};
    socklen_t cli_len = sizeof(cli_addr);
    const int cfd = ::accept(listen_fd_, reinterpret_cast<struct sockaddr*>(&cli_addr), &cli_len);
    if (cfd < 0) {
      if (errno == EINTR) continue;
      if (!running_.load(std::memory_order_acquire)) break;
      continue;
    }
#ifdef SO_NOSIGPIPE
    int nosig = 1;
    ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
    // Handle inline per connection — requests are short single-RPC roundtrips.
    handle_client_socket(cfd);
    ::close(cfd);
  }
#endif
}

void CopilotServer::handle_client_socket(int client_fd) {
#ifdef TVB_COPILOT_POSIX
  bool read_ok = false;
  const std::string line = recv_line(client_fd, 4u * 1024u * 1024u, 5000, &read_ok);
  if (!read_ok || line.empty()) return;

  nlohmann::json req;
  try {
    req = nlohmann::json::parse(line);
  } catch (...) {
    const std::string bad = "{\"ok\":false,\"error\":\"Invalid JSON request\"}\n";
    send_all(client_fd, bad.data(), bad.size());
    return;
  }

  std::string expected_token;
  std::string cur_surface;
  std::string cur_session_id;
  {
    std::lock_guard<std::mutex> lk(meta_mtx_);
    expected_token = token_;
    cur_surface = surface_;
    cur_session_id = session_id_;
  }
  const std::string got_token = req.value("token", std::string{});
  if (!constant_time_equal(got_token, expected_token)) {
    const std::string bad = "{\"ok\":false,\"error\":\"Unauthorized copilot token\"}\n";
    send_all(client_fd, bad.data(), bad.size());
    return;
  }

  const std::string method = req.value("method", std::string{});
  const nlohmann::json params =
      req.contains("params") && req["params"].is_object() ? req["params"] : nlohmann::json::object();

  // Answer copilot.ping directly on the acceptor thread so probes never wait on rendering.
  if (method == "copilot.ping") {
    const nlohmann::json pong = {
        {"ok", true},
        {"result",
         {
             {"pid", static_cast<int64_t>(::getpid())},
             {"surface", cur_surface},
             {"session_id", cur_session_id},
             {"port", port_},
         }},
    };
    const std::string out = pong.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n";
    send_all(client_fd, out.data(), out.size());
    return;
  }

  last_client_epoch_ms_.store(now_epoch_ms(), std::memory_order_release);

  auto prom = std::make_shared<std::promise<nlohmann::json>>();
  auto fut = prom->get_future();
  auto deferred = std::make_shared<DeferredReply>(
      [prom](const nlohmann::json& resp) { prom->set_value(resp); });

  {
    std::lock_guard<std::mutex> lk(queue_mtx_);
    if (!running_.load(std::memory_order_acquire)) {
      const std::string bad = "{\"ok\":false,\"error\":\"Copilot server shutting down\"}\n";
      send_all(client_fd, bad.data(), bad.size());
      return;
    }
    pending_queue_.push(PendingRequest{method, params, deferred});
  }
  if (on_wakeup_) {
    on_wakeup_();
  }

  nlohmann::json resp;
  if (fut.wait_for(std::chrono::seconds(15)) == std::future_status::ready) {
    resp = fut.get();
  } else {
    resp = {{"ok", false}, {"error", "Timed out waiting for UI main thread."}};
  }
  const std::string out = resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n";
  send_all(client_fd, out.data(), out.size());
#else
  (void)client_fd;
#endif
}

}  // namespace copilot
}  // namespace tvb_gui
