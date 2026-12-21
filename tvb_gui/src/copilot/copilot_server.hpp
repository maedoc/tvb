// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio") — Localhost Live Copilot IPC Server & Client.
// Enables tvb-mcp to inspect, control, and screenshot a live running tvb-studio (GUI)
// or tvb-tui (TUI) session safely on the UI main thread.
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <string>
#include <thread>

#include <nlohmann/json.hpp>

namespace tvb_gui {
namespace copilot {

struct CopilotDiscoveryInfo {
  int64_t pid = 0;
  std::string surface;       // "gui" | "tui"
  std::string host = "127.0.0.1";
  int port = 0;
  std::string token;
  std::string storage_root;
  std::string session_id;
};

struct DeferredReply {
  explicit DeferredReply(std::function<void(const nlohmann::json&)> fn)
      : reply_fn(std::move(fn)) {}
  void send(const nlohmann::json& resp) {
    if (sent.exchange(true)) return;
    if (reply_fn) reply_fn(resp);
  }
  std::atomic<bool> sent{false};
  std::function<void(const nlohmann::json&)> reply_fn;
};

// Handler returns std::nullopt if it will reply asynchronously via DeferredReply
// (e.g. GUI OpenGL screenshot captured after ImGui::Render before SwapWindow).
using CopilotRequestHandler = std::function<std::optional<nlohmann::json>(
    const std::string& method,
    const nlohmann::json& params,
    const std::shared_ptr<DeferredReply>& deferred)>;

class CopilotServer {
 public:
  CopilotServer() = default;
  ~CopilotServer();

  CopilotServer(const CopilotServer&) = delete;
  CopilotServer& operator=(const CopilotServer&) = delete;

  bool start(const std::string& storage_root,
             const std::string& surface,
             const std::string& session_id,
             int requested_port = 0,
             std::function<void()> on_wakeup = nullptr,
             std::string* err = nullptr);
  void stop();

  void update_session_id(const std::string& session_id);
  bool is_running() const { return running_.load(std::memory_order_acquire); }
  int port() const { return port_; }
  const std::string& discovery_path() const { return discovery_path_; }
  bool client_recently_active(double within_seconds = 10.0) const;

  // Must be called exclusively on the UI main thread.
  // Returns number of requests drained.
  size_t drain_on_main_thread(const CopilotRequestHandler& handler);

 private:
  struct PendingRequest {
    std::string method;
    nlohmann::json params;
    std::shared_ptr<DeferredReply> deferred;
  };

  void accept_loop();
  void handle_client_socket(int client_fd);
  bool write_discovery_file(std::string* err);
  void remove_discovery_file();

  std::string storage_root_;
  std::string surface_;
  std::string session_id_;
  std::string token_;
  std::string discovery_path_;
  int listen_fd_ = -1;
  int port_ = 0;

  std::atomic<bool> running_{false};
  std::atomic<int64_t> last_client_epoch_ms_{0};
  std::function<void()> on_wakeup_;
  std::thread accept_thread_;

  mutable std::mutex queue_mtx_;
  std::queue<PendingRequest> pending_queue_;
  mutable std::mutex meta_mtx_;
};

// Lightweight discovery + TCP JSON-RPC client used by tvb-mcp.
class CopilotClient {
 public:
  static std::string discovery_file_for_storage(const std::string& storage_root);
  static std::optional<CopilotDiscoveryInfo> read_discovery(const std::string& storage_root);

  // Connects to 127.0.0.1:<port>, sends authenticated JSON-RPC request line,
  // and reads one JSON response line. Returns std::nullopt on transport error.
  static std::optional<nlohmann::json> call(const CopilotDiscoveryInfo& info,
                                            const std::string& method,
                                            const nlohmann::json& params,
                                            int timeout_ms = 20000,
                                            std::string* err = nullptr);

  // Returns live discovery info iff copilot.json exists and responds to copilot.ping.
  static std::optional<CopilotDiscoveryInfo> probe_live(const std::string& storage_root,
                                                        int timeout_ms = 750);
};

// Shared base64 encoder (used for PNG image MCP responses).
std::string base64_encode(const uint8_t* data, size_t len);

// Helper to strip ANSI escape sequences for plain-text TUI snapshots.
std::string strip_ansi_escapes(const std::string& s);

}  // namespace copilot
}  // namespace tvb_gui
