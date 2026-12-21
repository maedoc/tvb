// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "queue_panel.hpp"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <cerrno>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

#include "../app/studio_app.hpp"
#include "theme.hpp"

namespace tvb_gui {
namespace ui {

namespace {

ImVec4 severity_color(app::NoticeSeverity sev, const RetroPalette& pal) {
  switch (sev) {
    case app::NoticeSeverity::Success: return pal.accent;
    case app::NoticeSeverity::Warning: return pal.warn;
    case app::NoticeSeverity::Error: return pal.danger;
    case app::NoticeSeverity::Info:
    default: return pal.secondary;
  }
}

#if defined(__APPLE__)
std::mutex& notif_pid_mutex() {
  static std::mutex m;
  return m;
}

std::vector<pid_t>& notif_pids() {
  static std::vector<pid_t> pids;
  return pids;
}

std::string sanitize_notification_str(const std::string& in) {
  std::string out;
  out.reserve(std::min<size_t>(in.size(), 180));
  size_t i = 0;
  while (i < in.size()) {
    const unsigned char c = static_cast<unsigned char>(in[i]);
    if (c < 0x80) {
      if (out.size() + 1 > 180) break;
      if (c == '\n' || c == '\r' || c == '\t') out.push_back(' ');
      else if (c >= 32 && c != 0x7F) out.push_back(static_cast<char>(c));
      ++i;
    } else {
      size_t seq_len = 1;
      if ((c & 0xE0) == 0xC0) seq_len = 2;
      else if ((c & 0xF0) == 0xE0) seq_len = 3;
      else if ((c & 0xF8) == 0xF0) seq_len = 4;
      else { ++i; continue; }
      if (i + seq_len > in.size()) break;
      bool valid = true;
      for (size_t k = 1; k < seq_len; ++k) {
        if ((static_cast<unsigned char>(in[i + k]) & 0xC0) != 0x80) {
          valid = false;
          break;
        }
      }
      if (!valid) { ++i; continue; }
      if (out.size() + seq_len > 180) break;
      out.append(in, i, seq_len);
      i += seq_len;
    }
  }
  return out;
}
#endif

}  // namespace

void reap_desktop_notifications() {
#if defined(__APPLE__)
  std::lock_guard<std::mutex> lk(notif_pid_mutex());
  auto& pids = notif_pids();
  for (auto it = pids.begin(); it != pids.end();) {
    const pid_t r = waitpid(*it, nullptr, WNOHANG);
    if (r > 0 || (r < 0 && errno == ECHILD)) {
      it = pids.erase(it);
    } else {
      ++it;
    }
  }
#endif
}

void send_desktop_notification(const std::string& title, const std::string& body) {
#if defined(__APPLE__)
  reap_desktop_notifications();
  static constexpr const char* kScript =
      "on run argv\n"
      "  display notification (item 1 of argv) with title \"TVB Studio\" subtitle (item 2 of argv)\n"
      "end run";
  const std::string safe_title = sanitize_notification_str(title);
  const std::string safe_body = sanitize_notification_str(body);
  const char* argv[] = {"/usr/bin/osascript", "-e", kScript, "--",
                        safe_body.c_str(), safe_title.c_str(), nullptr};
  pid_t pid = 0;
  if (posix_spawn(&pid, "/usr/bin/osascript", nullptr, nullptr,
                  const_cast<char* const*>(argv), environ) == 0 && pid > 0) {
    std::lock_guard<std::mutex> lk(notif_pid_mutex());
    notif_pids().push_back(pid);
  }
#else
  (void)title;
  (void)body;
#endif
}

void render_queue_window(app::AppContext& ctx, bool* p_open) {
  if (!p_open || !*p_open) return;

  const auto& pal = active_palette();
  const auto snap = ctx.jobs.queue_snapshot();

  ImGui::SetNextWindowSize(ImVec2(560.0f, 440.0f), ImGuiCond_FirstUseEver);
  if (!ImGui::Begin("WORK QUEUE [F9]", p_open)) {
    ImGui::End();
    return;
  }

  const size_t total_pending = (snap.has_active ? 1u : 0u) + snap.queued.size();
  draw_section_banner("QUEUE", "FIFO Background Job Queue & Completion ETA");

  // Summary strip
  if (total_pending == 0) {
    draw_led_badge("IDLE", pal.accent, true);
    ImGui::SameLine();
    ImGui::TextColored(pal.text_dim, "No active or queued jobs. Session completed: %d",
                       snap.session_completed_count);
  } else {
    draw_led_badge("ACTIVE", pal.secondary, true);
    ImGui::SameLine();
    ImGui::Text("%zu active + %zu queued",
                snap.has_active ? static_cast<size_t>(1) : static_cast<size_t>(0),
                snap.queued.size());
    ImGui::SameLine();
    std::string eta_str = "Queue ETA: ";
    if (snap.total_eta_s >= 0.0) {
      eta_str += "~" + app::format_duration_short(snap.total_eta_s);
      if (snap.total_eta_partial) eta_str += "+";
    } else {
      eta_str += "estimating...";
    }
    ImGui::TextColored(pal.accent, "| %s", eta_str.c_str());
  }

  // Controls row
#if defined(__APPLE__)
  ImGui::Checkbox("Desktop Alerts (macOS)", &ctx.desktop_notifications_enabled);
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip("Send macOS Notification Center alerts on queue milestones & completion");
  }
#else
  ImGui::BeginDisabled(true);
  bool desktop_unsupported = false;
  ImGui::Checkbox("Desktop Alerts (macOS only)", &desktop_unsupported);
  ImGui::EndDisabled();
  if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
    ImGui::SetTooltip("OS desktop alerts are currently supported on macOS");
  }
#endif
  ImGui::SameLine();
  if (!snap.queued.empty()) {
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.warn.x, pal.warn.y, pal.warn.z, 0.28f));
    if (ImGui::SmallButton("CLEAR QUEUED")) {
      ctx.jobs.clear_queued();
    }
    ImGui::PopStyleColor();
    ImGui::SameLine();
  }
  if (total_pending > 0) {
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.danger.x, pal.danger.y, pal.danger.z, 0.45f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(pal.danger.x, pal.danger.y, pal.danger.z, 0.72f));
    if (ImGui::SmallButton("STOP ALL")) {
      ctx.jobs.cancel_all();
    }
    ImGui::PopStyleColor(2);
  }

  ImGui::Separator();

  // Active Job Section
  ImGui::TextColored(pal.secondary, "RUNNING NOW");
  if (snap.has_active) {
    ImGui::BeginChild("##active_job_card", ImVec2(0.0f, 82.0f), ImGuiChildFlags_Borders);
    ImGui::TextColored(pal.accent, "[%s] #%llu  %s",
                       app::job_kind_badge(snap.active_kind),
                       static_cast<unsigned long long>(snap.active_id),
                       snap.active_title.c_str());
    const std::string elapsed_s = app::format_duration_short(snap.active_elapsed_s);
    const std::string eta_s = (snap.active_eta_s >= 0.0)
        ? ("ETA ~" + app::format_duration_short(snap.active_eta_s))
        : "ETA estimating...";
    const std::string overlay = snap.active_status + "  (" +
        std::to_string(static_cast<int>(std::llround(snap.active_progress_01 * 100.0))) + "%)";
    draw_stepped_progress_bar(snap.active_progress_01, ImVec2(-110.0f, 20.0f), overlay.c_str());
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.danger.x, pal.danger.y, pal.danger.z, 0.38f));
    if (ImGui::SmallButton("CANCEL JOB")) {
      ctx.jobs.request_cancel();
    }
    ImGui::PopStyleColor();
    ImGui::TextColored(pal.text_dim, "Elapsed: %s  |  %s", elapsed_s.c_str(), eta_s.c_str());
    ImGui::EndChild();
  } else {
    ImGui::TextDisabled("  (idle)");
  }

  ImGui::Spacing();
  ImGui::TextColored(pal.secondary, "QUEUED (%zu)", snap.queued.size());
  const float queue_h = snap.queued.empty() ? 38.0f : std::min(155.0f, 32.0f + 26.0f * static_cast<float>(snap.queued.size()));
  ImGui::BeginChild("##queued_jobs_list", ImVec2(0.0f, queue_h), ImGuiChildFlags_Borders);
  if (snap.queued.empty()) {
    ImGui::TextDisabled("Queue is empty — launch sweeps, simulations, or SBI jobs to queue them automatically.");
  } else if (ImGui::BeginTable("##q_table", 5,
                               ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
    ImGui::TableSetupColumn("#", ImGuiTableColumnFlags_WidthFixed, 26.0f);
    ImGui::TableSetupColumn("Kind", ImGuiTableColumnFlags_WidthFixed, 40.0f);
    ImGui::TableSetupColumn("Job", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("Est.", ImGuiTableColumnFlags_WidthFixed, 76.0f);
    ImGui::TableSetupColumn("Actions", ImGuiTableColumnFlags_WidthFixed, 84.0f);
    ImGui::TableHeadersRow();

    for (size_t i = 0; i < snap.queued.size(); ++i) {
      const auto& q = snap.queued[i];
      ImGui::TableNextRow();
      ImGui::PushID(static_cast<int>(q.id));
      ImGui::TableSetColumnIndex(0);
      ImGui::TextColored(pal.text_dim, "%zu", i + 1);
      ImGui::TableSetColumnIndex(1);
      ImGui::TextColored(pal.accent, "%s", app::job_kind_badge(q.kind));
      ImGui::TableSetColumnIndex(2);
      ImGui::TextUnformatted(q.title.c_str());
      ImGui::TableSetColumnIndex(3);
      if (q.est_duration_s >= 0.0) {
        ImGui::TextColored(pal.secondary, "~%s", app::format_duration_short(q.est_duration_s).c_str());
      } else {
        ImGui::TextDisabled("--");
      }
      ImGui::TableSetColumnIndex(4);
      if (i > 0) {
        if (ImGui::SmallButton("^")) ctx.jobs.move_queued_job(q.id, -1);
        ImGui::SameLine();
      }
      if (i + 1 < snap.queued.size()) {
        if (ImGui::SmallButton("v")) ctx.jobs.move_queued_job(q.id, +1);
        ImGui::SameLine();
      }
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.danger.x, pal.danger.y, pal.danger.z, 0.35f));
      if (ImGui::SmallButton("X")) ctx.jobs.cancel_queued_job(q.id);
      ImGui::PopStyleColor();
      ImGui::PopID();
    }
    ImGui::EndTable();
  }
  ImGui::EndChild();

  ImGui::Spacing();
  ImGui::TextColored(pal.secondary, "RECENT HISTORY (%zu)", snap.recent_history.size());
  if (!snap.recent_history.empty()) {
    ImGui::SameLine();
    if (ImGui::SmallButton("CLEAR LOG")) ctx.jobs.clear_history();
  }
  ImGui::BeginChild("##queue_history", ImVec2(0.0f, 0.0f), ImGuiChildFlags_Borders);
  if (snap.recent_history.empty()) {
    ImGui::TextDisabled("Completed jobs will appear here.");
  } else {
    for (auto it = snap.recent_history.rbegin(); it != snap.recent_history.rend(); ++it) {
      const auto& h = *it;
      const ImVec4 col = h.success ? pal.accent : (h.cancelled ? pal.warn : pal.danger);
      const char* tag = h.success ? "OK " : (h.cancelled ? "CAN" : "ERR");
      ImGui::TextColored(col, "[%s]", tag);
      ImGui::SameLine();
      ImGui::Text("[%s] %s (%s)", app::job_kind_badge(h.kind), h.title.c_str(),
                  app::format_duration_short(h.duration_seconds).c_str());
      if (!h.message.empty()) {
        ImGui::TextColored(pal.text_dim, "     %s", h.message.c_str());
      }
    }
  }
  ImGui::EndChild();

  ImGui::End();
}

void render_toast_notifications(app::AppContext& ctx) {
  reap_desktop_notifications();
  const auto now = std::chrono::steady_clock::now();
  // Prune expired toast banners
  ctx.toast_banners.erase(
      std::remove_if(ctx.toast_banners.begin(), ctx.toast_banners.end(),
                     [&](const app::ToastBanner& b) {
                       const double age = std::chrono::duration<double>(now - b.created_at).count();
                       return age >= b.lifetime_s;
                     }),
      ctx.toast_banners.end());

  if (ctx.toast_banners.empty()) return;

  const auto& pal = active_palette();
  ImGuiViewport* vp = ImGui::GetMainViewport();
  const float pad = 12.0f;
  const float avail_w = std::max(0.0f, vp->WorkSize.x - 16.0f);
  const float min_right = std::min(340.0f, std::max(200.0f, avail_w * 0.31f));
  const float max_right = std::max(min_right, std::min(500.0f, avail_w * 0.42f));
  const float right_inspector_w =
      ctx.show_right_sidebar ? (std::clamp(vp->WorkSize.x * 0.31f, min_right, max_right) + 18.0f) : 0.0f;
  const float toast_w = std::min(330.0f, std::max(220.0f, vp->WorkSize.x - right_inspector_w - 40.0f));
  const float wrap_w = toast_w - 20.0f;
  const float toast_x = vp->WorkPos.x + vp->WorkSize.x - right_inspector_w - toast_w - pad;
  float cur_y = vp->WorkPos.y + vp->WorkSize.y - 72.0f;

  // Show up to 4 most recent banners stacked upward above composer bar, left of right inspector
  const size_t max_show = std::min<size_t>(4u, ctx.toast_banners.size());
  for (size_t k = 0; k < max_show; ++k) {
    const auto& b = ctx.toast_banners[ctx.toast_banners.size() - 1 - k];
    const double age = std::chrono::duration<double>(now - b.created_at).count();
    const double rem = std::max(0.0, b.lifetime_s - age);
    const float alpha = (rem < 0.75) ? static_cast<float>(rem / 0.75) : 0.94f;
    const ImVec4 col = severity_color(b.severity, pal);

    const ImVec2 title_sz = ImGui::CalcTextSize(b.title.c_str(), nullptr, false, wrap_w);
    const ImVec2 body_sz = ImGui::CalcTextSize(b.body.c_str(), nullptr, false, wrap_w);
    const float est_h = std::max(54.0f, title_sz.y + body_sz.y + ImGui::GetStyle().ItemSpacing.y + 18.0f);
    cur_y -= est_h + 6.0f;
    ImGui::SetNextWindowPos(ImVec2(toast_x, cur_y), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(toast_w, 0.0f), ImGuiCond_Always);
    ImGui::SetNextWindowBgAlpha(alpha * 0.92f);

    ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(col.x, col.y, col.z, alpha));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.5f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 7.0f));
    char win_id[64];
    std::snprintf(win_id, sizeof(win_id), "##toast_banner_%llu",
                  static_cast<unsigned long long>(b.id));
    if (ImGui::Begin(win_id, nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoSavedSettings |
                         ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav |
                         ImGuiWindowFlags_AlwaysAutoResize)) {
      ImGui::PushTextWrapPos(wrap_w);
      ImGui::TextColored(ImVec4(col.x, col.y, col.z, alpha), "%s", b.title.c_str());
      ImGui::TextColored(ImVec4(pal.text.x, pal.text.y, pal.text.z, alpha), "%s", b.body.c_str());
      ImGui::PopTextWrapPos();
    }
    ImGui::End();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor();
  }
}

void render_quit_confirm_modal(app::AppContext& ctx, bool* p_show_modal,
                               bool* p_confirmed_quit) {
  if (!p_show_modal || !p_confirmed_quit) return;

  const char* popup_id = "Confirm Quit — Active Work Queue##quit_confirm";
  if (*p_show_modal && !ImGui::IsPopupOpen(popup_id)) {
    ImGui::OpenPopup(popup_id);
  }

  ImGuiViewport* vp = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(
      ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.5f, vp->WorkPos.y + vp->WorkSize.y * 0.5f),
      ImGuiCond_Always, ImVec2(0.5f, 0.5f));
  ImGui::SetNextWindowSize(ImVec2(470.0f, 0.0f), ImGuiCond_Always);

  const auto& pal = active_palette();
  ImGui::PushStyleColor(ImGuiCol_Border, pal.danger);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 2.0f);

  if (ImGui::BeginPopupModal(popup_id, nullptr,
                             ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove)) {
    const auto snap = ctx.jobs.queue_snapshot();
    const size_t q_pending = (snap.has_active ? 1u : 0u) + snap.queued.size();
    const size_t total_pending = std::max(q_pending, ctx.session.running_or_queued_count());

    // If all work finished while the modal was open, inform user cleanly.
    if (total_pending == 0) {
      ImGui::TextColored(pal.accent, "All queued jobs have finished!");
      ImGui::Spacing();
      if (ImGui::Button("Quit Now", ImVec2(140.0f, 0.0f))) {
        *p_confirmed_quit = true;
        *p_show_modal = false;
        ImGui::CloseCurrentPopup();
      }
      ImGui::SameLine();
      if (ImGui::Button("Stay Open", ImVec2(140.0f, 0.0f))) {
        *p_show_modal = false;
        ImGui::CloseCurrentPopup();
      }
    } else {
      ImGui::TextColored(pal.danger, "WARNING: %zu job(s) are still active or queued!",
                         total_pending);
      ImGui::Spacing();
      ImGui::TextWrapped(
          "Quitting now will immediately abort the running computation and discard all queued work.");
      ImGui::Spacing();
      ImGui::Separator();
      ImGui::Spacing();

      if (snap.has_active) {
        ImGui::TextColored(pal.accent, "Running: [%s] %s (%d%%)",
                           app::job_kind_badge(snap.active_kind),
                           snap.active_title.c_str(),
                           static_cast<int>(std::llround(snap.active_progress_01 * 100.0)));
      }
      if (!snap.queued.empty()) {
        ImGui::TextColored(pal.secondary, "Queued:  %zu job(s) waiting", snap.queued.size());
      }
      if (snap.total_eta_s >= 0.0) {
        ImGui::TextColored(pal.text_dim, "Estimated time remaining: ~%s%s",
                           app::format_duration_short(snap.total_eta_s).c_str(),
                           snap.total_eta_partial ? "+" : "");
      }

      ImGui::Spacing();
      ImGui::Separator();
      ImGui::Spacing();

      // Safe default: Cancel (leave open)
      if (ImGui::Button("Cancel (Leave Open)", ImVec2(205.0f, 32.0f)) ||
          ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
        *p_show_modal = false;
        ImGui::CloseCurrentPopup();
      }
      ImGui::SameLine(0.0f, 16.0f);

      // Vivid red danger button: really quit and stop everything
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.78f, 0.12f, 0.15f, 1.0f));
      ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.94f, 0.18f, 0.22f, 1.0f));
      ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.62f, 0.08f, 0.10f, 1.0f));
      ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.96f, 0.96f, 1.0f));
      if (ImGui::Button("QUIT & STOP EVERYTHING", ImVec2(220.0f, 32.0f))) {
        ctx.jobs.cancel_all();
        *p_confirmed_quit = true;
        *p_show_modal = false;
        ImGui::CloseCurrentPopup();
      }
      ImGui::PopStyleColor(4);
    }
    ImGui::EndPopup();
  }

  ImGui::PopStyleVar();
  ImGui::PopStyleColor();
}

}  // namespace ui
}  // namespace tvb_gui
