// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <string>

#include "../app/job_manager.hpp"

namespace tvb_gui {
namespace app {
struct AppContext;
}  // namespace app

namespace ui {

// Renders the toggleable "WORK QUEUE [F9]" floating window showing the active job,
// queued jobs (reorderable & individually cancellable), live queue ETA, and history.
void render_queue_window(app::AppContext& ctx, bool* p_open);

// Renders floating auto-fading queue progress & status toast notifications.
void render_toast_notifications(app::AppContext& ctx);

// Renders a red-danger confirmation modal when the user attempts to quit with
// active or queued jobs. Sets *p_confirmed_quit = true only on explicit confirm.
void render_quit_confirm_modal(app::AppContext& ctx, bool* p_show_modal,
                               bool* p_confirmed_quit);

// Fires a non-blocking OS desktop notification (macOS Notification Center via
// posix_spawn/osascript; safe no-op on other platforms or headless tests).
void send_desktop_notification(const std::string& title, const std::string& body);

// Reaps finished desktop-notification subprocesses spawned by this module.
void reap_desktop_notifications();

}  // namespace ui
}  // namespace tvb_gui
