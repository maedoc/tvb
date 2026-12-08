// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include "../core/resource_monitor.hpp"

namespace tvb_gui {
namespace app {
struct AppContext;
}  // namespace app

namespace ui {

// Renders a compact clickable CPU / RAM / Disk telemetry readout in the bottom tracker bar.
void render_status_bar_telemetry_strip(const core::ResourceMonitor& mon,
                                       bool* inout_show_window);

// Renders the toggleable "SYSTEM TELEMETRY [F7]" panel with arcade meters,
// CRT oscilloscope sparklines, and RAM/download cache guard buttons.
void render_telemetry_window(app::AppContext& ctx, bool* p_open);

}  // namespace ui
}  // namespace tvb_gui
