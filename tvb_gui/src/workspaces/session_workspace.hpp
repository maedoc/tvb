// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio") — Reactive Session-Stream Workspace.
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <functional>

#include "../app/studio_app.hpp"

namespace tvb_gui {
namespace workspaces {

struct SessionWorkspaceCallbacks {
  std::function<void()> on_request_quit;
  std::function<void()> on_toggle_help;
};

// Renders the full-viewport Reactive Session-Stream desktop workbench:
//   - Top Menu Bar + Session Toolbar (hash pill, branch selector/fork,
//     auto-rerun threshold, ALWAYS RERUN toggle, Run Stale, live Queue/ETA)
//   - Left Collapsible Sidebar (Branches, Session Outline, Project Data w/ DragDrop,
//     sticky Work Queue & Resource Monitor w/ ImPlot CPU sparkline)
//   - Center Main Stage (Linearized Reactive Cell Stream w/ inline parameter chips,
//     ImPlot 2D scenes, OpenGL 3D Brain viewport + Docked Bottom Fuzzy Composer)
//   - Right Collapsible Sidebar (Dedicated Cell Inspector + sticky Execution Logs)
void render_session_workspace(app::AppContext& ctx,
                              const SessionWorkspaceCallbacks& cbs = {});

}  // namespace workspaces
}  // namespace tvb_gui
