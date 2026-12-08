// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <array>
#include <cstdint>
#include <optional>

#include "keymap.hpp"

namespace tvb_gui {
namespace app {
struct AppContext;
}  // namespace app

namespace ui {

struct TutorialState {
  bool open = false;
  int mission_idx = 0;
  int step_idx = 0;
  std::array<uint32_t, 4> completed_masks{};
  int xp = 0;
};

// Re-evaluates tutorial mission objective flags, awards +100 XP on newly finished
// steps, and auto-advances step_idx inside the active mission.
void tick_tutorial(app::AppContext& ctx);

// Returns the WorkspaceId highlighted by the currently active incomplete step, if any.
std::optional<WorkspaceId> tutorial_target_workspace(const app::AppContext& ctx);

// Renders the interactive video-game style "TRAINING MISSIONS [F8]" console.
void render_tutorial_window(app::AppContext& ctx);

}  // namespace ui
}  // namespace tvb_gui
