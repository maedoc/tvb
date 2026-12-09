// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <string>
#include <vector>

namespace tvb_gui {
namespace ui {

enum class WorkspaceId {
  Data = 0,
  Mosaic = 1,
  Sweep = 2,
  Sbi = 3,
  Analyze = 4,
  Viz = 5,
};

struct KeyActionEvent {
  bool switch_workspace = false;
  WorkspaceId target_workspace = WorkspaceId::Data;
  bool toggle_command_palette = false;
  bool toggle_help_overlay = false;
  bool yank_selected = false;
  bool paste_yanked = false;
  bool run_active_job = false;
  bool cancel_or_close = false;
  bool cycle_panel_focus = false;
  int tree_move_delta = 0;
  bool inspect_selected = false;
  bool cycle_theme = false;
  bool toggle_crt_overlay = false;
  bool toggle_telemetry = false;
  bool toggle_tutorial = false;
  bool toggle_queue = false;
  bool cycle_tree_grouping = false;
  bool toggle_mark_selected = false;
  int tutorial_step_delta = 0;
};

struct KeyHelpEntry {
  const char* keys;
  const char* action;
  const char* scope;
};

const std::vector<KeyHelpEntry>& shortcut_help_entries();

// Evaluates ImGui global shortcuts without stealing keys while typing in an InputText.
KeyActionEvent poll_global_shortcuts(bool modal_open);

void render_shortcut_help_modal(bool* p_open);

}  // namespace ui
}  // namespace tvb_gui
