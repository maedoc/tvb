// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "keymap.hpp"

#include <imgui.h>

#include "theme.hpp"

namespace tvb_gui {
namespace ui {

const std::vector<KeyHelpEntry>& shortcut_help_entries() {
  static const std::vector<KeyHelpEntry> kEntries = {
      {"F1..F4, Shift+F5, F6 / Ctrl+1..6", "Switch workspace (DATA / MOSAIC / SWEEP / SBI / ANALYZE / VIZ; Cmd=Ctrl on macOS)", "Global"},
      {"F7  /  Ctrl+I", "Toggle System Telemetry HUD (CPU / RAM / Disk)", "Global"},
      {"F8  /  Ctrl+U", "Toggle Interactive Tutorial Missions ([ / ] Prev/Next step)", "Global"},
      {"F9  /  Ctrl+J", "Toggle Background Work Queue & ETA Panel", "Global"},
      {"Ctrl+K  or  :", "Open Command Palette (Cmd+K on macOS)", "Global"},
      {"y / p / m", "Yank GID / Paste-Drop / Mark or Unmark for Cohort Batch", "Global"},
      {"Ctrl+G", "Cycle Tree Grouping (FLAT / SUBJ / TYPE / TAG)", "Tree"},
      {"Ctrl+R  or  F5", "Run active workspace primary job (Cmd+R on macOS)", "Global"},
      {"Esc", "Cancel running background job or close modal", "Global"},
      {"j / k / Up / Dn", "Navigate Project Data Tree items", "Tree"},
      {"Enter", "Inspect / Open active datatype in VIZ", "Tree"},
      {"WASD / Q / E", "Orbit / Zoom 3D Brain Viewport camera", "3D Viz"},
      {"1 / 2 / 3 / 4", "Coronal / Sagittal / Axial / Isometric camera preset", "3D Viz"},
      {"H / B / R / Space", "Split hemispheres / ROI borders / Reset camera / Animate", "3D Viz"},
      {"Ctrl+T / Ctrl+Shift+T", "Cycle retro theme (CRT / AMBER / SYNTHWAVE / BORLAND) / Toggle CRT bezel", "Global"},
      {"?", "Toggle this keyboard cheat-sheet", "Global"},
  };
  return kEntries;
}

KeyActionEvent poll_global_shortcuts(bool modal_open) {
  KeyActionEvent ev;
  ImGuiIO& io = ImGui::GetIO();

  if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
    ev.cancel_or_close = true;
    return ev;
  }

  // Shortcuts allowed even if focused widget captures text (using Ctrl/Cmd/Fx modifiers)
  const bool mod = io.KeyCtrl || io.KeySuper;
  if (mod && ImGui::IsKeyPressed(ImGuiKey_K, false)) {
    ev.toggle_command_palette = true;
    return ev;
  }
  if (mod && ImGui::IsKeyPressed(ImGuiKey_R, false)) {
    ev.run_active_job = true;
    return ev;
  }
  if (mod && io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_T, false)) {
    ev.toggle_crt_overlay = true;
    return ev;
  }
  if (mod && ImGui::IsKeyPressed(ImGuiKey_T, false)) {
    ev.cycle_theme = true;
    return ev;
  }
  if (mod && ImGui::IsKeyPressed(ImGuiKey_G, false)) {
    ev.cycle_tree_grouping = true;
    return ev;
  }
  if ((mod && ImGui::IsKeyPressed(ImGuiKey_I, false)) || ImGui::IsKeyPressed(ImGuiKey_F7, false)) {
    ev.toggle_telemetry = true;
    return ev;
  }
  if ((mod && ImGui::IsKeyPressed(ImGuiKey_U, false)) || ImGui::IsKeyPressed(ImGuiKey_F8, false)) {
    ev.toggle_tutorial = true;
    return ev;
  }
  if ((mod && ImGui::IsKeyPressed(ImGuiKey_J, false)) || ImGui::IsKeyPressed(ImGuiKey_F9, false)) {
    ev.toggle_queue = true;
    return ev;
  }
  if (mod && ImGui::IsKeyPressed(ImGuiKey_Tab, false)) {
    ev.cycle_panel_focus = true;
    return ev;
  }
  const ImGuiKey num_keys[6] = {ImGuiKey_1, ImGuiKey_2, ImGuiKey_3,
                                ImGuiKey_4, ImGuiKey_5, ImGuiKey_6};
  for (int i = 0; i < 6; ++i) {
    if (mod && ImGui::IsKeyPressed(num_keys[i], false)) {
      ev.switch_workspace = true;
      ev.target_workspace = static_cast<WorkspaceId>(i);
      return ev;
    }
  }
  // Check Shift/Alt+F5 BEFORE bare F5 so Analyze workspace shortcut is reachable.
  if ((io.KeyShift || io.KeyAlt) && ImGui::IsKeyPressed(ImGuiKey_F5, false)) {
    ev.switch_workspace = true;
    ev.target_workspace = WorkspaceId::Analyze;
    return ev;
  }
  if (ImGui::IsKeyPressed(ImGuiKey_F5, false)) {
    ev.run_active_job = true;
    return ev;
  }

  const ImGuiKey fkeys[6] = {ImGuiKey_F1, ImGuiKey_F2, ImGuiKey_F3,
                             ImGuiKey_F4, ImGuiKey_F5, ImGuiKey_F6};
  for (int i = 0; i < 6; ++i) {
    if (i == 4) continue;  // F5 triggers run, Shift/Alt+F5 or Ctrl+5 switches Analyze
    if (ImGui::IsKeyPressed(fkeys[i], false)) {
      ev.switch_workspace = true;
      ev.target_workspace = static_cast<WorkspaceId>(i);
      return ev;
    }
  }

  if (modal_open || io.WantTextInput) return ev;

  for (int i = 0; i < io.InputQueueCharacters.Size; ++i) {
    const ImWchar ch = io.InputQueueCharacters[i];
    if (ch == ':') { ev.toggle_command_palette = true; return ev; }
    if (ch == '?') { ev.toggle_help_overlay = true; return ev; }
  }

  if (ImGui::IsKeyPressed(ImGuiKey_Y, false)) ev.yank_selected = true;
  if (ImGui::IsKeyPressed(ImGuiKey_P, false)) ev.paste_yanked = true;
  if (ImGui::IsKeyPressed(ImGuiKey_M, false)) ev.toggle_mark_selected = true;
  if (ImGui::IsKeyPressed(ImGuiKey_LeftBracket, false)) ev.tutorial_step_delta = -1;
  if (ImGui::IsKeyPressed(ImGuiKey_RightBracket, false)) ev.tutorial_step_delta = 1;
  if (ImGui::IsKeyPressed(ImGuiKey_J, false) || ImGui::IsKeyPressed(ImGuiKey_DownArrow, true))
    ev.tree_move_delta = 1;
  if (ImGui::IsKeyPressed(ImGuiKey_K, false) || ImGui::IsKeyPressed(ImGuiKey_UpArrow, true))
    ev.tree_move_delta = -1;
  if (ImGui::IsKeyPressed(ImGuiKey_Enter, false)) ev.inspect_selected = true;

  return ev;
}

void render_shortcut_help_modal(bool* p_open) {
  if (!*p_open) return;
  ImGui::SetNextWindowSize(ImVec2(720, 440), ImGuiCond_FirstUseEver);
  if (ImGui::Begin("TVB-STUDIO // KEYBOARD COMMAND MATRIX [?]", p_open)) {
    draw_section_banner("KEYS", "Vi/Tracker Navigation & Zero-Mouse Workflow");
    if (ImGui::BeginTable("keys_tbl", 3,
                          ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                              ImGuiTableFlags_SizingFixedFit)) {
      ImGui::TableSetupColumn("Binding", ImGuiTableColumnFlags_WidthFixed, 170.0f);
      ImGui::TableSetupColumn("Action", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("Scope", ImGuiTableColumnFlags_WidthFixed, 80.0f);
      ImGui::TableHeadersRow();
      for (const auto& e : shortcut_help_entries()) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextColored(active_palette().secondary, "%s", e.keys);
        ImGui::TableSetColumnIndex(1);
        ImGui::TextUnformatted(e.action);
        ImGui::TableSetColumnIndex(2);
        ImGui::TextColored(active_palette().text_dim, "%s", e.scope);
      }
      ImGui::EndTable();
    }
  }
  ImGui::End();
}

}  // namespace ui
}  // namespace tvb_gui
