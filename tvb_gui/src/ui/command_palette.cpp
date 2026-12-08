// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "command_palette.hpp"

#include <imgui.h>

#include <algorithm>
#include <cctype>

#include "theme.hpp"

namespace tvb_gui {
namespace ui {

namespace {

bool icontains(const std::string& hay, const std::string& needle) {
  if (needle.empty()) return true;
  auto it = std::search(
      hay.begin(), hay.end(), needle.begin(), needle.end(),
      [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) ==
               std::tolower(static_cast<unsigned char>(b));
      });
  return it != hay.end();
}

}  // namespace

void CommandPalette::render(const std::vector<PaletteCommand>& commands) {
  if (!open_) return;
  ImVec2 center = ImGui::GetMainViewport()->GetCenter();
  ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, ImVec2(0.5f, 0.35f));
  ImGui::SetNextWindowSize(ImVec2(580.0f, 360.0f), ImGuiCond_FirstUseEver);

  if (ImGui::Begin("COMMAND PALETTE [Ctrl+K / :]", &open_,
                   ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoDocking)) {
    if (just_opened_) {
      query_[0] = '\0';
      ImGui::SetKeyboardFocusHere();
      just_opened_ = false;
    }
    ImGui::SetNextItemWidth(-1.0f);
    const bool submitted = ImGui::InputText("##cmd_filter", query_, sizeof(query_),
                                            ImGuiInputTextFlags_EnterReturnsTrue);

    std::vector<const PaletteCommand*> matches;
    const std::string q(query_);
    for (const auto& cmd : commands) {
      if (icontains(cmd.category + " " + cmd.label, q)) matches.push_back(&cmd);
    }
    if (matches.empty()) {
      selected_idx_ = 0;
    } else {
      selected_idx_ = std::clamp(selected_idx_, 0, static_cast<int>(matches.size()) - 1);
      if (ImGui::IsKeyPressed(ImGuiKey_DownArrow, true)) {
        selected_idx_ = (selected_idx_ + 1) % static_cast<int>(matches.size());
      }
      if (ImGui::IsKeyPressed(ImGuiKey_UpArrow, true)) {
        selected_idx_ = (selected_idx_ + static_cast<int>(matches.size()) - 1) %
                        static_cast<int>(matches.size());
      }
    }

    ImGui::BeginChild("##cmd_list", ImVec2(0, -24.0f), ImGuiChildFlags_Borders);
    for (size_t i = 0; i < matches.size(); ++i) {
      const bool sel = (static_cast<int>(i) == selected_idx_);
      const std::string line = "[" + matches[i]->category + "] " + matches[i]->label;
      if (ImGui::Selectable(line.c_str(), sel)) {
        auto act = matches[i]->action;
        open_ = false;
        ImGui::EndChild();
        ImGui::End();
        if (act) act();
        return;
      }
      if (!matches[i]->shortcut.empty()) {
        ImGui::SameLine(ImGui::GetWindowWidth() - 120.0f);
        ImGui::TextColored(active_palette().secondary, "%s", matches[i]->shortcut.c_str());
      }
    }
    ImGui::EndChild();
    ImGui::TextColored(active_palette().text_dim, "UP/DN select  |  ENTER execute  |  ESC close");

    if (submitted && !matches.empty()) {
      auto act = matches[static_cast<size_t>(selected_idx_)]->action;
      open_ = false;
      ImGui::End();
      if (act) act();
      return;
    }
  }
  ImGui::End();
}

}  // namespace ui
}  // namespace tvb_gui
