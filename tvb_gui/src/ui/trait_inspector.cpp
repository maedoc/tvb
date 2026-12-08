// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "trait_inspector.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstring>

#include "theme.hpp"

namespace tvb_gui {
namespace ui {

bool render_trait_inspector(HasTraits& obj, const TraitInspectorCallbacks& cbs) {
  bool changed = false;
  auto traits = obj.traits_schema();

  if (ImGui::BeginTable("neotraits_tbl", 3,
                        ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_RowBg |
                            ImGuiTableFlags_SizingFixedFit)) {
    ImGui::TableSetupColumn("Attribute", ImGuiTableColumnFlags_WidthFixed, 130.0f);
    ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("Ops", ImGuiTableColumnFlags_WidthFixed, 68.0f);

    for (size_t i = 0; i < traits.size(); ++i) {
      auto& t = traits[i];
      ImGui::PushID(static_cast<int>(i));
      ImGui::TableNextRow();
      ImGui::TableSetColumnIndex(0);
      ImGui::TextUnformatted(t.label.empty() ? t.name.c_str() : t.label.c_str());
      if (!t.doc.empty() && ImGui::IsItemHovered()) {
        ImGui::SetTooltip("%s", t.doc.c_str());
      }

      ImGui::TableSetColumnIndex(1);
      ImGui::SetNextItemWidth(-1.0f);

      if (t.is_final) {
        if (t.type == AttrType::Int && t.get_num) {
          ImGui::TextColored(active_palette().accent, "%lld", static_cast<long long>(t.get_num()));
        } else if (t.type == AttrType::Float && t.get_num) {
          ImGui::TextColored(active_palette().accent, "%.4g", t.get_num());
        } else if (t.get_str) {
          ImGui::TextColored(active_palette().text_dim, "%s", t.get_str().c_str());
        }
      } else if (t.type == AttrType::Bool && t.get_bool && t.set_bool) {
        bool v = t.get_bool();
        if (ImGui::Checkbox("##v", &v)) {
          t.set_bool(v);
          changed = true;
        }
      } else if (t.type == AttrType::Float && t.get_num && t.set_num) {
        double v = t.get_num();
        const double step = t.domain.has_domain ? t.domain.step : 0.05;
        if (ImGui::InputDouble("##v", &v, step, step * 10.0, "%.5g")) {
          if (t.domain.has_domain) v = std::clamp(v, t.domain.lo, t.domain.hi);
          t.set_num(v);
          changed = true;
        }
      } else if (t.type == AttrType::Int && t.get_num && t.set_num) {
        int v = static_cast<int>(t.get_num());
        if (ImGui::InputInt("##v", &v)) {
          if (t.domain.has_domain) {
            v = std::clamp(v, static_cast<int>(t.domain.lo), static_cast<int>(t.domain.hi));
          }
          t.set_num(static_cast<double>(v));
          changed = true;
        }
      } else if (t.type == AttrType::Enum && t.get_str && t.set_str && !t.choices.empty()) {
        std::string cur = t.get_str();
        if (ImGui::BeginCombo("##v", cur.c_str())) {
          for (const auto& ch : t.choices) {
            if (ImGui::Selectable(ch.c_str(), ch == cur)) {
              t.set_str(ch);
              changed = true;
            }
          }
          ImGui::EndCombo();
        }
      } else if (t.get_str && t.set_str) {
        char buf[256]{};
        std::snprintf(buf, sizeof(buf), "%s", t.get_str().c_str());
        if (ImGui::InputText("##v", buf, sizeof(buf))) {
          t.set_str(buf);
          changed = true;
        }
      }

      ImGui::TableSetColumnIndex(2);
      if (t.sweepable && !t.is_final) {
        if (cbs.on_pin_sweep && ImGui::SmallButton("S")) cbs.on_pin_sweep(t);
        if (cbs.on_pin_sweep && ImGui::IsItemHovered()) ImGui::SetTooltip("Pin to PSE Sweep Axis");
        if (cbs.on_pin_sweep && cbs.on_pin_prior) ImGui::SameLine();
        if (cbs.on_pin_prior && ImGui::SmallButton("P")) cbs.on_pin_prior(t);
        if (cbs.on_pin_prior && ImGui::IsItemHovered()) ImGui::SetTooltip("Pin to SBI Prior");
      }
      ImGui::PopID();
    }
    ImGui::EndTable();
  }
  return changed;
}

}  // namespace ui
}  // namespace tvb_gui
