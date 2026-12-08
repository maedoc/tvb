// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "workspaces.hpp"

#include <imgui.h>

#include <cstdio>
#include <map>

#include "../io/importers.hpp"
#include "../ui/theme.hpp"

namespace tvb_gui {
namespace workspaces {

void render_data_workspace(app::AppContext& ctx) {
  static char import_path_buf[512]{};
  static char new_proj_name[64] = "Study_01";
  const auto& pal = ui::active_palette();

  if (ImGui::Begin("DATA & DOWNLOADS [F1]")) {
    ui::draw_section_banner("DATA", "Project Management, Local File Import & On-Demand tvb-data");

    ImGui::SetNextItemWidth(180.0f);
    ImGui::InputText("##new_proj", new_proj_name, sizeof(new_proj_name));
    ImGui::SameLine();
    if (ImGui::Button("+ CREATE PROJECT")) {
      std::string err;
      if (auto pr = ctx.dao->create_project(new_proj_name, "TVB Studio Project", &err)) {
        ctx.active_project = *pr;
        ctx.refresh_project_state();
        ctx.toast("Created project: " + pr->name);
      } else {
        ctx.toast("Project create error: " + err);
      }
    }
    ImGui::SameLine();
    if (ImGui::Button("GENERATE SYNTHETIC BRAIN KIT (OFFLINE READY)")) {
      ctx.generate_synthetic_test_kit();
    }

    ImGui::Spacing();
    ui::draw_section_banner("IMPORT", "Drop Any .h5 / .zip / .csv / .npy / .obj / .nii.gz File Here or Enter Path");
    ImGui::SetNextItemWidth(-120.0f);
    ImGui::InputTextWithHint("##imp_path", "/path/to/connectivity.zip or data.h5 or brain.nii.gz",
                             import_path_buf, sizeof(import_path_buf));
    ImGui::SameLine();
    if (ImGui::Button("IMPORT FILE", ImVec2(-1.0f, 0.0f))) {
      if (import_path_buf[0] != '\0') {
        auto r = io::import_file_auto(*ctx.dao, ctx.active_project.id, import_path_buf);
        ctx.toast(r.message);
        ctx.refresh_project_state();
        if (r.ok && !r.imported_gids.empty()) ctx.select_and_load_gid(r.imported_gids.front());
      }
    }

    ImGui::Spacing();
    ui::draw_section_banner("ON-DEMAND DATA", "tvb-data Curated Catalog (Zero Embedded Binary Bloat)");
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.25f));
    if (ImGui::Button("1-CLICK DOWNLOAD & LINK STARTER PACK (~10 MB: Conn76 + Cortex16k + RM + EEG65 + Leadfield)")) {
      ctx.jobs.launch_download_starter_pack(*ctx.dao, ctx.active_project.id);
    }
    ImGui::PopStyleColor();

    if (ImGui::BeginTable("catalog_tbl", 5,
                          ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                              ImGuiTableFlags_ScrollY,
                          ImVec2(0, 210.0f))) {
      ImGui::TableSetupColumn("Dataset", ImGuiTableColumnFlags_WidthFixed, 200.0f);
      ImGui::TableSetupColumn("Description", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("Size", ImGuiTableColumnFlags_WidthFixed, 75.0f);
      ImGui::TableSetupColumn("Status", ImGuiTableColumnFlags_WidthFixed, 75.0f);
      ImGui::TableSetupColumn("Action", ImGuiTableColumnFlags_WidthFixed, 135.0f);
      ImGui::TableHeadersRow();

      for (size_t i = 0; i < ctx.catalog_items.size(); ++i) {
        const auto& item = ctx.catalog_items[i];
        ImGui::PushID(static_cast<int>(i));
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextColored(item.in_starter_pack ? pal.accent : pal.text, "%s", item.name.c_str());
        ImGui::TableSetColumnIndex(1);
        ImGui::TextUnformatted(item.description.c_str());
        ImGui::TableSetColumnIndex(2);
        ImGui::Text("%.2f MB", static_cast<double>(item.approx_bytes) / (1024.0 * 1024.0));
        ImGui::TableSetColumnIndex(3);
        ImGui::TextColored(item.cached ? pal.accent : pal.text_dim, item.cached ? "CACHED" : "REMOTE");
        ImGui::TableSetColumnIndex(4);
        if (ImGui::SmallButton(item.cached ? "RE-IMPORT" : "DOWNLOAD+IMP")) {
          ctx.jobs.launch_download_item(*ctx.dao, ctx.active_project.id, item);
        }
        ImGui::PopID();
      }
      ImGui::EndTable();
    }

    ImGui::Spacing();
    ui::draw_section_banner("PROVENANCE DAG", "Project Datatype & Operation Lineage");
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float dag_h = std::max(140.0f, avail.y - 4.0f);
    ImGui::BeginChild("##dag_canvas", ImVec2(0, dag_h), ImGuiChildFlags_Borders);
    if (ctx.project_records.empty()) {
      ImGui::TextDisabled("No datatypes in project yet. Click GENERATE SYNTHETIC BRAIN KIT or DOWNLOAD STARTER PACK.");
    } else {
      ImDrawList* dl = ImGui::GetWindowDrawList();
      const ImVec2 orig = ImGui::GetCursorScreenPos();
      std::map<std::string, ImVec2> node_pos;
      const int cols = 4;
      for (size_t i = 0; i < ctx.project_records.size(); ++i) {
        const int r = static_cast<int>(i) / cols;
        const int c = static_cast<int>(i) % cols;
        const ImVec2 p0(orig.x + 12.0f + c * 220.0f, orig.y + 12.0f + r * 58.0f);
        const ImVec2 p1(p0.x + 195.0f, p0.y + 42.0f);
        node_pos[ctx.project_records[i].gid] = ImVec2((p0.x + p1.x) * 0.5f, (p0.y + p1.y) * 0.5f);
      }
      for (const auto& e : ctx.provenance_edges) {
        auto it_a = node_pos.find(e.input_gid);
        auto it_b = node_pos.find(e.output_gid);
        if (it_a != node_pos.end() && it_b != node_pos.end()) {
          const ImVec2& a = it_a->second;
          const ImVec2& b = it_b->second;
          dl->AddBezierCubic(a, ImVec2((a.x + b.x) * 0.5f, a.y),
                             ImVec2((a.x + b.x) * 0.5f, b.y), b,
                             ImGui::ColorConvertFloat4ToU32(pal.secondary), 1.6f);
        }
      }
      for (size_t i = 0; i < ctx.project_records.size(); ++i) {
        const auto& rec = ctx.project_records[i];
        const int r = static_cast<int>(i) / cols;
        const int c = static_cast<int>(i) % cols;
        const ImVec2 p0(orig.x + 12.0f + c * 220.0f, orig.y + 12.0f + r * 58.0f);
        const ImVec2 p1(p0.x + 195.0f, p0.y + 42.0f);
        const bool sel = (rec.gid == ctx.selected_gid);
        dl->AddRectFilled(p0, p1, ImGui::ColorConvertFloat4ToU32(pal.bg_panel));
        dl->AddRect(p0, p1, ImGui::ColorConvertFloat4ToU32(sel ? pal.accent : pal.border), 0.0f, 0, sel ? 2.0f : 1.0f);
        dl->AddText(ImVec2(p0.x + 6, p0.y + 4), ImGui::ColorConvertFloat4ToU32(pal.accent), rec.type.c_str());
        dl->AddText(ImVec2(p0.x + 6, p0.y + 20), ImGui::ColorConvertFloat4ToU32(pal.text), rec.title.c_str());
      }
    }
    ImGui::EndChild();
  }
  ImGui::End();
}

}  // namespace workspaces
}  // namespace tvb_gui
