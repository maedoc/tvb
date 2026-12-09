// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "workspaces.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstdio>
#include <map>
#include <optional>
#include <queue>
#include <set>
#include <unordered_set>
#include <utility>

#include "../core/resource_monitor.hpp"
#include "../io/importers.hpp"
#include "../ui/theme.hpp"

namespace tvb_gui {
namespace workspaces {

namespace {

std::unordered_set<std::string> compute_lineage_closure(
    const std::string& seed_gid, const std::vector<dao::ProvenanceEdge>& edges) {
  std::unordered_set<std::string> vis;
  if (seed_gid.empty()) return vis;
  std::queue<std::string> q;
  vis.insert(seed_gid);
  q.push(seed_gid);
  while (!q.empty()) {
    const std::string cur = q.front();
    q.pop();
    for (const auto& e : edges) {
      if (e.input_gid == cur && vis.insert(e.output_gid).second) q.push(e.output_gid);
      if (e.output_gid == cur && vis.insert(e.input_gid).second) q.push(e.input_gid);
    }
  }
  return vis;
}

}  // namespace

void render_data_workspace(app::AppContext& ctx) {
  static char import_path_buf[512]{};
  static char cohort_dir_buf[512]{};
  static char cohort_dir_tag[64]{};
  static char new_proj_name[64] = "Study_01";
  static int synth_cohort_n = 4;
  static char synth_cohort_tag[64]{};
  static char bulk_subj[128]{};
  static char bulk_tag[64]{};
  static int dag_scope = 0;  // 0=All, 1=ActiveSubject, 2=SelectedLineage
  const auto& pal = ui::active_palette();

  if (ImGui::Begin("DATA & DOWNLOADS [F1]")) {
    ui::draw_section_banner("DATA", "Projects, Multi-Subject Cohort Matrix, Importers & tvb-data");

    const char* subtabs[3] = {
        "CATALOG & IMPORT", "PROJECTS & COHORT MATRIX", "PROVENANCE DAG"};
    for (int t = 0; t < 3; ++t) {
      if (t > 0) ImGui::SameLine();
      const bool act = (ctx.data_subtab == t);
      if (act) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.34f));
      if (ImGui::Button(subtabs[t])) ctx.data_subtab = t;
      if (act) ImGui::PopStyleColor();
    }
    ImGui::Separator();

    // =========================================================================
    // TAB 0: CATALOG & IMPORT
    // =========================================================================
    if (ctx.data_subtab == 0) {
      ImGui::SetNextItemWidth(170.0f);
      ImGui::InputText("##new_proj", new_proj_name, sizeof(new_proj_name));
      ImGui::SameLine();
      if (ImGui::Button("+ CREATE PROJECT")) {
        std::string err;
        if (auto pr = ctx.dao->create_project(new_proj_name, "TVB Studio Project", &err)) {
          ctx.switch_project(*pr);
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
      ui::draw_section_banner("IMPORT", "Drop Any .h5 / .zip / .csv / .npy / .obj / .nii.gz File or Scan Cohort Folder");
      ImGui::SetNextItemWidth(-125.0f);
      ImGui::InputTextWithHint("##imp_path", "/path/to/connectivity.zip or data.h5 or brain.nii.gz",
                               import_path_buf, sizeof(import_path_buf));
      ImGui::SameLine();
      if (ImGui::Button("IMPORT FILE", ImVec2(-1.0f, 0.0f))) {
        if (import_path_buf[0] != '\0') {
          const std::string path_str(import_path_buf);
          dao::ProjectDao* dao_ptr = ctx.dao.get();
          const int64_t pid = ctx.active_project.id;
          ctx.jobs.launch_generic_task(
              app::JobKind::Download, "Importing file...",
              [dao_ptr, pid, path_str](const std::atomic<bool>& cancel) -> app::JobCompletionEvent {
                app::JobCompletionEvent ev;
                ev.kind = app::JobKind::Download;
                ev.title = "Import File";
                if (cancel.load()) {
                  ev.cancelled = true;
                  ev.message = "Import cancelled.";
                  return ev;
                }
                auto r = io::import_file_auto(*dao_ptr, pid, path_str);
                ev.success = r.ok;
                ev.message = r.message;
                ev.created_gids = std::move(r.imported_gids);
                ev.created_types = std::move(r.imported_types);
                return ev;
              },
              1.0, "Import: " + path_str, pid);
        }
      }

      ImGui::SetNextItemWidth(-315.0f);
      ImGui::InputTextWithHint("##coh_dir", "/path/to/bids_cohort_root (scans sub-XX folders/files)",
                               cohort_dir_buf, sizeof(cohort_dir_buf));
      ImGui::SameLine();
      ImGui::SetNextItemWidth(95.0f);
      ImGui::InputTextWithHint("##coh_tag", "CohortTag", cohort_dir_tag, sizeof(cohort_dir_tag));
      ImGui::SameLine();
      if (ImGui::Button("SCAN & IMPORT COHORT FOLDER", ImVec2(-1.0f, 0.0f))) {
        if (cohort_dir_buf[0] != '\0') {
          ctx.jobs.launch_cohort_directory_import(
              *ctx.dao, ctx.active_project.id, cohort_dir_buf, cohort_dir_tag);
        }
      }

      ImGui::Spacing();
      ui::draw_section_banner("ON-DEMAND DATA", "tvb-data Curated Catalog (Zero Embedded Binary Bloat)");
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.25f));
      if (ImGui::Button("1-CLICK DOWNLOAD & LINK STARTER PACK (~10 MB: Conn76 + Cortex16k + RM + EEG65 + Leadfield)")) {
        ctx.jobs.launch_download_starter_pack(*ctx.dao, ctx.active_project.id);
      }
      ImGui::PopStyleColor();

      const float tbl_h = std::max(180.0f, ImGui::GetContentRegionAvail().y - 6.0f);
      if (ImGui::BeginTable("catalog_tbl", 5,
                            ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY,
                            ImVec2(0, tbl_h))) {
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
    }

    // =========================================================================
    // TAB 1: PROJECTS & COHORT MATRIX
    // =========================================================================
    else if (ctx.data_subtab == 1) {
      static int64_t confirm_del_proj_id = -1;
      static std::string confirm_del_proj_name;
      bool open_del_proj_modal = false;
      bool open_del_marked_modal = false;
      std::optional<dao::ProjectRecord> pending_switch_proj;
      std::optional<std::pair<int64_t, std::string>> pending_link_proj;

      ui::draw_section_banner("PROJECTS", "Multi-Project Workspaces & Cross-Project Linked Sharing");
      if (ImGui::BeginTable("proj_summary_tbl", 5,
                            ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY,
                            ImVec2(0, 135.0f))) {
        ImGui::TableSetupColumn("Project", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Subjects", ImGuiTableColumnFlags_WidthFixed, 70.0f);
        ImGui::TableSetupColumn("Datasets", ImGuiTableColumnFlags_WidthFixed, 70.0f);
        ImGui::TableSetupColumn("Disk", ImGuiTableColumnFlags_WidthFixed, 90.0f);
        ImGui::TableSetupColumn("Actions", ImGuiTableColumnFlags_WidthFixed, 220.0f);
        ImGui::TableHeadersRow();

        for (size_t i = 0; i < ctx.project_summaries.size(); ++i) {
          const auto& ps = ctx.project_summaries[i];
          const bool is_cur = (ps.project.id == ctx.active_project.id);
          ImGui::PushID(static_cast<int>(ps.project.id));
          ImGui::TableNextRow();
          ImGui::TableSetColumnIndex(0);
          ImGui::TextColored(is_cur ? pal.accent : pal.text, "%s%s",
                             ps.project.name.c_str(), is_cur ? " [ACTIVE]" : "");
          ImGui::TableSetColumnIndex(1);
          ImGui::Text("%lld", static_cast<long long>(ps.subject_count));
          ImGui::TableSetColumnIndex(2);
          ImGui::Text("%lld", static_cast<long long>(ps.datatype_count));
          ImGui::TableSetColumnIndex(3);
          ImGui::TextUnformatted(core::format_bytes(static_cast<uint64_t>(std::max<int64_t>(0, ps.disk_bytes))).c_str());
          ImGui::TableSetColumnIndex(4);
          if (!is_cur && ImGui::SmallButton("SWITCH")) {
            pending_switch_proj = ps.project;
          }
          if (!is_cur && !ctx.marked_gids.empty()) {
            ImGui::SameLine();
            if (ImGui::SmallButton("LINK MARKED")) {
              pending_link_proj = std::make_pair(ps.project.id, ps.project.name);
            }
          }
          if (!is_cur && ctx.project_summaries.size() > 1) {
            ImGui::SameLine();
            if (ImGui::SmallButton("DEL")) {
              confirm_del_proj_id = ps.project.id;
              confirm_del_proj_name = ps.project.name;
              open_del_proj_modal = true;
            }
          }
          ImGui::PopID();
        }
        ImGui::EndTable();
      }

      if (pending_switch_proj) {
        ctx.switch_project(*pending_switch_proj);
      } else if (pending_link_proj) {
        int cnt = 0;
        for (const auto& gid : ctx.marked_gids) {
          if (ctx.dao->link_datatype_to_project(gid, pending_link_proj->first)) ++cnt;
        }
        ctx.refresh_project_state();
        ctx.toast("Linked " + std::to_string(cnt) + " marked item(s) -> " + pending_link_proj->second);
      }

      if (open_del_proj_modal) {
        ImGui::OpenPopup("Confirm Delete Project##del_proj_modal");
      }
      if (ImGui::BeginPopupModal("Confirm Delete Project##del_proj_modal", nullptr,
                                 ImGuiWindowFlags_AlwaysAutoResize)) {
        const bool has_jobs = ctx.jobs.has_jobs_for_project(confirm_del_proj_id);
        ImGui::Text("Delete project \"%s\" and all its owned datatypes?", confirm_del_proj_name.c_str());
        if (has_jobs) {
          ImGui::Spacing();
          ImGui::TextColored(pal.danger,
                             "Active or queued jobs are still targeting this project!");
          if (ImGui::Button("STOP PROJECT JOBS")) {
            ctx.jobs.cancel_jobs_for_project(confirm_del_proj_id);
          }
        }
        ImGui::Spacing();
        if (ImGui::Button("Cancel", ImVec2(110.0f, 0.0f))) {
          confirm_del_proj_id = -1;
          ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(has_jobs);
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.danger.x, pal.danger.y, pal.danger.z, 0.45f));
        if (ImGui::Button("DELETE PROJECT", ImVec2(140.0f, 0.0f))) {
          if (confirm_del_proj_id >= 0 && confirm_del_proj_id != ctx.active_project.id) {
            ctx.dao->delete_project(confirm_del_proj_id);
            ctx.refresh_project_state();
            ctx.toast("Deleted project: " + confirm_del_proj_name);
          }
          confirm_del_proj_id = -1;
          ImGui::CloseCurrentPopup();
        }
        ImGui::PopStyleColor();
        ImGui::EndDisabled();
        ImGui::EndPopup();
      }

      ImGui::Spacing();
      ui::draw_section_banner("COHORT", "Synthetic Cohort Generator & Bulk Tagging");
      ImGui::SetNextItemWidth(90.0f);
      if (ImGui::InputInt("Subjects", &synth_cohort_n)) synth_cohort_n = std::clamp(synth_cohort_n, 2, 32);
      ImGui::SameLine();
      ImGui::SetNextItemWidth(130.0f);
      ImGui::InputTextWithHint("Tag##synth_tag", "auto CTRL/CASE", synth_cohort_tag, sizeof(synth_cohort_tag));
      ImGui::SameLine();
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.28f));
      if (ImGui::Button("+ GENERATE SYNTHETIC COHORT")) {
        ctx.jobs.launch_synthetic_cohort_generation(
            *ctx.dao, ctx.active_project.id, synth_cohort_n, synth_cohort_tag);
      }
      ImGui::PopStyleColor();

      if (!ctx.marked_gids.empty()) {
        ImGui::TextColored(pal.secondary, "Marked (%zu items):", ctx.marked_gids.size());
        ImGui::SameLine();
        ImGui::SetNextItemWidth(110.0f);
        ImGui::InputTextWithHint("##bulk_sub", "New Subject", bulk_subj, sizeof(bulk_subj));
        ImGui::SameLine();
        ImGui::SetNextItemWidth(95.0f);
        ImGui::InputTextWithHint("##bulk_tag", "Cohort Tag", bulk_tag, sizeof(bulk_tag));
        ImGui::SameLine();
        if (ImGui::SmallButton("APPLY TO MARKED")) {
          int updated = 0;
          for (const auto& gid : ctx.marked_gids) {
            if (auto rec = ctx.dao->find_record(gid)) {
              const std::string ns = (bulk_subj[0] != '\0') ? std::string(bulk_subj) : rec->subject;
              auto tags = rec->user_tags;
              if (bulk_tag[0] != '\0') tags[0] = bulk_tag;
              if (ctx.dao->update_datatype_metadata(gid, rec->title, ns, rec->state, tags)) ++updated;
            }
          }
          ctx.refresh_project_state();
          ctx.toast("Updated metadata on " + std::to_string(updated) + " marked item(s).");
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("DELETE MARKED")) {
          open_del_marked_modal = true;
        }
      }

      if (open_del_marked_modal) {
        ImGui::OpenPopup("Confirm Delete Marked##del_marked_modal");
      }
      if (ImGui::BeginPopupModal("Confirm Delete Marked##del_marked_modal", nullptr,
                                 ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::Text("Delete %zu marked datatype(s) from project \"%s\"?",
                    ctx.marked_gids.size(), ctx.active_project.name.c_str());
        ImGui::Spacing();
        if (ImGui::Button("Cancel", ImVec2(110.0f, 0.0f))) {
          ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.danger.x, pal.danger.y, pal.danger.z, 0.45f));
        if (ImGui::Button("DELETE MARKED", ImVec2(140.0f, 0.0f))) {
          const auto copy = ctx.marked_gids;
          for (const auto& gid : copy) ctx.dao->delete_datatype(ctx.active_project.id, gid);
          ctx.marked_gids.clear();
          ctx.refresh_project_state();
          ctx.toast("Deleted " + std::to_string(copy.size()) + " marked datatype(s).");
          ImGui::CloseCurrentPopup();
        }
        ImGui::PopStyleColor();
        ImGui::EndPopup();
      }

      ImGui::Spacing();
      ui::draw_section_banner("MATRIX", "Subject x Modality Readiness Matrix");
      struct SubjectRow {
        std::string tag;
        int conn = 0, surf = 0, mosa = 0, ts = 0, anlz = 0, sbi = 0;
        uint64_t bytes = 0;
        std::vector<std::string> gids;
      };
      std::map<std::string, SubjectRow> matrix;
      for (const auto& r : ctx.project_records) {
        const std::string subj = r.subject.empty() ? "John Doe" : r.subject;
        auto& sr = matrix[subj];
        if (sr.tag.empty() && !r.user_tags[0].empty()) sr.tag = r.user_tags[0];
        sr.bytes += static_cast<uint64_t>(std::max<int64_t>(0, r.disk_size));
        sr.gids.push_back(r.gid);
        if (r.type.find("Connectivity") != std::string::npos) ++sr.conn;
        else if (r.type.find("Surface") != std::string::npos) ++sr.surf;
        else if (r.type.find("Mosaic") != std::string::npos) ++sr.mosa;
        else if (r.type.find("TimeSeries") != std::string::npos) ++sr.ts;
        else if (r.type.find("PosteriorResult") != std::string::npos) ++sr.sbi;
        else ++sr.anlz;
      }

      const float mat_h = std::max(140.0f, ImGui::GetContentRegionAvail().y - 6.0f);
      if (ImGui::BeginTable("cohort_mat_tbl", 10,
                            ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY,
                            ImVec2(0, mat_h))) {
        ImGui::TableSetupColumn("Subject", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Tag", ImGuiTableColumnFlags_WidthFixed, 75.0f);
        ImGui::TableSetupColumn("CONN", ImGuiTableColumnFlags_WidthFixed, 48.0f);
        ImGui::TableSetupColumn("SURF", ImGuiTableColumnFlags_WidthFixed, 48.0f);
        ImGui::TableSetupColumn("MOSA", ImGuiTableColumnFlags_WidthFixed, 48.0f);
        ImGui::TableSetupColumn("TS", ImGuiTableColumnFlags_WidthFixed, 48.0f);
        ImGui::TableSetupColumn("ANLZ", ImGuiTableColumnFlags_WidthFixed, 48.0f);
        ImGui::TableSetupColumn("SBI", ImGuiTableColumnFlags_WidthFixed, 48.0f);
        ImGui::TableSetupColumn("Disk", ImGuiTableColumnFlags_WidthFixed, 75.0f);
        ImGui::TableSetupColumn("Ops", ImGuiTableColumnFlags_WidthFixed, 95.0f);
        ImGui::TableHeadersRow();

        auto cell_cnt = [&](int n) {
          if (n > 0) ImGui::TextColored(pal.accent, "%d", n);
          else ImGui::TextColored(pal.text_dim, "-");
        };

        for (const auto& [subj, sr] : matrix) {
          ImGui::PushID(subj.c_str());
          ImGui::TableNextRow();
          ImGui::TableSetColumnIndex(0);
          const bool focused = (ctx.active_subject == subj);
          ImGui::TextColored(focused ? pal.secondary : pal.text, "%s%s",
                             subj.c_str(), focused ? " *" : "");
          ImGui::TableSetColumnIndex(1); ImGui::TextColored(pal.secondary, "%s", sr.tag.c_str());
          ImGui::TableSetColumnIndex(2); cell_cnt(sr.conn);
          ImGui::TableSetColumnIndex(3); cell_cnt(sr.surf);
          ImGui::TableSetColumnIndex(4); cell_cnt(sr.mosa);
          ImGui::TableSetColumnIndex(5); cell_cnt(sr.ts);
          ImGui::TableSetColumnIndex(6); cell_cnt(sr.anlz);
          ImGui::TableSetColumnIndex(7); cell_cnt(sr.sbi);
          ImGui::TableSetColumnIndex(8); ImGui::TextUnformatted(core::format_bytes(sr.bytes).c_str());
          ImGui::TableSetColumnIndex(9);
          if (ImGui::SmallButton("FOC")) ctx.focus_subject(subj);
          ImGui::SameLine();
          if (ImGui::SmallButton("MK")) {
            for (const auto& g : sr.gids) ctx.marked_gids.insert(g);
          }
          ImGui::PopID();
        }
        ImGui::EndTable();
      }
    }

    // =========================================================================
    // TAB 2: PROVENANCE DAG
    // =========================================================================
    else {
      ui::draw_section_banner("PROVENANCE DAG", "Project Datatype & Operation Lineage");
      const char* s_labels[3] = {"ALL PROJECT", "ACTIVE SUBJECT", "SELECTED LINEAGE"};
      for (int s = 0; s < 3; ++s) {
        if (s > 0) ImGui::SameLine();
        const bool act = (dag_scope == s);
        if (act) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.secondary.x, pal.secondary.y, pal.secondary.z, 0.30f));
        if (ImGui::SmallButton(s_labels[s])) dag_scope = s;
        if (act) ImGui::PopStyleColor();
      }

      std::unordered_set<std::string> lineage_keep;
      if (dag_scope == 2) lineage_keep = compute_lineage_closure(ctx.selected_gid, ctx.provenance_edges);

      std::vector<const dao::DataTypeRecord*> vis_recs;
      for (const auto& rec : ctx.project_records) {
        if (dag_scope == 1 && !ctx.active_subject.empty() && rec.subject != ctx.active_subject) continue;
        if (dag_scope == 2 && !lineage_keep.empty() &&
            lineage_keep.find(rec.gid) == lineage_keep.end()) continue;
        vis_recs.push_back(&rec);
      }

      const ImVec2 avail = ImGui::GetContentRegionAvail();
      const float dag_h = std::max(180.0f, avail.y - 6.0f);
      ImGui::BeginChild("##dag_canvas", ImVec2(0, dag_h), ImGuiChildFlags_Borders,
                        ImGuiWindowFlags_HorizontalScrollbar);
      if (vis_recs.empty()) {
        ImGui::TextDisabled("No datatypes match current Provenance DAG scope.");
      } else {
        const int cols = 4;
        const int rows = static_cast<int>((vis_recs.size() + cols - 1) / cols);
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImVec2 orig = ImGui::GetCursorScreenPos();
        std::map<std::string, ImVec2> node_pos;
        for (size_t i = 0; i < vis_recs.size(); ++i) {
          const int r = static_cast<int>(i) / cols;
          const int c = static_cast<int>(i) % cols;
          const ImVec2 p0(orig.x + 12.0f + c * 230.0f, orig.y + 12.0f + r * 66.0f);
          const ImVec2 p1(p0.x + 205.0f, p0.y + 48.0f);
          node_pos[vis_recs[i]->gid] = ImVec2((p0.x + p1.x) * 0.5f, (p0.y + p1.y) * 0.5f);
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
        for (size_t i = 0; i < vis_recs.size(); ++i) {
          const auto* rec = vis_recs[i];
          const int r = static_cast<int>(i) / cols;
          const int c = static_cast<int>(i) % cols;
          const ImVec2 p0(orig.x + 12.0f + c * 230.0f, orig.y + 12.0f + r * 66.0f);
          const ImVec2 p1(p0.x + 205.0f, p0.y + 48.0f);
          const bool sel = (rec->gid == ctx.selected_gid);
          const bool hovered = ImGui::IsWindowHovered() && ImGui::IsMouseHoveringRect(p0, p1);
          if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            ctx.select_and_load_gid(rec->gid);
          }
          dl->AddRectFilled(p0, p1, ImGui::ColorConvertFloat4ToU32(pal.bg_panel));
          dl->AddRect(p0, p1,
                      ImGui::ColorConvertFloat4ToU32(sel ? pal.accent : (hovered ? pal.secondary : pal.border)),
                      0.0f, 0, sel ? 2.0f : 1.0f);
          dl->AddText(ImVec2(p0.x + 6, p0.y + 4), ImGui::ColorConvertFloat4ToU32(pal.accent), rec->type.c_str());
          const std::string lbl = (!rec->subject.empty() && rec->subject != "John Doe")
              ? ("[" + rec->subject + "] " + rec->title) : rec->title;
          dl->AddText(ImVec2(p0.x + 6, p0.y + 22), ImGui::ColorConvertFloat4ToU32(pal.text), lbl.c_str());
        }
        ImGui::Dummy(ImVec2(cols * 230.0f + 24.0f, rows * 66.0f + 24.0f));
      }
      ImGui::EndChild();
    }
  }
  ImGui::End();
}

}  // namespace workspaces
}  // namespace tvb_gui
