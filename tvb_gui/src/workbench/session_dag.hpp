#pragma once
// Reactive Linearized SessionDAG Engine for TVB Workbench:
// Manages ordered/branched scientific cells, auto-wired DatatypeRef bindings,
// latency-aware reactive auto-rerun, asynchronous JobManager dispatch,
// fuzzy type-aware next-step suggestions, and SQLite/JSON persistence.

#include "workbench_session.hpp"
#include "workbench_types.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tvb::workbench {

enum class CellState {
  Pending = 0,
  Clean = 1,
  Stale = 2,
  Queued = 3,
  Running = 4,
  Error = 5,
};

const char* cell_state_name(CellState s);
CellState cell_state_from_name(const std::string& name);

struct SessionBranch {
  std::string id;
  std::string name;
  std::string forked_from_branch;
  std::string forked_after_cell_id;
};

struct AutoRerunPolicy {
  double threshold_ms = 1000.0;
  bool always_rerun_all = false;
  bool enabled = true;
};

struct SessionCell {
  std::string id;  // e.g. "c01", "c02", ...
  int seq_num = 0;
  std::string branch_id = "main";
  std::string tool_id;
  std::string title;
  nlohmann::json params = nlohmann::json::object();
  std::map<std::string, std::string> input_bindings;  // port -> "cell:<id>" or "gid:<uuid>"

  CellState state = CellState::Pending;
  double last_elapsed_ms = 0.0;
  bool has_run_once = false;
  std::string summary;
  std::string error;
  std::vector<std::string> output_gids;
  std::vector<std::string> output_types;
  nlohmann::json payload = nlohmann::json::object();
  std::vector<Plot2DScene> scenes;
  std::vector<std::string> logs;
  int active_scene_idx = 0;
  bool collapsed = false;
  uint64_t active_job_id = 0;
  bool auto_run_when_ready = false;  // transient: auto-launch when in-flight upstreams complete
};

struct DefaultToolSpawn {
  std::string tool_id;
  std::string port_name;
};

struct SuggestedItem {
  bool is_workflow = false;
  std::string id;
  std::string title;
  std::string category;
  std::string description;
  int match_score = 0;
  bool type_compatible = false;
  std::string matched_input_hint;
};

class SessionDAG {
 public:
  SessionDAG();
  ~SessionDAG();

  void bind(WorkbenchSession* wb,
            tvb_gui::dao::ProjectDao* dao,
            int64_t project_id,
            tvb_gui::app::JobManager* jobs = nullptr);

  void new_session(const std::string& title = "Untitled Session");

  // Accessors
  const std::string& session_id() const { return session_id_; }
  const std::string& title() const { return title_; }
  void set_title(const std::string& title);
  const std::string& active_branch_id() const { return active_branch_id_; }
  const std::vector<SessionBranch>& branches() const { return branches_; }
  const AutoRerunPolicy& policy() const { return policy_; }
  AutoRerunPolicy& policy_mut() { return policy_; }

  const SessionCell* find_cell(const std::string& id) const;
  SessionCell* find_cell_mut(const std::string& id);

  std::vector<const SessionCell*> active_branch_cells() const;
  std::vector<const SessionCell*> branch_cells(const std::string& branch_id) const;

  // Cell & workflow graph mutation
  std::string add_cell(const std::string& tool_id,
                       const nlohmann::json& param_overrides = nlohmann::json::object(),
                       const std::string& after_cell_id = "",
                       bool auto_run = true);

  std::vector<std::string> add_workflow(const std::string& workflow_id,
                                        const std::string& after_cell_id = "",
                                        bool auto_run = true);

  bool remove_cell(const std::string& cell_id);

  void set_cell_param(const std::string& cell_id,
                      const std::string& param_name,
                      const nlohmann::json& value);

  void set_cell_params(const std::string& cell_id,
                       const nlohmann::json& patch);

  void set_cell_binding(const std::string& cell_id,
                        const std::string& port_name,
                        const std::string& target);

  bool should_auto_rerun(const SessionCell& cell) const;

  std::vector<std::string> compatible_sources_for_port(
      const std::string& cell_id,
      const std::string& port_name) const;

  // Execution & reactivity
  bool run_cell(const std::string& cell_id,
                bool cascade_downstream = true,
                bool force_sync = false);

  size_t run_stale_cells(bool force_sync = false);
  bool run_all_blocking();
  bool poll_async_completions();

  size_t stale_count() const;
  size_t running_or_queued_count() const;

  // Branching
  std::string fork_branch(const std::string& after_cell_id,
                          const std::string& name = "");
  bool switch_branch(const std::string& branch_id);
  bool rename_branch(const std::string& branch_id, const std::string& new_name);

  // Fuzzy + type-aware next-step suggestions
  std::vector<SuggestedItem> suggest_next(const std::string& anchor_cell_id = "",
                                          const std::string& fuzzy_query = "") const;

  // Shared cross-UI helpers
  static std::optional<DefaultToolSpawn> default_tool_for_datatype(
      const std::string& datatype_type);
  nlohmann::json connectivity_regions_for_cell(const std::string& cell_id) const;

  // Persistence
  nlohmann::json to_json() const;
  bool from_json(const nlohmann::json& j, std::string* err = nullptr);
  bool save_to_dao(std::string* err = nullptr) const;
  bool load_from_dao(const std::string& id_or_prefix, std::string* err = nullptr);
  bool load_latest_from_dao(std::string* err = nullptr);
  bool save_to_file(const std::string& path, std::string* err = nullptr) const;
  bool load_from_file(const std::string& path, std::string* err = nullptr);

 private:
  struct AsyncSharedState;

  WorkbenchSession* wb_ = nullptr;
  tvb_gui::dao::ProjectDao* dao_ = nullptr;
  int64_t project_id_ = 0;
  tvb_gui::app::JobManager* jobs_ = nullptr;

  std::string session_id_;
  std::string title_ = "Untitled Session";
  std::string active_branch_id_ = "main";
  int next_seq_ = 1;
  int next_branch_seq_ = 2;
  uint64_t next_job_token_ = 1;
  bool draining_stale_pipeline_ = false;

  AutoRerunPolicy policy_{};
  std::vector<SessionBranch> branches_;
  std::vector<SessionCell> cells_;
  std::shared_ptr<AsyncSharedState> async_state_;

  // Internal helpers
  std::vector<std::string> branch_cell_ids(const std::string& branch_id) const;
  std::vector<std::string> downstream_dependents(const std::string& root_cell_id) const;
  std::vector<std::string> all_downstream_dependents(const std::string& root_cell_id) const;
  bool would_create_cycle(const std::string& cell_id, const std::string& target_cell_id) const;
  void mark_downstream_stale(const std::string& root_cell_id);
  bool upstream_bindings_ready(const SessionCell& cell) const;
  nlohmann::json resolve_effective_params(const SessionCell& cell, std::string* err = nullptr) const;
  void apply_tool_result(SessionCell& cell, const ToolResult& res, bool cancelled);
  void cascade_after_success(const std::string& finished_cell_id, bool force_sync);
  void auto_wire_cell(SessionCell& cell,
                      const std::vector<const SessionCell*>& preceding_cells,
                      const nlohmann::json& param_overrides);
  void maybe_auto_save() const;
};

}  // namespace tvb::workbench
