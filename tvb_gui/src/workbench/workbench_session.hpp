#pragma once
// Unified Composable Workbench Session: single registry of self-describing
// scientific Tools and multi-step Workflows bound to ProjectDAO + JobManager,
// shared across Desktop GUI, TUI, iOS, and unit tests.

#include "workbench_types.hpp"

#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace tvb::workbench {

using ToolFn = std::function<ToolResult(const WorkbenchContext&,
                                        const nlohmann::json&,
                                        const std::atomic<bool>*)>;

class WorkbenchSession {
 public:
  WorkbenchSession();

  // Bind to active ProjectDAO + project_id + FIFO JobManager (nullable for stateless tests)
  void bind_project(tvb_gui::dao::ProjectDao* dao,
                    int64_t project_id,
                    tvb_gui::app::JobManager* jobs = nullptr);
  WorkbenchContext context() const;

  // Discovery (used by GUI/TUI/iOS to build dynamic menus/forms/command palettes)
  std::vector<ToolSpec> list_tools(const std::string& category_filter = "") const;
  std::vector<WorkflowSpec> list_workflows(const std::string& category_filter = "") const;
  const ToolSpec* find_tool(const std::string& tool_id) const;
  const WorkflowSpec* find_workflow(const std::string& workflow_id) const;

  // Synchronous execution (callable directly from C++, ObjC++ iOS bridge, or worker thread)
  ToolResult invoke_tool(const std::string& tool_id,
                         const nlohmann::json& params = nlohmann::json::object(),
                         const std::atomic<bool>* cancel_flag = nullptr) const;

  WorkflowResult run_workflow(
      const std::string& workflow_id,
      const nlohmann::json& overrides = nlohmann::json::object(),
      const std::atomic<bool>* cancel_flag = nullptr) const;

  // Asynchronous FIFO Queue execution via bound JobManager (falls back to sync if jobs == nullptr)
  bool enqueue_tool(const std::string& tool_id,
                    const nlohmann::json& params = nlohmann::json::object());
  bool enqueue_workflow(const std::string& workflow_id,
                        const nlohmann::json& overrides = nlohmann::json::object());

  // Poll completed asynchronous results (thread-safe, drained by GUI/TUI/iOS render loops)
  std::vector<ToolResult> poll_completed_tools();
  std::vector<WorkflowResult> poll_completed_workflows();

  // Convenience JSON string entrypoints for thin language bridges (iOS Swift/ObjC++)
  std::string list_tools_json(const std::string& category_filter = "") const;
  std::string list_workflows_json(const std::string& category_filter = "") const;
  std::string invoke_tool_json(const std::string& tool_id,
                               const std::string& params_json,
                               const std::atomic<bool>* cancel_flag = nullptr) const;
  std::string run_workflow_json(const std::string& workflow_id,
                                const std::string& overrides_json,
                                const std::atomic<bool>* cancel_flag = nullptr) const;

  // Extensibility: register additional tools or workflows at runtime
  void register_tool(ToolSpec spec, ToolFn fn);
  void register_workflow(WorkflowSpec spec);

 private:
  void register_builtin_tools();
  void register_builtin_workflows();

  mutable std::mutex ctx_mtx_;
  WorkbenchContext ctx_;

  std::mutex completed_mtx_;
  std::vector<ToolResult> completed_tools_;
  std::vector<WorkflowResult> completed_workflows_;

  std::vector<ToolSpec> tool_specs_;
  std::unordered_map<std::string, size_t> tool_index_;
  std::vector<ToolFn> tool_fns_;

  std::vector<WorkflowSpec> workflow_specs_;
  std::unordered_map<std::string, size_t> workflow_index_;
};

// Shared default stateless session singleton for interactive single-node calls
WorkbenchSession& default_workbench();

}  // namespace tvb::workbench
