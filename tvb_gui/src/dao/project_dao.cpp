// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "project_dao.hpp"

#include <sqlite3.h>

#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>

#include <nlohmann/json.hpp>

#include "h5_io.hpp"

namespace tvb_gui {
namespace dao {

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

#ifdef __EMSCRIPTEN__
#define TVB_SQLITE_PRAGMAS \
  "PRAGMA journal_mode=MEMORY;\nPRAGMA synchronous=NORMAL;\nPRAGMA foreign_keys=ON;\nPRAGMA busy_timeout=5000;\n"
#else
#define TVB_SQLITE_PRAGMAS \
  "PRAGMA journal_mode=WAL;\nPRAGMA foreign_keys=ON;\nPRAGMA busy_timeout=5000;\n"
#endif

constexpr const char* kSchemaSql = TVB_SQLITE_PRAGMAS R"SQL(

CREATE TABLE IF NOT EXISTS USERS (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT UNIQUE NOT NULL,
  password TEXT,
  role TEXT DEFAULT 'ADMINISTRATOR',
  validated INTEGER DEFAULT 1,
  selected_project INTEGER DEFAULT 1,
  email TEXT,
  display_name TEXT
);

CREATE TABLE IF NOT EXISTS PROJECTS (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT UNIQUE NOT NULL,
  description TEXT,
  last_updated TEXT,
  fk_admin INTEGER,
  gid TEXT UNIQUE NOT NULL,
  version INTEGER DEFAULT 5,
  disable_sync INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS ALGORITHM_CATEGORIES (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  displayname TEXT NOT NULL,
  launchable INTEGER DEFAULT 1,
  rawinput INTEGER DEFAULT 0,
  order_nr INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS ALGORITHMS (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  module TEXT,
  classname TEXT,
  fk_category INTEGER,
  displayname TEXT,
  description TEXT
);

CREATE TABLE IF NOT EXISTS OPERATIONS (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  gid TEXT UNIQUE NOT NULL,
  fk_from_project INTEGER NOT NULL,
  fk_launched_by INTEGER DEFAULT 1,
  fk_launched_in INTEGER DEFAULT 1,
  fk_operation_group INTEGER,
  status TEXT DEFAULT '4-FINISHED',
  additional_info TEXT,
  start_date TEXT,
  completion_date TEXT,
  parameters TEXT,
  view_model_gid TEXT,
  visible INTEGER DEFAULT 1,
  user_group TEXT,
  range_values TEXT,
  result_disk_size INTEGER DEFAULT 0,
  queue_full INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS DATA_TYPES (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  gid TEXT UNIQUE NOT NULL,
  type TEXT NOT NULL,
  module TEXT,
  subject TEXT,
  state TEXT,
  visible INTEGER DEFAULT 1,
  invalid INTEGER DEFAULT 0,
  is_nan INTEGER DEFAULT 0,
  create_date TEXT,
  user_tag_1 TEXT,
  user_tag_2 TEXT,
  user_tag_3 TEXT,
  user_tag_4 TEXT,
  user_tag_5 TEXT,
  fk_from_operation INTEGER,
  fk_parent_burst INTEGER,
  fk_datatype_group INTEGER,
  disk_size INTEGER DEFAULT 0,
  fixed_generic_attributes TEXT
);

CREATE TABLE IF NOT EXISTS DATA_TYPES_GROUPS (
  id INTEGER PRIMARY KEY,
  fk_operation_group INTEGER,
  count_results INTEGER DEFAULT 0,
  no_of_ranges INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS LINKS (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  fk_from_datatype INTEGER NOT NULL,
  fk_to_project INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS BURST_CONFIGURATIONS (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  gid TEXT UNIQUE,
  fk_project INTEGER,
  name TEXT,
  status TEXT,
  start_time TEXT,
  finish_time TEXT
);

CREATE TABLE IF NOT EXISTS ConnectivityIndex (
  id INTEGER PRIMARY KEY REFERENCES DATA_TYPES(id) ON DELETE CASCADE,
  number_of_regions INTEGER,
  number_of_connections INTEGER,
  undirected INTEGER,
  speed REAL
);

CREATE TABLE IF NOT EXISTS SurfaceIndex (
  id INTEGER PRIMARY KEY REFERENCES DATA_TYPES(id) ON DELETE CASCADE,
  surface_type TEXT,
  number_of_vertices INTEGER,
  number_of_triangles INTEGER,
  bi_hemispheric INTEGER
);

CREATE TABLE IF NOT EXISTS RegionMappingIndex (
  id INTEGER PRIMARY KEY REFERENCES DATA_TYPES(id) ON DELETE CASCADE,
  fk_connectivity_gid TEXT,
  fk_surface_gid TEXT,
  length INTEGER
);

CREATE TABLE IF NOT EXISTS SensorsIndex (
  id INTEGER PRIMARY KEY REFERENCES DATA_TYPES(id) ON DELETE CASCADE,
  sensors_type TEXT,
  number_of_sensors INTEGER
);

CREATE TABLE IF NOT EXISTS ProjectionMatrixIndex (
  id INTEGER PRIMARY KEY REFERENCES DATA_TYPES(id) ON DELETE CASCADE,
  projection_type TEXT,
  n_sensors INTEGER,
  n_sources INTEGER
);

CREATE TABLE IF NOT EXISTS TimeSeriesIndex (
  id INTEGER PRIMARY KEY REFERENCES DATA_TYPES(id) ON DELETE CASCADE,
  time_series_type TEXT,
  sample_period REAL,
  data_length_1d INTEGER,
  data_length_2d INTEGER,
  data_length_3d INTEGER,
  data_length_4d INTEGER
);

CREATE TABLE IF NOT EXISTS MosaicNetworkIndex (
  id INTEGER PRIMARY KEY REFERENCES DATA_TYPES(id) ON DELETE CASCADE,
  number_of_subnets INTEGER,
  number_of_nodes INTEGER,
  number_of_inter_projections INTEGER,
  has_stochastic INTEGER,
  fk_connectivity_gid TEXT
);

CREATE TABLE IF NOT EXISTS SimulationBankIndex (
  id INTEGER PRIMARY KEY REFERENCES DATA_TYPES(id) ON DELETE CASCADE,
  n_sims INTEGER,
  n_valid INTEGER,
  param_dim INTEGER,
  feature_dim INTEGER
);

CREATE TABLE IF NOT EXISTS AmortizedPosteriorIndex (
  id INTEGER PRIMARY KEY REFERENCES DATA_TYPES(id) ON DELETE CASCADE,
  estimator_kind TEXT,
  ensemble_size INTEGER,
  param_dim INTEGER,
  feature_dim INTEGER
);

CREATE TABLE IF NOT EXISTS PosteriorCalibrationReportIndex (
  id INTEGER PRIMARY KEY REFERENCES DATA_TYPES(id) ON DELETE CASCADE,
  n_calibration INTEGER,
  param_dim INTEGER,
  min_ks_pvalue REAL
);

CREATE TABLE IF NOT EXISTS PosteriorResultIndex (
  id INTEGER PRIMARY KEY REFERENCES DATA_TYPES(id) ON DELETE CASCADE,
  n_samples INTEGER,
  param_dim INTEGER
);

CREATE TABLE IF NOT EXISTS DataTypeGroup (
  id INTEGER PRIMARY KEY REFERENCES DATA_TYPES(id) ON DELETE CASCADE,
  n_points INTEGER
);

CREATE TABLE IF NOT EXISTS TVB_STUDIO_FILES (
  gid TEXT PRIMARY KEY,
  fk_project INTEGER NOT NULL,
  h5_path TEXT NOT NULL,
  title TEXT,
  shape_summary TEXT
);

CREATE TABLE IF NOT EXISTS TVB_STUDIO_PROVENANCE (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  fk_project INTEGER NOT NULL,
  op_id INTEGER NOT NULL,
  op_name TEXT,
  input_gid TEXT,
  output_gid TEXT,
  role TEXT
);

CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY,
  project_id INTEGER NOT NULL,
  title TEXT NOT NULL,
  active_branch TEXT NOT NULL,
  json_blob TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dt_subject ON DATA_TYPES(subject);
CREATE INDEX IF NOT EXISTS idx_dt_type ON DATA_TYPES(type);
CREATE INDEX IF NOT EXISTS idx_dt_tag1 ON DATA_TYPES(user_tag_1);
CREATE INDEX IF NOT EXISTS idx_files_proj ON TVB_STUDIO_FILES(fk_project);
CREATE INDEX IF NOT EXISTS idx_links_proj ON LINKS(fk_to_project);
CREATE INDEX IF NOT EXISTS idx_sessions_proj_upd ON sessions(project_id, updated_at DESC);
)SQL";

std::string sanitize_folder_name(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  for (char c : raw) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '_' || c == '-') {
      out.push_back(c);
    } else {
      out.push_back('_');
    }
  }
  return out.empty() ? "Default_Project" : out;
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string xml_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    switch (c) {
      case '&': out += "&amp;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      case '"': out += "&quot;"; break;
      case '\'': out += "&apos;"; break;
      default: out.push_back(c); break;
    }
  }
  return out;
}

uint64_t safe_file_size(const fs::path& p) {
  std::error_code ec;
  if (!fs::exists(p, ec) || ec) return 0;
  const auto sz = fs::file_size(p, ec);
  return ec ? 0 : static_cast<uint64_t>(sz);
}

class Stmt {
 public:
  Stmt(sqlite3* db, const char* sql) : db_(db) {
    if (db_) sqlite3_prepare_v2(db_, sql, -1, &stmt_, nullptr);
  }
  ~Stmt() {
    if (stmt_) sqlite3_finalize(stmt_);
  }
  sqlite3_stmt* get() const { return stmt_; }
  explicit operator bool() const { return stmt_ != nullptr; }
 private:
  sqlite3* db_ = nullptr;
  sqlite3_stmt* stmt_ = nullptr;
};

class ScopedTxn {
 public:
  explicit ScopedTxn(sqlite3* db) : db_(db) {}
  ~ScopedTxn() {
    if (active_ && db_) {
      sqlite3_exec(db_, "ROLLBACK;", nullptr, nullptr, nullptr);
    }
  }
  bool begin(std::string* err) {
    if (!db_) {
      if (err) *err = "Database not open.";
      return false;
    }
    char* msg = nullptr;
    if (sqlite3_exec(db_, "BEGIN IMMEDIATE;", nullptr, nullptr, &msg) != SQLITE_OK) {
      if (err) *err = msg ? std::string(msg) : sqlite3_errmsg(db_);
      sqlite3_free(msg);
      return false;
    }
    active_ = true;
    return true;
  }
  bool commit(std::string* err) {
    if (!active_ || !db_) return false;
    char* msg = nullptr;
    if (sqlite3_exec(db_, "COMMIT;", nullptr, nullptr, &msg) != SQLITE_OK) {
      if (err) *err = msg ? std::string(msg) : sqlite3_errmsg(db_);
      sqlite3_free(msg);
      return false;
    }
    active_ = false;
    return true;
  }
 private:
  sqlite3* db_ = nullptr;
  bool active_ = false;
};

void bind_text(sqlite3_stmt* s, int idx, const std::string& v) {
  sqlite3_bind_text(s, idx, v.c_str(), static_cast<int>(v.size()), SQLITE_TRANSIENT);
}

std::string col_text(sqlite3_stmt* s, int idx) {
  const unsigned char* p = sqlite3_column_text(s, idx);
  return p ? reinterpret_cast<const char*>(p) : std::string();
}

std::string now_iso_utc() {
  const auto now = std::chrono::system_clock::now();
  const auto us =
      std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()) %
      1000000;
  const std::time_t tt = std::chrono::system_clock::to_time_t(now);
  std::tm tm_val{};
#if defined(_WIN32)
  gmtime_s(&tm_val, &tt);
#else
  gmtime_r(&tt, &tm_val);
#endif
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%06lldZ",
                tm_val.tm_year + 1900, tm_val.tm_mon + 1, tm_val.tm_mday,
                tm_val.tm_hour, tm_val.tm_min, tm_val.tm_sec,
                static_cast<long long>(us.count()));
  return std::string(buf);
}

constexpr uint64_t kMaxJsonArtifactBytes = 16ULL * 1024ULL * 1024ULL;  // 16 MiB cap

std::string escape_like_prefix(const std::string& raw) {
  std::string out;
  out.reserve(raw.size() + 4);
  for (char c : raw) {
    if (c == '\\' || c == '%' || c == '_') out.push_back('\\');
    out.push_back(c);
  }
  out.push_back('%');
  return out;
}

std::string escape_like_contains(const std::string& raw) {
  std::string out;
  out.reserve(raw.size() + 6);
  out.push_back('%');
  for (char c : raw) {
    if (c == '\\' || c == '%' || c == '_') out.push_back('\\');
    out.push_back(c);
  }
  out.push_back('%');
  return out;
}

bool is_valid_artifact_type_name(const std::string& s) {
  if (s.empty()) return false;
  for (unsigned char c : s) {
    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
          (c >= '0' && c <= '9') || c == '_')) {
      return false;
    }
  }
  return true;
}

bool write_file_atomic(const fs::path& dst, const std::string& content, std::string* err) {
  std::error_code ec;
  if (dst.has_parent_path()) {
    fs::create_directories(dst.parent_path(), ec);
  }
  fs::path tmp = dst;
  tmp += ".tmp." + Uuid::generate().to_hex32().substr(0, 12);
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      if (err) *err = "Failed opening temp artifact file: " + tmp.string();
      return false;
    }
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ofs.flush();
    if (!ofs) {
      ofs.close();
      fs::remove(tmp, ec);
      if (err) *err = "Failed flushing temp artifact file: " + tmp.string();
      return false;
    }
  }
  fs::rename(tmp, dst, ec);
  if (ec) {
    std::error_code rm_ec;
    fs::remove(tmp, rm_ec);
    if (err) *err = "Failed renaming artifact file into place: " + ec.message();
    return false;
  }
  return true;
}

bool is_path_within_root(const fs::path& candidate, const fs::path& root) {
  std::error_code ec1, ec2;
  fs::path c = fs::weakly_canonical(candidate, ec1).lexically_normal();
  fs::path r = fs::weakly_canonical(root, ec2).lexically_normal();
  if (ec1 || ec2 || r.empty()) return false;
  while (r.has_relative_path() && r.filename().empty()) {
    r = r.parent_path();
  }
  auto it_r = r.begin();
  auto it_c = c.begin();
  for (; it_r != r.end(); ++it_r, ++it_c) {
    if (it_c == c.end() || *it_c != *it_r) return false;
  }
  return it_c != c.end();
}

static std::string resolve_stored_h5_path(const std::string& storage_root,
                                          const std::string& stored) {
  if (stored.empty()) return stored;
  std::error_code ec;
  fs::path p(stored);
  if (p.is_relative()) {
    if (fs::exists(p, ec)) return stored;
    return (fs::path(storage_root) / p).string();
  }
  if (fs::exists(p, ec)) return stored;
  // iOS app updates rotate the sandbox container UUID; also supports relocated storage folders.
  for (const char* marker : {"/PROJECTS/", "\\PROJECTS\\"}) {
    const size_t pos = stored.find(marker);
    if (pos != std::string::npos) {
      fs::path rerooted = fs::path(storage_root) / stored.substr(pos + 1);
      if (fs::exists(rerooted, ec)) return rerooted.string();
    }
  }
  return stored;
}

SessionRecord read_session_row(sqlite3_stmt* s) {
  SessionRecord r;
  r.id = col_text(s, 0);
  r.project_id = sqlite3_column_int64(s, 1);
  r.title = col_text(s, 2);
  r.active_branch = col_text(s, 3);
  r.json_blob = col_text(s, 4);
  r.updated_at = col_text(s, 5);
  return r;
}

}  // namespace

ProjectDao::ProjectDao(std::string storage_root)
    : storage_root_(std::move(storage_root)) {}

ProjectDao::~ProjectDao() { close(); }

std::string ProjectDao::db_path() const {
  return (fs::path(storage_root_) / "tvb-database.db").string();
}

std::string ProjectDao::project_folder(const std::string& project_name) const {
  return (fs::path(storage_root_) / "PROJECTS" / sanitize_folder_name(project_name)).string();
}

bool ProjectDao::exec_sql(const char* sql, std::string* err) {
  if (!db_) {
    if (err) *err = "Database not open.";
    return false;
  }
  char* errmsg = nullptr;
  const int rc = sqlite3_exec(db_, sql, nullptr, nullptr, &errmsg);
  if (rc != SQLITE_OK) {
    if (err) *err = errmsg ? std::string(errmsg) : "SQLite exec error";
    sqlite3_free(errmsg);
    return false;
  }
  return true;
}

void ProjectDao::close_locked() {
  if (db_) {
    sqlite3_close(db_);
    db_ = nullptr;
  }
}

bool ProjectDao::open(std::string* err) {
  std::lock_guard<std::mutex> lock(db_mutex_);
  if (db_) return true;

  std::error_code ec;
  fs::create_directories(fs::path(storage_root_) / "PROJECTS", ec);
  fs::create_directories(fs::path(storage_root_) / "cache" / "downloads", ec);

  if (sqlite3_open(db_path().c_str(), &db_) != SQLITE_OK) {
    if (err) *err = db_ ? sqlite3_errmsg(db_) : "Cannot open SQLite database";
    close_locked();
    return false;
  }
  if (!exec_sql(kSchemaSql, err)) {
    close_locked();
    return false;
  }

  // Seed default user and algorithm record
  if (!exec_sql(
          "INSERT OR IGNORE INTO USERS (id, username, password, role, validated, display_name) "
          "VALUES (1, 'admin', '', 'ADMINISTRATOR', 1, 'TVB Studio User');",
          err) ||
      !exec_sql(
          "INSERT OR IGNORE INTO ALGORITHM_CATEGORIES (id, displayname) VALUES (1, 'TVB Studio');",
          err) ||
      !exec_sql(
          "INSERT OR IGNORE INTO ALGORITHMS (id, module, classname, fk_category, displayname) "
          "VALUES (1, 'tvb_studio', 'NativeAdapter', 1, 'TVB Studio Native Adapter');",
          err)) {
    close_locked();
    return false;
  }
  return true;
}

void ProjectDao::close() {
  std::lock_guard<std::mutex> lock(db_mutex_);
  close_locked();
}

void ProjectDao::write_project_xml(const ProjectRecord& proj) {
  const fs::path pdir(project_folder(proj.name));
  std::error_code ec;
  fs::create_directories(pdir, ec);
  std::ofstream ofs(pdir / "Project.xml", std::ios::trunc);
  if (!ofs) return;
  ofs << "<tvb_data>\n"
      << "  <name>" << xml_escape(proj.name) << "</name>\n"
      << "  <description>" << xml_escape(proj.description) << "</description>\n"
      << "  <gid>" << xml_escape(proj.gid) << "</gid>\n"
      << "  <version>5</version>\n"
      << "  <last_updated>" << xml_escape(proj.last_updated) << "</last_updated>\n"
      << "</tvb_data>\n";
}

ProjectRecord ProjectDao::ensure_default_project() {
  auto existing = list_projects();
  if (!existing.empty()) return existing.front();
  auto created = create_project("Default_Project", "TVB Studio Workspace Project");
  return created.value_or(ProjectRecord{1, "Default_Project", "", Uuid::generate().str(), now_tvb_datetime()});
}

std::optional<ProjectRecord> ProjectDao::create_project(const std::string& name,
                                                        const std::string& description,
                                                        std::string* err) {
  ProjectRecord pr;
  pr.name = name.empty() ? "Default_Project" : name;
  pr.description = description;
  pr.gid = Uuid::generate().str();
  pr.last_updated = now_tvb_datetime();
  const std::string candidate_dir = to_lower_ascii(sanitize_folder_name(pr.name));

  {
    std::lock_guard<std::mutex> lock(db_mutex_);
    if (!db_) {
      if (err) *err = "Database not open.";
      return std::nullopt;
    }
    ScopedTxn txn(db_);
    if (!txn.begin(err)) return std::nullopt;

    {
      Stmt chk(db_, "SELECT name FROM PROJECTS;");
      if (!chk) {
        if (err) *err = sqlite3_errmsg(db_);
        return std::nullopt;
      }
      while (sqlite3_step(chk.get()) == SQLITE_ROW) {
        const std::string existing_name = col_text(chk.get(), 0);
        if (to_lower_ascii(sanitize_folder_name(existing_name)) == candidate_dir) {
          if (err) {
            *err = "Project name collides with existing project folder '" +
                   sanitize_folder_name(pr.name) + "' (owned by '" + existing_name + "').";
          }
          return std::nullopt;
        }
      }
    }

    Stmt st(db_,
            "INSERT INTO PROJECTS (name, description, last_updated, fk_admin, gid, version, disable_sync) "
            "VALUES (?1, ?2, ?3, ?4, ?5, 5, 0);");
    if (!st) {
      if (err) *err = sqlite3_errmsg(db_);
      return std::nullopt;
    }
    bind_text(st.get(), 1, pr.name);
    bind_text(st.get(), 2, pr.description);
    bind_text(st.get(), 3, pr.last_updated);
    sqlite3_bind_int64(st.get(), 4, default_user_id_);
    bind_text(st.get(), 5, pr.gid);
    if (sqlite3_step(st.get()) != SQLITE_DONE) {
      if (err) *err = sqlite3_errmsg(db_);
      return std::nullopt;
    }
    pr.id = sqlite3_last_insert_rowid(db_);
    if (!txn.commit(err)) return std::nullopt;
  }

  write_project_xml(pr);
  return pr;
}

std::vector<ProjectRecord> ProjectDao::list_projects() {
  std::lock_guard<std::mutex> lock(db_mutex_);
  std::vector<ProjectRecord> out;
  if (!db_) return out;
  Stmt st(db_, "SELECT id, name, description, gid, last_updated FROM PROJECTS ORDER BY id ASC;");
  if (!st) return out;
  while (sqlite3_step(st.get()) == SQLITE_ROW) {
    ProjectRecord pr;
    pr.id = sqlite3_column_int64(st.get(), 0);
    pr.name = col_text(st.get(), 1);
    pr.description = col_text(st.get(), 2);
    pr.gid = col_text(st.get(), 3);
    pr.last_updated = col_text(st.get(), 4);
    out.push_back(std::move(pr));
  }
  return out;
}

std::vector<ProjectSummary> ProjectDao::list_project_summaries() {
  std::lock_guard<std::mutex> lock(db_mutex_);
  std::vector<ProjectSummary> out;
  if (!db_) return out;
  Stmt st(db_, "SELECT id, name, description, gid, last_updated FROM PROJECTS ORDER BY id ASC;");
  if (!st) return out;
  while (sqlite3_step(st.get()) == SQLITE_ROW) {
    ProjectSummary ps;
    ps.project.id = sqlite3_column_int64(st.get(), 0);
    ps.project.name = col_text(st.get(), 1);
    ps.project.description = col_text(st.get(), 2);
    ps.project.gid = col_text(st.get(), 3);
    ps.project.last_updated = col_text(st.get(), 4);
    out.push_back(std::move(ps));
  }
  for (auto& ps : out) {
    {
      Stmt q1(db_,
              "SELECT COUNT(*) FROM DATA_TYPES d JOIN TVB_STUDIO_FILES f ON d.gid = f.gid "
              "WHERE (f.fk_project = ?1 OR d.id IN (SELECT fk_from_datatype FROM LINKS WHERE fk_to_project = ?1));");
      if (q1) {
        sqlite3_bind_int64(q1.get(), 1, ps.project.id);
        if (sqlite3_step(q1.get()) == SQLITE_ROW) ps.datatype_count = sqlite3_column_int64(q1.get(), 0);
      }
    }
    {
      Stmt q2(db_,
              "SELECT COUNT(DISTINCT COALESCE(NULLIF(TRIM(d.subject), ''), 'John Doe')) "
              "FROM DATA_TYPES d JOIN TVB_STUDIO_FILES f ON d.gid = f.gid "
              "WHERE (f.fk_project = ?1 OR d.id IN (SELECT fk_from_datatype FROM LINKS WHERE fk_to_project = ?1));");
      if (q2) {
        sqlite3_bind_int64(q2.get(), 1, ps.project.id);
        if (sqlite3_step(q2.get()) == SQLITE_ROW) ps.subject_count = sqlite3_column_int64(q2.get(), 0);
      }
    }
    {
      Stmt q3(db_,
              "SELECT COALESCE(SUM(d.disk_size), 0) FROM DATA_TYPES d "
              "JOIN TVB_STUDIO_FILES f ON d.gid = f.gid WHERE f.fk_project = ?1;");
      if (q3) {
        sqlite3_bind_int64(q3.get(), 1, ps.project.id);
        if (sqlite3_step(q3.get()) == SQLITE_ROW) ps.disk_bytes = sqlite3_column_int64(q3.get(), 0);
      }
    }
  }
  return out;
}

std::optional<ProjectRecord> ProjectDao::get_project(int64_t project_id) {
  std::lock_guard<std::mutex> lock(db_mutex_);
  if (!db_) return std::nullopt;
  Stmt st(db_, "SELECT id, name, description, gid, last_updated FROM PROJECTS WHERE id=?1;");
  if (!st) return std::nullopt;
  sqlite3_bind_int64(st.get(), 1, project_id);
  if (sqlite3_step(st.get()) == SQLITE_ROW) {
    ProjectRecord pr;
    pr.id = sqlite3_column_int64(st.get(), 0);
    pr.name = col_text(st.get(), 1);
    pr.description = col_text(st.get(), 2);
    pr.gid = col_text(st.get(), 3);
    pr.last_updated = col_text(st.get(), 4);
    return pr;
  }
  return std::nullopt;
}

bool ProjectDao::delete_project(int64_t project_id, std::string* err) {
  std::string pname;
  {
    std::lock_guard<std::mutex> lock(db_mutex_);
    if (!db_) {
      if (err) *err = "Database not open.";
      return false;
    }
    ScopedTxn txn(db_);
    if (!txn.begin(err)) return false;

    {
      Stmt qp(db_, "SELECT name FROM PROJECTS WHERE id=?1;");
      if (!qp) {
        if (err) *err = sqlite3_errmsg(db_);
        return false;
      }
      sqlite3_bind_int64(qp.get(), 1, project_id);
      if (sqlite3_step(qp.get()) != SQLITE_ROW) {
        if (err) *err = "Project not found.";
        return false;
      }
      pname = col_text(qp.get(), 0);
    }

    auto run_del = [&](const char* sql) -> bool {
      Stmt st(db_, sql);
      if (!st) {
        if (err) *err = sqlite3_errmsg(db_);
        return false;
      }
      sqlite3_bind_int64(st.get(), 1, project_id);
      if (sqlite3_step(st.get()) != SQLITE_DONE) {
        if (err) *err = sqlite3_errmsg(db_);
        return false;
      }
      return true;
    };

    if (!run_del("DELETE FROM LINKS WHERE fk_to_project=?1 OR fk_from_datatype IN "
                 "(SELECT d.id FROM DATA_TYPES d JOIN TVB_STUDIO_FILES f ON d.gid=f.gid WHERE f.fk_project=?1);") ||
        !run_del("DELETE FROM TVB_STUDIO_FILES WHERE fk_project=?1;") ||
        !run_del("DELETE FROM TVB_STUDIO_PROVENANCE WHERE fk_project=?1;") ||
        !run_del("DELETE FROM DATA_TYPES WHERE fk_from_operation IN (SELECT id FROM OPERATIONS WHERE fk_from_project=?1);") ||
        !run_del("DELETE FROM OPERATIONS WHERE fk_from_project=?1;") ||
        !run_del("DELETE FROM sessions WHERE project_id=?1;") ||
        !run_del("DELETE FROM PROJECTS WHERE id=?1;")) {
      return false;
    }

    if (!txn.commit(err)) return false;
  }
  std::error_code ec;
  fs::remove_all(project_folder(pname), ec);
  return true;
}

int64_t ProjectDao::register_operation(int64_t project_id,
                                       const std::string& algorithm_name,
                                       const std::string& status,
                                       const std::vector<std::string>& /*input_gids*/,
                                       const std::string& params_json) {
  std::lock_guard<std::mutex> lock(db_mutex_);
  if (!db_) return 0;
  const std::string op_gid = Uuid::generate().str();
  const std::string now = now_tvb_datetime();
  Stmt st(db_,
          "INSERT INTO OPERATIONS (gid, fk_from_project, fk_launched_by, fk_launched_in, "
          "status, additional_info, start_date, completion_date, parameters, visible) "
          "VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 1);");
  if (!st) return 0;
  bind_text(st.get(), 1, op_gid);
  sqlite3_bind_int64(st.get(), 2, project_id);
  sqlite3_bind_int64(st.get(), 3, default_user_id_);
  sqlite3_bind_int64(st.get(), 4, default_algo_id_);
  bind_text(st.get(), 5, status);
  bind_text(st.get(), 6, algorithm_name);
  bind_text(st.get(), 7, now);
  bind_text(st.get(), 8, now);
  bind_text(st.get(), 9, params_json);
  if (sqlite3_step(st.get()) != SQLITE_DONE) return 0;
  return sqlite3_last_insert_rowid(db_);
}

std::string ProjectDao::make_datatype_h5_path(int64_t project_id, int64_t op_id,
                                              const HasTraits& dt) {
  auto pr = get_project(project_id);
  const std::string pname = pr ? pr->name : "Default_Project";
  const fs::path op_dir = fs::path(project_folder(pname)) / std::to_string(std::max<int64_t>(1, op_id));
  std::error_code ec;
  fs::create_directories(op_dir, ec);
  const std::string short_hex = dt.gid.to_hex32().substr(0, 12);
  return (op_dir / (dt.type_name() + "_" + short_hex + ".h5")).string();
}

bool ProjectDao::insert_datatype_common_locked(int64_t project_id, const HasTraits& dt,
                                               const std::string& h5_path,
                                               const std::string& shape_summary,
                                               int64_t op_id,
                                               const std::vector<std::string>& inputs,
                                               int64_t* out_dt_id,
                                               std::string* err) {
  if (!db_) {
    if (err) *err = "Database not open.";
    return false;
  }
  const int64_t disk_bytes = static_cast<int64_t>(safe_file_size(h5_path));
  const std::string gid_str = dt.gid.str();
  const std::string fixed_attrs = json({{"title", dt.title}}).dump();

  Stmt st(db_,
          "INSERT INTO DATA_TYPES "
          "(gid, type, module, subject, state, visible, invalid, is_nan, create_date, "
          "user_tag_1, user_tag_2, user_tag_3, user_tag_4, user_tag_5, "
          "fk_from_operation, disk_size, fixed_generic_attributes) "
          "VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17) "
          "ON CONFLICT(gid) DO UPDATE SET "
          "type=excluded.type, module=excluded.module, subject=excluded.subject, state=excluded.state, "
          "visible=excluded.visible, invalid=excluded.invalid, is_nan=excluded.is_nan, "
          "create_date=excluded.create_date, user_tag_1=excluded.user_tag_1, user_tag_2=excluded.user_tag_2, "
          "user_tag_3=excluded.user_tag_3, user_tag_4=excluded.user_tag_4, user_tag_5=excluded.user_tag_5, "
          "fk_from_operation=excluded.fk_from_operation, disk_size=excluded.disk_size, "
          "fixed_generic_attributes=excluded.fixed_generic_attributes;");
  if (!st) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  bind_text(st.get(), 1, gid_str);
  bind_text(st.get(), 2, dt.db_index_class());
  bind_text(st.get(), 3, dt.h5_written_by());
  bind_text(st.get(), 4, dt.subject);
  bind_text(st.get(), 5, dt.state);
  sqlite3_bind_int(st.get(), 6, dt.visible ? 1 : 0);
  sqlite3_bind_int(st.get(), 7, dt.invalid ? 1 : 0);
  sqlite3_bind_int(st.get(), 8, dt.is_nan ? 1 : 0);
  bind_text(st.get(), 9, dt.create_date);
  for (int i = 0; i < 5; ++i) {
    bind_text(st.get(), 10 + i, dt.user_tags[static_cast<size_t>(i)]);
  }
  sqlite3_bind_int64(st.get(), 15, op_id);
  sqlite3_bind_int64(st.get(), 16, disk_bytes);
  bind_text(st.get(), 17, fixed_attrs);
  if (sqlite3_step(st.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }

  int64_t dt_id = 0;
  {
    Stmt qid(db_, "SELECT id FROM DATA_TYPES WHERE gid=?1;");
    if (!qid) {
      if (err) *err = sqlite3_errmsg(db_);
      return false;
    }
    bind_text(qid.get(), 1, gid_str);
    if (sqlite3_step(qid.get()) != SQLITE_ROW) {
      if (err) *err = "Failed to fetch inserted DATA_TYPES id.";
      return false;
    }
    dt_id = sqlite3_column_int64(qid.get(), 0);
  }
  if (out_dt_id) *out_dt_id = dt_id;

  Stmt sf(db_,
          "INSERT INTO TVB_STUDIO_FILES (gid, fk_project, h5_path, title, shape_summary) "
          "VALUES (?1, ?2, ?3, ?4, ?5) "
          "ON CONFLICT(gid) DO UPDATE SET "
          "fk_project=excluded.fk_project, h5_path=excluded.h5_path, "
          "title=excluded.title, shape_summary=excluded.shape_summary;");
  if (!sf) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  bind_text(sf.get(), 1, gid_str);
  sqlite3_bind_int64(sf.get(), 2, project_id);
  bind_text(sf.get(), 3, h5_path);
  bind_text(sf.get(), 4, dt.title.empty() ? dt.type_name() : dt.title);
  bind_text(sf.get(), 5, shape_summary);
  if (sqlite3_step(sf.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }

  if (!inputs.empty()) {
    std::string op_name = dt.type_name();
    Stmt qop(db_, "SELECT additional_info FROM OPERATIONS WHERE id=?1;");
    if (qop) {
      sqlite3_bind_int64(qop.get(), 1, op_id);
      if (sqlite3_step(qop.get()) == SQLITE_ROW) {
        std::string s = col_text(qop.get(), 0);
        if (!s.empty()) op_name = s;
      }
    }
    for (const auto& ig : inputs) {
      if (ig.empty()) continue;
      Stmt sp(db_,
              "INSERT INTO TVB_STUDIO_PROVENANCE (fk_project, op_id, op_name, input_gid, output_gid, role) "
              "VALUES (?1, ?2, ?3, ?4, ?5, 'derived');");
      if (!sp) {
        if (err) *err = sqlite3_errmsg(db_);
        return false;
      }
      sqlite3_bind_int64(sp.get(), 1, project_id);
      sqlite3_bind_int64(sp.get(), 2, op_id);
      bind_text(sp.get(), 3, op_name);
      bind_text(sp.get(), 4, ig);
      bind_text(sp.get(), 5, gid_str);
      if (sqlite3_step(sp.get()) != SQLITE_DONE) {
        if (err) *err = sqlite3_errmsg(db_);
        return false;
      }
    }
  }
  return true;
}

bool ProjectDao::insert_datatype_common(int64_t project_id, const HasTraits& dt,
                                        const std::string& h5_path,
                                        const std::string& shape_summary,
                                        int64_t op_id,
                                        const std::vector<std::string>& inputs,
                                        int64_t* out_dt_id,
                                        std::string* err) {
  std::lock_guard<std::mutex> lock(db_mutex_);
  ScopedTxn txn(db_);
  if (!txn.begin(err)) return false;
  if (!insert_datatype_common_locked(project_id, dt, h5_path, shape_summary, op_id, inputs, out_dt_id, err)) {
    return false;
  }
  return txn.commit(err);
}

bool ProjectDao::store_connectivity(int64_t project_id, const ConnectivityData& dt,
                                    int64_t op_id, const std::vector<std::string>& inputs,
                                    std::string* err) {
  if (op_id <= 0) op_id = register_operation(project_id, "StoreConnectivity", "4-FINISHED", inputs);
  const std::string h5 = make_datatype_h5_path(project_id, op_id, dt);
  if (!write_connectivity_h5(h5, dt, err)) return false;
  const std::string shape = "[" + std::to_string(dt.number_of_regions) + "x" +
                            std::to_string(dt.number_of_regions) + "]";

  std::lock_guard<std::mutex> lock(db_mutex_);
  ScopedTxn txn(db_);
  if (!txn.begin(err)) return false;
  int64_t id = 0;
  if (!insert_datatype_common_locked(project_id, dt, h5, shape, op_id, inputs, &id, err)) return false;

  Stmt st(db_, "INSERT OR REPLACE INTO ConnectivityIndex (id, number_of_regions, number_of_connections, undirected, speed) VALUES (?1, ?2, ?3, ?4, ?5);");
  if (!st) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  sqlite3_bind_int64(st.get(), 1, id);
  sqlite3_bind_int64(st.get(), 2, dt.number_of_regions);
  sqlite3_bind_int64(st.get(), 3, dt.number_of_connections);
  sqlite3_bind_int(st.get(), 4, dt.undirected ? 1 : 0);
  sqlite3_bind_double(st.get(), 5, dt.speed);
  if (sqlite3_step(st.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  return txn.commit(err);
}

bool ProjectDao::store_surface(int64_t project_id, const SurfaceData& dt,
                               int64_t op_id, const std::vector<std::string>& inputs,
                               std::string* err) {
  if (op_id <= 0) op_id = register_operation(project_id, "StoreSurface", "4-FINISHED", inputs);
  const std::string h5 = make_datatype_h5_path(project_id, op_id, dt);
  if (!write_surface_h5(h5, dt, err)) return false;
  const std::string shape = "[" + std::to_string(dt.number_of_vertices) + "V, " +
                            std::to_string(dt.number_of_triangles) + "T]";

  std::lock_guard<std::mutex> lock(db_mutex_);
  ScopedTxn txn(db_);
  if (!txn.begin(err)) return false;
  int64_t id = 0;
  if (!insert_datatype_common_locked(project_id, dt, h5, shape, op_id, inputs, &id, err)) return false;

  Stmt st(db_, "INSERT OR REPLACE INTO SurfaceIndex (id, surface_type, number_of_vertices, number_of_triangles, bi_hemispheric) VALUES (?1, ?2, ?3, ?4, ?5);");
  if (!st) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  sqlite3_bind_int64(st.get(), 1, id);
  bind_text(st.get(), 2, dt.surface_type);
  sqlite3_bind_int64(st.get(), 3, dt.number_of_vertices);
  sqlite3_bind_int64(st.get(), 4, dt.number_of_triangles);
  sqlite3_bind_int(st.get(), 5, dt.bi_hemispheric ? 1 : 0);
  if (sqlite3_step(st.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  return txn.commit(err);
}

bool ProjectDao::store_region_mapping(int64_t project_id, const RegionMappingData& dt,
                                      int64_t op_id, const std::vector<std::string>& inputs,
                                      std::string* err) {
  if (op_id <= 0) op_id = register_operation(project_id, "StoreRegionMapping", "4-FINISHED", inputs);
  const std::string h5 = make_datatype_h5_path(project_id, op_id, dt);
  if (!write_region_mapping_h5(h5, dt, err)) return false;
  const std::string shape = "[" + std::to_string(dt.array_data.size()) + "]";

  std::lock_guard<std::mutex> lock(db_mutex_);
  ScopedTxn txn(db_);
  if (!txn.begin(err)) return false;
  int64_t id = 0;
  if (!insert_datatype_common_locked(project_id, dt, h5, shape, op_id, inputs, &id, err)) return false;

  Stmt st(db_, "INSERT OR REPLACE INTO RegionMappingIndex (id, fk_connectivity_gid, fk_surface_gid, length) VALUES (?1, ?2, ?3, ?4);");
  if (!st) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  sqlite3_bind_int64(st.get(), 1, id);
  bind_text(st.get(), 2, dt.connectivity_gid.str());
  bind_text(st.get(), 3, dt.surface_gid.str());
  sqlite3_bind_int64(st.get(), 4, static_cast<int64_t>(dt.array_data.size()));
  if (sqlite3_step(st.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  return txn.commit(err);
}

bool ProjectDao::store_sensors(int64_t project_id, const SensorsData& dt,
                               int64_t op_id, const std::vector<std::string>& inputs,
                               std::string* err) {
  if (op_id <= 0) op_id = register_operation(project_id, "StoreSensors", "4-FINISHED", inputs);
  const std::string h5 = make_datatype_h5_path(project_id, op_id, dt);
  if (!write_sensors_h5(h5, dt, err)) return false;
  const std::string shape = "[" + std::to_string(dt.number_of_sensors) + "]";

  std::lock_guard<std::mutex> lock(db_mutex_);
  ScopedTxn txn(db_);
  if (!txn.begin(err)) return false;
  int64_t id = 0;
  if (!insert_datatype_common_locked(project_id, dt, h5, shape, op_id, inputs, &id, err)) return false;

  Stmt st(db_, "INSERT OR REPLACE INTO SensorsIndex (id, sensors_type, number_of_sensors) VALUES (?1, ?2, ?3);");
  if (!st) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  sqlite3_bind_int64(st.get(), 1, id);
  bind_text(st.get(), 2, dt.sensors_type);
  sqlite3_bind_int64(st.get(), 3, dt.number_of_sensors);
  if (sqlite3_step(st.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  return txn.commit(err);
}

bool ProjectDao::store_projection(int64_t project_id, const ProjectionMatrixData& dt,
                                  int64_t op_id, const std::vector<std::string>& inputs,
                                  std::string* err) {
  if (op_id <= 0) op_id = register_operation(project_id, "StoreProjection", "4-FINISHED", inputs);
  const std::string h5 = make_datatype_h5_path(project_id, op_id, dt);
  if (!write_projection_matrix_h5(h5, dt, err)) return false;
  const std::string shape = "[" + std::to_string(dt.n_sensors) + "x" +
                            std::to_string(dt.n_sources) + "]";

  std::lock_guard<std::mutex> lock(db_mutex_);
  ScopedTxn txn(db_);
  if (!txn.begin(err)) return false;
  int64_t id = 0;
  if (!insert_datatype_common_locked(project_id, dt, h5, shape, op_id, inputs, &id, err)) return false;

  Stmt st(db_, "INSERT OR REPLACE INTO ProjectionMatrixIndex (id, projection_type, n_sensors, n_sources) VALUES (?1, ?2, ?3, ?4);");
  if (!st) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  sqlite3_bind_int64(st.get(), 1, id);
  bind_text(st.get(), 2, dt.projection_type);
  sqlite3_bind_int64(st.get(), 3, dt.n_sensors);
  sqlite3_bind_int64(st.get(), 4, dt.n_sources);
  if (sqlite3_step(st.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  return txn.commit(err);
}

bool ProjectDao::store_volume(int64_t project_id, const VolumeMriData& dt,
                              int64_t op_id, const std::vector<std::string>& inputs,
                              std::string* err) {
  if (op_id <= 0) op_id = register_operation(project_id, "StoreVolume", "4-FINISHED", inputs);
  const std::string h5 = make_datatype_h5_path(project_id, op_id, dt);
  if (!write_volume_mri_h5(h5, dt, err)) return false;
  const std::string shape = "[" + std::to_string(dt.dim_x) + "x" +
                            std::to_string(dt.dim_y) + "x" + std::to_string(dt.dim_z) + "]";
  return insert_datatype_common(project_id, dt, h5, shape, op_id, inputs, nullptr, err);
}

bool ProjectDao::store_tracts(int64_t project_id, const TractsData& dt,
                              int64_t op_id, const std::vector<std::string>& inputs,
                              std::string* err) {
  if (op_id <= 0) op_id = register_operation(project_id, "StoreTracts", "4-FINISHED", inputs);
  const std::string h5 = make_datatype_h5_path(project_id, op_id, dt);
  if (!write_tracts_h5(h5, dt, err)) return false;
  const std::string shape = "[" + std::to_string(dt.tract_start_idx.size()) + " tracts]";
  return insert_datatype_common(project_id, dt, h5, shape, op_id, inputs, nullptr, err);
}

bool ProjectDao::store_timeseries(int64_t project_id, const TimeSeriesData& dt,
                                  int64_t op_id, const std::vector<std::string>& inputs,
                                  std::string* err) {
  if (op_id <= 0) op_id = register_operation(project_id, "Simulation", "4-FINISHED", inputs);
  const std::string h5 = make_datatype_h5_path(project_id, op_id, dt);
  if (!write_time_series_h5(h5, dt, err)) return false;
  const std::string shape = "[" + std::to_string(dt.shape[0]) + "x" +
                            std::to_string(dt.shape[1]) + "x" +
                            std::to_string(dt.shape[2]) + "]";

  std::lock_guard<std::mutex> lock(db_mutex_);
  ScopedTxn txn(db_);
  if (!txn.begin(err)) return false;
  int64_t id = 0;
  if (!insert_datatype_common_locked(project_id, dt, h5, shape, op_id, inputs, &id, err)) return false;

  Stmt st(db_, "INSERT OR REPLACE INTO TimeSeriesIndex (id, time_series_type, sample_period, data_length_1d, data_length_2d, data_length_3d, data_length_4d) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7);");
  if (!st) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  sqlite3_bind_int64(st.get(), 1, id);
  bind_text(st.get(), 2, dt.time_series_type);
  sqlite3_bind_double(st.get(), 3, dt.sample_period);
  sqlite3_bind_int64(st.get(), 4, dt.shape[0]);
  sqlite3_bind_int64(st.get(), 5, dt.shape[1]);
  sqlite3_bind_int64(st.get(), 6, dt.shape[2]);
  sqlite3_bind_int64(st.get(), 7, dt.shape[3]);
  if (sqlite3_step(st.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  return txn.commit(err);
}

bool ProjectDao::store_mosaic(int64_t project_id, const MosaicConfigData& dt,
                              const ConnectivityData* conn,
                              int64_t op_id, const std::vector<std::string>& inputs,
                              std::string* err) {
  if (op_id <= 0) op_id = register_operation(project_id, "SaveMosaicNetwork", "4-FINISHED", inputs);
  const std::string h5 = make_datatype_h5_path(project_id, op_id, dt);
  if (!write_mosaic_network_h5(h5, dt, conn, err)) return false;
  int64_t total_nodes = 0;
  bool stoch = false;
  for (const auto& sn : dt.subnets) {
    total_nodes += static_cast<int64_t>(sn.node_indices.size());
    if (sn.noise_nsig > 0.0) stoch = true;
  }
  const std::string shape = "[" + std::to_string(dt.subnets.size()) + " subnets, " +
                            std::to_string(total_nodes) + " nodes]";

  std::lock_guard<std::mutex> lock(db_mutex_);
  ScopedTxn txn(db_);
  if (!txn.begin(err)) return false;
  int64_t id = 0;
  if (!insert_datatype_common_locked(project_id, dt, h5, shape, op_id, inputs, &id, err)) return false;

  Stmt st(db_, "INSERT OR REPLACE INTO MosaicNetworkIndex (id, number_of_subnets, number_of_nodes, number_of_inter_projections, has_stochastic, fk_connectivity_gid) VALUES (?1, ?2, ?3, ?4, ?5, ?6);");
  if (!st) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  sqlite3_bind_int64(st.get(), 1, id);
  sqlite3_bind_int64(st.get(), 2, static_cast<int64_t>(dt.subnets.size()));
  sqlite3_bind_int64(st.get(), 3, total_nodes);
  sqlite3_bind_int64(st.get(), 4, static_cast<int64_t>(dt.inter_projections.size()));
  sqlite3_bind_int(st.get(), 5, stoch ? 1 : 0);
  bind_text(st.get(), 6, dt.connectivity_gid.str());
  if (sqlite3_step(st.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  return txn.commit(err);
}

bool ProjectDao::store_simulation_bank(int64_t project_id, const SimulationBankData& dt,
                                       int64_t op_id, const std::vector<std::string>& inputs,
                                       std::string* err) {
  if (op_id <= 0) op_id = register_operation(project_id, "MonteCarloSampler", "4-FINISHED", inputs);
  const std::string h5 = make_datatype_h5_path(project_id, op_id, dt);
  if (!write_simulation_bank_h5(h5, dt, err)) return false;
  const std::string shape = "[" + std::to_string(dt.n_valid) + " sims, D=" +
                            std::to_string(dt.param_dim) + ", F=" + std::to_string(dt.feature_dim) + "]";

  std::lock_guard<std::mutex> lock(db_mutex_);
  ScopedTxn txn(db_);
  if (!txn.begin(err)) return false;
  int64_t id = 0;
  if (!insert_datatype_common_locked(project_id, dt, h5, shape, op_id, inputs, &id, err)) return false;

  Stmt st(db_, "INSERT OR REPLACE INTO SimulationBankIndex (id, n_sims, n_valid, param_dim, feature_dim) VALUES (?1, ?2, ?3, ?4, ?5);");
  if (!st) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  sqlite3_bind_int64(st.get(), 1, id);
  sqlite3_bind_int64(st.get(), 2, dt.n_sims);
  sqlite3_bind_int64(st.get(), 3, dt.n_valid);
  sqlite3_bind_int64(st.get(), 4, dt.param_dim);
  sqlite3_bind_int64(st.get(), 5, dt.feature_dim);
  if (sqlite3_step(st.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  return txn.commit(err);
}

bool ProjectDao::store_posterior(int64_t project_id, const AmortizedPosteriorData& dt,
                                 int64_t op_id, const std::vector<std::string>& inputs,
                                 std::string* err) {
  if (op_id <= 0) op_id = register_operation(project_id, "TrainAmortizedPosterior", "4-FINISHED", inputs);
  const std::string h5 = make_datatype_h5_path(project_id, op_id, dt);
  if (!write_amortized_posterior_h5(h5, dt, err)) return false;
  const std::string shape = "[" + dt.estimator_kind + " x" + std::to_string(dt.ensemble_size) + "]";

  std::lock_guard<std::mutex> lock(db_mutex_);
  ScopedTxn txn(db_);
  if (!txn.begin(err)) return false;
  int64_t id = 0;
  if (!insert_datatype_common_locked(project_id, dt, h5, shape, op_id, inputs, &id, err)) return false;

  Stmt st(db_, "INSERT OR REPLACE INTO AmortizedPosteriorIndex (id, estimator_kind, ensemble_size, param_dim, feature_dim) VALUES (?1, ?2, ?3, ?4, ?5);");
  if (!st) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  sqlite3_bind_int64(st.get(), 1, id);
  bind_text(st.get(), 2, dt.estimator_kind);
  sqlite3_bind_int64(st.get(), 3, dt.ensemble_size);
  sqlite3_bind_int64(st.get(), 4, dt.param_dim);
  sqlite3_bind_int64(st.get(), 5, dt.feature_dim);
  if (sqlite3_step(st.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  return txn.commit(err);
}

bool ProjectDao::store_calibration(int64_t project_id, const PosteriorCalibrationData& dt,
                                   int64_t op_id, const std::vector<std::string>& inputs,
                                   std::string* err) {
  if (op_id <= 0) op_id = register_operation(project_id, "CalibratePosterior", "4-FINISHED", inputs);
  const std::string h5 = make_datatype_h5_path(project_id, op_id, dt);
  if (!write_posterior_calibration_h5(h5, dt, err)) return false;
  const std::string shape = "[n_cal=" + std::to_string(dt.n_calibration) + "]";

  std::lock_guard<std::mutex> lock(db_mutex_);
  ScopedTxn txn(db_);
  if (!txn.begin(err)) return false;
  int64_t id = 0;
  if (!insert_datatype_common_locked(project_id, dt, h5, shape, op_id, inputs, &id, err)) return false;

  Stmt st(db_, "INSERT OR REPLACE INTO PosteriorCalibrationReportIndex (id, n_calibration, param_dim, min_ks_pvalue) VALUES (?1, ?2, ?3, ?4);");
  if (!st) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  sqlite3_bind_int64(st.get(), 1, id);
  sqlite3_bind_int64(st.get(), 2, dt.n_calibration);
  sqlite3_bind_int64(st.get(), 3, dt.param_dim);
  sqlite3_bind_double(st.get(), 4, dt.min_ks_pvalue);
  if (sqlite3_step(st.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  return txn.commit(err);
}

bool ProjectDao::store_posterior_result(int64_t project_id, const PosteriorResultData& dt,
                                        int64_t op_id, const std::vector<std::string>& inputs,
                                        std::string* err) {
  if (op_id <= 0) op_id = register_operation(project_id, "AmortizedInfer", "4-FINISHED", inputs);
  const std::string h5 = make_datatype_h5_path(project_id, op_id, dt);
  if (!write_posterior_result_h5(h5, dt, err)) return false;
  const std::string shape = "[" + std::to_string(dt.n_samples) + " samples, D=" +
                            std::to_string(dt.param_dim) + "]";

  std::lock_guard<std::mutex> lock(db_mutex_);
  ScopedTxn txn(db_);
  if (!txn.begin(err)) return false;
  int64_t id = 0;
  if (!insert_datatype_common_locked(project_id, dt, h5, shape, op_id, inputs, &id, err)) return false;

  Stmt st(db_, "INSERT OR REPLACE INTO PosteriorResultIndex (id, n_samples, param_dim) VALUES (?1, ?2, ?3);");
  if (!st) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  sqlite3_bind_int64(st.get(), 1, id);
  sqlite3_bind_int64(st.get(), 2, dt.n_samples);
  sqlite3_bind_int64(st.get(), 3, dt.param_dim);
  if (sqlite3_step(st.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  return txn.commit(err);
}

bool ProjectDao::store_matrix_analysis(int64_t project_id, const MatrixAnalysisData& dt,
                                       int64_t op_id, const std::vector<std::string>& inputs,
                                       std::string* err) {
  if (op_id <= 0) op_id = register_operation(project_id, dt.analysis_kind, "4-FINISHED", inputs);
  const std::string h5 = make_datatype_h5_path(project_id, op_id, dt);
  if (!write_matrix_analysis_h5(h5, dt, err)) return false;
  std::ostringstream ss;
  ss << "[";
  for (size_t i = 0; i < dt.shape.size(); ++i) {
    if (i > 0) ss << "x";
    ss << dt.shape[i];
  }
  ss << "]";
  return insert_datatype_common(project_id, dt, h5, ss.str(), op_id, inputs, nullptr, err);
}

bool ProjectDao::store_pse_group(int64_t project_id, const PseSweepGroupData& dt,
                                 int64_t op_id, const std::vector<std::string>& inputs,
                                 std::string* err) {
  if (op_id <= 0) op_id = register_operation(project_id, "ParameterSweep", "4-FINISHED", inputs);
  const std::string h5 = make_datatype_h5_path(project_id, op_id, dt);
  if (!write_pse_group_h5(h5, dt, err)) return false;
  const std::string shape = "[" + std::to_string(dt.n_points) + " pts]";

  std::lock_guard<std::mutex> lock(db_mutex_);
  ScopedTxn txn(db_);
  if (!txn.begin(err)) return false;
  int64_t id = 0;
  if (!insert_datatype_common_locked(project_id, dt, h5, shape, op_id, inputs, &id, err)) return false;

  Stmt st(db_, "INSERT OR REPLACE INTO DataTypeGroup (id, n_points) VALUES (?1, ?2);");
  if (!st) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  sqlite3_bind_int64(st.get(), 1, id);
  sqlite3_bind_int64(st.get(), 2, dt.n_points);
  if (sqlite3_step(st.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  return txn.commit(err);
}

namespace {
struct JsonArtifactTraits : public HasTraits {
  std::string type_name_str = "DynamicalRegime";
  std::string type_name() const override { return type_name_str; }
  std::string db_index_class() const override { return type_name_str; }
  std::string h5_written_by() const override { return "tvb_gui.workbench"; }
  std::vector<TraitAttr> traits_schema() override { return {}; }
  bool validate(std::string* /*err*/ = nullptr) const override { return true; }
};
}  // namespace

bool ProjectDao::store_json_artifact(int64_t project_id,
                                     const std::string& type_name,
                                     const std::string& title,
                                     const std::string& shape_summary,
                                     const std::string& json_text,
                                     std::string* out_gid,
                                     bool upsert_by_title,
                                     int64_t op_id,
                                     const std::vector<std::string>& inputs,
                                     std::string* err) {
  const std::string clean_type = type_name.empty() ? "DynamicalRegime" : type_name;
  if (!is_valid_artifact_type_name(clean_type)) {
    if (err) *err = "Invalid JSON artifact type_name: " + type_name;
    return false;
  }
  if (json_text.size() > kMaxJsonArtifactBytes) {
    if (err) *err = "JSON artifact exceeds maximum allowed size (16 MiB).";
    return false;
  }

  if (op_id <= 0) op_id = register_operation(project_id, "Save" + clean_type, "4-FINISHED", inputs);

  std::lock_guard<std::mutex> lock(db_mutex_);
  if (!db_) {
    if (err) *err = "Database not open.";
    return false;
  }
  ScopedTxn txn(db_);
  if (!txn.begin(err)) return false;

  std::string pname = "Default_Project";
  {
    Stmt qp(db_, "SELECT name FROM PROJECTS WHERE id=?1;");
    if (qp) {
      sqlite3_bind_int64(qp.get(), 1, project_id);
      if (sqlite3_step(qp.get()) == SQLITE_ROW) {
        std::string n = col_text(qp.get(), 0);
        if (!n.empty()) pname = std::move(n);
      }
    }
  }

  JsonArtifactTraits dt;
  dt.type_name_str = clean_type;
  dt.title = title.empty() ? clean_type : title;

  Uuid gid = Uuid::generate();
  std::string existing_path;
  bool found_existing = false;
  if (upsert_by_title && !title.empty()) {
    Stmt qex(db_,
             "SELECT d.gid, COALESCE(f.h5_path, ''), COALESCE(d.subject, ''), COALESCE(d.state, ''), "
             "COALESCE(d.user_tag_1, ''), COALESCE(d.user_tag_2, ''), COALESCE(d.user_tag_3, ''), "
             "COALESCE(d.user_tag_4, ''), COALESCE(d.user_tag_5, '') "
             "FROM DATA_TYPES d JOIN TVB_STUDIO_FILES f ON d.gid = f.gid "
             "WHERE f.fk_project = ?1 AND d.type = ?2 AND f.title = ?3 LIMIT 1;");
    if (!qex) {
      if (err) *err = sqlite3_errmsg(db_);
      return false;
    }
    sqlite3_bind_int64(qex.get(), 1, project_id);
    bind_text(qex.get(), 2, clean_type);
    bind_text(qex.get(), 3, title);
    if (sqlite3_step(qex.get()) == SQLITE_ROW) {
      const std::string gstr = col_text(qex.get(), 0);
      if (auto parsed = Uuid::parse(gstr)) {
        gid = *parsed;
        existing_path = resolve_stored_h5_path(storage_root_, col_text(qex.get(), 1));
        dt.subject = col_text(qex.get(), 2);
        const std::string st = col_text(qex.get(), 3);
        if (!st.empty()) dt.state = st;
        for (int i = 0; i < 5; ++i) {
          dt.user_tags[static_cast<size_t>(i)] = col_text(qex.get(), 4 + i);
        }
        found_existing = true;
      }
    }
  }
  if (gid.is_null()) gid = Uuid::generate();
  dt.gid = gid;

  std::string json_path = existing_path;
  bool created_new_file = false;
  if (json_path.empty()) {
    const fs::path op_dir =
        fs::path(project_folder(pname)) / std::to_string(std::max<int64_t>(1, op_id));
    const std::string short_hex = dt.gid.to_hex32().substr(0, 12);
    json_path = (op_dir / (dt.type_name() + "_" + short_hex + ".json")).string();
    created_new_file = true;
  } else {
    std::error_code ec;
    created_new_file = !found_existing && !fs::exists(json_path, ec);
  }

  if (!write_file_atomic(fs::path(json_path), json_text, err)) {
    return false;
  }

  if (!insert_datatype_common_locked(project_id, dt, json_path, shape_summary, op_id, inputs, nullptr, err) ||
      !txn.commit(err)) {
    if (created_new_file) {
      std::error_code ec;
      fs::remove(json_path, ec);
    }
    return false;
  }
  if (out_gid) *out_gid = gid.str();
  return true;
}

std::optional<std::string> ProjectDao::load_json_artifact(const std::string& gid, std::string* err) {
  auto rec = find_record(gid);
  if (!rec || rec->h5_path.empty()) {
    if (err) *err = "JSON artifact not found: " + gid;
    return std::nullopt;
  }
  const std::string& resolved = rec->h5_path;
  std::ifstream ifs(resolved, std::ios::binary | std::ios::ate);
  if (!ifs) {
    if (err) *err = "Failed opening JSON artifact file: " + resolved;
    return std::nullopt;
  }
  const std::streamoff sz = ifs.tellg();
  if (sz < 0) {
    if (err) *err = "Failed determining JSON artifact file size: " + resolved;
    return std::nullopt;
  }
  if (static_cast<uint64_t>(sz) > kMaxJsonArtifactBytes) {
    if (err) *err = "JSON artifact exceeds maximum allowed size (16 MiB): " + resolved;
    return std::nullopt;
  }
  std::string out(static_cast<size_t>(sz), '\0');
  ifs.seekg(0, std::ios::beg);
  if (sz > 0) {
    ifs.read(out.data(), sz);
  }
  if (ifs.bad() || (sz > 0 && !ifs)) {
    if (err) *err = "Failed reading JSON artifact file: " + resolved;
    return std::nullopt;
  }
  return out;
}

std::string ProjectDao::extract_origin_session_id(const DataTypeRecord& rec) {
  const std::string& tag = rec.user_tags[4];
  if (tag.rfind("sess:", 0) == 0 && tag.size() > 5u) {
    return tag.substr(5);
  }
  return {};
}

bool ProjectDao::tag_datatype_origin_session(const std::string& gid, const std::string& session_id) {
  if (gid.empty() || session_id.empty()) return false;
  std::lock_guard<std::mutex> lock(db_mutex_);
  if (!db_) return false;
  Stmt st(db_, "UPDATE DATA_TYPES SET user_tag_5 = ?1 WHERE gid = ?2 AND (user_tag_5 IS NULL OR user_tag_5 = '');");
  if (!st) return false;
  bind_text(st.get(), 1, "sess:" + session_id);
  bind_text(st.get(), 2, gid);
  return sqlite3_step(st.get()) == SQLITE_DONE;
}

std::string ProjectDao::origin_session_for_datatype(const std::string& gid) {
  if (auto rec = find_record(gid)) {
    return extract_origin_session_id(*rec);
  }
  return {};
}

std::optional<DataTypeRecord> ProjectDao::find_record(const std::string& gid) {
  std::lock_guard<std::mutex> lock(db_mutex_);
  if (!db_) return std::nullopt;
  Stmt st(db_,
          "SELECT d.id, d.gid, d.type, d.module, d.subject, d.state, d.create_date, "
          "COALESCE(f.title, d.type), COALESCE(f.h5_path, ''), COALESCE(f.shape_summary, ''), "
          "COALESCE(d.fk_from_operation, 0), COALESCE(d.disk_size, 0), d.visible, d.invalid, d.is_nan, "
          "COALESCE(d.user_tag_1, ''), COALESCE(d.user_tag_2, ''), COALESCE(d.user_tag_3, ''), "
          "COALESCE(d.user_tag_4, ''), COALESCE(d.user_tag_5, ''), COALESCE(f.fk_project, 0) "
          "FROM DATA_TYPES d LEFT JOIN TVB_STUDIO_FILES f ON d.gid = f.gid WHERE d.gid=?1;");
  if (!st) return std::nullopt;
  bind_text(st.get(), 1, gid);
  if (sqlite3_step(st.get()) == SQLITE_ROW) {
    DataTypeRecord r;
    r.id = sqlite3_column_int64(st.get(), 0);
    r.gid = col_text(st.get(), 1);
    r.type = col_text(st.get(), 2);
    r.module = col_text(st.get(), 3);
    r.subject = col_text(st.get(), 4);
    r.state = col_text(st.get(), 5);
    r.create_date = col_text(st.get(), 6);
    r.title = col_text(st.get(), 7);
    r.h5_path = resolve_stored_h5_path(storage_root_, col_text(st.get(), 8));
    r.shape_summary = col_text(st.get(), 9);
    r.fk_from_operation = sqlite3_column_int64(st.get(), 10);
    r.disk_size = sqlite3_column_int64(st.get(), 11);
    r.visible = sqlite3_column_int(st.get(), 12) != 0;
    r.invalid = sqlite3_column_int(st.get(), 13) != 0;
    r.is_nan = sqlite3_column_int(st.get(), 14) != 0;
    for (int i = 0; i < 5; ++i) r.user_tags[static_cast<size_t>(i)] = col_text(st.get(), 15 + i);
    r.owner_project_id = sqlite3_column_int64(st.get(), 20);
    return r;
  }
  return std::nullopt;
}

#define TVB_DAO_LOAD_IMPL(Name, RetType, Fn)                                      \
  std::optional<RetType> ProjectDao::Name(const std::string& gid, std::string* err) { \
    auto rec = find_record(gid);                                                  \
    if (!rec || rec->h5_path.empty()) {                                           \
      if (err) *err = "Datatype record not found for GID " + gid;                 \
      return std::nullopt;                                                        \
    }                                                                             \
    return Fn(rec->h5_path, err);                                                 \
  }

TVB_DAO_LOAD_IMPL(load_connectivity, ConnectivityData, read_connectivity_h5)
TVB_DAO_LOAD_IMPL(load_surface, SurfaceData, read_surface_h5)
TVB_DAO_LOAD_IMPL(load_region_mapping, RegionMappingData, read_region_mapping_h5)
TVB_DAO_LOAD_IMPL(load_sensors, SensorsData, read_sensors_h5)
TVB_DAO_LOAD_IMPL(load_projection, ProjectionMatrixData, read_projection_matrix_h5)
TVB_DAO_LOAD_IMPL(load_volume, VolumeMriData, read_volume_mri_h5)
TVB_DAO_LOAD_IMPL(load_tracts, TractsData, read_tracts_h5)
TVB_DAO_LOAD_IMPL(load_timeseries, TimeSeriesData, read_time_series_h5)
TVB_DAO_LOAD_IMPL(load_mosaic, MosaicConfigData, read_mosaic_network_h5)
TVB_DAO_LOAD_IMPL(load_simulation_bank, SimulationBankData, read_simulation_bank_h5)
TVB_DAO_LOAD_IMPL(load_posterior, AmortizedPosteriorData, read_amortized_posterior_h5)
TVB_DAO_LOAD_IMPL(load_calibration, PosteriorCalibrationData, read_posterior_calibration_h5)
TVB_DAO_LOAD_IMPL(load_posterior_result, PosteriorResultData, read_posterior_result_h5)
TVB_DAO_LOAD_IMPL(load_matrix_analysis, MatrixAnalysisData, read_matrix_analysis_h5)
TVB_DAO_LOAD_IMPL(load_pse_group, PseSweepGroupData, read_pse_group_h5)

std::vector<DataTypeRecord> ProjectDao::list_datatypes(int64_t project_id,
                                                       const std::string& type_filter) {
  std::lock_guard<std::mutex> lock(db_mutex_);
  std::vector<DataTypeRecord> out;
  if (!db_) return out;

  std::string sql =
      "SELECT d.id, d.gid, d.type, d.module, d.subject, d.state, d.create_date, "
      "COALESCE(f.title, d.type), COALESCE(f.h5_path, ''), COALESCE(f.shape_summary, ''), "
      "COALESCE(d.fk_from_operation, 0), COALESCE(d.disk_size, 0), d.visible, d.invalid, d.is_nan, "
      "COALESCE(d.user_tag_1, ''), COALESCE(d.user_tag_2, ''), COALESCE(d.user_tag_3, ''), "
      "COALESCE(d.user_tag_4, ''), COALESCE(d.user_tag_5, ''), COALESCE(f.fk_project, 0) "
      "FROM DATA_TYPES d JOIN TVB_STUDIO_FILES f ON d.gid = f.gid "
      "WHERE (f.fk_project = ?1 OR d.id IN (SELECT fk_from_datatype FROM LINKS WHERE fk_to_project = ?1))";
  if (!type_filter.empty()) sql += " AND d.type LIKE ?2 ESCAPE '\\'";
  sql += " ORDER BY d.id ASC;";

  Stmt st(db_, sql.c_str());
  if (!st) return out;
  sqlite3_bind_int64(st.get(), 1, project_id);
  if (!type_filter.empty()) {
    const std::string pat = escape_like_contains(type_filter);
    bind_text(st.get(), 2, pat);
  }
  while (sqlite3_step(st.get()) == SQLITE_ROW) {
    DataTypeRecord r;
    r.id = sqlite3_column_int64(st.get(), 0);
    r.gid = col_text(st.get(), 1);
    r.type = col_text(st.get(), 2);
    r.module = col_text(st.get(), 3);
    r.subject = col_text(st.get(), 4);
    r.state = col_text(st.get(), 5);
    r.create_date = col_text(st.get(), 6);
    r.title = col_text(st.get(), 7);
    r.h5_path = resolve_stored_h5_path(storage_root_, col_text(st.get(), 8));
    r.shape_summary = col_text(st.get(), 9);
    r.fk_from_operation = sqlite3_column_int64(st.get(), 10);
    r.disk_size = sqlite3_column_int64(st.get(), 11);
    r.visible = sqlite3_column_int(st.get(), 12) != 0;
    r.invalid = sqlite3_column_int(st.get(), 13) != 0;
    r.is_nan = sqlite3_column_int(st.get(), 14) != 0;
    for (int i = 0; i < 5; ++i) r.user_tags[static_cast<size_t>(i)] = col_text(st.get(), 15 + i);
    r.owner_project_id = sqlite3_column_int64(st.get(), 20);
    r.is_linked = (r.owner_project_id != 0 && r.owner_project_id != project_id);
    out.push_back(std::move(r));
  }
  return out;
}

std::vector<ProvenanceEdge> ProjectDao::get_provenance_edges(int64_t project_id) {
  std::lock_guard<std::mutex> lock(db_mutex_);
  std::vector<ProvenanceEdge> out;
  if (!db_) return out;
  Stmt st(db_,
          "SELECT op_id, op_name, input_gid, output_gid, role "
          "FROM TVB_STUDIO_PROVENANCE WHERE fk_project=?1 ORDER BY id ASC;");
  if (!st) return out;
  sqlite3_bind_int64(st.get(), 1, project_id);
  while (sqlite3_step(st.get()) == SQLITE_ROW) {
    ProvenanceEdge e;
    e.op_id = sqlite3_column_int64(st.get(), 0);
    e.op_name = col_text(st.get(), 1);
    e.input_gid = col_text(st.get(), 2);
    e.output_gid = col_text(st.get(), 3);
    e.role = col_text(st.get(), 4);
    out.push_back(std::move(e));
  }
  return out;
}

bool ProjectDao::update_datatype_metadata(const std::string& gid,
                                          const std::string& title,
                                          const std::string& subject,
                                          const std::string& state,
                                          const std::array<std::string, 5>& user_tags,
                                          std::string* err) {
  std::lock_guard<std::mutex> lock(db_mutex_);
  if (!db_) {
    if (err) *err = "Database not open.";
    return false;
  }
  ScopedTxn txn(db_);
  if (!txn.begin(err)) return false;

  Stmt st(db_,
          "UPDATE DATA_TYPES SET subject=?1, state=?2, "
          "user_tag_1=?3, user_tag_2=?4, user_tag_3=?5, user_tag_4=?6, user_tag_5=?7, "
          "fixed_generic_attributes=COALESCE(NULLIF(?8, ''), fixed_generic_attributes) "
          "WHERE gid=?9;");
  if (!st) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  bind_text(st.get(), 1, subject);
  bind_text(st.get(), 2, state);
  for (int i = 0; i < 5; ++i) bind_text(st.get(), 3 + i, user_tags[static_cast<size_t>(i)]);
  const std::string fixed_attrs = title.empty() ? std::string() : json({{"title", title}}).dump();
  bind_text(st.get(), 8, fixed_attrs);
  bind_text(st.get(), 9, gid);
  if (sqlite3_step(st.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  if (sqlite3_changes(db_) <= 0) {
    if (err) *err = "Datatype not found: " + gid;
    return false;
  }
  if (!title.empty()) {
    Stmt sf(db_, "UPDATE TVB_STUDIO_FILES SET title=?1 WHERE gid=?2;");
    if (!sf) {
      if (err) *err = sqlite3_errmsg(db_);
      return false;
    }
    bind_text(sf.get(), 1, title);
    bind_text(sf.get(), 2, gid);
    if (sqlite3_step(sf.get()) != SQLITE_DONE) {
      if (err) *err = sqlite3_errmsg(db_);
      return false;
    }

    // If renaming a DynamicalRegime JSON artifact, keep its internal "label" in sync
    std::string dtype, stored_path;
    {
      Stmt q(db_,
             "SELECT d.type, COALESCE(f.h5_path, '') FROM DATA_TYPES d "
             "LEFT JOIN TVB_STUDIO_FILES f ON d.gid = f.gid WHERE d.gid=?1;");
      if (q) {
        bind_text(q.get(), 1, gid);
        if (sqlite3_step(q.get()) == SQLITE_ROW) {
          dtype = col_text(q.get(), 0);
          stored_path = col_text(q.get(), 1);
        }
      }
    }
    if (dtype == "DynamicalRegime" && !stored_path.empty()) {
      const std::string resolved = resolve_stored_h5_path(storage_root_, stored_path);
      std::ifstream ifs(resolved, std::ios::binary | std::ios::ate);
      if (ifs) {
        const std::streamoff sz = ifs.tellg();
        if (sz > 0 && static_cast<uint64_t>(sz) <= kMaxJsonArtifactBytes) {
          std::string raw(static_cast<size_t>(sz), '\0');
          ifs.seekg(0, std::ios::beg);
          ifs.read(raw.data(), sz);
          if (!ifs.bad() && ifs) {
            ifs.close();
            json parsed = json::parse(raw, nullptr, false);
            if (!parsed.is_discarded() && parsed.is_object()) {
              parsed["label"] = title;
              std::string werr;
              if (write_file_atomic(fs::path(resolved), parsed.dump(2), &werr)) {
                const int64_t new_bytes = static_cast<int64_t>(safe_file_size(resolved));
                Stmt ssz(db_, "UPDATE DATA_TYPES SET disk_size=?1 WHERE gid=?2;");
                if (ssz) {
                  sqlite3_bind_int64(ssz.get(), 1, new_bytes);
                  bind_text(ssz.get(), 2, gid);
                  sqlite3_step(ssz.get());
                }
              }
            }
          }
        }
      }
    }
  }
  return txn.commit(err);
}

bool ProjectDao::link_datatype_to_project(const std::string& gid, int64_t target_project_id,
                                          std::string* err) {
  std::lock_guard<std::mutex> lock(db_mutex_);
  if (!db_) {
    if (err) *err = "Database not open.";
    return false;
  }
  ScopedTxn txn(db_);
  if (!txn.begin(err)) return false;

  int64_t dt_id = 0;
  int64_t owner_project_id = 0;
  {
    Stmt q(db_,
           "SELECT d.id, COALESCE(f.fk_project, 0) FROM DATA_TYPES d "
           "LEFT JOIN TVB_STUDIO_FILES f ON d.gid = f.gid WHERE d.gid=?1;");
    if (!q) {
      if (err) *err = sqlite3_errmsg(db_);
      return false;
    }
    bind_text(q.get(), 1, gid);
    if (sqlite3_step(q.get()) != SQLITE_ROW) {
      if (err) *err = "Datatype not found for GID " + gid;
      return false;
    }
    dt_id = sqlite3_column_int64(q.get(), 0);
    owner_project_id = sqlite3_column_int64(q.get(), 1);
  }
  if (owner_project_id == target_project_id) {
    return txn.commit(err);
  }
  {
    Stmt chk(db_, "SELECT 1 FROM LINKS WHERE fk_from_datatype=?1 AND fk_to_project=?2;");
    if (!chk) {
      if (err) *err = sqlite3_errmsg(db_);
      return false;
    }
    sqlite3_bind_int64(chk.get(), 1, dt_id);
    sqlite3_bind_int64(chk.get(), 2, target_project_id);
    if (sqlite3_step(chk.get()) == SQLITE_ROW) return txn.commit(err);
  }
  Stmt ins(db_, "INSERT INTO LINKS (fk_from_datatype, fk_to_project) VALUES (?1, ?2);");
  if (!ins) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  sqlite3_bind_int64(ins.get(), 1, dt_id);
  sqlite3_bind_int64(ins.get(), 2, target_project_id);
  if (sqlite3_step(ins.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  return txn.commit(err);
}

bool ProjectDao::delete_datatype(int64_t project_id, const std::string& gid, std::string* err) {
  std::string h5_to_remove;
  {
    std::lock_guard<std::mutex> lock(db_mutex_);
    if (!db_) {
      if (err) *err = "Database not open.";
      return false;
    }
    ScopedTxn txn(db_);
    if (!txn.begin(err)) return false;

    int64_t dt_id = 0;
    int64_t owner_project_id = 0;
    std::string h5_path;
    {
      Stmt q(db_,
             "SELECT d.id, COALESCE(f.fk_project, 0), COALESCE(f.h5_path, '') "
             "FROM DATA_TYPES d LEFT JOIN TVB_STUDIO_FILES f ON d.gid = f.gid WHERE d.gid=?1;");
      if (!q) {
        if (err) *err = sqlite3_errmsg(db_);
        return false;
      }
      bind_text(q.get(), 1, gid);
      if (sqlite3_step(q.get()) != SQLITE_ROW) {
        if (err) *err = "Datatype not found.";
        return false;
      }
      dt_id = sqlite3_column_int64(q.get(), 0);
      owner_project_id = sqlite3_column_int64(q.get(), 1);
      h5_path = col_text(q.get(), 2);
    }

    if (owner_project_id != 0 && owner_project_id != project_id) {
      Stmt sl(db_, "DELETE FROM LINKS WHERE fk_from_datatype=?1 AND fk_to_project=?2;");
      if (!sl) {
        if (err) *err = sqlite3_errmsg(db_);
        return false;
      }
      sqlite3_bind_int64(sl.get(), 1, dt_id);
      sqlite3_bind_int64(sl.get(), 2, project_id);
      if (sqlite3_step(sl.get()) != SQLITE_DONE) {
        if (err) *err = sqlite3_errmsg(db_);
        return false;
      }
      return txn.commit(err);
    }

    {
      Stmt sl(db_, "DELETE FROM LINKS WHERE fk_from_datatype=?1;");
      if (!sl) {
        if (err) *err = sqlite3_errmsg(db_);
        return false;
      }
      sqlite3_bind_int64(sl.get(), 1, dt_id);
      if (sqlite3_step(sl.get()) != SQLITE_DONE) {
        if (err) *err = sqlite3_errmsg(db_);
        return false;
      }
    }
    {
      Stmt st1(db_, "DELETE FROM TVB_STUDIO_FILES WHERE gid=?1 AND fk_project=?2;");
      if (!st1) {
        if (err) *err = sqlite3_errmsg(db_);
        return false;
      }
      bind_text(st1.get(), 1, gid);
      sqlite3_bind_int64(st1.get(), 2, project_id);
      if (sqlite3_step(st1.get()) != SQLITE_DONE) {
        if (err) *err = sqlite3_errmsg(db_);
        return false;
      }
    }
    {
      Stmt st2(db_, "DELETE FROM TVB_STUDIO_PROVENANCE WHERE input_gid=?1 OR output_gid=?1;");
      if (!st2) {
        if (err) *err = sqlite3_errmsg(db_);
        return false;
      }
      bind_text(st2.get(), 1, gid);
      if (sqlite3_step(st2.get()) != SQLITE_DONE) {
        if (err) *err = sqlite3_errmsg(db_);
        return false;
      }
    }
    {
      Stmt st3(db_, "DELETE FROM DATA_TYPES WHERE gid=?1;");
      if (!st3) {
        if (err) *err = sqlite3_errmsg(db_);
        return false;
      }
      bind_text(st3.get(), 1, gid);
      if (sqlite3_step(st3.get()) != SQLITE_DONE) {
        if (err) *err = sqlite3_errmsg(db_);
        return false;
      }
    }
    if (!txn.commit(err)) return false;
    h5_to_remove = std::move(h5_path);
  }
  if (!h5_to_remove.empty()) {
    const std::string resolved = resolve_stored_h5_path(storage_root_, h5_to_remove);
    if (is_path_within_root(fs::path(resolved), fs::path(storage_root_))) {
      std::error_code ec;
      fs::remove(resolved, ec);
    }
  }
  return true;
}

uint64_t ProjectDao::total_tracked_disk_bytes() {
  uint64_t total = 0;
  {
    std::lock_guard<std::mutex> lock(db_mutex_);
    if (db_) {
      Stmt st(db_, "SELECT COALESCE(SUM(disk_size), 0) FROM DATA_TYPES;");
      if (st && sqlite3_step(st.get()) == SQLITE_ROW) {
        total = static_cast<uint64_t>(std::max<int64_t>(0, sqlite3_column_int64(st.get(), 0)));
      }
    }
  }
  total += safe_file_size(fs::path(db_path()));
  total += safe_file_size(fs::path(db_path() + "-wal"));
  return total;
}

int ProjectDao::scan_and_sync_project_folder(int64_t project_id, std::string* err) {
  auto pr = get_project(project_id);
  if (!pr) {
    if (err) *err = "Project not found.";
    return 0;
  }
  const fs::path pdir(project_folder(pr->name));
  std::error_code ec;
  if (!fs::exists(pdir, ec) || ec) return 0;

  int synced = 0;
  for (auto it = fs::recursive_directory_iterator(pdir, fs::directory_options::skip_permission_denied, ec);
       !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
    std::error_code entry_ec;
    if (!it->is_regular_file(entry_ec) || entry_ec || it->path().extension() != ".h5") continue;
    const std::string h5_path = it->path().string();
    H5HeaderInfo hdr = inspect_h5_header(h5_path);
    if (!hdr.valid) continue;
    if (hdr.gid.is_null()) hdr.gid = Uuid::generate();
    const std::string gstr = hdr.gid.str();
    if (find_record(gstr).has_value()) continue;

    // Register untracked .h5 file cleanly via DATA_TYPES + TVB_STUDIO_FILES
    const int64_t op_id = register_operation(project_id, "FolderSyncImport");
    struct ScannedTrait : public HasTraits {
      std::string tname, wb, dbcls;
      std::string type_name() const override { return tname; }
      std::string h5_written_by() const override { return wb; }
      std::string db_index_class() const override { return dbcls; }
      std::vector<TraitAttr> traits_schema() override { return {}; }
      bool validate(std::string*) const override { return true; }
    } stub;
    stub.gid = hdr.gid;
    stub.tname = hdr.type_name.empty() ? "UnknownDataType" : hdr.type_name;
    stub.wb = hdr.written_by;
    stub.dbcls = stub.tname + "Index";
    if (stub.tname == "DataTypeGroup") stub.dbcls = "DataTypeGroup";
    stub.title = hdr.title.empty() ? it->path().stem().string() : hdr.title;
    stub.subject = hdr.subject;
    stub.state = hdr.state.empty() ? "RAW_DATA" : hdr.state;
    stub.create_date = hdr.create_date;
    if (stub.create_date.rfind("datetime:", 0) == 0) stub.create_date.erase(0, 9);
    stub.visible = hdr.visible;
    stub.invalid = hdr.invalid;
    stub.is_nan = hdr.is_nan;

    if (insert_datatype_common(project_id, stub, h5_path, hdr.shape_summary, op_id, {}, nullptr, err)) {
      ++synced;
    }
  }
  return synced;
}

bool ProjectDao::save_session_json(const std::string& session_id,
                                   int64_t project_id,
                                   const std::string& title,
                                   const std::string& active_branch,
                                   const std::string& json_blob,
                                   std::string* err) {
  std::lock_guard<std::mutex> lock(db_mutex_);
  if (!db_) {
    if (err) *err = "Database not open.";
    return false;
  }
  if (session_id.empty()) {
    if (err) *err = "Session ID cannot be empty.";
    return false;
  }
  const std::string ts = now_iso_utc();
  const std::string eff_branch = active_branch.empty() ? "main" : active_branch;
  Stmt st(db_,
          "INSERT INTO sessions (id, project_id, title, active_branch, json_blob, updated_at) "
          "VALUES (?1, ?2, ?3, ?4, ?5, ?6) "
          "ON CONFLICT(id) DO UPDATE SET "
          "project_id=excluded.project_id, "
          "title=excluded.title, "
          "active_branch=excluded.active_branch, "
          "json_blob=excluded.json_blob, "
          "updated_at=excluded.updated_at;");
  if (!st) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  bind_text(st.get(), 1, session_id);
  sqlite3_bind_int64(st.get(), 2, project_id);
  bind_text(st.get(), 3, title);
  bind_text(st.get(), 4, eff_branch);
  bind_text(st.get(), 5, json_blob);
  bind_text(st.get(), 6, ts);
  if (sqlite3_step(st.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  return true;
}

std::optional<SessionRecord> ProjectDao::load_session_json(
    const std::string& session_id_or_prefix) {
  std::lock_guard<std::mutex> lock(db_mutex_);
  if (!db_ || session_id_or_prefix.empty()) return std::nullopt;

  // 1. Exact ID match first
  {
    Stmt st(db_,
            "SELECT id, project_id, title, active_branch, json_blob, updated_at "
            "FROM sessions WHERE id=?1 LIMIT 1;");
    if (st) {
      bind_text(st.get(), 1, session_id_or_prefix);
      if (sqlite3_step(st.get()) == SQLITE_ROW) {
        return read_session_row(st.get());
      }
    }
  }

  // 2. Prefix match ordered by updated_at DESC
  {
    Stmt st(db_,
            "SELECT id, project_id, title, active_branch, json_blob, updated_at "
            "FROM sessions WHERE id LIKE ?1 ESCAPE '\\' ORDER BY updated_at DESC LIMIT 1;");
    if (st) {
      bind_text(st.get(), 1, escape_like_prefix(session_id_or_prefix));
      if (sqlite3_step(st.get()) == SQLITE_ROW) {
        return read_session_row(st.get());
      }
    }
  }
  return std::nullopt;
}

std::optional<SessionRecord> ProjectDao::load_latest_session(int64_t project_id) {
  std::lock_guard<std::mutex> lock(db_mutex_);
  if (!db_) return std::nullopt;
  if (project_id > 0) {
    Stmt st(db_,
            "SELECT id, project_id, title, active_branch, json_blob, updated_at "
            "FROM sessions WHERE project_id=?1 ORDER BY updated_at DESC LIMIT 1;");
    if (!st) return std::nullopt;
    sqlite3_bind_int64(st.get(), 1, project_id);
    if (sqlite3_step(st.get()) == SQLITE_ROW) return read_session_row(st.get());
  } else {
    Stmt st(db_,
            "SELECT id, project_id, title, active_branch, json_blob, updated_at "
            "FROM sessions ORDER BY updated_at DESC LIMIT 1;");
    if (!st) return std::nullopt;
    if (sqlite3_step(st.get()) == SQLITE_ROW) return read_session_row(st.get());
  }
  return std::nullopt;
}

std::vector<SessionRecord> ProjectDao::list_sessions(int64_t project_id) {
  std::lock_guard<std::mutex> lock(db_mutex_);
  std::vector<SessionRecord> out;
  if (!db_) return out;
  if (project_id > 0) {
    Stmt st(db_,
            "SELECT id, project_id, title, active_branch, json_blob, updated_at "
            "FROM sessions WHERE project_id=?1 ORDER BY updated_at DESC;");
    if (!st) return out;
    sqlite3_bind_int64(st.get(), 1, project_id);
    while (sqlite3_step(st.get()) == SQLITE_ROW) {
      out.push_back(read_session_row(st.get()));
    }
  } else {
    Stmt st(db_,
            "SELECT id, project_id, title, active_branch, json_blob, updated_at "
            "FROM sessions ORDER BY updated_at DESC;");
    if (!st) return out;
    while (sqlite3_step(st.get()) == SQLITE_ROW) {
      out.push_back(read_session_row(st.get()));
    }
  }
  return out;
}

bool ProjectDao::delete_session(const std::string& session_id, std::string* err) {
  std::lock_guard<std::mutex> lock(db_mutex_);
  if (!db_) {
    if (err) *err = "Database not open.";
    return false;
  }
  Stmt st(db_, "DELETE FROM sessions WHERE id=?1;");
  if (!st) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  bind_text(st.get(), 1, session_id);
  if (sqlite3_step(st.get()) != SQLITE_DONE) {
    if (err) *err = sqlite3_errmsg(db_);
    return false;
  }
  return true;
}

}  // namespace dao
}  // namespace tvb_gui
