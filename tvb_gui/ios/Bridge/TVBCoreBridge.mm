// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio") — iOS Objective-C++ Bridge Implementation.
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#import "TVBCoreBridge.h"
#import <os/log.h>

#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "tvb_gui/analyzers/native_analyzers.hpp"
#include "tvb_gui/app/job_manager.hpp"
#include "tvb_gui/core/datatypes.hpp"
#include "tvb_gui/core/model_catalog_data.hpp"
#include "tvb_gui/core/resource_monitor.hpp"
#include "tvb_gui/dao/project_dao.hpp"
#include "tvb_gui/io/data_downloader.hpp"
#include "tvb_gui/io/importers.hpp"
#include "tvb_gui/viz/brain_mesh_builder.hpp"
#include "tvb_gui/workbench/session_dag.hpp"
#include "tvb_gui/workbench/workbench_session.hpp"

#include <tvb/sbi/tvb_infer.hpp>
#include <tvb/models/tvb_isa_dispatch.hpp>
#include <tvb/models/tvb_model_registry.hpp>
#include <tvb/sim/tvb_features.hpp>

using json = nlohmann::json;

static os_log_t TVBBridgeLog(void) {
  static os_log_t log;
  static dispatch_once_t once;
  dispatch_once(&once, ^{
    log = os_log_create("org.thevirtualbrain.studio.ios", "CoreBridge");
  });
  return log;
}

static std::string TVBJsonDump(const nlohmann::json &j) {
  return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

static NSString *TVBToNS(const std::string &s) {
  return [NSString stringWithUTF8String:s.c_str()] ?: @"";
}

static std::string TVBFromNS(NSString * _Nullable s) {
  if (!s) return {};
  const char *c = [s UTF8String];
  return c ? std::string(c) : std::string();
}

static NSError *TVBMakeError(NSInteger code, const std::string &msg) {
  return [NSError errorWithDomain:@"org.thevirtualbrain.studio.ios"
                             code:code
                         userInfo:@{NSLocalizedDescriptionKey: TVBToNS(msg)}];
}

static TVBImportSummary *TVBEmptyImportSummary(const std::string &message) {
  TVBImportSummary *out = [TVBImportSummary new];
  out.ok = NO;
  out.detectedKind = @"";
  out.importedGids = @[];
  out.importedTypes = @[];
  out.message = TVBToNS(message);
  return out;
}

static TVBQueueSnapshot *TVBEmptyQueueSnapshot(void) {
  TVBQueueSnapshot *out = [TVBQueueSnapshot new];
  out.activeBadge = @"";
  out.activeTitle = @"";
  out.activeStatus = @"IDLE";
  out.queued = @[];
  out.recentHistory = @[];
  return out;
}

static TVBBrainMeshPayload *TVBEmptyBrainMeshPayload(void) {
  TVBBrainMeshPayload *out = [TVBBrainMeshPayload new];
  out.triVerticesData = [NSData data];
  out.triIndicesData = [NSData data];
  out.lineVerticesData = [NSData data];
  out.regionLabels = @[];
  out.scalarLabel = @"";
  out.nStateVars = 1;
  out.samplePeriodMs = 1.0;
  return out;
}

#define TVB_TRY try {
#define TVB_CATCH_RETURN(fallback)                                                                 \
  } catch (const std::exception &ex) {                                                             \
    os_log_error(TVBBridgeLog(), "%{public}s C++ exception: %{public}s", __PRETTY_FUNCTION__,      \
                 ex.what());                                                                       \
    return (fallback);                                                                             \
  } catch (...) {                                                                                  \
    os_log_error(TVBBridgeLog(), "%{public}s unknown C++ exception", __PRETTY_FUNCTION__);         \
    return (fallback);                                                                             \
  }

#define TVB_CATCH_VOID                                                                             \
  } catch (const std::exception &ex) {                                                             \
    os_log_error(TVBBridgeLog(), "%{public}s C++ exception: %{public}s", __PRETTY_FUNCTION__,      \
                 ex.what());                                                                       \
  } catch (...) {                                                                                  \
    os_log_error(TVBBridgeLog(), "%{public}s unknown C++ exception", __PRETTY_FUNCTION__);         \
  }

#define TVB_CATCH_ERROR_RETURN(errCode, fallback)                                                  \
  } catch (const std::exception &ex) {                                                             \
    os_log_error(TVBBridgeLog(), "%{public}s C++ exception: %{public}s", __PRETTY_FUNCTION__,      \
                 ex.what());                                                                       \
    if (error) *error = TVBMakeError((errCode), ex.what());                                        \
    return (fallback);                                                                             \
  } catch (...) {                                                                                  \
    os_log_error(TVBBridgeLog(), "%{public}s unknown C++ exception", __PRETTY_FUNCTION__);         \
    if (error) *error = TVBMakeError((errCode), "Unexpected C++ error.");                          \
    return (fallback);                                                                             \
  }

// MARK: - Objective-C Model Class Implementations

@implementation TVBProjectItem @end
@implementation TVBDatatypeItem @end
@implementation TVBProvenanceEdgeItem @end
@implementation TVBImportSummary @end
@implementation TVBCatalogItem @end
@implementation TVBModelParamInfo @end
@implementation TVBModelMetaInfo @end
@implementation TVBSweepTargetItem @end
@implementation TVBPhasePlaneField @end
@implementation TVBQueuedJobItem @end
@implementation TVBCompletedJobItem @end
@implementation TVBQueueSnapshot @end
@implementation TVBQueueNoticeItem @end
@implementation TVBJobCompletionItem @end
@implementation TVBResourceSnapshot @end
@implementation TVBBrainMeshPayload @end
@implementation TVBTimeSeriesPayload @end
@implementation TVBMatrixPayload @end
@implementation TVBPsePayload @end
@implementation TVBVolumeSlicePayload @end
@implementation TVBPosteriorResultPayload @end
@implementation TVBCalibrationPayload @end

// MARK: - Native NSURLSession Downloader Registration

static void TVBRegisterNativeIOSDownloader(void) {
  static std::once_flag once;
  std::call_once(once, []() {
    tvb_gui::io::set_custom_http_downloader(
        [](const std::string &url_str,
           const std::string &dest_part_path,
           int64_t &out_bytes,
           const std::atomic<bool> *cancel_flag,
           const std::function<void(int64_t, int64_t)> &progress_cb,
           std::string &out_err) -> bool {
          @autoreleasepool {
            NSURL *url = [NSURL URLWithString:TVBToNS(url_str)];
            if (!url) {
              out_err = "Invalid URL: " + url_str;
              return false;
            }
            NSURLSessionConfiguration *cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
            cfg.timeoutIntervalForRequest = 30.0;
            cfg.timeoutIntervalForResource = 600.0;
            NSURLSession *session = [NSURLSession sessionWithConfiguration:cfg];

            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            __block BOOL success = NO;
            __block int64_t downloaded = 0;
            __block NSString *errMsg = nil;
            NSString *destPath = TVBToNS(dest_part_path);

            NSURLSessionDownloadTask *task = [session
                downloadTaskWithURL:url
                  completionHandler:^(NSURL * _Nullable location,
                                      NSURLResponse * _Nullable response,
                                      NSError * _Nullable error) {
                    if (error) {
                      errMsg = error.localizedDescription;
                    } else if ([response isKindOfClass:[NSHTTPURLResponse class]] &&
                               ((NSHTTPURLResponse *)response).statusCode >= 400) {
                      NSInteger sc = ((NSHTTPURLResponse *)response).statusCode;
                      errMsg = [NSString stringWithFormat:@"HTTP %ld", (long)sc];
                    } else if (location) {
                      NSFileManager *fm = [NSFileManager defaultManager];
                      [fm removeItemAtPath:destPath error:nil];
                      NSError *moveErr = nil;
                      if ([fm moveItemAtURL:location
                                      toURL:[NSURL fileURLWithPath:destPath]
                                      error:&moveErr]) {
                        NSDictionary *attrs = [fm attributesOfItemAtPath:destPath error:nil];
                        downloaded = [attrs fileSize];
                        success = YES;
                      } else {
                        errMsg = moveErr.localizedDescription ?: @"Failed to move downloaded file.";
                      }
                    } else {
                      errMsg = @"Empty download response.";
                    }
                    dispatch_semaphore_signal(sem);
                  }];
            [task resume];

            while (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 100 * NSEC_PER_MSEC)) != 0) {
              if (cancel_flag && cancel_flag->load()) {
                [task cancel];
                dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC));
                [session invalidateAndCancel];
                out_err = "Download cancelled.";
                return false;
              }
              if (progress_cb) {
                progress_cb(task.countOfBytesReceived, task.countOfBytesExpectedToReceive);
              }
            }
            [session finishTasksAndInvalidate];

            if (!success) {
              out_err = TVBFromNS(errMsg ?: @"Download failed.");
              return false;
            }
            out_bytes = downloaded;
            if (progress_cb) progress_cb(downloaded, downloaded);
            return true;
          }
        });
  });
}

// MARK: - Helper to find ModelCatalogEntry & ModelInfo

static const tvb_gui::ModelCatalogEntry *TVBFindCatalogModel(const std::string &name) {
  return tvb_gui::find_model_catalog_entry(name);
}

static std::string TVBCategoryName(tvb_gui::io::DatasetCategory c) {
  switch (c) {
    case tvb_gui::io::DatasetCategory::Connectivity: return "Connectivity";
    case tvb_gui::io::DatasetCategory::Surface: return "Surface";
    case tvb_gui::io::DatasetCategory::RegionMapping: return "Region Mapping";
    case tvb_gui::io::DatasetCategory::Sensors: return "Sensors";
    case tvb_gui::io::DatasetCategory::Projection: return "Projection";
    case tvb_gui::io::DatasetCategory::Archive: return "Archive";
  }
  return "Dataset";
}

// MARK: - TVBCoreBridge Private State

@interface TVBCoreBridge () {
  std::unique_ptr<tvb_gui::dao::ProjectDao> _dao;
  std::unique_ptr<tvb_gui::app::JobManager> _jobs;
  std::unique_ptr<tvb_gui::core::ResourceMonitor> _resMon;
  std::unique_ptr<tvb::workbench::WorkbenchSession> _workbench;
  std::unique_ptr<tvb::workbench::SessionDAG> _session;
  std::recursive_mutex _sessionMutex;
  int64_t _activeProjectId;

  std::mutex _meshMutex;
  std::optional<tvb_gui::SurfaceData> _cachedSurface;
  std::optional<tvb_gui::RegionMappingData> _cachedRm;
  std::optional<tvb_gui::ConnectivityData> _cachedConn;
  std::optional<tvb_gui::SensorsData> _cachedSensors;
  std::optional<tvb_gui::TractsData> _cachedTracts;
  std::optional<tvb_gui::TimeSeriesData> _cachedTs;
  std::optional<tvb_gui::MosaicConfigData> _cachedMosaic;
  std::optional<tvb_gui::MatrixAnalysisData> _cachedScalar;
  std::vector<float> _scalarSlice;
  std::string _scalarLabel;
  tvb_gui::viz::BrainMeshOptions _cachedMeshOpt;
  tvb_gui::viz::BrainMeshOutput _cachedMeshOut;
}
@property (nonatomic, readwrite, copy) NSString *storageRoot;
@property (nonatomic, readwrite, assign) int64_t defaultProjectId;
@end

@implementation TVBCoreBridge

- (void)clearCachedMeshes {
  std::lock_guard<std::mutex> mlk(_meshMutex);
  _cachedSurface.reset();
  _cachedRm.reset();
  _cachedConn.reset();
  _cachedSensors.reset();
  _cachedTracts.reset();
  _cachedTs.reset();
  _cachedMosaic.reset();
  _cachedScalar.reset();
  _scalarSlice.clear();
  _scalarLabel.clear();
  _cachedMeshOut = {};
}

- (void)evictCachedDatatypeWithGid:(const std::string &)gid {
  if (gid.empty()) return;
  std::lock_guard<std::mutex> mlk(_meshMutex);
  if (_cachedSurface && _cachedSurface->gid.str() == gid) _cachedSurface.reset();
  if (_cachedRm && _cachedRm->gid.str() == gid) _cachedRm.reset();
  if (_cachedConn && _cachedConn->gid.str() == gid) _cachedConn.reset();
  if (_cachedSensors && _cachedSensors->gid.str() == gid) _cachedSensors.reset();
  if (_cachedTracts && _cachedTracts->gid.str() == gid) _cachedTracts.reset();
  if (_cachedTs && _cachedTs->gid.str() == gid) _cachedTs.reset();
  if (_cachedMosaic && _cachedMosaic->gid.str() == gid) _cachedMosaic.reset();
  if (_cachedScalar && _cachedScalar->gid.str() == gid) {
    _cachedScalar.reset();
    _scalarSlice.clear();
    _scalarLabel.clear();
  }
}

- (nullable instancetype)initWithStorageRoot:(NSString *)storageRoot
                                       error:(NSError * _Nullable * _Nullable)error {
  self = [super init];
  if (!self) return nil;
  TVB_TRY
  TVBRegisterNativeIOSDownloader();

  _storageRoot = [storageRoot copy];
  _dao = std::make_unique<tvb_gui::dao::ProjectDao>(TVBFromNS(storageRoot));
  std::string err;
  if (!_dao->open(&err)) {
    if (error) *error = TVBMakeError(1001, err.empty() ? "Failed to open TVB ProjectDao" : err);
    return nil;
  }
  auto defProj = _dao->ensure_default_project();
  _defaultProjectId = defProj.id;
  _activeProjectId = _defaultProjectId;
  _jobs = std::make_unique<tvb_gui::app::JobManager>();
  _resMon = std::make_unique<tvb_gui::core::ResourceMonitor>();
  _workbench = std::make_unique<tvb::workbench::WorkbenchSession>();
  _workbench->bind_project(_dao.get(), _defaultProjectId, _jobs.get());
  _session = std::make_unique<tvb::workbench::SessionDAG>();
  _session->bind(_workbench.get(), _dao.get(), _defaultProjectId, _jobs.get());
  return self;
  TVB_CATCH_ERROR_RETURN(1001, nil)
}

- (void)dealloc {
  TVB_TRY
  if (_jobs) {
    _jobs->cancel_all();
    _jobs->wait();
  }
  if (_dao) {
    _dao->close();
  }
  TVB_CATCH_VOID
}

// MARK: - Projects & Datatypes

- (NSArray<TVBProjectItem *> *)listProjects {
  TVB_TRY
  auto summaries = _dao->list_project_summaries();
  NSMutableArray<TVBProjectItem *> *out = [NSMutableArray arrayWithCapacity:summaries.size()];
  for (const auto &s : summaries) {
    TVBProjectItem *item = [TVBProjectItem new];
    item.projectId = s.project.id;
    item.name = TVBToNS(s.project.name);
    item.projectDescription = TVBToNS(s.project.description);
    item.gid = TVBToNS(s.project.gid);
    item.lastUpdated = TVBToNS(s.project.last_updated);
    item.datatypeCount = s.datatype_count;
    item.diskBytes = s.disk_bytes;
    [out addObject:item];
  }
  return out;
  TVB_CATCH_RETURN(@[])
}

- (nullable TVBProjectItem *)createProjectWithName:(NSString *)name
                                       description:(NSString *)description
                                             error:(NSError * _Nullable * _Nullable)error {
  TVB_TRY
  std::string err;
  auto created = _dao->create_project(TVBFromNS(name), TVBFromNS(description), &err);
  if (!created) {
    if (error) *error = TVBMakeError(1002, err.empty() ? "Could not create project." : err);
    return nil;
  }
  TVBProjectItem *item = [TVBProjectItem new];
  item.projectId = created->id;
  item.name = TVBToNS(created->name);
  item.projectDescription = TVBToNS(created->description);
  item.gid = TVBToNS(created->gid);
  item.lastUpdated = TVBToNS(created->last_updated);
  return item;
  TVB_CATCH_ERROR_RETURN(1002, nil)
}

- (BOOL)deleteProject:(int64_t)projectId error:(NSError * _Nullable * _Nullable)error {
  TVB_TRY
  {
    std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
    if (projectId == _activeProjectId) {
      if (error) {
        *error = TVBMakeError(
            1003,
            "Cannot delete the active project. Switch to another project first.");
      }
      return NO;
    }
  }
  _jobs->cancel_jobs_for_project(projectId);
  auto projectStillBusy = [&]() -> bool {
    const auto snap = _jobs->queue_snapshot();
    if (snap.has_active && snap.active_project_id == projectId) return true;
    for (const auto &q : snap.queued) {
      if (q.project_id == projectId) return true;
    }
    return false;
  };
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (projectStillBusy() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  if (projectStillBusy()) {
    if (error) {
      *error = TVBMakeError(
          1003,
          "Project still has an active job running. Wait for cancellation to finish before deleting.");
    }
    return NO;
  }
  std::string err;
  if (!_dao->delete_project(projectId, &err)) {
    if (error) *error = TVBMakeError(1003, err.empty() ? "Could not delete project." : err);
    return NO;
  }
  return YES;
  TVB_CATCH_ERROR_RETURN(1003, NO)
}

static std::string TVBNormalizeTypeName(const std::string &raw) {
  static const std::string kSuffix = "Index";
  if (raw.size() > kSuffix.size() &&
      raw.compare(raw.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0) {
    return raw.substr(0, raw.size() - kSuffix.size());
  }
  return raw;
}

- (NSArray<TVBDatatypeItem *> *)listDatatypesForProject:(int64_t)projectId
                                             typeFilter:(nullable NSString *)typeFilter {
  TVB_TRY
  auto recs = _dao->list_datatypes(projectId, TVBFromNS(typeFilter));
  NSMutableArray<TVBDatatypeItem *> *out = [NSMutableArray arrayWithCapacity:recs.size()];
  for (const auto &r : recs) {
    TVBDatatypeItem *item = [TVBDatatypeItem new];
    item.datatypeId = r.id;
    item.gid = TVBToNS(r.gid);
    item.typeName = TVBToNS(TVBNormalizeTypeName(r.type));
    item.title = TVBToNS(r.title);
    item.subject = TVBToNS(r.subject);
    item.state = TVBToNS(r.state);
    item.createDate = TVBToNS(r.create_date);
    item.shapeSummary = TVBToNS(r.shape_summary);
    item.h5Path = TVBToNS(r.h5_path);
    item.diskSize = r.disk_size;
    item.isLinked = r.is_linked;
    [out addObject:item];
  }
  return out;
  TVB_CATCH_RETURN(@[])
}

- (NSArray<TVBProvenanceEdgeItem *> *)provenanceEdgesForProject:(int64_t)projectId {
  TVB_TRY
  auto edges = _dao->get_provenance_edges(projectId);
  NSMutableArray<TVBProvenanceEdgeItem *> *out = [NSMutableArray arrayWithCapacity:edges.size()];
  for (const auto &e : edges) {
    TVBProvenanceEdgeItem *item = [TVBProvenanceEdgeItem new];
    item.opId = e.op_id;
    item.opName = TVBToNS(e.op_name);
    item.inputGid = TVBToNS(e.input_gid);
    item.outputGid = TVBToNS(e.output_gid);
    item.role = TVBToNS(e.role);
    [out addObject:item];
  }
  return out;
  TVB_CATCH_RETURN(@[])
}

- (TVBImportSummary *)importFileAtPath:(NSString *)path intoProject:(int64_t)projectId {
  TVB_TRY
  auto res = tvb_gui::io::import_file_auto(*_dao, projectId, TVBFromNS(path));
  TVBImportSummary *out = [TVBImportSummary new];
  out.ok = res.ok;
  out.detectedKind = TVBToNS(res.detected_kind);
  NSMutableArray<NSString *> *gids = [NSMutableArray arrayWithCapacity:res.imported_gids.size()];
  for (const auto &g : res.imported_gids) [gids addObject:TVBToNS(g)];
  out.importedGids = gids;
  NSMutableArray<NSString *> *types = [NSMutableArray arrayWithCapacity:res.imported_types.size()];
  for (const auto &t : res.imported_types) [types addObject:TVBToNS(t)];
  out.importedTypes = types;
  out.message = TVBToNS(res.message);
  return out;
  TVB_CATCH_RETURN(TVBEmptyImportSummary("Import failed with an unexpected error."))
}

- (BOOL)deleteDatatypeWithGid:(NSString *)gid
                  fromProject:(int64_t)projectId
                        error:(NSError * _Nullable * _Nullable)error {
  TVB_TRY
  const std::string g = TVBFromNS(gid);
  std::string err;
  if (!_dao->delete_datatype(projectId, g, &err)) {
    if (error) *error = TVBMakeError(1004, err.empty() ? "Delete failed." : err);
    return NO;
  }
  [self evictCachedDatatypeWithGid:g];
  return YES;
  TVB_CATCH_ERROR_RETURN(1004, NO)
}

- (BOOL)createOfflineTestKitInProject:(int64_t)projectId
                                error:(NSError * _Nullable * _Nullable)error {
  TVB_TRY
  std::string err;
  const int64_t op_id = _dao->register_operation(projectId, "OfflineTestKit", "4-FINISHED");

  auto conn = tvb_gui::ConnectivityData::make_synthetic_test(16, 0.25);
  conn.title = "Synthetic Connectome (16 regions)";
  conn.subject = "DemoSubject";
  if (!_dao->store_connectivity(projectId, conn, op_id, {}, &err)) {
    if (error) *error = TVBMakeError(1005, err);
    return NO;
  }

  auto surf = tvb_gui::SurfaceData::make_synthetic_sphere(16, 28, 65.0);
  surf.title = "Synthetic Cortical Sphere";
  surf.subject = "DemoSubject";
  if (!_dao->store_surface(projectId, surf, op_id, {}, &err)) {
    if (error) *error = TVBMakeError(1006, err);
    return NO;
  }

  tvb_gui::RegionMappingData rm;
  rm.title = "Synthetic Region Mapping (16 regions)";
  rm.subject = "DemoSubject";
  rm.connectivity_gid = conn.gid;
  rm.surface_gid = surf.gid;
  rm.array_data.resize(static_cast<size_t>(surf.number_of_vertices), 0);
  for (int64_t vi = 0; vi < surf.number_of_vertices; ++vi) {
    const double vx = surf.vertices[static_cast<size_t>(vi * 3 + 0)];
    const double vy = surf.vertices[static_cast<size_t>(vi * 3 + 1)];
    const double vz = surf.vertices[static_cast<size_t>(vi * 3 + 2)];
    int best = 0;
    double best_d2 = std::numeric_limits<double>::max();
    for (int64_t r = 0; r < conn.number_of_regions; ++r) {
      const double dx = vx - conn.centres[static_cast<size_t>(r * 3 + 0)];
      const double dy = vy - conn.centres[static_cast<size_t>(r * 3 + 1)];
      const double dz = vz - conn.centres[static_cast<size_t>(r * 3 + 2)];
      const double d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best_d2) {
        best_d2 = d2;
        best = static_cast<int>(r);
      }
    }
    rm.array_data[static_cast<size_t>(vi)] = best;
  }
  if (!_dao->store_region_mapping(projectId, rm, op_id, {conn.gid.str(), surf.gid.str()}, &err)) {
    if (error) *error = TVBMakeError(1007, err);
    return NO;
  }

  auto mosaic = tvb_gui::MosaicConfigData::make_default_for_connectivity(conn, "Generic2dOscillator");
  mosaic.title = "Demo Generic2dOscillator Mosaic";
  mosaic.subject = "DemoSubject";
  mosaic.surface_gid = surf.gid;
  mosaic.region_mapping_gid = rm.gid;
  mosaic.simulation_length_ms = 500.0;
  if (!mosaic.subnets.empty()) {
    mosaic.subnets[0].noise_nsig = 0.002;
    mosaic.subnets[0].integrator = tvb::ir::IntegratorKind::HeunStochastic;
  }
  if (!_dao->store_mosaic(projectId, mosaic, &conn, op_id, {conn.gid.str()}, &err)) {
    if (error) *error = TVBMakeError(1008, err);
    return NO;
  }

  // Queue an immediate fast demo simulation so 3D cortex playback & TimeSeries are ready right away.
  _jobs->launch_single_simulation(*_dao, projectId, mosaic, conn, &surf, &rm, nullptr, nullptr,
                                  {mosaic.gid.str(), conn.gid.str()});
  return YES;
  TVB_CATCH_ERROR_RETURN(1005, NO)
}

- (NSArray<NSString *> *)regionLabelsForConnectivityGid:(NSString *)connGid {
  TVB_TRY
  auto c = _dao->load_connectivity(TVBFromNS(connGid));
  if (!c) return @[];
  const int64_t N = std::max<int64_t>(0, c->number_of_regions);
  NSMutableArray<NSString *> *out = [NSMutableArray arrayWithCapacity:static_cast<NSUInteger>(N)];
  for (int64_t i = 0; i < N; ++i) {
    if (static_cast<size_t>(i) < c->region_labels.size() && !c->region_labels[static_cast<size_t>(i)].empty()) {
      [out addObject:TVBToNS(c->region_labels[static_cast<size_t>(i)])];
    } else {
      [out addObject:[NSString stringWithFormat:@"R%lld", i]];
    }
  }
  return out;
  TVB_CATCH_RETURN(@[])
}

- (nullable NSString *)cloneModifiedConnectivityGid:(NSString *)connGid
                                          inProject:(int64_t)projectId
                                           newTitle:(NSString *)newTitle
                                      normalizeMode:(int32_t)normalizeMode
                                        weightScale:(double)weightScale
                                         tractScale:(double)tractScale
                                    lesionedRegions:(NSArray<NSNumber *> *)lesionedRegions
                                              error:(NSError * _Nullable * _Nullable)error {
  TVB_TRY
  auto loaded = _dao->load_connectivity(TVBFromNS(connGid));
  if (!loaded) {
    if (error) *error = TVBMakeError(1020, "Source Connectivity not found.");
    return nil;
  }
  tvb_gui::ConnectivityData c = std::move(*loaded);
  c.gid = tvb_gui::Uuid::generate();
  c.title = TVBFromNS(newTitle);
  const size_t N = static_cast<size_t>(std::max<int64_t>(0, c.number_of_regions));

  // 1. Apply structural lesions (zero incoming & outgoing weights for selected regions)
  if (c.weights.size() >= N * N) {
    for (NSNumber *num in lesionedRegions) {
      const size_t r = static_cast<size_t>(num.intValue);
      if (r >= N) continue;
      for (size_t j = 0; j < N; ++j) {
        c.weights[r * N + j] = 0.0;
        c.weights[j * N + r] = 0.0;
      }
    }
  }

  // 2. Normalize weights: 1 = by global max, 2 = by row sum
  if (normalizeMode == 1 && !c.weights.empty()) {
    double mx = 0.0;
    for (double w : c.weights) mx = std::max(mx, std::fabs(w));
    if (mx > 1e-12) {
      for (double &w : c.weights) w /= mx;
    }
  } else if (normalizeMode == 2 && c.weights.size() >= N * N) {
    for (size_t i = 0; i < N; ++i) {
      double rs = 0.0;
      for (size_t j = 0; j < N; ++j) rs += std::fabs(c.weights[i * N + j]);
      if (rs > 1e-12) {
        for (size_t j = 0; j < N; ++j) c.weights[i * N + j] /= rs;
      }
    }
  }

  // 3. Apply uniform weight & tract-length scaling
  if (std::isfinite(weightScale) && weightScale >= 0.0 && std::fabs(weightScale - 1.0) > 1e-6) {
    for (double &w : c.weights) w *= weightScale;
  }
  if (std::isfinite(tractScale) && tractScale > 0.0 && std::fabs(tractScale - 1.0) > 1e-6) {
    for (double &tl : c.tract_lengths) tl *= tractScale;
  }

  c.configure();
  const int64_t op_id = _dao->register_operation(projectId, "EditConnectivity", "4-FINISHED", {TVBFromNS(connGid)});
  std::string err;
  if (!_dao->store_connectivity(projectId, c, op_id, {TVBFromNS(connGid)}, &err)) {
    if (error) *error = TVBMakeError(1021, err.empty() ? "Failed saving modified Connectivity." : err);
    return nil;
  }
  return TVBToNS(c.gid.str());
  TVB_CATCH_ERROR_RETURN(1021, nil)
}

- (nullable NSString *)createSyntheticConnectivityInProject:(int64_t)projectId
                                                      title:(NSString *)title
                                                   nRegions:(int32_t)nRegions
                                                weightScale:(double)weightScale
                                                      error:(NSError * _Nullable * _Nullable)error {
  TVB_TRY
  const int n = std::clamp<int>(nRegions, 4, 128);
  auto c = tvb_gui::ConnectivityData::make_synthetic_test(n, std::clamp(weightScale, 0.01, 2.0));
  c.title = TVBFromNS(title);
  if (c.title.empty()) c.title = "Synthetic Connectome (" + std::to_string(n) + " regions)";
  const int64_t op_id = _dao->register_operation(projectId, "SyntheticConnectivity", "4-FINISHED");
  std::string err;
  if (!_dao->store_connectivity(projectId, c, op_id, {}, &err)) {
    if (error) *error = TVBMakeError(1022, err.empty() ? "Failed creating Synthetic Connectivity." : err);
    return nil;
  }
  return TVBToNS(c.gid.str());
  TVB_CATCH_ERROR_RETURN(1022, nil)
}

// MARK: - Catalog & Downloads

- (NSArray<TVBCatalogItem *> *)listCatalogDatasets {
  TVB_TRY
  auto items = tvb_gui::io::list_catalog_with_cache_status(_dao->storage_root());
  NSMutableArray<TVBCatalogItem *> *out = [NSMutableArray arrayWithCapacity:items.size()];
  for (const auto &it : items) {
    TVBCatalogItem *obj = [TVBCatalogItem new];
    obj.itemId = TVBToNS(it.id);
    obj.name = TVBToNS(it.name);
    obj.itemDescription = TVBToNS(it.description);
    obj.filename = TVBToNS(it.filename);
    obj.category = TVBToNS(TVBCategoryName(it.category));
    obj.approxBytes = it.approx_bytes;
    obj.inStarterPack = it.in_starter_pack;
    obj.cached = it.cached;
    [out addObject:obj];
  }
  return out;
  TVB_CATCH_RETURN(@[])
}

- (BOOL)launchStarterPackDownloadInProject:(int64_t)projectId {
  TVB_TRY
  return _jobs->launch_download_starter_pack(*_dao, projectId);
  TVB_CATCH_RETURN(NO)
}

- (BOOL)launchCatalogDownloadWithItemId:(NSString *)itemId inProject:(int64_t)projectId {
  TVB_TRY
  const std::string target = TVBFromNS(itemId);
  for (const auto &it : tvb_gui::io::builtin_tvb_data_catalog()) {
    if (it.id == target) {
      return _jobs->launch_download_item(*_dao, projectId, it);
    }
  }
  return NO;
  TVB_CATCH_RETURN(NO)
}

// MARK: - Model Catalog, Mosaic & Phase Plane

- (NSArray<TVBModelMetaInfo *> *)modelCatalog {
  TVB_TRY
  const auto cat = tvb_gui::all_model_catalog_entries();
  NSMutableArray<TVBModelMetaInfo *> *out = [NSMutableArray arrayWithCapacity:cat.size()];
  for (const auto &entry : cat) {
    TVBModelMetaInfo *m = [TVBModelMetaInfo new];
    m.name = TVBToNS(entry.name);
    m.modelId = entry.model_id;
    m.nModes = entry.n_modes;
    NSMutableArray<NSString *> *svNames = [NSMutableArray arrayWithCapacity:entry.svar_names.size()];
    for (const auto &sn : entry.svar_names) [svNames addObject:TVBToNS(sn)];
    m.svarNames = svNames;
    NSMutableArray<NSNumber *> *lo = [NSMutableArray arrayWithCapacity:entry.svar_lo.size()];
    for (double v : entry.svar_lo) [lo addObject:@(v)];
    m.svarLo = lo;
    NSMutableArray<NSNumber *> *hi = [NSMutableArray arrayWithCapacity:entry.svar_hi.size()];
    for (double v : entry.svar_hi) [hi addObject:@(v)];
    m.svarHi = hi;

    NSMutableArray<TVBModelParamInfo *> *ps = [NSMutableArray arrayWithCapacity:entry.params.size()];
    for (const auto &p : entry.params) {
      TVBModelParamInfo *pi = [TVBModelParamInfo new];
      pi.name = TVBToNS(p.name);
      pi.label = TVBToNS(p.label);
      pi.doc = TVBToNS(p.doc);
      pi.defaultVal = p.default_val;
      pi.lo = p.lo;
      pi.hi = p.hi;
      pi.step = p.step;
      [ps addObject:pi];
    }
    m.params = ps;
    [out addObject:m];
  }
  return out;
  TVB_CATCH_RETURN(@[])
}

- (nullable NSString *)defaultMosaicJSONForConnectivityGid:(NSString *)connGid
                                                 modelName:(NSString *)modelName {
  TVB_TRY
  auto conn = _dao->load_connectivity(TVBFromNS(connGid));
  if (!conn) return nil;
  auto mosaic = tvb_gui::MosaicConfigData::make_default_for_connectivity(*conn, TVBFromNS(modelName));
  return TVBToNS(mosaic.to_json_spec());
  TVB_CATCH_RETURN(nil)
}

- (nullable NSString *)loadMosaicJSONForGid:(NSString *)mosaicGid {
  TVB_TRY
  auto m = _dao->load_mosaic(TVBFromNS(mosaicGid));
  if (!m) return nil;
  return TVBToNS(m->to_json_spec());
  TVB_CATCH_RETURN(nil)
}

- (nullable NSString *)saveMosaicJSON:(NSString *)mosaicJSON
                            inProject:(int64_t)projectId
                      connectivityGid:(nullable NSString *)connGid
                                error:(NSError * _Nullable * _Nullable)error {
  TVB_TRY
  auto m = tvb_gui::MosaicConfigData::from_json_spec(TVBFromNS(mosaicJSON));
  std::optional<tvb_gui::ConnectivityData> conn;
  if (connGid && connGid.length > 0) {
    conn = _dao->load_connectivity(TVBFromNS(connGid));
    if (conn) m.connectivity_gid = conn->gid;
  }
  std::string err;
  const int64_t op_id = _dao->register_operation(projectId, "SaveMosaicNetwork", "4-FINISHED");
  std::vector<std::string> inputs;
  if (conn) inputs.push_back(conn->gid.str());
  if (!_dao->store_mosaic(projectId, m, conn ? &(*conn) : nullptr, op_id, inputs, &err)) {
    if (error) *error = TVBMakeError(1010, err.empty() ? "Failed saving MosaicNetwork." : err);
    return nil;
  }
  return TVBToNS(m.gid.str());
  TVB_CATCH_ERROR_RETURN(1011, nil)
}

- (NSArray<TVBSweepTargetItem *> *)availableSweepTargetsForMosaicJSON:(NSString *)mosaicJSON {
  TVB_TRY
  auto m = tvb_gui::MosaicConfigData::from_json_spec(TVBFromNS(mosaicJSON));
  auto targets = m.available_sweep_params();
  NSMutableArray<TVBSweepTargetItem *> *out = [NSMutableArray arrayWithCapacity:targets.size()];
  for (const auto &t : targets) {
    TVBSweepTargetItem *it = [TVBSweepTargetItem new];
    it.key = TVBToNS(t.key);
    it.targetDescription = TVBToNS(t.description);
    it.defaultVal = t.default_val;
    it.lo = t.domain.lo;
    it.hi = t.domain.hi;
    it.step = t.domain.step;
    [out addObject:it];
  }
  return out;
  TVB_CATCH_RETURN(@[])
}

- (nullable TVBPhasePlaneField *)computePhasePlaneForModel:(NSString *)modelName
                                                    params:(NSDictionary<NSString *, NSNumber *> *)params
                                                      xVar:(int32_t)xVar
                                                      yVar:(int32_t)yVar
                                                      xMin:(double)xMin
                                                      xMax:(double)xMax
                                                      yMin:(double)yMin
                                                      yMax:(double)yMax
                                                     gridN:(int32_t)gridN
                                             couplingDrive:(double)couplingDrive {
  TVB_TRY
  const std::string mname = TVBFromNS(modelName);
  const auto *cat = TVBFindCatalogModel(mname);
  const auto *info = tvb::ir::ModelRegistry::instance().find_by_name(mname);
  if (!cat || !info || info->n_svar < 2) return nil;

  const int G = std::clamp<int>(gridN, 8, 64);
  const int n_grid = G * G;
  const int M = std::max(1, info->n_modes);
  const int sx_idx = std::clamp<int>(xVar, 0, info->n_svar - 1);
  const int sy_idx = std::clamp<int>(yVar, 0, info->n_svar - 1);

  std::vector<float> param_vals(static_cast<size_t>(info->n_parm), 0.0f);
  for (size_t p = 0; p < info->parm_names.size() && p < param_vals.size(); ++p) {
    float val = 0.0f;
    for (const auto &mp : cat->params) {
      if (mp.name == info->parm_names[p]) { val = static_cast<float>(mp.default_val); break; }
    }
    NSNumber *overrideNum = params[TVBToNS(info->parm_names[p])];
    if (overrideNum) val = overrideNum.floatValue;
    param_vals[p] = val;
  }

  std::vector<float> extra_svars(static_cast<size_t>(info->n_svar), 0.0f);
  for (int sv = 0; sv < info->n_svar; ++sv) {
    if (sv < static_cast<int>(cat->svar_lo.size()) && sv < static_cast<int>(cat->svar_hi.size())) {
      extra_svars[static_cast<size_t>(sv)] =
          static_cast<float>(0.5 * (cat->svar_lo[static_cast<size_t>(sv)] + cat->svar_hi[static_cast<size_t>(sv)]));
    }
  }

  const double dx_grid = (xMax - xMin) / static_cast<double>(G - 1);
  const double dy_grid = (yMax - yMin) / static_cast<double>(G - 1);
  std::vector<float> x_buf(static_cast<size_t>(info->n_svar * n_grid * M), 0.0f);
  std::vector<float> c_buf(static_cast<size_t>(std::max(1, info->n_cvar) * n_grid * M),
                           static_cast<float>(couplingDrive));
  std::vector<float> p_buf(static_cast<size_t>(n_grid * info->n_parm), 0.0f);
  std::vector<float> dx_buf(static_cast<size_t>(info->n_svar * n_grid * M), 0.0f);

  for (int n = 0; n < n_grid; ++n) {
    for (int p = 0; p < info->n_parm; ++p) {
      p_buf[static_cast<size_t>(n * info->n_parm + p)] = param_vals[static_cast<size_t>(p)];
    }
  }
  for (int sv = 0; sv < info->n_svar; ++sv) {
    for (int j = 0; j < G; ++j) {
      for (int i = 0; i < G; ++i) {
        const int node = j * G + i;
        float val = extra_svars[static_cast<size_t>(sv)];
        if (sv == sx_idx) val = static_cast<float>(xMin + i * dx_grid);
        if (sv == sy_idx) val = static_cast<float>(yMin + j * dy_grid);
        for (int m = 0; m < M; ++m) {
          x_buf[static_cast<size_t>((sv * n_grid + node) * M + m)] = val;
        }
      }
    }
  }

  const float *derived_ptr = cat->default_derived.empty() ? nullptr : cat->default_derived.data();
  tvb::dispatch_dfun_isa_with_isa<1>(
      tvb::resolve_executor_isa(), info->id, n_grid, M, info->n_parm, info->n_svar, info->n_cvar,
      x_buf.data(), c_buf.data(), p_buf.data(), derived_ptr, nullptr, 0, dx_buf.data());

  NSMutableArray<NSNumber *> *fxArr = [NSMutableArray arrayWithCapacity:static_cast<NSUInteger>(n_grid)];
  NSMutableArray<NSNumber *> *fyArr = [NSMutableArray arrayWithCapacity:static_cast<NSUInteger>(n_grid)];
  for (int n = 0; n < n_grid; ++n) {
    const float fxv = dx_buf[static_cast<size_t>((sx_idx * n_grid + n) * M)];
    const float fyv = dx_buf[static_cast<size_t>((sy_idx * n_grid + n) * M)];
    [fxArr addObject:@(std::isfinite(fxv) ? fxv : 0.0f)];
    [fyArr addObject:@(std::isfinite(fyv) ? fyv : 0.0f)];
  }

  TVBPhasePlaneField *field = [TVBPhasePlaneField new];
  field.gridN = G;
  field.xMin = xMin;
  field.xMax = xMax;
  field.yMin = yMin;
  field.yMax = yMax;
  field.fx = fxArr;
  field.fy = fyArr;
  return field;
  TVB_CATCH_RETURN(nil)
}

- (NSArray<NSNumber *> *)integratePhasePlaneOrbitForModel:(NSString *)modelName
                                                   params:(NSDictionary<NSString *, NSNumber *> *)params
                                                     xVar:(int32_t)xVar
                                                     yVar:(int32_t)yVar
                                                       x0:(double)x0
                                                       y0:(double)y0
                                                       dt:(double)dt
                                                    steps:(int32_t)steps
                                            couplingDrive:(double)couplingDrive {
  TVB_TRY
  const std::string mname = TVBFromNS(modelName);
  const auto *cat = TVBFindCatalogModel(mname);
  const auto *info = tvb::ir::ModelRegistry::instance().find_by_name(mname);
  if (!cat || !info || info->n_svar < 2) return @[];

  const int M = std::max(1, info->n_modes);
  const int sx_idx = std::clamp<int>(xVar, 0, info->n_svar - 1);
  const int sy_idx = std::clamp<int>(yVar, 0, info->n_svar - 1);
  const int n_steps = std::clamp<int>(steps, 10, 4000);

  std::vector<float> param_vals(static_cast<size_t>(info->n_parm), 0.0f);
  for (size_t p = 0; p < info->parm_names.size() && p < param_vals.size(); ++p) {
    float val = 0.0f;
    for (const auto &mp : cat->params) {
      if (mp.name == info->parm_names[p]) { val = static_cast<float>(mp.default_val); break; }
    }
    NSNumber *overrideNum = params[TVBToNS(info->parm_names[p])];
    if (overrideNum) val = overrideNum.floatValue;
    param_vals[p] = val;
  }

  std::vector<float> sx(static_cast<size_t>(info->n_svar), 0.0f);
  for (int sv = 0; sv < info->n_svar; ++sv) {
    if (sv < static_cast<int>(cat->svar_lo.size()) && sv < static_cast<int>(cat->svar_hi.size())) {
      sx[static_cast<size_t>(sv)] =
          static_cast<float>(0.5 * (cat->svar_lo[static_cast<size_t>(sv)] + cat->svar_hi[static_cast<size_t>(sv)]));
    }
  }
  sx[static_cast<size_t>(sx_idx)] = static_cast<float>(x0);
  sx[static_cast<size_t>(sy_idx)] = static_cast<float>(y0);

  std::vector<float> single_x(static_cast<size_t>(info->n_svar * M), 0.0f);
  std::vector<float> single_c(static_cast<size_t>(std::max(1, info->n_cvar) * M),
                              static_cast<float>(couplingDrive));
  std::vector<float> single_dx(static_cast<size_t>(info->n_svar * M), 0.0f);
  const float *derived_ptr = cat->default_derived.empty() ? nullptr : cat->default_derived.data();
  const tvb::IsaKind isa = tvb::resolve_executor_isa();

  NSMutableArray<NSNumber *> *pts = [NSMutableArray arrayWithCapacity:static_cast<NSUInteger>(n_steps * 2)];
  for (int st = 0; st < n_steps; ++st) {
    const double curx = static_cast<double>(sx[static_cast<size_t>(sx_idx)]);
    const double cury = static_cast<double>(sx[static_cast<size_t>(sy_idx)]);
    if (!std::isfinite(curx) || !std::isfinite(cury) || std::fabs(curx) > 1e5 || std::fabs(cury) > 1e5) break;
    [pts addObject:@(curx)];
    [pts addObject:@(cury)];
    for (int sv = 0; sv < info->n_svar; ++sv) {
      for (int m = 0; m < M; ++m) single_x[static_cast<size_t>(sv * M + m)] = sx[static_cast<size_t>(sv)];
    }
    tvb::dispatch_dfun_isa_with_isa<1>(
        isa, info->id, 1, M, info->n_parm, info->n_svar, info->n_cvar,
        single_x.data(), single_c.data(), param_vals.data(), derived_ptr, nullptr, 0, single_dx.data());
    for (int sv = 0; sv < info->n_svar; ++sv) {
      sx[static_cast<size_t>(sv)] += static_cast<float>(dt) * single_dx[static_cast<size_t>(sv * M)];
    }
  }
  return pts;
  TVB_CATCH_RETURN(@[])
}

// MARK: - Compute & Queue Jobs

- (BOOL)launchSimulationInProject:(int64_t)projectId
                       mosaicJSON:(NSString *)mosaicJSON
                  connectivityGid:(NSString *)connGid
                       surfaceGid:(nullable NSString *)surfaceGid
                 regionMappingGid:(nullable NSString *)regionMappingGid {
  TVB_TRY
  auto mosaic = tvb_gui::MosaicConfigData::from_json_spec(TVBFromNS(mosaicJSON));
  auto conn = _dao->load_connectivity(TVBFromNS(connGid));
  if (!conn) return NO;
  std::optional<tvb_gui::SurfaceData> surf;
  std::optional<tvb_gui::RegionMappingData> rm;
  std::optional<tvb_gui::ProjectionMatrixData> proj;
  std::optional<tvb_gui::SensorsData> sensors;
  if (surfaceGid && surfaceGid.length > 0) surf = _dao->load_surface(TVBFromNS(surfaceGid));
  if (regionMappingGid && regionMappingGid.length > 0) rm = _dao->load_region_mapping(TVBFromNS(regionMappingGid));
  for (const auto &mon : mosaic.monitors) {
    if (!proj && !mon.projection_gid.is_null()) proj = _dao->load_projection(mon.projection_gid.str());
    if (!sensors && !mon.sensors_gid.is_null()) sensors = _dao->load_sensors(mon.sensors_gid.str());
  }

  return _jobs->launch_single_simulation(
      *_dao, projectId, mosaic, *conn,
      surf ? &(*surf) : nullptr, rm ? &(*rm) : nullptr,
      proj ? &(*proj) : nullptr, sensors ? &(*sensors) : nullptr,
      {conn->gid.str()});
  TVB_CATCH_RETURN(NO)
}

- (BOOL)launchParameterSweepInProject:(int64_t)projectId
                           mosaicJSON:(NSString *)mosaicJSON
                      connectivityGid:(NSString *)connGid
                             axesJSON:(NSString *)axesJSON
                           maxThreads:(int32_t)maxThreads
                       checkpointPath:(nullable NSString *)checkpointPath {
  TVB_TRY
  auto mosaic = tvb_gui::MosaicConfigData::from_json_spec(TVBFromNS(mosaicJSON));
  auto conn = _dao->load_connectivity(TVBFromNS(connGid));
  if (!conn) return NO;

  const auto avail = mosaic.available_sweep_params();
  const auto j = json::parse(TVBFromNS(axesJSON));
  if (!j.is_array() || j.empty()) return NO;

  tvb_gui::app::SweepJobSpec spec;
  spec.mosaic = std::move(mosaic);
  spec.conn = std::move(*conn);
  spec.n_threads = std::max(0, static_cast<int>(maxThreads));
  spec.checkpoint_path = TVBFromNS(checkpointPath);
  spec.inputs = {spec.conn.gid.str()};

  for (const auto &axj : j) {
    const std::string key = axj.value("key", "");
    const double lo = axj.value("lo", 0.0);
    const double hi = axj.value("hi", 1.0);
    const int n_steps = std::clamp<int>(axj.value("steps", 4), 2, 32);

    const tvb_gui::SweepTargetInfo *found = nullptr;
    for (const auto &t : avail) {
      if (t.key == key) { found = &t; break; }
    }
    if (!found) continue;

    tvb_gui::PseSweepAxis axis;
    axis.name = key;
    axis.values.reserve(static_cast<size_t>(n_steps));
    for (int i = 0; i < n_steps; ++i) {
      const double frac = (n_steps == 1) ? 0.0 : static_cast<double>(i) / static_cast<double>(n_steps - 1);
      axis.values.push_back(lo + frac * (hi - lo));
    }
    spec.axes.push_back(std::move(axis));
    spec.axis_targets.push_back(*found);
  }
  if (spec.axes.empty()) return NO;
  return _jobs->launch_parameter_sweep(*_dao, projectId, std::move(spec));
  TVB_CATCH_RETURN(NO)
}

- (BOOL)launchMonteCarloBankInProject:(int64_t)projectId
                           mosaicJSON:(NSString *)mosaicJSON
                      connectivityGid:(NSString *)connGid
                           configJSON:(NSString *)configJSON
                           maxThreads:(int32_t)maxThreads {
  TVB_TRY
  auto mosaic = tvb_gui::MosaicConfigData::from_json_spec(TVBFromNS(mosaicJSON));
  auto conn = _dao->load_connectivity(TVBFromNS(connGid));
  if (!conn) return NO;
  const auto avail = mosaic.available_sweep_params();
  const auto cfg = json::parse(TVBFromNS(configJSON));

  tvb_gui::app::MonteCarloJobSpec spec;
  spec.mosaic = std::move(mosaic);
  spec.conn = std::move(*conn);
  spec.n_sims = std::clamp<int64_t>(cfg.value("n_sims", 64), 16, 4096);
  spec.burn_in_ms = std::max(0.0, cfg.value("burn_in_ms", 100.0));
  spec.master_seed = cfg.value("seed", 42u);
  spec.n_threads = std::max(0, static_cast<int>(maxThreads));
  spec.inputs = {spec.conn.gid.str()};

  if (cfg.contains("features") && cfg["features"].is_array()) {
    for (const auto &f : cfg["features"]) spec.feature_names.push_back(f.get<std::string>());
  }
  if (spec.feature_names.empty()) {
    spec.feature_names = {"mean", "std", "rms", "dominant_freq"};
  }

  if (cfg.contains("priors") && cfg["priors"].is_array()) {
    for (const auto &pj : cfg["priors"]) {
      const std::string key = pj.value("key", "");
      const tvb_gui::SweepTargetInfo *found = nullptr;
      for (const auto &t : avail) {
        if (t.key == key) { found = &t; break; }
      }
      if (!found) continue;
      const std::string kind = pj.value("kind", "uniform");
      const double a = pj.value("lo", found->domain.lo);
      const double b = pj.value("hi", found->domain.hi);

      tvb::infer::PriorSpec1D sp;
      if (kind == "normal") {
        const double mu = 0.5 * (a + b);
        const double sd = std::max(1e-4, 0.25 * std::fabs(b - a));
        sp = tvb::infer::PriorSpec1D::normal(mu, sd, key);
      } else if (kind == "truncated_normal") {
        const double mu = 0.5 * (a + b);
        const double sd = std::max(1e-4, 0.25 * std::fabs(b - a));
        sp = tvb::infer::PriorSpec1D::truncated_normal(mu, sd, std::min(a, b), std::max(a, b), key);
      } else {
        sp = tvb::infer::PriorSpec1D::box_uniform(std::min(a, b), std::max(a, b), key);
      }
      spec.prior.dims.push_back(std::move(sp));

      tvb::infer::McOverrideTarget tgt;
      tgt.target = found->target;
      tgt.target_idx = found->target_idx;
      tgt.param_idx = found->param_idx;
      tgt.node_idx = found->node_idx;
      tgt.stim_idx = found->stim_idx;
      spec.targets.push_back(tgt);
      spec.param_names.push_back(key);
    }
  }
  if (spec.prior.dims.empty()) return NO;

  spec.feature_config_json = TVBJsonDump(json({
      {"feature_names", spec.feature_names},
      {"burn_in_ms", spec.burn_in_ms},
      {"spatial_reduction", "MeanStd"},
  }));
  return _jobs->launch_monte_carlo_bank(*_dao, projectId, std::move(spec));
  TVB_CATCH_RETURN(NO)
}

- (BOOL)launchCdeTrainingInProject:(int64_t)projectId
                           bankGid:(NSString *)bankGid
                     estimatorKind:(NSString *)estimatorKind
                            epochs:(int32_t)epochs
                         hiddenDim:(int32_t)hiddenDim {
  TVB_TRY
  auto bank = _dao->load_simulation_bank(TVBFromNS(bankGid));
  if (!bank) return NO;

  tvb_gui::app::TrainPosteriorJobSpec spec;
  spec.bank = std::move(*bank);
  const std::string kind = TVBFromNS(estimatorKind);
  if (kind == "MDN") {
    spec.cde_kind = tvb::cde::CdeKind::MDN;
    spec.estimator_name = "MDN";
  } else if (kind == "MAF") {
    spec.cde_kind = tvb::cde::CdeKind::MAF;
    spec.estimator_name = "MAF";
  } else {
    spec.cde_kind = tvb::cde::CdeKind::NSF;
    spec.estimator_name = "NSF";
  }
  const int hd = std::clamp<int>(hiddenDim, 16, 256);
  spec.est_params.n_blocks = 3;
  spec.est_params.n_bins = 6;
  spec.est_params.hidden_dims = {hd, hd};
  spec.est_params.ensemble_size = 1;
  spec.train_cfg.hidden_dims = {hd, hd};
  spec.train_cfg.n_epochs = std::clamp<int>(epochs, 10, 500);
  spec.train_cfg.learning_rate = 1e-3;
  spec.train_cfg.batch_size = std::min(64, std::max(8, static_cast<int>(spec.bank.n_valid / 2)));
  spec.inputs = {spec.bank.gid.str()};
  return _jobs->launch_cde_training(*_dao, projectId, std::move(spec));
  TVB_CATCH_RETURN(NO)
}

- (BOOL)launchCalibrationInProject:(int64_t)projectId
                      posteriorGid:(NSString *)posteriorGid
                           bankGid:(NSString *)bankGid
                              nCal:(int32_t)nCal
                      nPostSamples:(int32_t)nPostSamples {
  TVB_TRY
  auto post = _dao->load_posterior(TVBFromNS(posteriorGid));
  auto bank = _dao->load_simulation_bank(TVBFromNS(bankGid));
  if (!post || !bank) return NO;

  tvb_gui::app::CalibrationJobSpec spec;
  spec.posterior = std::move(*post);
  spec.heldout_or_bank = std::move(*bank);
  spec.n_cal = std::clamp<int64_t>(nCal, 8, 512);
  spec.n_post_samples = std::clamp<int64_t>(nPostSamples, 50, 2000);
  spec.inputs = {spec.posterior.gid.str(), spec.heldout_or_bank.gid.str()};
  return _jobs->launch_calibration(*_dao, projectId, std::move(spec));
  TVB_CATCH_RETURN(NO)
}

- (BOOL)launchInferenceInProject:(int64_t)projectId
                    posteriorGid:(NSString *)posteriorGid
                 obsTimeseriesGid:(nullable NSString *)obsTimeseriesGid
                         bankGid:(nullable NSString *)bankGid
                        nSamples:(int32_t)nSamples {
  TVB_TRY
  auto post = _dao->load_posterior(TVBFromNS(posteriorGid));
  if (!post || !post->ensure_hydrated()) return NO;
  const int expected_f = post->runtime_posterior->feature_dim();

  tvb_gui::app::InferenceJobSpec spec;
  spec.posterior = std::move(*post);
  spec.n_samples = std::clamp<int64_t>(nSamples, 100, 10000);
  spec.inputs = {spec.posterior.gid.str()};

  // Prefer extracting features from selected observation TimeSeries if compatible; otherwise use bank row 0.
  bool have_obs = false;
  if (obsTimeseriesGid && obsTimeseriesGid.length > 0) {
    if (auto ts = _dao->load_timeseries(TVBFromNS(obsTimeseriesGid))) {
      try {
        std::vector<std::string> feat_names = spec.posterior.feature_names;
        double burn_in_ms = 0.0;
        if (!spec.posterior.feature_config_json.empty()) {
          auto fcfg = json::parse(spec.posterior.feature_config_json);
          if (fcfg.contains("feature_names") && fcfg["feature_names"].is_array()) {
            feat_names.clear();
            for (const auto &fn : fcfg["feature_names"]) feat_names.push_back(fn.get<std::string>());
          }
          burn_in_ms = fcfg.value("burn_in_ms", 0.0);
        }
        const int64_t T = ts->shape[0];
        if (T >= 1) {
          const int64_t V = std::max<int64_t>(1, ts->shape[1]);
          const int64_t S = std::max<int64_t>(1, ts->shape[2]);
          const int64_t M = std::max<int64_t>(1, ts->shape[3]);
          const int64_t raw_t0 = static_cast<int64_t>(burn_in_ms / std::max(1e-6, ts->sample_period));
          const int64_t t0 = std::clamp<int64_t>(raw_t0, 0, T - 1);
          const int64_t t_len = std::max<int64_t>(1, T - t0);
          std::vector<double> series(static_cast<size_t>(S * t_len), 0.0);
          for (int64_t s = 0; s < S; ++s) {
            for (int64_t t = 0; t < t_len; ++t) {
              const size_t idx = static_cast<size_t>(((t0 + t) * V * S + s) * M);
              series[static_cast<size_t>(s * t_len + t)] = (idx < ts->data.size()) ? static_cast<double>(ts->data[idx]) : 0.0;
            }
          }
          tvb::FeatureParams fparams;
          fparams.fs = 1000.0 / std::max(1e-6, ts->sample_period);
          auto feats = tvb::compute_batch_features(
              series.data(), static_cast<int>(S), static_cast<int>(t_len), feat_names, fparams);
          std::vector<double> reduced;
          for (const auto &fo : feats) {
            double sum = 0.0, sq = 0.0;
            int cnt = 0;
            for (double v : fo.data) {
              if (std::isfinite(v)) { sum += v; sq += v * v; ++cnt; }
            }
            const double mean = (cnt > 0) ? (sum / cnt) : 0.0;
            const double var = (cnt > 0) ? std::max(0.0, sq / cnt - mean * mean) : 0.0;
            reduced.push_back(mean);
            reduced.push_back(std::sqrt(var));
          }
          if (static_cast<int>(reduced.size()) == expected_f) {
            spec.x_obs = std::move(reduced);
            spec.inputs.push_back(ts->gid.str());
            have_obs = true;
          }
        }
      } catch (...) {
      }
    }
  }

  if (!have_obs && bankGid && bankGid.length > 0) {
    if (auto bank = _dao->load_simulation_bank(TVBFromNS(bankGid))) {
      if (bank->n_valid > 0 && bank->feature_dim == expected_f) {
        spec.x_obs.resize(static_cast<size_t>(expected_f));
        for (int f = 0; f < expected_f; ++f) spec.x_obs[static_cast<size_t>(f)] = bank->features[static_cast<size_t>(f)];
        spec.ground_truth_theta.resize(static_cast<size_t>(bank->param_dim));
        for (int64_t d = 0; d < bank->param_dim; ++d) {
          spec.ground_truth_theta[static_cast<size_t>(d)] = bank->theta[static_cast<size_t>(d)];
        }
        have_obs = true;
      }
    }
  }
  if (!have_obs) return NO;
  return _jobs->launch_inference(*_dao, projectId, std::move(spec));
  TVB_CATCH_RETURN(NO)
}

- (BOOL)launchAnalyzerInProject:(int64_t)projectId
                   analyzerKind:(int32_t)analyzerKind
                      sourceGid:(NSString *)sourceGid
                  windowSamples:(int32_t)windowSamples
                    stepSamples:(int32_t)stepSamples
                         maxLag:(int32_t)maxLag {
  TVB_TRY
  const std::string gid = TVBFromNS(sourceGid);
  const char *names[9] = {
      "Pearson FC", "FCD Dynamics", "Cross-Correlation", "Fourier PSD",
      "Coherence", "Wavelet CWT", "PCA Modes", "Graph Metrics", "Multiscale Entropy"};
  const int kind = std::clamp<int>(analyzerKind, 0, 8);
  std::string title = std::string("Analyze ") + names[kind];

  auto *daoPtr = _dao.get();
  return _jobs->launch_generic_task(
      tvb_gui::app::JobKind::Analyzer,
      title,
      [daoPtr, projectId, kind, gid, windowSamples, stepSamples, maxLag](
          const std::atomic<bool> &cancel) -> tvb_gui::app::JobCompletionEvent {
        tvb_gui::app::JobCompletionEvent ev;
        ev.kind = tvb_gui::app::JobKind::Analyzer;
        ev.project_id = projectId;
        ev.title = "Analyzer";
        try {
          if (cancel.load()) { ev.cancelled = true; return ev; }

          tvb_gui::MatrixAnalysisData mat;
          if (kind == 7) {
            auto conn = daoPtr->load_connectivity(gid);
            if (!conn) { ev.message = "Connectivity not found."; return ev; }
            mat = tvb_gui::analyzers::compute_graph_metrics(*conn);
          } else {
            auto ts = daoPtr->load_timeseries(gid);
            if (!ts) { ev.message = "TimeSeries not found."; return ev; }
            switch (kind) {
              case 0: mat = tvb_gui::analyzers::compute_pearson_fc(*ts); break;
              case 1: mat = tvb_gui::analyzers::compute_fcd(*ts, std::max(4, windowSamples), std::max(1, stepSamples)); break;
              case 2: mat = tvb_gui::analyzers::compute_cross_correlation(*ts, std::max(2, maxLag)); break;
              case 3: mat = tvb_gui::analyzers::compute_fourier_spectrum(*ts); break;
              case 4: mat = tvb_gui::analyzers::compute_coherence_spectrum(*ts); break;
              case 5: mat = tvb_gui::analyzers::compute_wavelet_scalogram(*ts); break;
              case 6: mat = tvb_gui::analyzers::compute_pca(*ts); break;
              default: mat = tvb_gui::analyzers::compute_mse(*ts); break;
            }
          }
          const int64_t op_id = daoPtr->register_operation(projectId, mat.analysis_kind, "4-FINISHED", {gid});
          std::string err;
          if (daoPtr->store_matrix_analysis(projectId, mat, op_id, {gid}, &err)) {
            ev.success = true;
            ev.created_gids.push_back(mat.gid.str());
            ev.created_types.push_back(mat.type_name());
            ev.message = "Saved " + mat.title;
          } else {
            ev.message = err.empty() ? "Failed saving analysis." : err;
          }
        } catch (const std::exception &ex) {
          ev.success = false;
          ev.message = std::string("Analyzer error: ") + ex.what();
        } catch (...) {
          ev.success = false;
          ev.message = "Analyzer failed with an unexpected error.";
        }
        return ev;
      },
      1.0, title, projectId);
  TVB_CATCH_RETURN(NO)
}

// MARK: - Queue Control & Telemetry

- (TVBQueueSnapshot *)queueSnapshot {
  TVB_TRY
  const auto snap = _jobs->queue_snapshot();
  TVBQueueSnapshot *out = [TVBQueueSnapshot new];
  out.hasActive = snap.has_active;
  out.activeId = snap.active_id;
  out.activeBadge = TVBToNS(tvb_gui::app::job_kind_badge(snap.active_kind));
  out.activeTitle = TVBToNS(snap.active_title);
  out.activeStatus = TVBToNS(snap.active_status);
  out.activeProgress01 = snap.active_progress_01;
  out.activeElapsedSeconds = snap.active_elapsed_s;
  out.activeEtaSeconds = snap.active_eta_s;
  out.totalEtaSeconds = snap.total_eta_s;
  out.totalEtaPartial = snap.total_eta_partial;
  out.sessionCompletedCount = snap.session_completed_count;
  out.sessionFailedCount = snap.session_failed_count;

  NSMutableArray<TVBQueuedJobItem *> *qArr = [NSMutableArray arrayWithCapacity:snap.queued.size()];
  for (const auto &q : snap.queued) {
    TVBQueuedJobItem *qi = [TVBQueuedJobItem new];
    qi.jobId = q.id;
    qi.projectId = q.project_id;
    qi.badge = TVBToNS(tvb_gui::app::job_kind_badge(q.kind));
    qi.title = TVBToNS(q.title);
    qi.estDurationSeconds = q.est_duration_s;
    [qArr addObject:qi];
  }
  out.queued = qArr;

  NSMutableArray<TVBCompletedJobItem *> *hArr = [NSMutableArray arrayWithCapacity:snap.recent_history.size()];
  for (const auto &h : snap.recent_history) {
    TVBCompletedJobItem *hi = [TVBCompletedJobItem new];
    hi.jobId = h.id;
    hi.badge = TVBToNS(tvb_gui::app::job_kind_badge(h.kind));
    hi.title = TVBToNS(h.title);
    hi.message = TVBToNS(h.message);
    hi.success = h.success;
    hi.cancelled = h.cancelled;
    hi.durationSeconds = h.duration_seconds;
    [hArr addObject:hi];
  }
  out.recentHistory = hArr;
  return out;
  TVB_CATCH_RETURN(TVBEmptyQueueSnapshot())
}

- (NSArray<TVBJobCompletionItem *> *)pollCompletedEvents {
  TVB_TRY
  auto evs = _jobs->poll_completed();
  NSMutableArray<TVBJobCompletionItem *> *out = [NSMutableArray arrayWithCapacity:evs.size()];
  for (const auto &e : evs) {
    TVBJobCompletionItem *it = [TVBJobCompletionItem new];
    it.jobId = e.job_id;
    it.projectId = e.project_id;
    it.success = e.success;
    it.cancelled = e.cancelled;
    it.title = TVBToNS(e.title);
    it.message = TVBToNS(e.message);
    NSMutableArray<NSString *> *gids = [NSMutableArray arrayWithCapacity:e.created_gids.size()];
    for (const auto &g : e.created_gids) [gids addObject:TVBToNS(g)];
    it.createdGids = gids;
    NSMutableArray<NSString *> *types = [NSMutableArray arrayWithCapacity:e.created_types.size()];
    for (const auto &t : e.created_types) [types addObject:TVBToNS(t)];
    it.createdTypes = types;
    [out addObject:it];
  }
  return out;
  TVB_CATCH_RETURN(@[])
}

- (NSArray<TVBQueueNoticeItem *> *)pollNotices {
  TVB_TRY
  auto ns = _jobs->poll_notices();
  NSMutableArray<TVBQueueNoticeItem *> *out = [NSMutableArray arrayWithCapacity:ns.size()];
  for (const auto &n : ns) {
    TVBQueueNoticeItem *it = [TVBQueueNoticeItem new];
    it.severity = static_cast<int32_t>(n.severity);
    it.title = TVBToNS(n.title);
    it.body = TVBToNS(n.body);
    it.worthyOfNotification = n.desktop_worthy;
    [out addObject:it];
  }
  return out;
  TVB_CATCH_RETURN(@[])
}

- (void)cancelActiveJob { TVB_TRY _jobs->request_cancel(); TVB_CATCH_VOID }
- (BOOL)cancelQueuedJob:(uint64_t)jobId { TVB_TRY return _jobs->cancel_queued_job(jobId); TVB_CATCH_RETURN(NO) }
- (BOOL)moveQueuedJob:(uint64_t)jobId delta:(int32_t)delta { TVB_TRY return _jobs->move_queued_job(jobId, delta); TVB_CATCH_RETURN(NO) }
- (NSUInteger)clearQueuedJobs { TVB_TRY return static_cast<NSUInteger>(_jobs->clear_queued()); TVB_CATCH_RETURN(0) }
- (void)cancelAllJobs { TVB_TRY _jobs->cancel_all(); TVB_CATCH_VOID }
- (void)clearJobHistory { TVB_TRY _jobs->clear_history(); TVB_CATCH_VOID }

- (TVBResourceSnapshot *)resourceSnapshotForProject:(int64_t)projectId {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  uint64_t projBytes = 0;
  for (const auto &s : _dao->list_project_summaries()) {
    if (s.project.id == projectId) { projBytes = static_cast<uint64_t>(std::max<int64_t>(0, s.disk_bytes)); break; }
  }
  _resMon->tick(0, projBytes, _dao->total_tracked_disk_bytes(), _dao->storage_root());
  const auto &s = _resMon->snapshot();

  TVBResourceSnapshot *out = [TVBResourceSnapshot new];
  out.procCpuPercent = s.proc_cpu_pct;
  out.logicalCores = s.logical_cores;
  out.procRssBytes = s.proc_rss_bytes;
  out.totalMemoryBytes = s.sys_ram_total_bytes;
#if TARGET_OS_IPHONE
  uint64_t avail = static_cast<uint64_t>(os_proc_available_memory());
  if (avail == 0 && s.sys_ram_total_bytes > s.sys_ram_used_bytes) {
    avail = s.sys_ram_total_bytes - s.sys_ram_used_bytes;
  }
  out.availableMemoryBytes = avail;
#else
  out.availableMemoryBytes = (s.sys_ram_total_bytes > s.sys_ram_used_bytes)
                                 ? (s.sys_ram_total_bytes - s.sys_ram_used_bytes)
                                 : 0;
#endif
  out.activeProjectDiskBytes = s.active_project_disk_bytes;
  out.totalTvbDiskBytes = s.total_tvb_disk_bytes;
  out.volumeFreeBytes = s.volume_free_bytes;
  return out;
  TVB_CATCH_RETURN([TVBResourceSnapshot new])
}

// MARK: - 3D Metal Brain Mesh & Picking

- (TVBBrainMeshPayload *)buildBrainMeshWithSurfaceGid:(nullable NSString *)surfaceGid
                                     regionMappingGid:(nullable NSString *)regionMappingGid
                                      connectivityGid:(nullable NSString *)connectivityGid
                                           sensorsGid:(nullable NSString *)sensorsGid
                                            tractsGid:(nullable NSString *)tractsGid
                                        timeseriesGid:(nullable NSString *)timeseriesGid
                                         scalarMapGid:(nullable NSString *)scalarMapGid
                                          overlayMode:(nullable NSString *)overlayMode
                                            scalarRow:(NSInteger)scalarRow
                                           mosaicJSON:(nullable NSString *)mosaicJSON
                                                 mode:(int32_t)mode
                                     splitHemispheres:(BOOL)splitHemispheres
                                            showEdges:(BOOL)showEdges
                                    showRegionBorders:(BOOL)showRegionBorders
                                        edgeThreshold:(float)edgeThreshold
                                            timeIndex:(int32_t)timeIndex
                                        stateVarIndex:(int32_t)stateVarIndex
                                       selectedRegion:(int32_t)selectedRegion {
  TVB_TRY
  std::lock_guard<std::mutex> lk(_meshMutex);

  auto loadOrClear = [&](const std::string &gid, auto &slot, auto loader) {
    if (gid.empty()) {
      slot.reset();
    } else if (!slot || slot->gid.str() != gid) {
      slot = loader(gid);
    }
  };

  std::string om = TVBFromNS(overlayMode);
  if (om.empty()) om = "Auto";
  const bool suppressTs = (om == "Parcellation" || om == "ScalarMap");

  loadOrClear(TVBFromNS(surfaceGid), _cachedSurface, [&](const std::string &g) { return _dao->load_surface(g); });
  loadOrClear(TVBFromNS(regionMappingGid), _cachedRm, [&](const std::string &g) { return _dao->load_region_mapping(g); });
  loadOrClear(TVBFromNS(connectivityGid), _cachedConn, [&](const std::string &g) { return _dao->load_connectivity(g); });
  loadOrClear(TVBFromNS(sensorsGid), _cachedSensors, [&](const std::string &g) { return _dao->load_sensors(g); });
  loadOrClear(TVBFromNS(tractsGid), _cachedTracts, [&](const std::string &g) { return _dao->load_tracts(g); });
  if (suppressTs) {
    _cachedTs.reset();
  } else {
    loadOrClear(TVBFromNS(timeseriesGid), _cachedTs, [&](const std::string &g) { return _dao->load_timeseries(g); });
  }

  _scalarSlice.clear();
  _scalarLabel.clear();
  const std::string smGid = TVBFromNS(scalarMapGid);
  if (om != "Parcellation" && (om == "ScalarMap" || om == "Auto") && !smGid.empty()) {
    loadOrClear(smGid, _cachedScalar, [&](const std::string &g) { return _dao->load_matrix_analysis(g); });
    if (_cachedScalar && !_cachedScalar->array_data.empty()) {
      int rows = 1;
      int cols = static_cast<int>(_cachedScalar->array_data.size());
      if (_cachedScalar->shape.size() >= 2 && _cachedScalar->shape[0] > 0 && _cachedScalar->shape[1] > 0) {
        rows = static_cast<int>(_cachedScalar->shape[0]);
        cols = static_cast<int>(_cachedScalar->shape[1]);
      }
      const int rr = std::clamp<int>(static_cast<int>(scalarRow), 0, rows - 1);
      _scalarSlice.resize(static_cast<size_t>(cols));
      for (int c = 0; c < cols; ++c) {
        const size_t idx = static_cast<size_t>(rr) * static_cast<size_t>(cols) + static_cast<size_t>(c);
        _scalarSlice[static_cast<size_t>(c)] =
            (idx < _cachedScalar->array_data.size() && std::isfinite(_cachedScalar->array_data[idx]))
                ? static_cast<float>(_cachedScalar->array_data[idx])
                : 0.0f;
      }
      _scalarLabel = (static_cast<size_t>(rr) < _cachedScalar->labels.size() &&
                      !_cachedScalar->labels[static_cast<size_t>(rr)].empty())
                         ? _cachedScalar->labels[static_cast<size_t>(rr)]
                         : _cachedScalar->analysis_kind;
    }
  } else {
    _cachedScalar.reset();
  }

  if (mosaicJSON && mosaicJSON.length > 0) {
    try { _cachedMosaic = tvb_gui::MosaicConfigData::from_json_spec(TVBFromNS(mosaicJSON)); }
    catch (...) { _cachedMosaic.reset(); }
  } else {
    _cachedMosaic.reset();
  }

  tvb_gui::viz::BrainMeshScene scene;
  scene.surface = _cachedSurface ? &(*_cachedSurface) : nullptr;
  scene.region_mapping = _cachedRm ? &(*_cachedRm) : nullptr;
  scene.connectivity = _cachedConn ? &(*_cachedConn) : nullptr;
  scene.sensors = _cachedSensors ? &(*_cachedSensors) : nullptr;
  scene.tracts = _cachedTracts ? &(*_cachedTracts) : nullptr;
  scene.timeseries = (!suppressTs && _cachedTs) ? &(*_cachedTs) : nullptr;
  scene.mosaic = _cachedMosaic ? &(*_cachedMosaic) : nullptr;
  scene.scalar_overlay = _scalarSlice.empty() ? nullptr : &_scalarSlice;

  _cachedMeshOpt.mode = static_cast<tvb_gui::viz::BrainMeshMode>(std::clamp<int>(mode, 0, 3));
  _cachedMeshOpt.split_hemispheres = splitHemispheres;
  _cachedMeshOpt.show_edges = showEdges;
  _cachedMeshOpt.show_region_borders = showRegionBorders;
  _cachedMeshOpt.edge_threshold_norm = edgeThreshold;
  _cachedMeshOpt.scrub_time_idx = timeIndex;
  _cachedMeshOpt.state_var_idx = stateVarIndex;
  _cachedMeshOpt.selected_region = selectedRegion;

  tvb_gui::viz::build_brain_mesh(scene, _cachedMeshOpt, _cachedMeshOut);

  TVBBrainMeshPayload *payload = [TVBBrainMeshPayload new];
  payload.triVerticesData = [NSData dataWithBytes:_cachedMeshOut.tri_vertices.data()
                                           length:_cachedMeshOut.tri_vertices.size() * sizeof(float)];
  payload.triIndicesData = [NSData dataWithBytes:_cachedMeshOut.tri_indices.data()
                                          length:_cachedMeshOut.tri_indices.size() * sizeof(uint32_t)];
  payload.lineVerticesData = [NSData dataWithBytes:_cachedMeshOut.line_vertices.data()
                                            length:_cachedMeshOut.line_vertices.size() * sizeof(float)];
  payload.triVertexCount = static_cast<int32_t>(_cachedMeshOut.tri_vertices.size() / 9);
  payload.triIndexCount = static_cast<int32_t>(_cachedMeshOut.tri_indices.size());
  payload.lineVertexCount = static_cast<int32_t>(_cachedMeshOut.line_vertices.size() / 9);
  payload.centerX = _cachedMeshOut.center[0];
  payload.centerY = _cachedMeshOut.center[1];
  payload.centerZ = _cachedMeshOut.center[2];
  payload.boundingRadius = _cachedMeshOut.bounding_radius;
  payload.tsMin = _cachedMeshOut.ts_min;
  payload.tsMax = _cachedMeshOut.ts_max;
  payload.nTimeSteps = (!suppressTs && _cachedTs) ? static_cast<int32_t>(_cachedTs->shape[0]) : 0;
  payload.nStateVars = (!suppressTs && _cachedTs) ? static_cast<int32_t>(std::max<int64_t>(1, _cachedTs->shape[1])) : 1;
  payload.samplePeriodMs = (!suppressTs && _cachedTs) ? _cachedTs->sample_period : 1.0;
  payload.scalarLabel = TVBToNS(_scalarLabel);

  NSMutableArray<NSString *> *labels = [NSMutableArray array];
  if (_cachedConn) {
    for (const auto &l : _cachedConn->region_labels) [labels addObject:TVBToNS(l)];
  }
  payload.regionLabels = labels;
  return payload;
  TVB_CATCH_RETURN(TVBEmptyBrainMeshPayload())
}

- (TVBBrainMeshPayload *)buildBrainMeshWithSurfaceGid:(nullable NSString *)surfaceGid
                                     regionMappingGid:(nullable NSString *)regionMappingGid
                                      connectivityGid:(nullable NSString *)connectivityGid
                                           sensorsGid:(nullable NSString *)sensorsGid
                                            tractsGid:(nullable NSString *)tractsGid
                                        timeseriesGid:(nullable NSString *)timeseriesGid
                                           mosaicJSON:(nullable NSString *)mosaicJSON
                                                 mode:(int32_t)mode
                                     splitHemispheres:(BOOL)splitHemispheres
                                            showEdges:(BOOL)showEdges
                                    showRegionBorders:(BOOL)showRegionBorders
                                        edgeThreshold:(float)edgeThreshold
                                            timeIndex:(int32_t)timeIndex
                                        stateVarIndex:(int32_t)stateVarIndex
                                       selectedRegion:(int32_t)selectedRegion {
  return [self buildBrainMeshWithSurfaceGid:surfaceGid
                           regionMappingGid:regionMappingGid
                            connectivityGid:connectivityGid
                                 sensorsGid:sensorsGid
                                  tractsGid:tractsGid
                              timeseriesGid:timeseriesGid
                               scalarMapGid:nil
                                overlayMode:@"Auto"
                                  scalarRow:0
                                 mosaicJSON:mosaicJSON
                                       mode:mode
                           splitHemispheres:splitHemispheres
                                  showEdges:showEdges
                          showRegionBorders:showRegionBorders
                              edgeThreshold:edgeThreshold
                                  timeIndex:timeIndex
                              stateVarIndex:stateVarIndex
                             selectedRegion:selectedRegion];
}

- (nullable NSData *)updateBrainMeshColorsAtTimeIndex:(int32_t)timeIndex
                                        stateVarIndex:(int32_t)stateVarIndex
                                       selectedRegion:(int32_t)selectedRegion {
  TVB_TRY
  std::lock_guard<std::mutex> lk(_meshMutex);
  tvb_gui::viz::BrainMeshScene scene;
  scene.surface = _cachedSurface ? &(*_cachedSurface) : nullptr;
  scene.region_mapping = _cachedRm ? &(*_cachedRm) : nullptr;
  scene.connectivity = _cachedConn ? &(*_cachedConn) : nullptr;
  scene.sensors = _cachedSensors ? &(*_cachedSensors) : nullptr;
  scene.tracts = _cachedTracts ? &(*_cachedTracts) : nullptr;
  scene.timeseries = _cachedTs ? &(*_cachedTs) : nullptr;
  scene.mosaic = _cachedMosaic ? &(*_cachedMosaic) : nullptr;
  scene.scalar_overlay = _scalarSlice.empty() ? nullptr : &_scalarSlice;

  _cachedMeshOpt.scrub_time_idx = timeIndex;
  _cachedMeshOpt.state_var_idx = stateVarIndex;
  _cachedMeshOpt.selected_region = selectedRegion;

  if (!tvb_gui::viz::update_brain_mesh_colors(scene, _cachedMeshOpt, _cachedMeshOut)) {
    return nil;
  }
  return [NSData dataWithBytes:_cachedMeshOut.tri_vertices.data()
                        length:_cachedMeshOut.tri_vertices.size() * sizeof(float)];
  TVB_CATCH_RETURN(nil)
}

- (NSInteger)pickBrainRegionWithRayOriginX:(float)ox y:(float)oy z:(float)oz
                                      dirX:(float)dx dirY:(float)dy dirZ:(float)dz {
  TVB_TRY
  std::lock_guard<std::mutex> lk(_meshMutex);
  tvb_gui::viz::BrainMeshScene scene;
  scene.surface = _cachedSurface ? &(*_cachedSurface) : nullptr;
  scene.region_mapping = _cachedRm ? &(*_cachedRm) : nullptr;
  scene.connectivity = _cachedConn ? &(*_cachedConn) : nullptr;
  return tvb_gui::viz::pick_brain_region_from_ray(scene, _cachedMeshOpt, {ox, oy, oz}, {dx, dy, dz});
  TVB_CATCH_RETURN(-1)
}

// MARK: - 2D Visualization Loaders

- (nullable TVBTimeSeriesPayload *)loadTimeSeriesPreviewForGid:(NSString *)gid
                                                 maxTimePoints:(int32_t)maxTimePoints
                                                   maxChannels:(int32_t)maxChannels
                                                 stateVarIndex:(int32_t)stateVarIndex {
  TVB_TRY
  auto ts = _dao->load_timeseries(TVBFromNS(gid));
  if (!ts || ts->data.empty()) return nil;

  const int64_t T = std::max<int64_t>(1, ts->shape[0]);
  const int64_t V = std::max<int64_t>(1, ts->shape[1]);
  const int64_t S = std::max<int64_t>(1, ts->shape[2]);
  const int64_t M = std::max<int64_t>(1, ts->shape[3]);
  const int64_t v_idx = std::clamp<int64_t>(stateVarIndex, 0, V - 1);

  const int outC = static_cast<int>(std::min<int64_t>(S, std::max(1, maxChannels)));
  const int targetT = std::max(16, maxTimePoints);
  const int stepT = static_cast<int>(std::max<int64_t>(1, T / targetT));
  const int outT = static_cast<int>((T + stepT - 1) / stepT);

  NSMutableArray<NSNumber *> *times = [NSMutableArray arrayWithCapacity:static_cast<NSUInteger>(outT)];
  NSMutableArray<NSNumber *> *vals = [NSMutableArray arrayWithCapacity:static_cast<NSUInteger>(outT * outC)];
  for (int64_t t = 0; t < T; t += stepT) {
    const double t_ms = (static_cast<size_t>(t) < ts->time.size())
                            ? ts->time[static_cast<size_t>(t)]
                            : (ts->start_time + static_cast<double>(t) * ts->sample_period);
    [times addObject:@(t_ms)];
    for (int ch = 0; ch < outC; ++ch) {
      const size_t idx = static_cast<size_t>(((t * V + v_idx) * S + ch) * M);
      const float val = (idx < ts->data.size() && std::isfinite(ts->data[idx])) ? ts->data[idx] : 0.0f;
      [vals addObject:@(val)];
    }
  }

  NSMutableArray<NSString *> *labels = [NSMutableArray arrayWithCapacity:static_cast<NSUInteger>(outC)];
  for (int ch = 0; ch < outC; ++ch) {
    if (static_cast<size_t>(ch) < ts->space_labels.size() && !ts->space_labels[static_cast<size_t>(ch)].empty()) {
      [labels addObject:TVBToNS(ts->space_labels[static_cast<size_t>(ch)])];
    } else {
      [labels addObject:[NSString stringWithFormat:@"R%d", ch]];
    }
  }

  TVBTimeSeriesPayload *out = [TVBTimeSeriesPayload new];
  out.title = TVBToNS(ts->title);
  out.nTime = static_cast<int32_t>(times.count);
  out.nChannels = outC;
  out.totalChannels = static_cast<int32_t>(S);
  out.nStateVars = static_cast<int32_t>(V);
  out.samplePeriodMs = ts->sample_period;
  out.timeMs = times;
  out.channelLabels = labels;
  out.values = vals;
  return out;
  TVB_CATCH_RETURN(nil)
}

- (nullable TVBMatrixPayload *)loadConnectivityMatrixForGid:(NSString *)gid tractLengths:(BOOL)tractLengths {
  TVB_TRY
  auto c = _dao->load_connectivity(TVBFromNS(gid));
  if (!c || c->number_of_regions <= 0) return nil;
  const int N = static_cast<int>(c->number_of_regions);
  const auto &src = tractLengths ? c->tract_lengths : c->weights;
  if (static_cast<int>(src.size()) < N * N) return nil;

  double mn = std::numeric_limits<double>::max();
  double mx = std::numeric_limits<double>::lowest();
  NSMutableArray<NSNumber *> *vals = [NSMutableArray arrayWithCapacity:static_cast<NSUInteger>(N * N)];
  for (int i = 0; i < N * N; ++i) {
    const double v = std::isfinite(src[static_cast<size_t>(i)]) ? src[static_cast<size_t>(i)] : 0.0;
    mn = std::min(mn, v);
    mx = std::max(mx, v);
    [vals addObject:@(v)];
  }
  NSMutableArray<NSString *> *labels = [NSMutableArray arrayWithCapacity:static_cast<NSUInteger>(N)];
  for (int i = 0; i < N; ++i) {
    if (static_cast<size_t>(i) < c->region_labels.size()) [labels addObject:TVBToNS(c->region_labels[static_cast<size_t>(i)])];
    else [labels addObject:[NSString stringWithFormat:@"R%d", i]];
  }
  TVBMatrixPayload *out = [TVBMatrixPayload new];
  out.title = TVBToNS(c->title + (tractLengths ? " (Tract Lengths)" : " (Weights)"));
  out.kind = tractLengths ? @"TractLengths" : @"Weights";
  out.rows = N;
  out.cols = N;
  out.values = vals;
  out.labels = labels;
  out.axisX = @[];
  out.timeAxis = @[];
  out.summaryStats = @[@(c->number_of_connections), @(c->speed)];
  out.minVal = mn;
  out.maxVal = std::max(mn + 1e-6, mx);
  return out;
  TVB_CATCH_RETURN(nil)
}

- (nullable TVBMatrixPayload *)loadMatrixAnalysisForGid:(NSString *)gid {
  TVB_TRY
  auto m = _dao->load_matrix_analysis(TVBFromNS(gid));
  if (!m || m->array_data.empty()) return nil;

  int rows = 1, cols = static_cast<int>(m->array_data.size());
  size_t sliceOffset = 0;
  if (m->shape.size() == 2) {
    rows = static_cast<int>(m->shape[0]);
    cols = static_cast<int>(m->shape[1]);
  } else if (m->shape.size() >= 3) {
    // Take center slice (e.g. lag 0 or mid frequency/channel) for 2D heatmap display.
    const size_t d0 = m->shape[0] > 0 ? static_cast<size_t>(m->shape[0]) : 0;
    rows = static_cast<int>(m->shape[1]);
    cols = static_cast<int>(m->shape[2]);
    if (rows > 0 && cols > 0) {
      sliceOffset = (d0 / 2) * static_cast<size_t>(rows) * static_cast<size_t>(cols);
    }
  }
  if (rows <= 0 || cols <= 0) return nil;
  const size_t availCount = (m->array_data.size() > sliceOffset) ? (m->array_data.size() - sliceOffset) : 0;

  // Stride-downsample huge 2D display matrices (e.g. legacy large FCDs) so iOS never OOMs boxing millions of NSNumbers.
  const bool isSpectralOr1D = (m->analysis_kind == "FourierSpectrum" ||
                               m->analysis_kind == "MultiscaleEntropy");
  const int kMaxGridDim = 180;
  int outRows = rows;
  int outCols = cols;
  if (!isSpectralOr1D && (rows > kMaxGridDim || cols > kMaxGridDim)) {
    outRows = std::min(rows, kMaxGridDim);
    outCols = std::min(cols, kMaxGridDim);
  }

  double mn = std::numeric_limits<double>::max();
  double mx = std::numeric_limits<double>::lowest();
  NSMutableArray<NSNumber *> *vals = [NSMutableArray arrayWithCapacity:static_cast<NSUInteger>(outRows * outCols)];
  if (outRows == rows && outCols == cols) {
    const size_t count = std::min(static_cast<size_t>(rows) * static_cast<size_t>(cols), availCount);
    for (size_t i = 0; i < count; ++i) {
      const double v = std::isfinite(m->array_data[sliceOffset + i]) ? m->array_data[sliceOffset + i] : 0.0;
      mn = std::min(mn, v);
      mx = std::max(mx, v);
      [vals addObject:@(v)];
    }
  } else {
    for (int r = 0; r < outRows; ++r) {
      const int srcR = std::min(rows - 1, static_cast<int>((static_cast<int64_t>(r) * rows) / outRows));
      for (int c = 0; c < outCols; ++c) {
        const int srcC = std::min(cols - 1, static_cast<int>((static_cast<int64_t>(c) * cols) / outCols));
        const size_t idx = static_cast<size_t>(srcR) * static_cast<size_t>(cols) + static_cast<size_t>(srcC);
        const double v = (idx < availCount && std::isfinite(m->array_data[sliceOffset + idx]))
                             ? m->array_data[sliceOffset + idx]
                             : 0.0;
        mn = std::min(mn, v);
        mx = std::max(mx, v);
        [vals addObject:@(v)];
      }
    }
  }
  if (availCount == 0 || mn > mx) {
    mn = 0.0;
    mx = 0.0;
  }
  rows = outRows;
  cols = outCols;
  NSMutableArray<NSString *> *labels = [NSMutableArray arrayWithCapacity:m->labels.size()];
  for (const auto &l : m->labels) [labels addObject:TVBToNS(l)];
  NSMutableArray<NSNumber *> *axisX = [NSMutableArray arrayWithCapacity:m->frequencies.size()];
  for (double f : m->frequencies) [axisX addObject:@(std::isfinite(f) ? f : 0.0)];
  NSMutableArray<NSNumber *> *tAxis = [NSMutableArray arrayWithCapacity:m->time_axis.size()];
  for (double ta : m->time_axis) [tAxis addObject:@(std::isfinite(ta) ? ta : 0.0)];

  TVBMatrixPayload *out = [TVBMatrixPayload new];
  out.title = TVBToNS(m->title);
  out.kind = TVBToNS(m->analysis_kind);
  out.rows = rows;
  out.cols = cols;
  out.values = vals;
  out.labels = labels;
  out.axisX = axisX;
  out.timeAxis = tAxis;
  out.summaryStats = axisX;
  out.minVal = mn;
  out.maxVal = std::max(mn + 1e-6, mx);
  return out;
  TVB_CATCH_RETURN(nil)
}

- (nullable TVBPsePayload *)loadPseSweepForGid:(NSString *)gid {
  TVB_TRY
  auto p = _dao->load_pse_group(TVBFromNS(gid));
  if (!p) return nil;
  TVBPsePayload *out = [TVBPsePayload new];
  out.title = TVBToNS(p->title);
  out.nPoints = static_cast<int32_t>(p->n_points);

  NSMutableArray<NSString *> *axNames = [NSMutableArray arrayWithCapacity:p->axes.size()];
  NSMutableArray<NSArray<NSNumber *> *> *axVals = [NSMutableArray arrayWithCapacity:p->axes.size()];
  for (const auto &a : p->axes) {
    [axNames addObject:TVBToNS(a.name)];
    NSMutableArray<NSNumber *> *vs = [NSMutableArray arrayWithCapacity:a.values.size()];
    for (double v : a.values) [vs addObject:@(v)];
    [axVals addObject:vs];
  }
  out.axisNames = axNames;
  out.axisValues = axVals;

  NSMutableArray<NSString *> *mNames = [NSMutableArray arrayWithCapacity:p->metric_names.size()];
  for (const auto &mn : p->metric_names) [mNames addObject:TVBToNS(mn)];
  out.metricNames = mNames;

  NSMutableArray<NSNumber *> *mVals = [NSMutableArray arrayWithCapacity:p->metric_values.size()];
  for (double v : p->metric_values) [mVals addObject:@(std::isfinite(v) ? v : 0.0)];
  out.metricValues = mVals;

  NSMutableArray<NSNumber *> *mask = [NSMutableArray arrayWithCapacity:p->valid_mask.size()];
  for (uint8_t b : p->valid_mask) [mask addObject:@(b != 0)];
  out.validMask = mask;
  return out;
  TVB_CATCH_RETURN(nil)
}

- (nullable TVBVolumeSlicePayload *)loadVolumeSliceForGid:(NSString *)gid
                                                     axis:(int32_t)axis
                                               sliceIndex:(int32_t)sliceIndex {
  TVB_TRY
  auto vol = _dao->load_volume(TVBFromNS(gid));
  if (!vol || vol->voxels.empty() || vol->dim_x <= 0 || vol->dim_y <= 0 || vol->dim_z <= 0) return nil;

  const int64_t X = vol->dim_x, Y = vol->dim_y, Z = vol->dim_z;
  float mn = std::numeric_limits<float>::max();
  float mx = std::numeric_limits<float>::lowest();
  for (float v : vol->voxels) {
    if (!std::isfinite(v)) continue;
    mn = std::min(mn, v);
    mx = std::max(mx, v);
  }
  if (mn > mx) {
    mn = 0.0f;
    mx = 0.0f;
  }
  const float inv = 1.0f / std::max(1e-6f, mx - mn);

  auto sample = [&](int64_t x, int64_t y, int64_t z) -> uint8_t {
    const size_t idx = static_cast<size_t>((z * Y + y) * X + x);
    if (idx >= vol->voxels.size()) return 0;
    const float v = vol->voxels[idx];
    if (!std::isfinite(v)) return 0;
    const float t = std::clamp((v - mn) * inv, 0.0f, 1.0f);
    return static_cast<uint8_t>(t * 255.0f);
  };

  int w = 0, h = 0;
  std::vector<uint8_t> bytes;
  const int ax = std::clamp<int>(axis, 0, 2);
  if (ax == 0) {
    // Axial (Z fixed -> X x Y)
    const int64_t z = std::clamp<int64_t>(sliceIndex, 0, Z - 1);
    w = static_cast<int>(X); h = static_cast<int>(Y);
    bytes.resize(static_cast<size_t>(w * h));
    for (int64_t y = 0; y < Y; ++y)
      for (int64_t x = 0; x < X; ++x)
        bytes[static_cast<size_t>((Y - 1 - y) * X + x)] = sample(x, y, z);
  } else if (ax == 1) {
    // Coronal (Y fixed -> X x Z)
    const int64_t y = std::clamp<int64_t>(sliceIndex, 0, Y - 1);
    w = static_cast<int>(X); h = static_cast<int>(Z);
    bytes.resize(static_cast<size_t>(w * h));
    for (int64_t z = 0; z < Z; ++z)
      for (int64_t x = 0; x < X; ++x)
        bytes[static_cast<size_t>((Z - 1 - z) * X + x)] = sample(x, y, z);
  } else {
    // Sagittal (X fixed -> Y x Z)
    const int64_t x = std::clamp<int64_t>(sliceIndex, 0, X - 1);
    w = static_cast<int>(Y); h = static_cast<int>(Z);
    bytes.resize(static_cast<size_t>(w * h));
    for (int64_t z = 0; z < Z; ++z)
      for (int64_t y = 0; y < Y; ++y)
        bytes[static_cast<size_t>((Z - 1 - z) * Y + y)] = sample(x, y, z);
  }

  TVBVolumeSlicePayload *out = [TVBVolumeSlicePayload new];
  out.title = TVBToNS(vol->title);
  out.dimX = static_cast<int32_t>(X);
  out.dimY = static_cast<int32_t>(Y);
  out.dimZ = static_cast<int32_t>(Z);
  out.sliceWidth = w;
  out.sliceHeight = h;
  out.grayscaleBytes = [NSData dataWithBytes:bytes.data() length:bytes.size()];
  return out;
  TVB_CATCH_RETURN(nil)
}

- (nullable TVBPosteriorResultPayload *)loadPosteriorResultForGid:(NSString *)gid {
  TVB_TRY
  auto r = _dao->load_posterior_result(TVBFromNS(gid));
  if (!r) return nil;
  auto vecToNS = [](const std::vector<double> &v) {
    NSMutableArray<NSNumber *> *a = [NSMutableArray arrayWithCapacity:v.size()];
    for (double x : v) [a addObject:@(std::isfinite(x) ? x : 0.0)];
    return a;
  };
  TVBPosteriorResultPayload *out = [TVBPosteriorResultPayload new];
  out.title = TVBToNS(r->title);
  out.nSamples = static_cast<int32_t>(r->n_samples);
  out.paramDim = static_cast<int32_t>(r->param_dim);
  NSMutableArray<NSString *> *pnames = [NSMutableArray arrayWithCapacity:r->param_names.size()];
  for (const auto &pn : r->param_names) [pnames addObject:TVBToNS(pn)];
  out.paramNames = pnames;
  out.mapEstimate = vecToNS(r->map_estimate);
  out.posteriorMean = vecToNS(r->posterior_mean);
  out.posteriorStd = vecToNS(r->posterior_std);
  out.q05 = vecToNS(r->posterior_q05);
  out.q50 = vecToNS(r->posterior_q50);
  out.q95 = vecToNS(r->posterior_q95);
  out.activeEigenvalues = vecToNS(r->active_eigenvalues);

  const int64_t keepS = std::min<int64_t>(r->n_samples, 400);
  const int64_t D = std::max<int64_t>(1, r->param_dim);
  NSMutableArray<NSNumber *> *samps = [NSMutableArray arrayWithCapacity:static_cast<NSUInteger>(keepS * D)];
  for (int64_t i = 0; i < keepS * D && static_cast<size_t>(i) < r->samples.size(); ++i) {
    const double v = r->samples[static_cast<size_t>(i)];
    [samps addObject:@(std::isfinite(v) ? v : 0.0)];
  }
  out.samples = samps;
  return out;
  TVB_CATCH_RETURN(nil)
}

- (nullable TVBCalibrationPayload *)loadCalibrationReportForGid:(NSString *)gid {
  TVB_TRY
  auto c = _dao->load_calibration(TVBFromNS(gid));
  if (!c) return nil;
  auto vecToNS = [](const std::vector<double> &v) {
    NSMutableArray<NSNumber *> *a = [NSMutableArray arrayWithCapacity:v.size()];
    for (double x : v) [a addObject:@(std::isfinite(x) ? x : 0.0)];
    return a;
  };
  TVBCalibrationPayload *out = [TVBCalibrationPayload new];
  out.title = TVBToNS(c->title);
  out.nCalibration = static_cast<int32_t>(c->n_calibration);
  out.paramDim = static_cast<int32_t>(c->param_dim);
  out.minKsPValue = c->min_ks_pvalue;
  NSMutableArray<NSString *> *pnames = [NSMutableArray arrayWithCapacity:c->param_names.size()];
  for (const auto &pn : c->param_names) [pnames addObject:TVBToNS(pn)];
  out.paramNames = pnames;
  out.ksPValues = vecToNS(c->ks_pvalues);
  out.coverageLevels = vecToNS(c->coverage_levels);
  out.hpdCoverage = vecToNS(c->hpd_coverage);
  NSMutableArray<NSNumber *> *ranks = [NSMutableArray arrayWithCapacity:c->sbc_ranks.size()];
  for (int64_t rk : c->sbc_ranks) [ranks addObject:@(rk)];
  out.sbcRanks = ranks;
  return out;
  TVB_CATCH_RETURN(nil)
}

// MARK: - Composable Workbench Core Passthrough (tvb::workbench)

- (void)bindWorkbenchProjectId:(int64_t)projectId {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  const bool projectChanged = (_activeProjectId != projectId);
  _activeProjectId = projectId;
  if (projectChanged) {
    if (_jobs) _jobs->request_cancel();
    [self clearCachedMeshes];
  }
  if (_workbench) {
    _workbench->bind_project(_dao.get(), projectId, _jobs.get());
  }
  if (_session) {
    _session->bind(_workbench.get(), _dao.get(), projectId, _jobs.get());
  }
  TVB_CATCH_VOID
}

- (NSString *)workbenchToolsJSON {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  return _workbench ? TVBToNS(_workbench->list_tools_json("")) : @"[]";
  TVB_CATCH_RETURN(@"[]")
}

- (NSString *)workbenchWorkflowsJSON {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  return _workbench ? TVBToNS(_workbench->list_workflows_json("")) : @"[]";
  TVB_CATCH_RETURN(@"[]")
}

- (NSString *)listWorkbenchToolsJSON:(nullable NSString *)category {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  const std::string cat = category ? TVBFromNS(category) : std::string();
  return _workbench ? TVBToNS(_workbench->list_tools_json(cat)) : @"[]";
  TVB_CATCH_RETURN(@"[]")
}

- (NSString *)listWorkbenchWorkflowsJSON:(nullable NSString *)category {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  const std::string cat = category ? TVBFromNS(category) : std::string();
  return _workbench ? TVBToNS(_workbench->list_workflows_json(cat)) : @"[]";
  TVB_CATCH_RETURN(@"[]")
}

- (NSString *)invokeWorkbenchTool:(NSString *)toolId paramsJSON:(NSString *)paramsJSON {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  return _workbench ? TVBToNS(_workbench->invoke_tool_json(TVBFromNS(toolId), TVBFromNS(paramsJSON))) : @"{}";
  TVB_CATCH_RETURN(@"{}")
}

- (NSString *)runWorkbenchWorkflow:(NSString *)workflowId overridesJSON:(NSString *)overridesJSON {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  return _workbench ? TVBToNS(_workbench->run_workflow_json(TVBFromNS(workflowId), TVBFromNS(overridesJSON))) : @"{}";
  TVB_CATCH_RETURN(@"{}")
}

- (BOOL)enqueueWorkbenchTool:(NSString *)toolId paramsJSON:(NSString *)paramsJSON {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_workbench) return NO;
  const std::string s = TVBFromNS(paramsJSON);
  nlohmann::json p = s.empty() ? nlohmann::json::object() : nlohmann::json::parse(s);
  return _workbench->enqueue_tool(TVBFromNS(toolId), p) ? YES : NO;
  TVB_CATCH_RETURN(NO)
}

- (BOOL)enqueueWorkbenchWorkflow:(NSString *)workflowId overridesJSON:(NSString *)overridesJSON {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_workbench) return NO;
  const std::string s = TVBFromNS(overridesJSON);
  nlohmann::json p = s.empty() ? nlohmann::json::object() : nlohmann::json::parse(s);
  return _workbench->enqueue_workflow(TVBFromNS(workflowId), p) ? YES : NO;
  TVB_CATCH_RETURN(NO)
}

// MARK: - Reactive SessionDAG Engine (tvb::workbench::SessionDAG)

- (NSString *)sessionSnapshotJSON {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return @"{}";
  nlohmann::json j = _session->to_json();
  nlohmann::json activeIds = nlohmann::json::array();
  for (const auto *c : _session->active_branch_cells()) {
    activeIds.push_back(c->id);
  }
  j["active_branch_cell_ids"] = std::move(activeIds);
  j["stale_count"] = _session->stale_count();
  j["running_or_queued_count"] = _session->running_or_queued_count();
  return TVBToNS(TVBJsonDump(j));
  TVB_CATCH_RETURN(@"{}")
}

- (NSString *)sessionNewWithTitle:(NSString *)title {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return @"{}";
  [self clearCachedMeshes];
  const std::string t = TVBFromNS(title);
  _session->new_session(t.empty() ? "Untitled Session" : t);
  _session->save_to_dao(nullptr);
  return [self sessionSnapshotJSON];
  TVB_CATCH_RETURN(@"{}")
}

- (NSString *)sessionLoadLatest {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return @"{}";
  [self clearCachedMeshes];
  std::string err;
  if (!_session->load_latest_from_dao(&err)) {
    _session->new_session("Untitled Session");
    _session->save_to_dao(nullptr);
  }
  return [self sessionSnapshotJSON];
  TVB_CATCH_RETURN(@"{}")
}

- (NSString *)sessionLoadById:(NSString *)idOrPrefix {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return @"{}";
  [self clearCachedMeshes];
  std::string err;
  _session->load_from_dao(TVBFromNS(idOrPrefix), &err);
  return [self sessionSnapshotJSON];
  TVB_CATCH_RETURN(@"{}")
}

- (NSString *)sessionListJSON {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_dao) return @"[]";
  const auto recs = _dao->list_sessions(_activeProjectId);
  nlohmann::json arr = nlohmann::json::array();
  for (const auto &r : recs) {
    arr.push_back({
        {"id", r.id},
        {"project_id", r.project_id},
        {"title", r.title},
        {"active_branch", r.active_branch},
        {"updated_at", r.updated_at},
    });
  }
  return TVBToNS(TVBJsonDump(arr));
  TVB_CATCH_RETURN(@"[]")
}

- (NSString *)sessionAddCell:(NSString *)toolId
                  paramsJSON:(NSString *)paramsJSON
                 afterCellId:(NSString *)afterCellId
                     autoRun:(BOOL)autoRun {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return @"";
  nlohmann::json overrides = nlohmann::json::object();
  const std::string pstr = TVBFromNS(paramsJSON);
  if (!pstr.empty()) {
    try {
      auto parsed = nlohmann::json::parse(pstr);
      if (parsed.is_object()) overrides = std::move(parsed);
    } catch (...) {
    }
  }
  const std::string cid = _session->add_cell(
      TVBFromNS(toolId), overrides, TVBFromNS(afterCellId), autoRun ? true : false);
  return TVBToNS(cid);
  TVB_CATCH_RETURN(@"")
}

- (NSArray<NSString *> *)sessionAddWorkflow:(NSString *)workflowId
                                afterCellId:(NSString *)afterCellId
                                    autoRun:(BOOL)autoRun {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return @[];
  const auto ids = _session->add_workflow(
      TVBFromNS(workflowId), TVBFromNS(afterCellId), autoRun ? true : false);
  NSMutableArray<NSString *> *out = [NSMutableArray arrayWithCapacity:ids.size()];
  for (const auto &cid : ids) [out addObject:TVBToNS(cid)];
  return out;
  TVB_CATCH_RETURN(@[])
}

- (BOOL)sessionRemoveCell:(NSString *)cellId {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return NO;
  return _session->remove_cell(TVBFromNS(cellId)) ? YES : NO;
  TVB_CATCH_RETURN(NO)
}

- (void)sessionSetCellParam:(NSString *)cellId
                  paramName:(NSString *)paramName
                  valueJSON:(NSString *)valueJSON {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return;
  const std::string vstr = TVBFromNS(valueJSON);
  nlohmann::json val;
  try {
    val = nlohmann::json::parse(vstr);
  } catch (...) {
    val = vstr;
  }
  _session->set_cell_param(TVBFromNS(cellId), TVBFromNS(paramName), val);
  TVB_CATCH_VOID
}

- (BOOL)sessionSetCellParams:(NSString *)cellId
                  paramsJSON:(NSString *)paramsJSON {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session || cellId.length == 0) return NO;
  const std::string cid = TVBFromNS(cellId);
  if (!_session->find_cell(cid)) return NO;
  const std::string pstr = TVBFromNS(paramsJSON);
  if (pstr.empty()) return NO;
  nlohmann::json patch = nlohmann::json::parse(pstr);
  if (!patch.is_object()) return NO;
  _session->set_cell_params(cid, patch);
  return YES;
  TVB_CATCH_RETURN(NO)
}

- (void)sessionSetCellBinding:(NSString *)cellId
                     portName:(NSString *)portName
                       target:(NSString *)target {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return;
  _session->set_cell_binding(TVBFromNS(cellId), TVBFromNS(portName), TVBFromNS(target));
  TVB_CATCH_VOID
}

- (NSArray<NSString *> *)sessionCompatibleSourcesForCell:(NSString *)cellId
                                                portName:(NSString *)portName {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return @[];
  const auto srcs = _session->compatible_sources_for_port(TVBFromNS(cellId), TVBFromNS(portName));
  NSMutableArray<NSString *> *out = [NSMutableArray arrayWithCapacity:srcs.size()];
  for (const auto &s : srcs) [out addObject:TVBToNS(s)];
  return out;
  TVB_CATCH_RETURN(@[])
}

- (BOOL)sessionRunCell:(NSString *)cellId cascade:(BOOL)cascade {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return NO;
  return _session->run_cell(TVBFromNS(cellId), cascade ? true : false, /*force_sync=*/false) ? YES : NO;
  TVB_CATCH_RETURN(NO)
}

- (NSInteger)sessionRunStaleCells {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return 0;
  return static_cast<NSInteger>(_session->run_stale_cells(/*force_sync=*/false));
  TVB_CATCH_RETURN(0)
}

- (BOOL)sessionRunAllBlocking {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return NO;
  return _session->run_all_blocking() ? YES : NO;
  TVB_CATCH_RETURN(NO)
}

- (BOOL)sessionPollAsyncCompletions {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return NO;
  return _session->poll_async_completions() ? YES : NO;
  TVB_CATCH_RETURN(NO)
}

- (NSString *)sessionForkBranchAfterCell:(NSString *)afterCellId name:(NSString *)name {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return @"";
  return TVBToNS(_session->fork_branch(TVBFromNS(afterCellId), TVBFromNS(name)));
  TVB_CATCH_RETURN(@"")
}

- (BOOL)sessionSwitchBranch:(NSString *)branchId {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return NO;
  return _session->switch_branch(TVBFromNS(branchId)) ? YES : NO;
  TVB_CATCH_RETURN(NO)
}

- (void)sessionSetAutoRerunThresholdMs:(double)thresholdMs
                               enabled:(BOOL)enabled
                        alwaysRerunAll:(BOOL)alwaysRerunAll {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return;
  auto &pol = _session->policy_mut();
  pol.threshold_ms = thresholdMs;
  pol.enabled = enabled ? true : false;
  pol.always_rerun_all = alwaysRerunAll ? true : false;
  _session->save_to_dao(nullptr);
  TVB_CATCH_VOID
}

- (NSString *)sessionSuggestNextJSON:(NSString *)anchorCellId query:(NSString *)query {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return @"[]";
  const auto items = _session->suggest_next(TVBFromNS(anchorCellId), TVBFromNS(query));
  nlohmann::json arr = nlohmann::json::array();
  for (const auto &it : items) {
    arr.push_back({
        {"is_workflow", it.is_workflow},
        {"id", it.id},
        {"title", it.title},
        {"category", it.category},
        {"description", it.description},
        {"match_score", it.match_score},
        {"type_compatible", it.type_compatible},
        {"matched_input_hint", it.matched_input_hint},
    });
  }
  return TVBToNS(TVBJsonDump(arr));
  TVB_CATCH_RETURN(@"[]")
}

- (BOOL)sessionSave {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return NO;
  return _session->save_to_dao(nullptr) ? YES : NO;
  TVB_CATCH_RETURN(NO)
}

// MARK: - Granular Workbench Helpers

- (void)setSessionTitle:(NSString *)title {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return;
  const std::string t = TVBFromNS(title);
  if (t.empty()) return;
  _session->set_title(t);
  _session->save_to_dao(nullptr);
  TVB_CATCH_VOID
}

- (BOOL)renameBranch:(NSString *)branchId name:(NSString *)newName {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return NO;
  const std::string bid = TVBFromNS(branchId);
  const std::string nm = TVBFromNS(newName);
  if (bid.empty() || nm.empty()) return NO;
  const bool ok = _session->rename_branch(bid, nm);
  if (ok) _session->save_to_dao(nullptr);
  return ok ? YES : NO;
  TVB_CATCH_RETURN(NO)
}

- (NSString *)connectivityRegionsJsonForCell:(NSString *)cellId {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_session) return @"[]";
  const auto arr = _session->connectivity_regions_for_cell(TVBFromNS(cellId));
  return TVBToNS(TVBJsonDump(arr));
  TVB_CATCH_RETURN(@"[]")
}

- (NSString *)modelCatalogParamsJsonForModel:(NSString *)modelName {
  TVB_TRY
  const auto *cat = TVBFindCatalogModel(TVBFromNS(modelName));
  if (!cat) return @"[]";
  nlohmann::json arr = nlohmann::json::array();
  for (const auto &p : cat->params) {
    arr.push_back({
        {"name", p.name},
        {"label", p.label},
        {"default_val", p.default_val},
        {"lo", p.lo},
        {"hi", p.hi},
        {"step", p.step},
        {"doc", p.doc},
    });
  }
  return TVBToNS(TVBJsonDump(arr));
  TVB_CATCH_RETURN(@"[]")
}

- (NSString *)projectLibraryJson {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_dao) return @"[]";
  const auto recs = _dao->list_datatypes(_activeProjectId, "");
  nlohmann::json arr = nlohmann::json::array();
  for (const auto &r : recs) {
    const std::string origin_sid = tvb_gui::dao::ProjectDao::extract_origin_session_id(r);
    arr.push_back({
        {"gid", r.gid},
        {"type", TVBNormalizeTypeName(r.type)},
        {"raw_type", r.type},
        {"title", r.title},
        {"shape_summary", r.shape_summary},
        {"disk_size", r.disk_size},
        {"origin_session_id", origin_sid},
        {"create_date", r.create_date},
        {"subject", r.subject},
    });
  }
  return TVBToNS(TVBJsonDump(arr));
  TVB_CATCH_RETURN(@"[]")
}

- (nullable NSDictionary<NSString *, NSString *> *)defaultToolForDatatype:(NSString *)typeName {
  TVB_TRY
  const auto sp = tvb::workbench::SessionDAG::default_tool_for_datatype(TVBFromNS(typeName));
  if (!sp) return nil;
  return @{
    @"tool_id": TVBToNS(sp->tool_id),
    @"port_name": TVBToNS(sp->port_name),
  };
  TVB_CATCH_RETURN(nil)
}

- (BOOL)renameDatatypeGid:(NSString *)gid title:(NSString *)newTitle {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_dao) return NO;
  const std::string g = TVBFromNS(gid);
  const std::string t = TVBFromNS(newTitle);
  if (g.empty() || t.empty()) return NO;
  auto rec = _dao->find_record(g);
  if (!rec) return NO;
  std::string err;
  return _dao->update_datatype_metadata(g, t, rec->subject, rec->state, rec->user_tags, &err) ? YES : NO;
  TVB_CATCH_RETURN(NO)
}

- (BOOL)deleteDatatypeGid:(NSString *)gid {
  TVB_TRY
  std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
  if (!_dao) return NO;
  const std::string g = TVBFromNS(gid);
  std::string err;
  if (!_dao->delete_datatype(_activeProjectId, g, &err)) {
    return NO;
  }
  [self evictCachedDatatypeWithGid:g];
  return YES;
  TVB_CATCH_RETURN(NO)
}

- (BOOL)importFileIntoCell:(NSString *)cellId
                      path:(NSString *)path
                     error:(NSError * _Nullable * _Nullable)error {
  TVB_TRY
  if (cellId.length == 0 || path.length == 0) {
    if (error) *error = TVBMakeError(1030, "Cell ID and source file path are required.");
    return NO;
  }
  @autoreleasepool {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSString *stdSource = [path stringByStandardizingPath];
    BOOL isDir = NO;
    if (![fm fileExistsAtPath:stdSource isDirectory:&isDir] || isDir) {
      if (error) *error = TVBMakeError(1031, "Source path does not exist or is a directory.");
      return NO;
    }
    NSString *resolvedSrc = [stdSource stringByResolvingSymlinksInPath];
    NSDictionary *attrs = [fm attributesOfItemAtPath:resolvedSrc error:nil];
    if (!attrs || ![[attrs fileType] isEqualToString:NSFileTypeRegular]) {
      if (error) *error = TVBMakeError(1031, "Source path is not a regular file.");
      return NO;
    }

    NSString *importsDir = [[_storageRoot stringByAppendingPathComponent:@"imports"] stringByStandardizingPath];
    NSString *importsPrefix = [importsDir hasSuffix:@"/"]
                                  ? importsDir
                                  : [importsDir stringByAppendingString:@"/"];
    NSString *resolvedPath = stdSource;

    // Persist a copy inside <storageRoot>/imports/ so security-scoped or temp files
    // remain readable if the cell is re-run later in the session.
    if (![stdSource hasPrefix:importsPrefix]) {
      NSError *dirErr = nil;
      if (![fm createDirectoryAtPath:importsDir
          withIntermediateDirectories:YES
                           attributes:nil
                                error:&dirErr]) {
        if (error) *error = dirErr ?: TVBMakeError(1032, "Failed to create imports directory.");
        return NO;
      }

      NSString *rawBase = [[stdSource lastPathComponent]
          stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
      NSString *sanitized = [[rawBase stringByReplacingOccurrencesOfString:@"/" withString:@""]
          stringByReplacingOccurrencesOfString:@"\\" withString:@""];
      if (sanitized.length == 0 || [sanitized isEqualToString:@"."] || [sanitized isEqualToString:@".."]) {
        if (error) *error = TVBMakeError(1033, "Invalid source filename.");
        return NO;
      }

      NSString *uniqueName = [NSString stringWithFormat:@"%@_%@", [[NSUUID UUID] UUIDString], sanitized];
      NSString *destPath = [importsDir stringByAppendingPathComponent:uniqueName];
      [fm removeItemAtPath:destPath error:nil];
      NSError *copyErr = nil;
      if (![fm copyItemAtPath:stdSource toPath:destPath error:&copyErr]) {
        if (error) *error = copyErr ?: TVBMakeError(1034, "Failed to copy imported file into app storage.");
        return NO;
      }
      resolvedPath = destPath;
    }

    std::lock_guard<std::recursive_mutex> lk(_sessionMutex);
    if (!_session) {
      if (error) *error = TVBMakeError(1035, "Session engine is unavailable.");
      return NO;
    }
    const std::string cid = TVBFromNS(cellId);
    if (!_session->find_cell(cid)) {
      if (error) *error = TVBMakeError(1036, "Target import cell not found.");
      return NO;
    }
    _session->set_cell_param(cid, "path", TVBFromNS(resolvedPath));
    const auto *cell = _session->find_cell(cid);
    if (!cell) {
      if (error) *error = TVBMakeError(1036, "Target import cell was removed.");
      return NO;
    }
    if (cell->state == tvb::workbench::CellState::Error) {
      if (error) *error = TVBMakeError(1037, cell->error.empty() ? "Import failed." : cell->error);
      return NO;
    }
    if (cell->state != tvb::workbench::CellState::Clean &&
        cell->state != tvb::workbench::CellState::Running &&
        cell->state != tvb::workbench::CellState::Queued) {
      const bool ran = _session->run_cell(cid, /*cascade_downstream=*/true, /*force_sync=*/false);
      cell = _session->find_cell(cid);
      if (!ran || (cell && cell->state == tvb::workbench::CellState::Error)) {
        const std::string msg = (cell && !cell->error.empty()) ? cell->error : "Failed to run import cell.";
        if (error) *error = TVBMakeError(1037, msg);
        return NO;
      }
    }
    return YES;
  }
  TVB_CATCH_ERROR_RETURN(1038, NO)
}

@end
