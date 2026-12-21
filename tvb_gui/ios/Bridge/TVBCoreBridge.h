// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio") — iOS Objective-C++ Bridge.
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

// MARK: - Project & Datatype Records

@interface TVBProjectItem : NSObject
@property (nonatomic, assign) int64_t projectId;
@property (nonatomic, copy) NSString *name;
@property (nonatomic, copy) NSString *projectDescription;
@property (nonatomic, copy) NSString *gid;
@property (nonatomic, copy) NSString *lastUpdated;
@property (nonatomic, assign) int64_t datatypeCount;
@property (nonatomic, assign) int64_t diskBytes;
@end

@interface TVBDatatypeItem : NSObject
@property (nonatomic, assign) int64_t datatypeId;
@property (nonatomic, copy) NSString *gid;
@property (nonatomic, copy) NSString *typeName;
@property (nonatomic, copy) NSString *title;
@property (nonatomic, copy) NSString *subject;
@property (nonatomic, copy) NSString *state;
@property (nonatomic, copy) NSString *createDate;
@property (nonatomic, copy) NSString *shapeSummary;
@property (nonatomic, copy) NSString *h5Path;
@property (nonatomic, assign) int64_t diskSize;
@property (nonatomic, assign) BOOL isLinked;
@end

@interface TVBProvenanceEdgeItem : NSObject
@property (nonatomic, assign) int64_t opId;
@property (nonatomic, copy) NSString *opName;
@property (nonatomic, copy) NSString *inputGid;
@property (nonatomic, copy) NSString *outputGid;
@property (nonatomic, copy) NSString *role;
@end

@interface TVBImportSummary : NSObject
@property (nonatomic, assign) BOOL ok;
@property (nonatomic, copy) NSString *detectedKind;
@property (nonatomic, copy) NSArray<NSString *> *importedGids;
@property (nonatomic, copy) NSArray<NSString *> *importedTypes;
@property (nonatomic, copy) NSString *message;
@end

@interface TVBCatalogItem : NSObject
@property (nonatomic, copy) NSString *itemId;
@property (nonatomic, copy) NSString *name;
@property (nonatomic, copy) NSString *itemDescription;
@property (nonatomic, copy) NSString *filename;
@property (nonatomic, copy) NSString *category;
@property (nonatomic, assign) int64_t approxBytes;
@property (nonatomic, assign) BOOL inStarterPack;
@property (nonatomic, assign) BOOL cached;
@end

// MARK: - Model Catalog & Phase Plane

@interface TVBModelParamInfo : NSObject
@property (nonatomic, copy) NSString *name;
@property (nonatomic, copy) NSString *label;
@property (nonatomic, copy) NSString *doc;
@property (nonatomic, assign) double defaultVal;
@property (nonatomic, assign) double lo;
@property (nonatomic, assign) double hi;
@property (nonatomic, assign) double step;
@end

@interface TVBModelMetaInfo : NSObject
@property (nonatomic, copy) NSString *name;
@property (nonatomic, assign) int32_t modelId;
@property (nonatomic, assign) int32_t nModes;
@property (nonatomic, copy) NSArray<NSString *> *svarNames;
@property (nonatomic, copy) NSArray<NSNumber *> *svarLo;
@property (nonatomic, copy) NSArray<NSNumber *> *svarHi;
@property (nonatomic, copy) NSArray<TVBModelParamInfo *> *params;
@end

@interface TVBSweepTargetItem : NSObject
@property (nonatomic, copy) NSString *key;
@property (nonatomic, copy) NSString *targetDescription;
@property (nonatomic, assign) double defaultVal;
@property (nonatomic, assign) double lo;
@property (nonatomic, assign) double hi;
@property (nonatomic, assign) double step;
@end

@interface TVBPhasePlaneField : NSObject
@property (nonatomic, assign) int32_t gridN;
@property (nonatomic, assign) double xMin;
@property (nonatomic, assign) double xMax;
@property (nonatomic, assign) double yMin;
@property (nonatomic, assign) double yMax;
@property (nonatomic, copy) NSArray<NSNumber *> *fx;  // gridN * gridN
@property (nonatomic, copy) NSArray<NSNumber *> *fy;  // gridN * gridN
@end

// MARK: - Queue & Telemetry

@interface TVBQueuedJobItem : NSObject
@property (nonatomic, assign) uint64_t jobId;
@property (nonatomic, assign) int64_t projectId;
@property (nonatomic, copy) NSString *badge;
@property (nonatomic, copy) NSString *title;
@property (nonatomic, assign) double estDurationSeconds;
@end

@interface TVBCompletedJobItem : NSObject
@property (nonatomic, assign) uint64_t jobId;
@property (nonatomic, copy) NSString *badge;
@property (nonatomic, copy) NSString *title;
@property (nonatomic, copy) NSString *message;
@property (nonatomic, assign) BOOL success;
@property (nonatomic, assign) BOOL cancelled;
@property (nonatomic, assign) double durationSeconds;
@end

@interface TVBQueueSnapshot : NSObject
@property (nonatomic, assign) BOOL hasActive;
@property (nonatomic, assign) uint64_t activeId;
@property (nonatomic, copy) NSString *activeBadge;
@property (nonatomic, copy) NSString *activeTitle;
@property (nonatomic, copy) NSString *activeStatus;
@property (nonatomic, assign) double activeProgress01;
@property (nonatomic, assign) double activeElapsedSeconds;
@property (nonatomic, assign) double activeEtaSeconds;
@property (nonatomic, copy) NSArray<TVBQueuedJobItem *> *queued;
@property (nonatomic, assign) double totalEtaSeconds;
@property (nonatomic, assign) BOOL totalEtaPartial;
@property (nonatomic, copy) NSArray<TVBCompletedJobItem *> *recentHistory;
@property (nonatomic, assign) int32_t sessionCompletedCount;
@property (nonatomic, assign) int32_t sessionFailedCount;
@end

@interface TVBQueueNoticeItem : NSObject
@property (nonatomic, assign) int32_t severity;  // 0=Info, 1=Success, 2=Warning, 3=Error
@property (nonatomic, copy) NSString *title;
@property (nonatomic, copy) NSString *body;
@property (nonatomic, assign) BOOL worthyOfNotification;
@end

@interface TVBJobCompletionItem : NSObject
@property (nonatomic, assign) uint64_t jobId;
@property (nonatomic, assign) int64_t projectId;
@property (nonatomic, assign) BOOL success;
@property (nonatomic, assign) BOOL cancelled;
@property (nonatomic, copy) NSString *title;
@property (nonatomic, copy) NSString *message;
@property (nonatomic, copy) NSArray<NSString *> *createdGids;
@property (nonatomic, copy) NSArray<NSString *> *createdTypes;
@end

@interface TVBResourceSnapshot : NSObject
@property (nonatomic, assign) double procCpuPercent;
@property (nonatomic, assign) int32_t logicalCores;
@property (nonatomic, assign) uint64_t procRssBytes;
@property (nonatomic, assign) uint64_t availableMemoryBytes;
@property (nonatomic, assign) uint64_t totalMemoryBytes;
@property (nonatomic, assign) uint64_t activeProjectDiskBytes;
@property (nonatomic, assign) uint64_t totalTvbDiskBytes;
@property (nonatomic, assign) uint64_t volumeFreeBytes;
@end

// MARK: - Visualization Payloads

@interface TVBBrainMeshPayload : NSObject
@property (nonatomic, copy) NSData *triVerticesData;   // packed float[9]: px,py,pz,nx,ny,nz,r,g,b
@property (nonatomic, copy) NSData *triIndicesData;    // packed uint32
@property (nonatomic, copy) NSData *lineVerticesData;  // packed float[9]
@property (nonatomic, assign) int32_t triVertexCount;
@property (nonatomic, assign) int32_t triIndexCount;
@property (nonatomic, assign) int32_t lineVertexCount;
@property (nonatomic, assign) float centerX;
@property (nonatomic, assign) float centerY;
@property (nonatomic, assign) float centerZ;
@property (nonatomic, assign) float boundingRadius;
@property (nonatomic, assign) float tsMin;
@property (nonatomic, assign) float tsMax;
@property (nonatomic, assign) int32_t nTimeSteps;
@property (nonatomic, assign) int32_t nStateVars;
@property (nonatomic, assign) double samplePeriodMs;
@property (nonatomic, copy) NSArray<NSString *> *regionLabels;
@property (nonatomic, copy) NSString *scalarLabel;
@end

@interface TVBTimeSeriesPayload : NSObject
@property (nonatomic, copy) NSString *title;
@property (nonatomic, assign) int32_t nTime;
@property (nonatomic, assign) int32_t nChannels;
@property (nonatomic, assign) int32_t totalChannels;
@property (nonatomic, assign) int32_t nStateVars;
@property (nonatomic, assign) double samplePeriodMs;
@property (nonatomic, copy) NSArray<NSNumber *> *timeMs;
@property (nonatomic, copy) NSArray<NSString *> *channelLabels;
@property (nonatomic, copy) NSArray<NSNumber *> *values;  // [nTime * nChannels] row-major
@end

@interface TVBMatrixPayload : NSObject
@property (nonatomic, copy) NSString *title;
@property (nonatomic, copy) NSString *kind;
@property (nonatomic, assign) int32_t rows;
@property (nonatomic, assign) int32_t cols;
@property (nonatomic, copy) NSArray<NSNumber *> *values;      // [rows * cols]
@property (nonatomic, copy) NSArray<NSString *> *labels;
@property (nonatomic, copy) NSArray<NSNumber *> *axisX;       // frequencies or scales
@property (nonatomic, copy) NSArray<NSNumber *> *timeAxis;    // PCA variance ratios or lag/time axis
@property (nonatomic, copy) NSArray<NSNumber *> *summaryStats;
@property (nonatomic, assign) double minVal;
@property (nonatomic, assign) double maxVal;
@end

@interface TVBPsePayload : NSObject
@property (nonatomic, copy) NSString *title;
@property (nonatomic, assign) int32_t nPoints;
@property (nonatomic, copy) NSArray<NSString *> *axisNames;
@property (nonatomic, copy) NSArray<NSArray<NSNumber *> *> *axisValues;
@property (nonatomic, copy) NSArray<NSString *> *metricNames;
@property (nonatomic, copy) NSArray<NSNumber *> *metricValues;  // [nPoints * nMetrics]
@property (nonatomic, copy) NSArray<NSNumber *> *validMask;
@end

@interface TVBVolumeSlicePayload : NSObject
@property (nonatomic, copy) NSString *title;
@property (nonatomic, assign) int32_t dimX;
@property (nonatomic, assign) int32_t dimY;
@property (nonatomic, assign) int32_t dimZ;
@property (nonatomic, assign) int32_t sliceWidth;
@property (nonatomic, assign) int32_t sliceHeight;
@property (nonatomic, copy) NSData *grayscaleBytes;  // uint8 [sliceWidth * sliceHeight]
@end

@interface TVBPosteriorResultPayload : NSObject
@property (nonatomic, copy) NSString *title;
@property (nonatomic, assign) int32_t nSamples;
@property (nonatomic, assign) int32_t paramDim;
@property (nonatomic, copy) NSArray<NSString *> *paramNames;
@property (nonatomic, copy) NSArray<NSNumber *> *mapEstimate;
@property (nonatomic, copy) NSArray<NSNumber *> *posteriorMean;
@property (nonatomic, copy) NSArray<NSNumber *> *posteriorStd;
@property (nonatomic, copy) NSArray<NSNumber *> *q05;
@property (nonatomic, copy) NSArray<NSNumber *> *q50;
@property (nonatomic, copy) NSArray<NSNumber *> *q95;
@property (nonatomic, copy) NSArray<NSNumber *> *samples;  // [min(nSamples,400) * paramDim]
@property (nonatomic, copy) NSArray<NSNumber *> *activeEigenvalues;
@end

@interface TVBCalibrationPayload : NSObject
@property (nonatomic, copy) NSString *title;
@property (nonatomic, assign) int32_t nCalibration;
@property (nonatomic, assign) int32_t paramDim;
@property (nonatomic, assign) double minKsPValue;
@property (nonatomic, copy) NSArray<NSString *> *paramNames;
@property (nonatomic, copy) NSArray<NSNumber *> *ksPValues;
@property (nonatomic, copy) NSArray<NSNumber *> *coverageLevels;
@property (nonatomic, copy) NSArray<NSNumber *> *hpdCoverage;
@property (nonatomic, copy) NSArray<NSNumber *> *sbcRanks;
@end

// MARK: - Core Bridge Facade

@interface TVBCoreBridge : NSObject

- (nullable instancetype)initWithStorageRoot:(NSString *)storageRoot
                                       error:(NSError * _Nullable * _Nullable)error NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

@property (nonatomic, readonly, copy) NSString *storageRoot;
@property (nonatomic, readonly, assign) int64_t defaultProjectId;

// Projects & Datatypes
- (NSArray<TVBProjectItem *> *)listProjects;
- (nullable TVBProjectItem *)createProjectWithName:(NSString *)name
                                       description:(NSString *)description
                                             error:(NSError * _Nullable * _Nullable)error;
- (BOOL)deleteProject:(int64_t)projectId error:(NSError * _Nullable * _Nullable)error;
- (NSArray<TVBDatatypeItem *> *)listDatatypesForProject:(int64_t)projectId
                                             typeFilter:(nullable NSString *)typeFilter;
- (NSArray<TVBProvenanceEdgeItem *> *)provenanceEdgesForProject:(int64_t)projectId;
- (TVBImportSummary *)importFileAtPath:(NSString *)path intoProject:(int64_t)projectId;
- (BOOL)deleteDatatypeWithGid:(NSString *)gid
                  fromProject:(int64_t)projectId
                        error:(NSError * _Nullable * _Nullable)error;
- (BOOL)createOfflineTestKitInProject:(int64_t)projectId
                                error:(NSError * _Nullable * _Nullable)error;
- (NSArray<NSString *> *)regionLabelsForConnectivityGid:(NSString *)connGid;
- (nullable NSString *)cloneModifiedConnectivityGid:(NSString *)connGid
                                          inProject:(int64_t)projectId
                                           newTitle:(NSString *)newTitle
                                      normalizeMode:(int32_t)normalizeMode
                                        weightScale:(double)weightScale
                                         tractScale:(double)tractScale
                                    lesionedRegions:(NSArray<NSNumber *> *)lesionedRegions
                                              error:(NSError * _Nullable * _Nullable)error;
- (nullable NSString *)createSyntheticConnectivityInProject:(int64_t)projectId
                                                      title:(NSString *)title
                                                   nRegions:(int32_t)nRegions
                                                weightScale:(double)weightScale
                                                      error:(NSError * _Nullable * _Nullable)error;

// TVB Built-in Data Catalog (via native NSURLSession)
- (NSArray<TVBCatalogItem *> *)listCatalogDatasets;
- (BOOL)launchStarterPackDownloadInProject:(int64_t)projectId;
- (BOOL)launchCatalogDownloadWithItemId:(NSString *)itemId inProject:(int64_t)projectId;

// Models, Mosaic & Phase Plane
- (NSArray<TVBModelMetaInfo *> *)modelCatalog;
- (nullable NSString *)defaultMosaicJSONForConnectivityGid:(NSString *)connGid
                                                 modelName:(NSString *)modelName;
- (nullable NSString *)loadMosaicJSONForGid:(NSString *)mosaicGid;
- (nullable NSString *)saveMosaicJSON:(NSString *)mosaicJSON
                            inProject:(int64_t)projectId
                      connectivityGid:(nullable NSString *)connGid
                                error:(NSError * _Nullable * _Nullable)error;
- (NSArray<TVBSweepTargetItem *> *)availableSweepTargetsForMosaicJSON:(NSString *)mosaicJSON;
- (nullable TVBPhasePlaneField *)computePhasePlaneForModel:(NSString *)modelName
                                                    params:(NSDictionary<NSString *, NSNumber *> *)params
                                                      xVar:(int32_t)xVar
                                                      yVar:(int32_t)yVar
                                                      xMin:(double)xMin
                                                      xMax:(double)xMax
                                                      yMin:(double)yMin
                                                      yMax:(double)yMax
                                                     gridN:(int32_t)gridN
                                             couplingDrive:(double)couplingDrive;
- (NSArray<NSNumber *> *)integratePhasePlaneOrbitForModel:(NSString *)modelName
                                                   params:(NSDictionary<NSString *, NSNumber *> *)params
                                                     xVar:(int32_t)xVar
                                                     yVar:(int32_t)yVar
                                                       x0:(double)x0
                                                       y0:(double)y0
                                                       dt:(double)dt
                                                    steps:(int32_t)steps
                                            couplingDrive:(double)couplingDrive;

// Compute & Queue Jobs
- (BOOL)launchSimulationInProject:(int64_t)projectId
                       mosaicJSON:(NSString *)mosaicJSON
                  connectivityGid:(NSString *)connGid
                       surfaceGid:(nullable NSString *)surfaceGid
                 regionMappingGid:(nullable NSString *)regionMappingGid;
- (BOOL)launchParameterSweepInProject:(int64_t)projectId
                           mosaicJSON:(NSString *)mosaicJSON
                      connectivityGid:(NSString *)connGid
                             axesJSON:(NSString *)axesJSON
                           maxThreads:(int32_t)maxThreads
                       checkpointPath:(nullable NSString *)checkpointPath;
- (BOOL)launchMonteCarloBankInProject:(int64_t)projectId
                           mosaicJSON:(NSString *)mosaicJSON
                      connectivityGid:(NSString *)connGid
                           configJSON:(NSString *)configJSON
                           maxThreads:(int32_t)maxThreads;
- (BOOL)launchCdeTrainingInProject:(int64_t)projectId
                           bankGid:(NSString *)bankGid
                     estimatorKind:(NSString *)estimatorKind
                            epochs:(int32_t)epochs
                         hiddenDim:(int32_t)hiddenDim;
- (BOOL)launchCalibrationInProject:(int64_t)projectId
                      posteriorGid:(NSString *)posteriorGid
                           bankGid:(NSString *)bankGid
                              nCal:(int32_t)nCal
                      nPostSamples:(int32_t)nPostSamples;
- (BOOL)launchInferenceInProject:(int64_t)projectId
                    posteriorGid:(NSString *)posteriorGid
                 obsTimeseriesGid:(nullable NSString *)obsTimeseriesGid
                         bankGid:(nullable NSString *)bankGid
                        nSamples:(int32_t)nSamples;
- (BOOL)launchAnalyzerInProject:(int64_t)projectId
                   analyzerKind:(int32_t)analyzerKind
                      sourceGid:(NSString *)sourceGid
                  windowSamples:(int32_t)windowSamples
                    stepSamples:(int32_t)stepSamples
                         maxLag:(int32_t)maxLag;

// Queue Control & Telemetry
- (TVBQueueSnapshot *)queueSnapshot;
- (NSArray<TVBJobCompletionItem *> *)pollCompletedEvents;
- (NSArray<TVBQueueNoticeItem *> *)pollNotices;
- (void)cancelActiveJob;
- (BOOL)cancelQueuedJob:(uint64_t)jobId;
- (BOOL)moveQueuedJob:(uint64_t)jobId delta:(int32_t)delta;
- (NSUInteger)clearQueuedJobs;
- (void)cancelAllJobs;
- (void)clearJobHistory;
- (TVBResourceSnapshot *)resourceSnapshotForProject:(int64_t)projectId;

// Visualization Payloads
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
                                       selectedRegion:(int32_t)selectedRegion;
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
                                       selectedRegion:(int32_t)selectedRegion;
- (nullable NSData *)updateBrainMeshColorsAtTimeIndex:(int32_t)timeIndex
                                        stateVarIndex:(int32_t)stateVarIndex
                                       selectedRegion:(int32_t)selectedRegion;
- (NSInteger)pickBrainRegionWithRayOriginX:(float)ox y:(float)oy z:(float)oz
                                      dirX:(float)dx dirY:(float)dy dirZ:(float)dz;
- (nullable TVBTimeSeriesPayload *)loadTimeSeriesPreviewForGid:(NSString *)gid
                                                 maxTimePoints:(int32_t)maxTimePoints
                                                   maxChannels:(int32_t)maxChannels
                                                 stateVarIndex:(int32_t)stateVarIndex;
- (nullable TVBMatrixPayload *)loadConnectivityMatrixForGid:(NSString *)gid tractLengths:(BOOL)tractLengths;
- (nullable TVBMatrixPayload *)loadMatrixAnalysisForGid:(NSString *)gid;
- (nullable TVBPsePayload *)loadPseSweepForGid:(NSString *)gid;
- (nullable TVBVolumeSlicePayload *)loadVolumeSliceForGid:(NSString *)gid
                                                     axis:(int32_t)axis
                                               sliceIndex:(int32_t)sliceIndex;
- (nullable TVBPosteriorResultPayload *)loadPosteriorResultForGid:(NSString *)gid;
- (nullable TVBCalibrationPayload *)loadCalibrationReportForGid:(NSString *)gid;

// Composable Workbench Core (tvb::workbench — bound to active ProjectDao + JobManager)
- (void)bindWorkbenchProjectId:(int64_t)projectId;
- (NSString *)workbenchToolsJSON;
- (NSString *)workbenchWorkflowsJSON;
- (NSString *)listWorkbenchToolsJSON:(nullable NSString *)category;
- (NSString *)listWorkbenchWorkflowsJSON:(nullable NSString *)category;
- (NSString *)invokeWorkbenchTool:(NSString *)toolId paramsJSON:(NSString *)paramsJSON;
- (NSString *)runWorkbenchWorkflow:(NSString *)workflowId overridesJSON:(NSString *)overridesJSON;
- (BOOL)enqueueWorkbenchTool:(NSString *)toolId paramsJSON:(NSString *)paramsJSON;
- (BOOL)enqueueWorkbenchWorkflow:(NSString *)workflowId overridesJSON:(NSString *)overridesJSON;

// Reactive SessionDAG Engine (tvb::workbench::SessionDAG)
- (NSString *)sessionNewWithTitle:(NSString *)title;
- (NSString *)sessionLoadLatest;
- (NSString *)sessionLoadById:(NSString *)idOrPrefix;
- (NSString *)sessionListJSON;
- (NSString *)sessionSnapshotJSON;
- (NSString *)sessionAddCell:(NSString *)toolId
                  paramsJSON:(NSString *)paramsJSON
                 afterCellId:(NSString *)afterCellId
                     autoRun:(BOOL)autoRun;
- (NSArray<NSString *> *)sessionAddWorkflow:(NSString *)workflowId
                                afterCellId:(NSString *)afterCellId
                                    autoRun:(BOOL)autoRun;
- (BOOL)sessionRemoveCell:(NSString *)cellId;
- (void)sessionSetCellParam:(NSString *)cellId
                  paramName:(NSString *)paramName
                  valueJSON:(NSString *)valueJSON;
- (BOOL)sessionSetCellParams:(NSString *)cellId
                  paramsJSON:(NSString *)paramsJSON;
- (void)sessionSetCellBinding:(NSString *)cellId
                     portName:(NSString *)portName
                       target:(NSString *)target;
- (NSArray<NSString *> *)sessionCompatibleSourcesForCell:(NSString *)cellId
                                                portName:(NSString *)portName;
- (BOOL)sessionRunCell:(NSString *)cellId cascade:(BOOL)cascade;
- (NSInteger)sessionRunStaleCells;
- (BOOL)sessionRunAllBlocking;
- (BOOL)sessionPollAsyncCompletions;
- (NSString *)sessionForkBranchAfterCell:(NSString *)afterCellId name:(NSString *)name;
- (BOOL)sessionSwitchBranch:(NSString *)branchId;
- (void)sessionSetAutoRerunThresholdMs:(double)thresholdMs
                               enabled:(BOOL)enabled
                        alwaysRerunAll:(BOOL)alwaysRerunAll;
- (NSString *)sessionSuggestNextJSON:(NSString *)anchorCellId query:(NSString *)query;
- (BOOL)sessionSave;

// Granular Workbench Helpers (Rename, Node Assigner, Model Params, Project Library, File Import)
- (void)setSessionTitle:(NSString *)title;
- (BOOL)renameBranch:(NSString *)branchId name:(NSString *)newName;
- (NSString *)connectivityRegionsJsonForCell:(NSString *)cellId;
- (NSString *)modelCatalogParamsJsonForModel:(NSString *)modelName;
- (NSString *)projectLibraryJson;
- (nullable NSDictionary<NSString *, NSString *> *)defaultToolForDatatype:(NSString *)typeName;
- (BOOL)renameDatatypeGid:(NSString *)gid title:(NSString *)newTitle;
- (BOOL)deleteDatatypeGid:(NSString *)gid;
- (BOOL)importFileIntoCell:(NSString *)cellId
                      path:(NSString *)path
                     error:(NSError * _Nullable * _Nullable)error;

@end

NS_ASSUME_NONNULL_END
