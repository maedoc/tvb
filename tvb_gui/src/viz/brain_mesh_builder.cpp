// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "brain_mesh_builder.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace tvb_gui {
namespace viz {

namespace {

constexpr std::array<std::array<float, 3>, 6> kSubnetColors = {{
    {0.20f, 0.78f, 0.45f},
    {0.98f, 0.58f, 0.12f},
    {0.12f, 0.68f, 0.96f},
    {0.92f, 0.28f, 0.52f},
    {0.62f, 0.42f, 0.96f},
    {0.92f, 0.84f, 0.22f},
}};

void push_octa_sphere(std::vector<float>& verts, std::vector<uint32_t>& idx,
                      float cx, float cy, float cz, float radius,
                      float r, float g, float b) {
  const uint32_t base = static_cast<uint32_t>(verts.size() / 9);
  const float pts[6][3] = {
      {0, 0, 1}, {1, 0, 0}, {0, 1, 0}, {-1, 0, 0}, {0, -1, 0}, {0, 0, -1}};
  for (int i = 0; i < 6; ++i) {
    verts.push_back(cx + pts[i][0] * radius);
    verts.push_back(cy + pts[i][1] * radius);
    verts.push_back(cz + pts[i][2] * radius);
    verts.push_back(pts[i][0]);
    verts.push_back(pts[i][1]);
    verts.push_back(pts[i][2]);
    verts.push_back(r);
    verts.push_back(g);
    verts.push_back(b);
  }
  const uint32_t faces[8][3] = {
      {0, 1, 2}, {0, 2, 3}, {0, 3, 4}, {0, 4, 1},
      {5, 2, 1}, {5, 3, 2}, {5, 4, 3}, {5, 1, 4},
  };
  for (int f = 0; f < 8; ++f) {
    idx.push_back(base + faces[f][0]);
    idx.push_back(base + faces[f][1]);
    idx.push_back(base + faces[f][2]);
  }
}

std::vector<int> build_region_subnet_map(const BrainMeshScene& scene) {
  std::vector<int> reg_sub;
  if (scene.mosaic && scene.connectivity && scene.connectivity->number_of_regions > 0) {
    reg_sub.assign(static_cast<size_t>(scene.connectivity->number_of_regions), -1);
    for (size_t s = 0; s < scene.mosaic->subnets.size(); ++s) {
      for (int32_t r : scene.mosaic->subnets[s].node_indices) {
        if (r >= 0 && r < static_cast<int32_t>(reg_sub.size())) {
          reg_sub[static_cast<size_t>(r)] = static_cast<int>(s);
        }
      }
    }
  }
  return reg_sub;
}

void compute_bounds(const std::vector<float>& tri_vertices,
                    const std::vector<float>& line_vertices,
                    std::array<float, 3>& out_center,
                    float& out_radius) {
  float minx = std::numeric_limits<float>::max();
  float miny = minx, minz = minx;
  float maxx = std::numeric_limits<float>::lowest();
  float maxy = maxx, maxz = maxx;
  bool any = false;

  auto scan = [&](const std::vector<float>& buf) {
    for (size_t i = 0; i + 8 < buf.size(); i += 9) {
      const float x = buf[i], y = buf[i + 1], z = buf[i + 2];
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
      minx = std::min(minx, x);
      miny = std::min(miny, y);
      minz = std::min(minz, z);
      maxx = std::max(maxx, x);
      maxy = std::max(maxy, y);
      maxz = std::max(maxz, z);
      any = true;
    }
  };
  scan(tri_vertices);
  scan(line_vertices);

  if (!any) {
    out_center = {0.0f, 0.0f, 0.0f};
    out_radius = 100.0f;
    return;
  }
  out_center = {0.5f * (minx + maxx), 0.5f * (miny + maxy), 0.5f * (minz + maxz)};
  const float dx = maxx - out_center[0];
  const float dy = maxy - out_center[1];
  const float dz = maxz - out_center[2];
  out_radius = std::max(10.0f, std::sqrt(dx * dx + dy * dy + dz * dz));
}

bool ray_sphere_intersect(const std::array<float, 3>& ro,
                          const std::array<float, 3>& rd,
                          const std::array<float, 3>& c,
                          float radius,
                          float& out_t) {
  const float ocx = ro[0] - c[0];
  const float ocy = ro[1] - c[1];
  const float ocz = ro[2] - c[2];
  const float b = ocx * rd[0] + ocy * rd[1] + ocz * rd[2];
  const float cc = ocx * ocx + ocy * ocy + ocz * ocz - radius * radius;
  const float disc = b * b - cc;
  if (disc < 0.0f) return false;
  const float s = std::sqrt(disc);
  float t = -b - s;
  if (t < 0.0f) t = -b + s;
  if (t < 0.0f) return false;
  out_t = t;
  return true;
}

bool ray_triangle_intersect(const std::array<float, 3>& ro,
                            const std::array<float, 3>& rd,
                            const std::array<float, 3>& v0,
                            const std::array<float, 3>& v1,
                            const std::array<float, 3>& v2,
                            float& out_t) {
  const float e1x = v1[0] - v0[0], e1y = v1[1] - v0[1], e1z = v1[2] - v0[2];
  const float e2x = v2[0] - v0[0], e2y = v2[1] - v0[1], e2z = v2[2] - v0[2];
  const float px = rd[1] * e2z - rd[2] * e2y;
  const float py = rd[2] * e2x - rd[0] * e2z;
  const float pz = rd[0] * e2y - rd[1] * e2x;
  const float det = e1x * px + e1y * py + e1z * pz;
  if (std::fabs(det) < 1e-6f) return false;
  const float inv_det = 1.0f / det;
  const float tx = ro[0] - v0[0], ty = ro[1] - v0[1], tz = ro[2] - v0[2];
  const float u = (tx * px + ty * py + tz * pz) * inv_det;
  if (u < 0.0f || u > 1.0f) return false;
  const float qx = ty * e1z - tz * e1y;
  const float qy = tz * e1x - tx * e1z;
  const float qz = tx * e1y - ty * e1x;
  const float v = (rd[0] * qx + rd[1] * qy + rd[2] * qz) * inv_det;
  if (v < 0.0f || u + v > 1.0f) return false;
  const float t = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
  if (t <= 1e-4f) return false;
  out_t = t;
  return true;
}

}  // namespace

std::array<float, 3> brain_value_to_rgb(float norm01) {
  if (!std::isfinite(norm01)) return {0.48f, 0.54f, 0.50f};
  const float t = std::clamp(norm01, 0.0f, 1.0f);
  if (t < 0.25f) {
    const float k = t / 0.25f;
    return {0.06f, 0.18f + 0.34f * k, 0.42f + 0.32f * k};
  }
  if (t < 0.5f) {
    const float k = (t - 0.25f) / 0.25f;
    return {0.06f + 0.16f * k, 0.52f + 0.40f * k, 0.74f - 0.36f * k};
  }
  if (t < 0.75f) {
    const float k = (t - 0.5f) / 0.25f;
    return {0.22f + 0.73f * k, 0.92f - 0.14f * k, 0.38f - 0.26f * k};
  }
  const float k = (t - 0.75f) / 0.25f;
  return {0.95f + 0.05f * k, 0.78f - 0.54f * k, 0.12f + 0.06f * k};
}

void compute_timeseries_range(const TimeSeriesData* ts, float& out_min, float& out_max) {
  out_min = -1.0f;
  out_max = 1.0f;
  if (!ts || ts->data.empty()) return;
  float mn = std::numeric_limits<float>::max();
  float mx = std::numeric_limits<float>::lowest();
  bool any = false;
  for (float v : ts->data) {
    if (!std::isfinite(v)) continue;
    mn = std::min(mn, v);
    mx = std::max(mx, v);
    any = true;
  }
  if (!any) return;
  out_min = mn;
  out_max = std::max(mn + 1e-4f, mx);
}

float sample_timeseries_scalar(const TimeSeriesData* ts, int t_idx, int var_idx, int space_idx) {
  if (!ts || ts->data.empty() || ts->shape[0] <= 0 || ts->shape[2] <= 0) return 0.0f;
  const int64_t T = ts->shape[0];
  const int64_t V = std::max<int64_t>(1, ts->shape[1]);
  const int64_t S = ts->shape[2];
  const int64_t M = std::max<int64_t>(1, ts->shape[3]);
  const int64_t t = std::clamp<int64_t>(t_idx, 0, T - 1);
  const int64_t v = std::clamp<int64_t>(var_idx, 0, V - 1);
  if (space_idx < 0 || space_idx >= S) return 0.0f;
  const size_t idx = static_cast<size_t>(((t * V + v) * S + space_idx) * M);
  return (idx < ts->data.size()) ? ts->data[idx] : 0.0f;
}

void build_brain_mesh(const BrainMeshScene& scene,
                      const BrainMeshOptions& opt,
                      BrainMeshOutput& out,
                      float precomputed_ts_min,
                      float precomputed_ts_max) {
  out.tri_vertices.clear();
  out.tri_indices.clear();
  out.line_vertices.clear();

  float ts_min = -1.0f;
  float ts_max = 1.0f;
  const bool use_scalar = (scene.scalar_overlay && !scene.scalar_overlay->empty());
  if (use_scalar) {
    float mn = std::numeric_limits<float>::max();
    float mx = std::numeric_limits<float>::lowest();
    bool any = false;
    for (float v : *scene.scalar_overlay) {
      if (!std::isfinite(v)) continue;
      mn = std::min(mn, v);
      mx = std::max(mx, v);
      any = true;
    }
    if (any) {
      ts_min = mn;
      ts_max = std::max(mn + 1e-5f, mx);
    }
  } else if (scene.timeseries && !scene.timeseries->data.empty()) {
    if (precomputed_ts_min < precomputed_ts_max) {
      ts_min = precomputed_ts_min;
      ts_max = precomputed_ts_max;
    } else {
      compute_timeseries_range(scene.timeseries, ts_min, ts_max);
    }
  }
  out.ts_min = ts_min;
  out.ts_max = ts_max;

  const float inv_span = 1.0f / std::max(1e-5f, ts_max - ts_min);
  auto norm_val = [&](float v) -> float { return (v - ts_min) * inv_span; };

  const std::vector<int> reg_sub = build_region_subnet_map(scene);

  // 1. Cortical surface (SurfaceActivity or muted reference for Sensors3D)
  if (scene.surface &&
      (opt.mode == BrainMeshMode::SurfaceActivity || opt.mode == BrainMeshMode::Sensors3D)) {
    const auto& s = *scene.surface;
    const size_t nv = std::min<size_t>(
        static_cast<size_t>(std::max<int64_t>(0, s.number_of_vertices)),
        s.vertices.size() / 3);
    out.tri_vertices.reserve(nv * 9);

    for (size_t i = 0; i < nv; ++i) {
      float x = static_cast<float>(s.vertices[i * 3 + 0]);
      const float y = static_cast<float>(s.vertices[i * 3 + 1]);
      const float z = static_cast<float>(s.vertices[i * 3 + 2]);
      if (opt.split_hemispheres && i < s.hemisphere_mask.size()) {
        x += (s.hemisphere_mask[i] != 0) ? 18.0f : -18.0f;
      }
      const float nx =
          (i * 3 + 2 < s.vertex_normals.size()) ? static_cast<float>(s.vertex_normals[i * 3 + 0]) : 0.0f;
      const float ny =
          (i * 3 + 2 < s.vertex_normals.size()) ? static_cast<float>(s.vertex_normals[i * 3 + 1]) : 0.0f;
      const float nz =
          (i * 3 + 2 < s.vertex_normals.size()) ? static_cast<float>(s.vertex_normals[i * 3 + 2]) : 1.0f;

      std::array<float, 3> col{0.68f, 0.72f, 0.76f};
      if (opt.mode == BrainMeshMode::Sensors3D) {
        col = {0.36f, 0.40f, 0.44f};
      } else {
        int reg = -1;
        if (scene.region_mapping && i < scene.region_mapping->array_data.size()) {
          reg = static_cast<int>(scene.region_mapping->array_data[i]);
        }
        if (use_scalar) {
          if (scene.scalar_overlay->size() == nv) {
            col = brain_value_to_rgb(norm_val((*scene.scalar_overlay)[i]));
          } else if (reg >= 0 && static_cast<size_t>(reg) < scene.scalar_overlay->size()) {
            col = brain_value_to_rgb(norm_val((*scene.scalar_overlay)[static_cast<size_t>(reg)]));
          }
        } else if (scene.timeseries && !scene.timeseries->data.empty()) {
          if (scene.timeseries->time_series_type == "TimeSeriesSurface" &&
              static_cast<int64_t>(i) < scene.timeseries->shape[2]) {
            col = brain_value_to_rgb(norm_val(
                sample_timeseries_scalar(scene.timeseries, opt.scrub_time_idx, opt.state_var_idx,
                                         static_cast<int>(i))));
          } else if (reg >= 0 && reg < scene.timeseries->shape[2]) {
            col = brain_value_to_rgb(norm_val(
                sample_timeseries_scalar(scene.timeseries, opt.scrub_time_idx, opt.state_var_idx, reg)));
          }
        } else if (reg >= 0 && reg < static_cast<int>(reg_sub.size()) &&
                   reg_sub[static_cast<size_t>(reg)] >= 0) {
          col = kSubnetColors[static_cast<size_t>(reg_sub[static_cast<size_t>(reg)]) % kSubnetColors.size()];
        } else if (reg >= 0) {
          col = brain_value_to_rgb(static_cast<float>((reg * 37) % 100) / 100.0f);
        }
        if (reg >= 0 && reg == opt.selected_region) {
          col = {1.0f, 0.88f, 0.20f};
        }
      }
      out.tri_vertices.insert(out.tri_vertices.end(),
                              {x, y, z, nx, ny, nz, col[0], col[1], col[2]});
    }

    out.tri_indices.reserve(s.triangles.size());
    std::vector<uint8_t> is_border;
    const bool check_borders = opt.show_region_borders && opt.mode == BrainMeshMode::SurfaceActivity &&
                               scene.region_mapping &&
                               scene.region_mapping->array_data.size() >= nv && nv > 0;
    if (check_borders) is_border.assign(nv, 0u);

    for (size_t t = 0; t + 2 < s.triangles.size(); t += 3) {
      const int64_t i0 = s.triangles[t];
      const int64_t i1 = s.triangles[t + 1];
      const int64_t i2 = s.triangles[t + 2];
      if (i0 < 0 || i1 < 0 || i2 < 0) continue;
      const size_t u0 = static_cast<size_t>(i0);
      const size_t u1 = static_cast<size_t>(i1);
      const size_t u2 = static_cast<size_t>(i2);
      if (u0 >= nv || u1 >= nv || u2 >= nv) continue;
      out.tri_indices.push_back(static_cast<uint32_t>(u0));
      out.tri_indices.push_back(static_cast<uint32_t>(u1));
      out.tri_indices.push_back(static_cast<uint32_t>(u2));
      if (check_borders) {
        const int64_t r0 = scene.region_mapping->array_data[u0];
        const int64_t r1 = scene.region_mapping->array_data[u1];
        const int64_t r2 = scene.region_mapping->array_data[u2];
        if (r0 != r1 || r1 != r2) {
          is_border[u0] = 1u;
          is_border[u1] = 1u;
          is_border[u2] = 1u;
        }
      }
    }

    if (check_borders) {
      for (size_t vi = 0; vi < nv; ++vi) {
        if (is_border[vi]) {
          out.tri_vertices[vi * 9 + 6] *= 0.65f;
          out.tri_vertices[vi * 9 + 7] *= 0.65f;
          out.tri_vertices[vi * 9 + 8] *= 0.65f;
        }
      }
    }
  }

  // 2. Connectome region nodes & thresholded structural edges
  if (scene.connectivity &&
      (opt.mode == BrainMeshMode::Connectome3D ||
       (opt.mode == BrainMeshMode::SurfaceActivity && !scene.surface))) {
    const auto& c = *scene.connectivity;
    const size_t N = std::min<size_t>(
        static_cast<size_t>(std::max<int64_t>(0, c.number_of_regions)),
        c.centres.size() / 3);
    double w_max = 1e-9;
    for (double w : c.weights) w_max = std::max(w_max, std::fabs(w));

    for (size_t i = 0; i < N; ++i) {
      float x = static_cast<float>(c.centres[i * 3 + 0]);
      const float y = static_cast<float>(c.centres[i * 3 + 1]);
      const float z = static_cast<float>(c.centres[i * 3 + 2]);
      if (opt.split_hemispheres && i < c.hemispheres.size()) {
        x += (c.hemispheres[i] != 0) ? 18.0f : -18.0f;
      }
      std::array<float, 3> col =
          (i < c.hemispheres.size() && c.hemispheres[i] != 0)
              ? std::array<float, 3>{0.98f, 0.58f, 0.14f}
              : std::array<float, 3>{0.18f, 0.72f, 0.96f};
      if (i < reg_sub.size() && reg_sub[i] >= 0) {
        col = kSubnetColors[static_cast<size_t>(reg_sub[i]) % kSubnetColors.size()];
      }
      if (use_scalar && i < scene.scalar_overlay->size()) {
        col = brain_value_to_rgb(norm_val((*scene.scalar_overlay)[i]));
      } else if (scene.timeseries && !scene.timeseries->data.empty() &&
          static_cast<int64_t>(i) < scene.timeseries->shape[2]) {
        col = brain_value_to_rgb(norm_val(
            sample_timeseries_scalar(scene.timeseries, opt.scrub_time_idx, opt.state_var_idx,
                                     static_cast<int>(i))));
      }
      if (static_cast<int>(i) == opt.selected_region) {
        col = {1.0f, 0.88f, 0.20f};
      }
      const float rad = (static_cast<int>(i) == opt.selected_region) ? 5.2f : 3.4f;
      push_octa_sphere(out.tri_vertices, out.tri_indices, x, y, z, rad, col[0], col[1], col[2]);
    }

    const size_t w_stride = static_cast<size_t>(std::max<int64_t>(0, c.number_of_regions));
    if (opt.show_edges && N > 0 && w_stride >= N && c.weights.size() >= N * w_stride) {
      const double thresh = static_cast<double>(opt.edge_threshold_norm) * w_max;
      for (size_t i = 0; i < N; ++i) {
        float x0 = static_cast<float>(c.centres[i * 3 + 0]);
        if (opt.split_hemispheres && i < c.hemispheres.size()) {
          x0 += (c.hemispheres[i] != 0) ? 18.0f : -18.0f;
        }
        const float y0 = static_cast<float>(c.centres[i * 3 + 1]);
        const float z0 = static_cast<float>(c.centres[i * 3 + 2]);
        for (size_t j = i + 1; j < N; ++j) {
          const double w =
              std::max(std::fabs(c.weights[i * w_stride + j]), std::fabs(c.weights[j * w_stride + i]));
          if (w < thresh) continue;
          float x1 = static_cast<float>(c.centres[j * 3 + 0]);
          if (opt.split_hemispheres && j < c.hemispheres.size()) {
            x1 += (c.hemispheres[j] != 0) ? 18.0f : -18.0f;
          }
          const float y1 = static_cast<float>(c.centres[j * 3 + 1]);
          const float z1 = static_cast<float>(c.centres[j * 3 + 2]);
          const float wn = static_cast<float>(w / w_max);
          const float er = 0.20f + 0.65f * wn;
          const float eg = 0.50f + 0.35f * wn;
          const float eb = 0.85f - 0.30f * wn;
          out.line_vertices.insert(out.line_vertices.end(), {x0, y0, z0, 0, 0, 1, er, eg, eb});
          out.line_vertices.insert(out.line_vertices.end(), {x1, y1, z1, 0, 0, 1, er, eg, eb});
        }
      }
    }
  }

  // 3. Sensors markers
  if (scene.sensors && opt.mode == BrainMeshMode::Sensors3D) {
    const auto& sn = *scene.sensors;
    const int64_t n_sens = std::min<int64_t>(
        std::max<int64_t>(0, sn.number_of_sensors),
        static_cast<int64_t>(sn.locations.size() / 3));
    for (int64_t i = 0; i < n_sens; ++i) {
      const float x = static_cast<float>(sn.locations[static_cast<size_t>(i * 3 + 0)]);
      const float y = static_cast<float>(sn.locations[static_cast<size_t>(i * 3 + 1)]);
      const float z = static_cast<float>(sn.locations[static_cast<size_t>(i * 3 + 2)]);
      std::array<float, 3> col{1.0f, 0.72f, 0.14f};
      if (scene.timeseries && !scene.timeseries->data.empty() && i < scene.timeseries->shape[2]) {
        col = brain_value_to_rgb(norm_val(
            sample_timeseries_scalar(scene.timeseries, opt.scrub_time_idx, opt.state_var_idx,
                                     static_cast<int>(i))));
      }
      push_octa_sphere(out.tri_vertices, out.tri_indices, x, y, z, 2.8f, col[0], col[1], col[2]);
    }
  }

  // 4. White-matter tracts
  if (scene.tracts && opt.mode == BrainMeshMode::Tracts3D) {
    const auto& tr = *scene.tracts;
    const uint64_t max_pts = static_cast<uint64_t>(tr.vertices.size() / 3);
    for (size_t k = 0; k + 1 < tr.tract_start_idx.size(); ++k) {
      const uint64_t a = tr.tract_start_idx[k];
      const uint64_t b = std::min(tr.tract_start_idx[k + 1], max_pts);
      if (a >= b) continue;
      for (uint64_t p = a; p + 1 < b; ++p) {
        const float* p0 = &tr.vertices[static_cast<size_t>(p * 3)];
        const float* p1 = &tr.vertices[static_cast<size_t>((p + 1) * 3)];
        const float dx = std::fabs(p1[0] - p0[0]);
        const float dy = std::fabs(p1[1] - p0[1]);
        const float dz = std::fabs(p1[2] - p0[2]);
        const float n = std::sqrt(dx * dx + dy * dy + dz * dz) + 1e-6f;
        out.line_vertices.insert(out.line_vertices.end(),
                                 {p0[0], p0[1], p0[2], 0, 0, 1, dx / n, dy / n, dz / n});
        out.line_vertices.insert(out.line_vertices.end(),
                                 {p1[0], p1[1], p1[2], 0, 0, 1, dx / n, dy / n, dz / n});
      }
    }
  }

  compute_bounds(out.tri_vertices, out.line_vertices, out.center, out.bounding_radius);
}

bool update_brain_mesh_colors(const BrainMeshScene& scene,
                              const BrainMeshOptions& opt,
                              BrainMeshOutput& out) {
  const bool use_scalar = (scene.scalar_overlay && !scene.scalar_overlay->empty());
  if (!use_scalar && (!scene.timeseries || scene.timeseries->data.empty())) return false;
  const float inv_span = 1.0f / std::max(1e-5f, out.ts_max - out.ts_min);
  auto norm_val = [&](float v) -> float { return (v - out.ts_min) * inv_span; };

  if (opt.mode == BrainMeshMode::SurfaceActivity && scene.surface) {
    const size_t nv = std::min<size_t>(
        static_cast<size_t>(std::max<int64_t>(0, scene.surface->number_of_vertices)),
        scene.surface->vertices.size() / 3);
    if (out.tri_vertices.size() != nv * 9) return false;

    const bool is_surface_ts = (!use_scalar && scene.timeseries &&
                                scene.timeseries->time_series_type == "TimeSeriesSurface");
    for (size_t i = 0; i < nv; ++i) {
      int reg = -1;
      if (scene.region_mapping && i < scene.region_mapping->array_data.size()) {
        reg = static_cast<int>(scene.region_mapping->array_data[i]);
      }
      std::array<float, 3> col{0.68f, 0.72f, 0.76f};
      if (use_scalar) {
        if (scene.scalar_overlay->size() == nv) {
          col = brain_value_to_rgb(norm_val((*scene.scalar_overlay)[i]));
        } else if (reg >= 0 && static_cast<size_t>(reg) < scene.scalar_overlay->size()) {
          col = brain_value_to_rgb(norm_val((*scene.scalar_overlay)[static_cast<size_t>(reg)]));
        }
      } else if (is_surface_ts && static_cast<int64_t>(i) < scene.timeseries->shape[2]) {
        col = brain_value_to_rgb(norm_val(
            sample_timeseries_scalar(scene.timeseries, opt.scrub_time_idx, opt.state_var_idx,
                                     static_cast<int>(i))));
      } else if (reg >= 0 && reg < scene.timeseries->shape[2]) {
        col = brain_value_to_rgb(norm_val(
            sample_timeseries_scalar(scene.timeseries, opt.scrub_time_idx, opt.state_var_idx, reg)));
      }
      if (reg >= 0 && reg == opt.selected_region) {
        col = {1.0f, 0.88f, 0.20f};
      }
      out.tri_vertices[i * 9 + 6] = col[0];
      out.tri_vertices[i * 9 + 7] = col[1];
      out.tri_vertices[i * 9 + 8] = col[2];
    }
    return true;
  }

  if (scene.connectivity &&
      (opt.mode == BrainMeshMode::Connectome3D ||
       (opt.mode == BrainMeshMode::SurfaceActivity && !scene.surface))) {
    const size_t N = std::min<size_t>(
        static_cast<size_t>(std::max<int64_t>(0, scene.connectivity->number_of_regions)),
        scene.connectivity->centres.size() / 3);
    if (out.tri_vertices.size() != N * 6 * 9) return false;
    for (size_t i = 0; i < N; ++i) {
      std::array<float, 3> col{0.18f, 0.72f, 0.96f};
      if (use_scalar && i < scene.scalar_overlay->size()) {
        const float v = (*scene.scalar_overlay)[i];
        if (std::isfinite(v)) col = brain_value_to_rgb(norm_val(v));
      } else if (scene.timeseries && !scene.timeseries->data.empty() &&
                 static_cast<int64_t>(i) < scene.timeseries->shape[2]) {
        col = brain_value_to_rgb(norm_val(
            sample_timeseries_scalar(scene.timeseries, opt.scrub_time_idx, opt.state_var_idx,
                                     static_cast<int>(i))));
      }
      if (static_cast<int>(i) == opt.selected_region) {
        col = {1.0f, 0.88f, 0.20f};
      }
      for (size_t k = 0; k < 6; ++k) {
        const size_t base = (i * 6 + k) * 9;
        out.tri_vertices[base + 6] = col[0];
        out.tri_vertices[base + 7] = col[1];
        out.tri_vertices[base + 8] = col[2];
      }
    }
    return true;
  }

  return false;
}

int pick_brain_region_from_ray(const BrainMeshScene& scene,
                               const BrainMeshOptions& opt,
                               const std::array<float, 3>& ray_origin,
                               const std::array<float, 3>& ray_dir) {
  float rd_len = std::sqrt(ray_dir[0] * ray_dir[0] + ray_dir[1] * ray_dir[1] + ray_dir[2] * ray_dir[2]);
  if (rd_len < 1e-6f) return -1;
  const std::array<float, 3> rd{ray_dir[0] / rd_len, ray_dir[1] / rd_len, ray_dir[2] / rd_len};

  float best_t = std::numeric_limits<float>::max();
  int best_region = -1;

  // Prefer cortical triangle picking when surface + region_mapping are active.
  if (scene.surface && scene.region_mapping &&
      opt.mode == BrainMeshMode::SurfaceActivity) {
    const auto& s = *scene.surface;
    const size_t nv = std::min<size_t>(
        static_cast<size_t>(std::max<int64_t>(0, s.number_of_vertices)),
        s.vertices.size() / 3);
    const auto& rm = scene.region_mapping->array_data;
    auto vert_pos = [&](size_t idx) -> std::array<float, 3> {
      float x = static_cast<float>(s.vertices[idx * 3 + 0]);
      if (opt.split_hemispheres && idx < s.hemisphere_mask.size()) {
        x += (s.hemisphere_mask[idx] != 0) ? 18.0f : -18.0f;
      }
      return {x, static_cast<float>(s.vertices[idx * 3 + 1]),
              static_cast<float>(s.vertices[idx * 3 + 2])};
    };

    for (size_t t = 0; t + 2 < s.triangles.size(); t += 3) {
      const int64_t i0 = s.triangles[t];
      const int64_t i1 = s.triangles[t + 1];
      const int64_t i2 = s.triangles[t + 2];
      if (i0 < 0 || i1 < 0 || i2 < 0) continue;
      const size_t u0 = static_cast<size_t>(i0);
      const size_t u1 = static_cast<size_t>(i1);
      const size_t u2 = static_cast<size_t>(i2);
      if (u0 >= nv || u1 >= nv || u2 >= nv) continue;
      float hit_t = 0.0f;
      if (ray_triangle_intersect(ray_origin, rd, vert_pos(u0), vert_pos(u1), vert_pos(u2), hit_t)) {
        if (hit_t < best_t && u0 < rm.size()) {
          best_t = hit_t;
          best_region = static_cast<int>(rm[u0]);
        }
      }
    }
    if (best_region >= 0) return best_region;
  }

  // Fall back to picking connectivity region spheres (generous touch hit radius).
  if (scene.connectivity) {
    const auto& c = *scene.connectivity;
    const size_t N = std::min<size_t>(
        static_cast<size_t>(std::max<int64_t>(0, c.number_of_regions)),
        c.centres.size() / 3);
    for (size_t i = 0; i < N; ++i) {
      float x = static_cast<float>(c.centres[i * 3 + 0]);
      if (opt.split_hemispheres && i < c.hemispheres.size()) {
        x += (c.hemispheres[i] != 0) ? 18.0f : -18.0f;
      }
      const std::array<float, 3> center{
          x, static_cast<float>(c.centres[i * 3 + 1]), static_cast<float>(c.centres[i * 3 + 2])};
      float hit_t = 0.0f;
      if (ray_sphere_intersect(ray_origin, rd, center, 8.5f, hit_t) && hit_t < best_t) {
        best_t = hit_t;
        best_region = static_cast<int>(i);
      }
    }
  }

  return best_region;
}

}  // namespace viz
}  // namespace tvb_gui
