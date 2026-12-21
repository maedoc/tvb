// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "gl_viewport.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "../ui/theme.hpp"
#include "brain_mesh_builder.hpp"
#include "gl_loader.hpp"

namespace tvb_gui {
namespace viz {

namespace {

constexpr float kPi = 3.14159265f;

const char* kVertSrc = R"GLSL(
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
uniform mat4 uMVP;
out vec3 vNormal;
out vec3 vColor;
void main() {
  gl_Position = uMVP * vec4(aPos, 1.0);
  vNormal = aNormal;
  vColor = aColor;
}
)GLSL";

const char* kFragSrc = R"GLSL(
#version 330 core
in vec3 vNormal;
in vec3 vColor;
uniform int uLit;
uniform vec3 uLightDir;
out vec4 FragColor;
void main() {
  if (uLit == 0) {
    FragColor = vec4(vColor, 1.0);
    return;
  }
  vec3 n = normalize(vNormal);
  float diff = max(abs(dot(n, normalize(uLightDir))), 0.0);
  float rim = pow(1.0 - max(abs(n.z), 0.0), 2.0) * 0.18;
  vec3 col = vColor * (0.32 + 0.72 * diff) + vec3(rim * 0.2, rim * 0.4, rim * 0.25);
  FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
)GLSL";

std::array<float, 16> mul_mat4(const std::array<float, 16>& a,
                               const std::array<float, 16>& b) {
  std::array<float, 16> r{};
  for (int c = 0; c < 4; ++c) {
    for (int row = 0; row < 4; ++row) {
      float s = 0.0f;
      for (int k = 0; k < 4; ++k) s += a[k * 4 + row] * b[c * 4 + k];
      r[c * 4 + row] = s;
    }
  }
  return r;
}

std::array<float, 16> make_perspective(float fovy_rad, float aspect, float zn, float zf) {
  const float f = 1.0f / std::tan(fovy_rad * 0.5f);
  std::array<float, 16> m{};
  m[0] = f / std::max(0.05f, aspect);
  m[5] = f;
  m[10] = (zf + zn) / (zn - zf);
  m[11] = -1.0f;
  m[14] = (2.0f * zf * zn) / (zn - zf);
  return m;
}

std::array<float, 16> make_look_at(float ex, float ey, float ez,
                                   float cx, float cy, float cz,
                                   float ux, float uy, float uz) {
  float fx = cx - ex, fy = cy - ey, fz = cz - ez;
  float fl = std::sqrt(fx * fx + fy * fy + fz * fz) + 1e-6f;
  fx /= fl; fy /= fl; fz /= fl;

  float sx = fy * uz - fz * uy;
  float sy = fz * ux - fx * uz;
  float sz = fx * uy - fy * ux;
  float sl = std::sqrt(sx * sx + sy * sy + sz * sz) + 1e-6f;
  sx /= sl; sy /= sl; sz /= sl;

  float vx = sy * fz - sz * fy;
  float vy = sz * fx - sx * fz;
  float vz = sx * fy - sy * fx;

  std::array<float, 16> m{};
  m[0] = sx;  m[4] = sy;  m[8]  = sz;  m[12] = -(sx * ex + sy * ey + sz * ez);
  m[1] = vx;  m[5] = vy;  m[9]  = vz;  m[13] = -(vx * ex + vy * ey + vz * ez);
  m[2] = -fx; m[6] = -fy; m[10] = -fz; m[14] =  (fx * ex + fy * ey + fz * ez);
  m[15] = 1.0f;
  return m;
}

void value_to_colormap(float norm01, ImVec4& out_col) {
  if (!std::isfinite(norm01)) {
    out_col = ImVec4(0.48f, 0.54f, 0.50f, 1.0f);
    return;
  }
  const float t = std::clamp(norm01, 0.0f, 1.0f);
  if (t < 0.25f) {
    float k = t / 0.25f;
    out_col = ImVec4(0.05f, 0.15f + 0.35f * k, 0.35f + 0.35f * k, 1.0f);
  } else if (t < 0.5f) {
    float k = (t - 0.25f) / 0.25f;
    out_col = ImVec4(0.05f + 0.15f * k, 0.50f + 0.45f * k, 0.70f - 0.35f * k, 1.0f);
  } else if (t < 0.75f) {
    float k = (t - 0.5f) / 0.25f;
    out_col = ImVec4(0.20f + 0.75f * k, 0.95f - 0.15f * k, 0.35f - 0.25f * k, 1.0f);
  } else {
    float k = (t - 0.75f) / 0.25f;
    out_col = ImVec4(0.95f + 0.05f * k, 0.80f - 0.55f * k, 0.10f + 0.05f * k, 1.0f);
  }
}

void push_octa_sphere(std::vector<float>& verts, std::vector<unsigned int>& idx,
                      float cx, float cy, float cz, float radius,
                      float r, float g, float b) {
  const unsigned int base = static_cast<unsigned int>(verts.size() / 9);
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
  const unsigned int faces[8][3] = {
      {0, 1, 2}, {0, 2, 3}, {0, 3, 4}, {0, 4, 1},
      {5, 2, 1}, {5, 3, 2}, {5, 4, 3}, {5, 1, 4},
  };
  for (int f = 0; f < 8; ++f) {
    idx.push_back(base + faces[f][0]);
    idx.push_back(base + faces[f][1]);
    idx.push_back(base + faces[f][2]);
  }
}

float sample_ts_value(const TimeSeriesData* ts, int t_idx, int space_idx) {
  if (!ts || ts->data.empty() || ts->shape[0] <= 0 || ts->shape[2] <= 0) return 0.0f;
  const int64_t T = ts->shape[0];
  const int64_t V = std::max<int64_t>(1, ts->shape[1]);
  const int64_t S = ts->shape[2];
  const int64_t M = std::max<int64_t>(1, ts->shape[3]);
  const int64_t t = std::clamp<int64_t>(t_idx, 0, T - 1);
  if (space_idx < 0 || space_idx >= S) return 0.0f;
  const size_t idx = static_cast<size_t>((t * V * S + space_idx) * M);
  return (idx < ts->data.size()) ? ts->data[idx] : 0.0f;
}

}  // namespace

GlViewport::~GlViewport() { shutdown(); }

void GlViewport::shutdown() {
  if (!gl_initialized_) return;
  auto& gl = gl_procs();
  if (gl.loaded && SDL_GL_GetCurrentContext() != nullptr) {
    if (color_tex_) glDeleteTextures(1, &color_tex_);
    if (depth_rb_) gl.DeleteRenderbuffers(1, &depth_rb_);
    if (fbo_) gl.DeleteFramebuffers(1, &fbo_);
    if (ebo_) gl.DeleteBuffers(1, &ebo_);
    if (vbo_) gl.DeleteBuffers(1, &vbo_);
    if (line_vbo_) gl.DeleteBuffers(1, &line_vbo_);
    if (vao_) gl.DeleteVertexArrays(1, &vao_);
    if (prog_) gl.DeleteProgram(prog_);
  }
  fbo_ = color_tex_ = depth_rb_ = prog_ = vao_ = vbo_ = ebo_ = line_vbo_ = 0;
  fbo_w_ = fbo_h_ = 0;
  gl_initialized_ = false;
  gpu_buffers_dirty_ = true;
}

bool GlViewport::ensure_gl() {
  if (gl_initialized_) return true;
  if (!init_gl_functions()) return false;
  auto& gl = gl_procs();

  auto compile = [&](GLenum type, const char* src) -> GLuint {
    GLuint s = gl.CreateShader(type);
    gl.ShaderSource(s, 1, &src, nullptr);
    gl.CompileShader(s);
    GLint ok = 0;
    gl.GetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
      gl.DeleteShader(s);
      return 0;
    }
    return s;
  };
  GLuint vs = compile(GL_VERTEX_SHADER, kVertSrc);
  GLuint fs = compile(GL_FRAGMENT_SHADER, kFragSrc);
  if (!vs || !fs) {
    if (vs) gl.DeleteShader(vs);
    if (fs) gl.DeleteShader(fs);
    return false;
  }
  prog_ = gl.CreateProgram();
  gl.AttachShader(prog_, vs);
  gl.AttachShader(prog_, fs);
  gl.LinkProgram(prog_);
  gl.DeleteShader(vs);
  gl.DeleteShader(fs);

  GLint linked = 0;
  gl.GetProgramiv(prog_, GL_LINK_STATUS, &linked);
  if (!linked) {
    gl.DeleteProgram(prog_);
    prog_ = 0;
    return false;
  }

  gl.GenVertexArrays(1, &vao_);
  gl.GenBuffers(1, &vbo_);
  gl.GenBuffers(1, &ebo_);
  gl.GenBuffers(1, &line_vbo_);
  gl_initialized_ = (prog_ != 0 && vao_ != 0 && vbo_ != 0 && ebo_ != 0 && line_vbo_ != 0);
  if (!gl_initialized_) {
    if (ebo_) gl.DeleteBuffers(1, &ebo_);
    if (vbo_) gl.DeleteBuffers(1, &vbo_);
    if (line_vbo_) gl.DeleteBuffers(1, &line_vbo_);
    if (vao_) gl.DeleteVertexArrays(1, &vao_);
    if (prog_) gl.DeleteProgram(prog_);
    prog_ = vao_ = vbo_ = ebo_ = line_vbo_ = 0;
  }
  gpu_buffers_dirty_ = true;
  return gl_initialized_;
}

bool GlViewport::ensure_fbo(int w, int h) {
  w = std::clamp(w, 64, 4096);
  h = std::clamp(h, 64, 4096);
  if (fbo_ != 0 && fbo_w_ == w && fbo_h_ == h) return true;
  auto& gl = gl_procs();
  if (!gl.loaded) return false;

  if (color_tex_) glDeleteTextures(1, &color_tex_);
  if (depth_rb_) gl.DeleteRenderbuffers(1, &depth_rb_);
  if (fbo_) gl.DeleteFramebuffers(1, &fbo_);
  fbo_ = color_tex_ = depth_rb_ = 0;
  fbo_w_ = fbo_h_ = 0;

  GLint prev_draw_fbo = 0, prev_read_fbo = 0;
  glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prev_draw_fbo);
  glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &prev_read_fbo);
  gl.GenFramebuffers(1, &fbo_);
  gl.BindFramebuffer(GL_FRAMEBUFFER, fbo_);

  glGenTextures(1, &color_tex_);
  glBindTexture(GL_TEXTURE_2D, color_tex_);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color_tex_, 0);

  gl.GenRenderbuffers(1, &depth_rb_);
  gl.BindRenderbuffer(GL_RENDERBUFFER, depth_rb_);
  gl.RenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, w, h);
  gl.FramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, depth_rb_);

  const bool complete = (gl.CheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
  gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, static_cast<GLuint>(prev_draw_fbo));
  gl.BindFramebuffer(GL_READ_FRAMEBUFFER, static_cast<GLuint>(prev_read_fbo));
  if (!complete) {
    if (color_tex_) glDeleteTextures(1, &color_tex_);
    if (depth_rb_) gl.DeleteRenderbuffers(1, &depth_rb_);
    if (fbo_) gl.DeleteFramebuffers(1, &fbo_);
    fbo_ = color_tex_ = depth_rb_ = 0;
    fbo_w_ = fbo_h_ = 0;
    return false;
  }
  fbo_w_ = w;
  fbo_h_ = h;
  return true;
}

void GlViewport::build_geometry(const BrainSceneInput& scene) {
  GeomCacheKey key;
  key.mode = mode;
  key.split_hemispheres = split_hemispheres;
  key.show_region_borders = show_region_borders;
  key.show_edges = show_edges;
  key.edge_threshold_norm = edge_threshold_norm;
  key.scrub_time_idx = scene.timeseries ? scrub_time_idx : 0;
  key.selected_region = selected_region;
  if (scene.surface) {
    key.surf_gid = scene.surface->gid.str();
    key.surf_nv = scene.surface->vertices.size();
    key.surf_nt = scene.surface->triangles.size();
  }
  if (scene.region_mapping) {
    key.rm_gid = scene.region_mapping->gid.str();
    key.rm_n = scene.region_mapping->array_data.size();
  }
  if (scene.connectivity) {
    key.conn_gid = scene.connectivity->gid.str();
    key.conn_nw = scene.connectivity->weights.size();
    key.conn_nc = scene.connectivity->centres.size();
  }
  if (scene.sensors) {
    key.sens_gid = scene.sensors->gid.str();
    key.sens_n = scene.sensors->locations.size();
  }
  if (scene.tracts) {
    key.tracts_gid = scene.tracts->gid.str();
    key.tracts_n = scene.tracts->vertices.size();
  }
  if (scene.timeseries) {
    key.ts_gid = scene.timeseries->gid.str();
    key.ts_n = scene.timeseries->data.size();
  }
  if (scene.mosaic) {
    key.mosaic_gid = scene.mosaic->gid.str();
    size_t mh = scene.mosaic->subnets.size();
    for (const auto& sn : scene.mosaic->subnets) {
      mh = mh * 131 + sn.node_indices.size();
    }
    key.mosaic_hash = mh;
  }
  const bool use_scalar = (scene.scalar_overlay && !scene.scalar_overlay->empty());
  if (use_scalar) {
    key.scalar_tag = scene.scalar_label;
    key.scalar_n = scene.scalar_overlay->size();
    uint64_t h = 1469598103934665603ULL;
    for (float fv : *scene.scalar_overlay) {
      uint32_t bits = 0;
      std::memcpy(&bits, &fv, sizeof(bits));
      h ^= bits;
      h *= 1099511628211ULL;
    }
    key.scalar_hash = h;
  }

  if (geom_cache_valid_ && geom_cache_key_ == key) {
    return;
  }

  tri_vertices_.clear();
  tri_indices_.clear();
  line_vertices_.clear();

  float ts_min = -1.0f, ts_max = 1.0f;
  has_active_cbar_ = false;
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
      has_active_cbar_ = true;
      active_cbar_min_ = ts_min;
      active_cbar_max_ = ts_max;
    }
  } else if (scene.timeseries && !scene.timeseries->data.empty()) {
    const std::string tgid = scene.timeseries->gid.str();
    const size_t tsz = scene.timeseries->data.size();
    const float tfirst = scene.timeseries->data.front();
    const float tlast = scene.timeseries->data.back();
    uint32_t fbits = 0, lbits = 0;
    std::memcpy(&fbits, &tfirst, sizeof(fbits));
    std::memcpy(&lbits, &tlast, sizeof(lbits));
    if (!ts_range_valid_ || ts_range_gid_ != tgid || ts_range_size_ != tsz ||
        ts_range_first_bits_ != fbits || ts_range_last_bits_ != lbits) {
      const auto [it_min, it_max] =
          std::minmax_element(scene.timeseries->data.begin(), scene.timeseries->data.end());
      cached_ts_min_ = std::isfinite(*it_min) ? *it_min : -1.0f;
      cached_ts_max_ = std::isfinite(*it_max) ? std::max(cached_ts_min_ + 1e-4f, *it_max)
                                              : (cached_ts_min_ + 1.0f);
      ts_range_gid_ = tgid;
      ts_range_size_ = tsz;
      ts_range_first_bits_ = fbits;
      ts_range_last_bits_ = lbits;
      ts_range_valid_ = true;
    }
    ts_min = cached_ts_min_;
    ts_max = cached_ts_max_;
    has_active_cbar_ = true;
    active_cbar_min_ = ts_min;
    active_cbar_max_ = ts_max;
  }
  auto norm_val = [&](float v) -> float { return (v - ts_min) / (ts_max - ts_min); };

  // Precompute subnetwork color mapping per region if Mosaic present
  std::vector<int> reg_sub;
  if (scene.mosaic && scene.connectivity && scene.connectivity->number_of_regions > 0) {
    reg_sub.assign(static_cast<size_t>(scene.connectivity->number_of_regions), -1);
    for (size_t s = 0; s < scene.mosaic->subnets.size(); ++s) {
      for (int32_t r : scene.mosaic->subnets[s].node_indices) {
        if (r >= 0 && r < static_cast<int32_t>(reg_sub.size())) reg_sub[static_cast<size_t>(r)] = static_cast<int>(s);
      }
    }
  }

  const ImVec4 sub_cols[6] = {
      {0.20f, 1.00f, 0.40f, 1.0f}, {1.00f, 0.69f, 0.00f, 1.0f},
      {0.00f, 0.90f, 1.00f, 1.0f}, {1.00f, 0.25f, 0.55f, 1.0f},
      {0.65f, 0.45f, 1.00f, 1.0f}, {0.95f, 0.95f, 0.30f, 1.0f},
  };

  // Surface mesh for SurfaceActivity (or semi-dimmed anatomical reference for Sensors3D)
  if (scene.surface && (mode == BrainVizMode::SurfaceActivity || mode == BrainVizMode::Sensors3D)) {
    const auto& s = *scene.surface;
    const size_t nv = std::min<size_t>(
        static_cast<size_t>(std::max<int64_t>(0, s.number_of_vertices)),
        s.vertices.size() / 3);
    tri_vertices_.reserve(nv * 9);

    for (size_t i = 0; i < nv; ++i) {
      float x = static_cast<float>(s.vertices[i * 3 + 0]);
      const float y = static_cast<float>(s.vertices[i * 3 + 1]);
      const float z = static_cast<float>(s.vertices[i * 3 + 2]);
      if (split_hemispheres && i < s.hemisphere_mask.size()) {
        x += (s.hemisphere_mask[i] != 0) ? 18.0f : -18.0f;
      }
      const float nx = (i * 3 + 2 < s.vertex_normals.size()) ? static_cast<float>(s.vertex_normals[i * 3 + 0]) : 0.0f;
      const float ny = (i * 3 + 2 < s.vertex_normals.size()) ? static_cast<float>(s.vertex_normals[i * 3 + 1]) : 0.0f;
      const float nz = (i * 3 + 2 < s.vertex_normals.size()) ? static_cast<float>(s.vertex_normals[i * 3 + 2]) : 1.0f;

      ImVec4 col(0.50f, 0.58f, 0.52f, 1.0f);
      if (mode == BrainVizMode::Sensors3D) {
        col = ImVec4(0.24f, 0.32f, 0.28f, 1.0f);
      } else {
        int reg = -1;
        if (scene.region_mapping && i < scene.region_mapping->array_data.size()) {
          reg = static_cast<int>(scene.region_mapping->array_data[i]);
        }
        if (use_scalar) {
          if (scene.scalar_overlay->size() == nv) {
            value_to_colormap(norm_val((*scene.scalar_overlay)[i]), col);
          } else if (reg >= 0 && static_cast<size_t>(reg) < scene.scalar_overlay->size()) {
            value_to_colormap(norm_val((*scene.scalar_overlay)[static_cast<size_t>(reg)]), col);
          }
        } else if (scene.timeseries && !scene.timeseries->data.empty()) {
          if (scene.timeseries->time_series_type == "TimeSeriesSurface" &&
              static_cast<int64_t>(i) < scene.timeseries->shape[2]) {
            value_to_colormap(norm_val(sample_ts_value(scene.timeseries, scrub_time_idx, static_cast<int>(i))), col);
          } else if (reg >= 0 && reg < scene.timeseries->shape[2]) {
            value_to_colormap(norm_val(sample_ts_value(scene.timeseries, scrub_time_idx, reg)), col);
          }
        } else if (reg >= 0 && reg < static_cast<int>(reg_sub.size()) && reg_sub[static_cast<size_t>(reg)] >= 0) {
          col = sub_cols[reg_sub[static_cast<size_t>(reg)] % 6];
        } else if (reg >= 0) {
          value_to_colormap(static_cast<float>((reg * 37) % 100) / 100.0f, col);
        }
        if (reg >= 0 && reg == selected_region) {
          col = ImVec4(1.0f, 0.95f, 0.35f, 1.0f);
        }
      }
      tri_vertices_.insert(tri_vertices_.end(), {x, y, z, nx, ny, nz, col.x, col.y, col.z});
    }

    tri_indices_.reserve(s.triangles.size());
    std::vector<uint8_t> is_border;
    const bool check_borders = show_region_borders && scene.region_mapping &&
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
      tri_indices_.push_back(static_cast<unsigned int>(u0));
      tri_indices_.push_back(static_cast<unsigned int>(u1));
      tri_indices_.push_back(static_cast<unsigned int>(u2));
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
          tri_vertices_[vi * 9 + 6] *= 0.65f;
          tri_vertices_[vi * 9 + 7] *= 0.65f;
          tri_vertices_[vi * 9 + 8] *= 0.65f;
        }
      }
    }
  }

  // Connectome spheres & thresholded edges
  if (scene.connectivity &&
      (mode == BrainVizMode::Connectome3D ||
       (mode == BrainVizMode::SurfaceActivity && !scene.surface))) {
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
      if (split_hemispheres && i < c.hemispheres.size()) {
        x += (c.hemispheres[i] != 0) ? 18.0f : -18.0f;
      }
      ImVec4 col = (i < c.hemispheres.size() && c.hemispheres[i] != 0)
                       ? ImVec4(1.0f, 0.65f, 0.15f, 1.0f)
                       : ImVec4(0.20f, 1.0f, 0.45f, 1.0f);
      if (i < reg_sub.size() && reg_sub[i] >= 0) col = sub_cols[reg_sub[i] % 6];
      if (use_scalar && i < scene.scalar_overlay->size()) {
        value_to_colormap(norm_val((*scene.scalar_overlay)[i]), col);
      } else if (scene.timeseries && !scene.timeseries->data.empty() &&
          static_cast<int64_t>(i) < scene.timeseries->shape[2]) {
        value_to_colormap(norm_val(sample_ts_value(scene.timeseries, scrub_time_idx, static_cast<int>(i))), col);
      }
      if (static_cast<int>(i) == selected_region) col = ImVec4(1.0f, 1.0f, 0.25f, 1.0f);
      const float rad = (static_cast<int>(i) == selected_region) ? 5.2f : 3.4f;
      push_octa_sphere(tri_vertices_, tri_indices_, x, y, z, rad, col.x, col.y, col.z);
    }

    const size_t w_stride = static_cast<size_t>(std::max<int64_t>(0, c.number_of_regions));
    if (show_edges && N > 0 && w_stride >= N && c.weights.size() >= N * w_stride) {
      const double thresh = edge_threshold_norm * w_max;
      for (size_t i = 0; i < N; ++i) {
        float x0 = static_cast<float>(c.centres[i * 3 + 0]);
        if (split_hemispheres && i < c.hemispheres.size()) x0 += (c.hemispheres[i] != 0) ? 18.0f : -18.0f;
        const float y0 = static_cast<float>(c.centres[i * 3 + 1]);
        const float z0 = static_cast<float>(c.centres[i * 3 + 2]);
        for (size_t j = 0; j < N; ++j) {
          if (i == j) continue;
          const double w = std::fabs(c.weights[i * w_stride + j]);
          if (w < thresh) continue;
          float x1 = static_cast<float>(c.centres[j * 3 + 0]);
          if (split_hemispheres && j < c.hemispheres.size()) x1 += (c.hemispheres[j] != 0) ? 18.0f : -18.0f;
          const float y1 = static_cast<float>(c.centres[j * 3 + 1]);
          const float z1 = static_cast<float>(c.centres[j * 3 + 2]);
          const float wn = static_cast<float>(w / w_max);
          line_vertices_.insert(line_vertices_.end(),
                                {x0, y0, z0, 0, 0, 1, 0.15f + 0.65f * wn, 0.65f * wn, 0.25f});
          line_vertices_.insert(line_vertices_.end(),
                                {x1, y1, z1, 0, 0, 1, 0.15f + 0.65f * wn, 0.65f * wn, 0.25f});
        }
      }
    }
  }

  // Sensors markers
  if (scene.sensors && mode == BrainVizMode::Sensors3D) {
    const auto& sn = *scene.sensors;
    const int64_t n_sens = std::min<int64_t>(
        std::max<int64_t>(0, sn.number_of_sensors),
        static_cast<int64_t>(sn.locations.size() / 3));
    for (int64_t i = 0; i < n_sens; ++i) {
      const float x = static_cast<float>(sn.locations[static_cast<size_t>(i * 3 + 0)]);
      const float y = static_cast<float>(sn.locations[static_cast<size_t>(i * 3 + 1)]);
      const float z = static_cast<float>(sn.locations[static_cast<size_t>(i * 3 + 2)]);
      ImVec4 col(1.0f, 0.72f, 0.10f, 1.0f);
      if (scene.timeseries && !scene.timeseries->data.empty() && i < scene.timeseries->shape[2]) {
        value_to_colormap(norm_val(sample_ts_value(scene.timeseries, scrub_time_idx, static_cast<int>(i))), col);
      }
      push_octa_sphere(tri_vertices_, tri_indices_, x, y, z, 2.8f, col.x, col.y, col.z);
    }
  }

  // White-matter tracts
  if (scene.tracts && mode == BrainVizMode::Tracts3D) {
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
        line_vertices_.insert(line_vertices_.end(),
                              {p0[0], p0[1], p0[2], 0, 0, 1, dx / n, dy / n, dz / n});
        line_vertices_.insert(line_vertices_.end(),
                              {p1[0], p1[1], p1[2], 0, 0, 1, dx / n, dy / n, dz / n});
      }
    }
  }

  geom_cache_key_ = std::move(key);
  geom_cache_valid_ = true;
  gpu_buffers_dirty_ = true;
}

bool GlViewport::render_gl_scene(const BrainSceneInput& /*scene*/, int w, int h) {
  auto& gl = gl_procs();
  if (!gl.loaded || !ensure_fbo(w, h)) return false;

  GLint prev_draw_fbo = 0, prev_read_fbo = 0;
  GLint prev_vp[4] = {0, 0, 0, 0};
  glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prev_draw_fbo);
  glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &prev_read_fbo);
  glGetIntegerv(GL_VIEWPORT, prev_vp);
  gl.BindFramebuffer(GL_FRAMEBUFFER, fbo_);
  glViewport(0, 0, w, h);
  const auto& pal = ui::active_palette();
  glClearColor(pal.bg_child.x, pal.bg_child.y, pal.bg_child.z, 1.0f);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  glEnable(GL_DEPTH_TEST);

  const float yr = yaw_deg * kPi / 180.0f;
  const float pr = std::clamp(pitch_deg, -85.0f, 85.0f) * kPi / 180.0f;
  const float ex = pan_x + distance * std::cos(pr) * std::cos(yr);
  const float ey = pan_y + distance * std::cos(pr) * std::sin(yr);
  const float ez = distance * std::sin(pr);
  const auto proj = make_perspective(45.0f * kPi / 180.0f,
                                     static_cast<float>(w) / static_cast<float>(std::max(1, h)),
                                     1.0f, 2000.0f);
  const auto view = make_look_at(ex, ey, ez, pan_x, pan_y, 0.0f, 0.0f, 0.0f, 1.0f);
  const auto mvp = mul_mat4(proj, view);

  gl.UseProgram(prog_);
  const GLint u_mvp = gl.GetUniformLocation(prog_, "uMVP");
  const GLint u_lit = gl.GetUniformLocation(prog_, "uLit");
  const GLint u_ldir = gl.GetUniformLocation(prog_, "uLightDir");
  gl.UniformMatrix4fv(u_mvp, 1, GL_FALSE, mvp.data());
  gl.Uniform3f(u_ldir, ex - pan_x, ey - pan_y, ez);

  gl.BindVertexArray(vao_);
  const GLsizei stride = static_cast<GLsizei>(9 * sizeof(float));
  if (!tri_vertices_.empty() && !tri_indices_.empty()) {
    gl.Uniform1i(u_lit, 1);
    gl.BindBuffer(GL_ARRAY_BUFFER, vbo_);
    gl.BindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo_);
    if (gpu_buffers_dirty_) {
      gl.BufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(tri_vertices_.size() * sizeof(float)),
                    tri_vertices_.data(), GL_DYNAMIC_DRAW);
      gl.BufferData(GL_ELEMENT_ARRAY_BUFFER,
                    static_cast<GLsizeiptr>(tri_indices_.size() * sizeof(unsigned int)),
                    tri_indices_.data(), GL_DYNAMIC_DRAW);
    }
    gl.VertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(0));
    gl.EnableVertexAttribArray(0);
    gl.VertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(3 * sizeof(float)));
    gl.EnableVertexAttribArray(1);
    gl.VertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(6 * sizeof(float)));
    gl.EnableVertexAttribArray(2);

    if (wireframe) glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
    glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(tri_indices_.size()), GL_UNSIGNED_INT, nullptr);
    if (wireframe) glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
  }

  if (!line_vertices_.empty()) {
    gl.Uniform1i(u_lit, 0);
    gl.BindBuffer(GL_ARRAY_BUFFER, line_vbo_);
    if (gpu_buffers_dirty_) {
      gl.BufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(line_vertices_.size() * sizeof(float)),
                    line_vertices_.data(), GL_DYNAMIC_DRAW);
    }
    gl.VertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(0));
    gl.EnableVertexAttribArray(0);
    gl.VertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(3 * sizeof(float)));
    gl.EnableVertexAttribArray(1);
    gl.VertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(6 * sizeof(float)));
    gl.EnableVertexAttribArray(2);
    glDrawArrays(GL_LINES, 0, static_cast<GLsizei>(line_vertices_.size() / 9));
  }
  gpu_buffers_dirty_ = false;

  gl.BindVertexArray(0);
  gl.UseProgram(0);
  glDisable(GL_DEPTH_TEST);
  gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, static_cast<GLuint>(prev_draw_fbo));
  gl.BindFramebuffer(GL_READ_FRAMEBUFFER, static_cast<GLuint>(prev_read_fbo));
  glViewport(prev_vp[0], prev_vp[1], prev_vp[2], prev_vp[3]);
  return true;
}

void GlViewport::render_software_fallback(const BrainSceneInput& scene,
                                          const ImVec2& p0, const ImVec2& p1) {
  ImDrawList* dl = ImGui::GetWindowDrawList();
  const auto& pal = ui::active_palette();
  dl->AddRectFilled(p0, p1, ImGui::ColorConvertFloat4ToU32(pal.bg_child));
  dl->AddRect(p0, p1, ImGui::ColorConvertFloat4ToU32(pal.border));

  const float cx = (p0.x + p1.x) * 0.5f;
  const float cy = (p0.y + p1.y) * 0.5f;
  const float scale = std::min(p1.x - p0.x, p1.y - p0.y) * 0.35f / std::max(40.0f, distance * 0.35f);
  const float yr = yaw_deg * kPi / 180.0f;
  const float pr = pitch_deg * kPi / 180.0f;

  auto project = [&](float x, float y, float z) -> ImVec2 {
    const float x1 = x * std::cos(yr) - y * std::sin(yr);
    const float y1 = x * std::sin(yr) + y * std::cos(yr);
    const float z2 = z * std::cos(pr) - y1 * std::sin(pr);
    return ImVec2(cx + x1 * scale, cy - z2 * scale);
  };

  if (scene.connectivity) {
    const auto& c = *scene.connectivity;
    const size_t N = std::min<size_t>(
        static_cast<size_t>(std::max<int64_t>(0, c.number_of_regions)),
        c.centres.size() / 3);
    const size_t w_stride = static_cast<size_t>(std::max<int64_t>(0, c.number_of_regions));
    const bool has_weights = (N > 0 && w_stride >= N && c.weights.size() >= N * w_stride);
    const ImU32 ecol = ImGui::ColorConvertFloat4ToU32(ImVec4(pal.border.x, pal.border.y, pal.border.z, 0.6f));
    const ImU32 ncol = ImGui::ColorConvertFloat4ToU32(pal.accent);
    for (size_t i = 0; i < N; ++i) {
      const ImVec2 a = project(static_cast<float>(c.centres[i * 3]),
                               static_cast<float>(c.centres[i * 3 + 1]),
                               static_cast<float>(c.centres[i * 3 + 2]));
      if (has_weights) {
        for (size_t j = i + 1; j < N; ++j) {
          if (std::fabs(c.weights[i * w_stride + j]) > 0.0) {
            const ImVec2 b = project(static_cast<float>(c.centres[j * 3]),
                                     static_cast<float>(c.centres[j * 3 + 1]),
                                     static_cast<float>(c.centres[j * 3 + 2]));
            dl->AddLine(a, b, ecol, 1.0f);
          }
        }
      }
      dl->AddCircleFilled(a, 4.0f, ncol);
    }
  }
  dl->AddText(ImVec2(p0.x + 8, p0.y + 8),
              ImGui::ColorConvertFloat4ToU32(pal.text_dim),
              "[3D VIEWPORT // SOFTWARE WIREFRAME FALLBACK]");
}

void GlViewport::handle_input(const ImVec2& canvas_p0, const ImVec2& canvas_sz,
                              const BrainSceneInput& scene) {
  ImGuiIO& io = ImGui::GetIO();
  if (ImGui::IsItemHovered()) {
    if (ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
      yaw_deg += io.MouseDelta.x * 0.45f;
      pitch_deg = std::clamp(pitch_deg + io.MouseDelta.y * 0.45f, -85.0f, 85.0f);
    }
    if (ImGui::IsMouseDragging(ImGuiMouseButton_Right)) {
      pan_x -= io.MouseDelta.x * 0.25f;
      pan_y += io.MouseDelta.y * 0.25f;
    }
    if (std::fabs(io.MouseWheel) > 0.0f) {
      distance = std::clamp(distance * std::pow(0.9f, io.MouseWheel), 35.0f, 800.0f);
    }
    if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
      const ImVec2 drag = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left);
      if (drag.x * drag.x + drag.y * drag.y < 16.0f &&
          canvas_sz.x > 10.0f && canvas_sz.y > 10.0f) {
        const float yr = yaw_deg * kPi / 180.0f;
        const float pr = std::clamp(pitch_deg, -85.0f, 85.0f) * kPi / 180.0f;
        const float ex = pan_x + distance * std::cos(pr) * std::cos(yr);
        const float ey = pan_y + distance * std::cos(pr) * std::sin(yr);
        const float ez = distance * std::sin(pr);
        auto norm3 = [](std::array<float, 3> v) -> std::array<float, 3> {
          const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
          return l > 1e-6f ? std::array<float, 3>{v[0] / l, v[1] / l, v[2] / l} : std::array<float, 3>{0, 0, 1};
        };
        const std::array<float, 3> fwd = norm3({pan_x - ex, pan_y - ey, -ez});
        const std::array<float, 3> right = norm3({fwd[1] * 1.0f - fwd[2] * 0.0f,
                                                  fwd[2] * 0.0f - fwd[0] * 1.0f,
                                                  0.0f});
        const std::array<float, 3> up = {
            right[1] * fwd[2] - right[2] * fwd[1],
            right[2] * fwd[0] - right[0] * fwd[2],
            right[0] * fwd[1] - right[1] * fwd[0]};
        const ImVec2 mp = io.MousePos;
        const float ndc_x = 2.0f * (mp.x - canvas_p0.x) / canvas_sz.x - 1.0f;
        const float ndc_y = 1.0f - 2.0f * (mp.y - canvas_p0.y) / canvas_sz.y;
        const float aspect = canvas_sz.x / canvas_sz.y;
        const float tan_h = std::tan(22.5f * kPi / 180.0f);
        const std::array<float, 3> rd = norm3({
            fwd[0] + ndc_x * aspect * tan_h * right[0] + ndc_y * tan_h * up[0],
            fwd[1] + ndc_x * aspect * tan_h * right[1] + ndc_y * tan_h * up[1],
            fwd[2] + ndc_x * aspect * tan_h * right[2] + ndc_y * tan_h * up[2]});
        BrainMeshScene ms{scene.surface, scene.region_mapping, scene.connectivity,
                          scene.sensors, scene.tracts, scene.timeseries,
                          scene.mosaic, scene.scalar_overlay};
        BrainMeshOptions mo;
        mo.mode = static_cast<BrainMeshMode>(static_cast<int>(mode));
        mo.split_hemispheres = split_hemispheres;
        mo.show_edges = show_edges;
        mo.show_region_borders = show_region_borders;
        mo.edge_threshold_norm = edge_threshold_norm;
        mo.scrub_time_idx = scrub_time_idx;
        mo.selected_region = selected_region;
        selected_region = pick_brain_region_from_ray(ms, mo, {ex, ey, ez}, rd);
      }
    }
  }
  if ((ImGui::IsWindowFocused() || ImGui::IsItemHovered()) &&
      !io.WantTextInput && !io.KeyCtrl && !io.KeySuper && !io.KeyAlt) {
    if (ImGui::IsKeyDown(ImGuiKey_A)) yaw_deg -= 1.8f;
    if (ImGui::IsKeyDown(ImGuiKey_D)) yaw_deg += 1.8f;
    if (ImGui::IsKeyDown(ImGuiKey_W)) pitch_deg = std::clamp(pitch_deg + 1.5f, -85.0f, 85.0f);
    if (ImGui::IsKeyDown(ImGuiKey_S)) pitch_deg = std::clamp(pitch_deg - 1.5f, -85.0f, 85.0f);
    if (ImGui::IsKeyDown(ImGuiKey_Q)) distance = std::clamp(distance - 2.5f, 35.0f, 800.0f);
    if (ImGui::IsKeyDown(ImGuiKey_E)) distance = std::clamp(distance + 2.5f, 35.0f, 800.0f);
    if (ImGui::IsKeyPressed(ImGuiKey_1, false)) { yaw_deg = 0.0f; pitch_deg = 0.0f; }
    if (ImGui::IsKeyPressed(ImGuiKey_2, false)) { yaw_deg = 90.0f; pitch_deg = 0.0f; }
    if (ImGui::IsKeyPressed(ImGuiKey_3, false)) { yaw_deg = 0.0f; pitch_deg = 84.0f; }
    if (ImGui::IsKeyPressed(ImGuiKey_4, false)) { yaw_deg = -40.0f; pitch_deg = 22.0f; }
    if (ImGui::IsKeyPressed(ImGuiKey_H, false)) split_hemispheres = !split_hemispheres;
    if (ImGui::IsKeyPressed(ImGuiKey_B, false)) show_region_borders = !show_region_borders;
    if (ImGui::IsKeyPressed(ImGuiKey_R, false)) {
      yaw_deg = -40.0f; pitch_deg = 22.0f; distance = 220.0f; pan_x = 0.0f; pan_y = 0.0f;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) playing = !playing;
  }
  if (playing && scene.timeseries && scene.timeseries->shape[0] > 1) {
    scrub_time_idx = (scrub_time_idx + 1) % static_cast<int>(scene.timeseries->shape[0]);
  }
  (void)canvas_p0;
  (void)canvas_sz;
}

void GlViewport::render(const char* id, const BrainSceneInput& scene, const ImVec2& size) {
  ImGui::PushID(id);
  const char* mode_names[4] = {"SURFACE", "CONNECTOME", "SENSORS", "TRACTS"};
  for (int m = 0; m < 4; ++m) {
    if (m > 0) ImGui::SameLine();
    const bool active = (static_cast<int>(mode) == m);
    if (active) ImGui::PushStyleColor(ImGuiCol_Button, ui::active_palette().border_hi);
    if (ImGui::SmallButton(mode_names[m])) mode = static_cast<BrainVizMode>(m);
    if (active) ImGui::PopStyleColor();
  }
  ImGui::SameLine();
  ImGui::Checkbox("Hemi[H]", &split_hemispheres);
  ImGui::SameLine();
  ImGui::Checkbox("Wire", &wireframe);
  if (mode == BrainVizMode::Connectome3D) {
    ImGui::SameLine();
    ImGui::SetNextItemWidth(90.0f);
    ImGui::SliderFloat("Thr", &edge_threshold_norm, 0.0f, 0.9f, "%.2f");
  }
  if (scene.timeseries && scene.timeseries->shape[0] > 1) {
    ImGui::SameLine();
    if (ImGui::SmallButton(playing ? "PAUSE" : "PLAY")) playing = !playing;
    ImGui::SameLine();
    ImGui::SetNextItemWidth(140.0f);
    ImGui::SliderInt("t", &scrub_time_idx, 0, static_cast<int>(scene.timeseries->shape[0] - 1));
  }

  ImVec2 avail = ImGui::GetContentRegionAvail();
  const float w = (size.x > 0.0f) ? size.x : std::max(120.0f, avail.x);
  const float h = (size.y > 0.0f) ? size.y : std::max(160.0f, avail.y - 4.0f);

  const ImVec2 p0 = ImGui::GetCursorScreenPos();
  build_geometry(scene);

  bool gl_ok = false;
  if (ensure_gl()) {
    const ImVec2 fb_scale = ImGui::GetIO().DisplayFramebufferScale;
    const int fb_w = std::max(64, static_cast<int>(w * std::max(1.0f, fb_scale.x)));
    const int fb_h = std::max(64, static_cast<int>(h * std::max(1.0f, fb_scale.y)));
    gl_ok = render_gl_scene(scene, fb_w, fb_h);
  }
  if (gl_ok && color_tex_ != 0) {
    ImGui::Image(static_cast<ImTextureID>(color_tex_),
                 ImVec2(w, h), ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f));
    handle_input(p0, ImVec2(w, h), scene);
  } else {
    ImGui::InvisibleButton("##sw_canvas", ImVec2(w, h));
    render_software_fallback(scene, p0, ImVec2(p0.x + w, p0.y + h));
    handle_input(p0, ImVec2(w, h), scene);
  }

  // HUD Colorbar (bottom-right) & Selected Region Pill (top-left)
  ImDrawList* dl = ImGui::GetWindowDrawList();
  const auto& pal = ui::active_palette();
  if (has_active_cbar_ && w >= 190.0f && h >= 80.0f) {
    const float cb_w = 160.0f;
    const float cb_h = 38.0f;
    const ImVec2 bx0(p0.x + w - cb_w - 10.0f, p0.y + h - cb_h - 10.0f);
    const ImVec2 bx1(bx0.x + cb_w, bx0.y + cb_h);
    dl->AddRectFilled(bx0, bx1, IM_COL32(8, 12, 16, 205), 3.0f);
    dl->AddRect(bx0, bx1, ImGui::ColorConvertFloat4ToU32(pal.border), 3.0f);
    const std::string lbl = !scene.scalar_label.empty() ? scene.scalar_label : "Activity";
    dl->AddText(ImVec2(bx0.x + 6.0f, bx0.y + 3.0f),
                ImGui::ColorConvertFloat4ToU32(pal.text), lbl.c_str());
    const float bar_x0 = bx0.x + 6.0f;
    const float bar_x1 = bx1.x - 6.0f;
    const float bar_y0 = bx0.y + 18.0f;
    const float bar_y1 = bx0.y + 25.0f;
    constexpr int kSegs = 20;
    for (int k = 0; k < kSegs; ++k) {
      const float t0 = static_cast<float>(k) / static_cast<float>(kSegs);
      const float t1 = static_cast<float>(k + 1) / static_cast<float>(kSegs);
      ImVec4 cc;
      value_to_colormap(0.5f * (t0 + t1), cc);
      dl->AddRectFilled(ImVec2(bar_x0 + (bar_x1 - bar_x0) * t0, bar_y0),
                        ImVec2(bar_x0 + (bar_x1 - bar_x0) * t1 + 0.5f, bar_y1),
                        ImGui::ColorConvertFloat4ToU32(cc));
    }
    char lo_buf[32], hi_buf[32];
    std::snprintf(lo_buf, sizeof(lo_buf), "%.3g", active_cbar_min_);
    std::snprintf(hi_buf, sizeof(hi_buf), "%.3g", active_cbar_max_);
    dl->AddText(ImVec2(bar_x0, bar_y1 + 1.0f),
                ImGui::ColorConvertFloat4ToU32(pal.text_dim), lo_buf);
    const float hi_w = ImGui::CalcTextSize(hi_buf).x;
    dl->AddText(ImVec2(bar_x1 - hi_w, bar_y1 + 1.0f),
                ImGui::ColorConvertFloat4ToU32(pal.text_dim), hi_buf);
  }
  if (selected_region >= 0 && w >= 160.0f && h >= 60.0f) {
    std::string rname = "R" + std::to_string(selected_region);
    if (scene.connectivity &&
        static_cast<size_t>(selected_region) < scene.connectivity->region_labels.size() &&
        !scene.connectivity->region_labels[static_cast<size_t>(selected_region)].empty()) {
      rname = scene.connectivity->region_labels[static_cast<size_t>(selected_region)];
    }
    std::string pill = "Region #" + std::to_string(selected_region) + ": " + rname;
    if (scene.scalar_overlay && static_cast<size_t>(selected_region) < scene.scalar_overlay->size()) {
      char vb[32];
      std::snprintf(vb, sizeof(vb), "  val=%.3g", (*scene.scalar_overlay)[static_cast<size_t>(selected_region)]);
      pill += vb;
    } else if (scene.timeseries && !scene.timeseries->data.empty() &&
               selected_region < scene.timeseries->shape[2]) {
      char vb[32];
      std::snprintf(vb, sizeof(vb), "  val=%.3g", sample_ts_value(scene.timeseries, scrub_time_idx, selected_region));
      pill += vb;
    }
    const ImVec2 tsz = ImGui::CalcTextSize(pill.c_str());
    const ImVec2 pp0(p0.x + 8.0f, p0.y + 8.0f);
    const ImVec2 pp1(pp0.x + tsz.x + 12.0f, pp0.y + tsz.y + 6.0f);
    dl->AddRectFilled(pp0, pp1, IM_COL32(8, 12, 16, 215), 3.0f);
    dl->AddRect(pp0, pp1, ImGui::ColorConvertFloat4ToU32(pal.accent), 3.0f);
    dl->AddText(ImVec2(pp0.x + 6.0f, pp0.y + 3.0f),
                ImGui::ColorConvertFloat4ToU32(pal.accent), pill.c_str());
  }
  ImGui::PopID();
}

}  // namespace viz
}  // namespace tvb_gui
