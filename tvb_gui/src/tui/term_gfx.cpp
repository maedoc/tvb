// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-TUI ("tvb-tui").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "term_gfx.hpp"

#include <miniz.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <unordered_set>
#include <vector>

#include <ftxui/dom/node.hpp>
#include <ftxui/screen/color.hpp>
#include <ftxui/screen/screen.hpp>

namespace tvb_gui {
namespace tui {

namespace {

// Canonical 128-entry Kitty row/column diacritics table (gen/rowcolumn-diacritics.txt).
constexpr uint32_t kKittyDiacritics[128] = {
    0x0305, 0x030D, 0x030E, 0x0310, 0x0312, 0x033D, 0x033E, 0x033F,
    0x0346, 0x034A, 0x034B, 0x034C, 0x0350, 0x0351, 0x0352, 0x0357,
    0x035B, 0x0363, 0x0364, 0x0365, 0x0366, 0x0367, 0x0368, 0x0369,
    0x036A, 0x036B, 0x036C, 0x036D, 0x036E, 0x036F, 0x0483, 0x0484,
    0x0485, 0x0486, 0x0487, 0x0592, 0x0593, 0x0594, 0x0595, 0x0597,
    0x0598, 0x0599, 0x059C, 0x059D, 0x059E, 0x059F, 0x05A0, 0x05A1,
    0x05A8, 0x05A9, 0x05AB, 0x05AC, 0x05AF, 0x05C4, 0x0610, 0x0611,
    0x0612, 0x0613, 0x0614, 0x0615, 0x0616, 0x0617, 0x0657, 0x0658,
    0x0659, 0x065A, 0x065B, 0x065D, 0x065E, 0x06D6, 0x06D7, 0x06D8,
    0x06D9, 0x06DA, 0x06DB, 0x06DC, 0x06DF, 0x06E0, 0x06E1, 0x06E2,
    0x06E4, 0x06E7, 0x06E8, 0x06EB, 0x06EC, 0x0730, 0x0732, 0x0733,
    0x0735, 0x0736, 0x073A, 0x073D, 0x073F, 0x0740, 0x0741, 0x0743,
    0x0745, 0x0747, 0x0749, 0x074A, 0x07EB, 0x07EC, 0x07ED, 0x07EE,
    0x07EF, 0x07F0, 0x07F1, 0x07F3, 0x0816, 0x0817, 0x0818, 0x0819,
    0x081B, 0x081C, 0x081D, 0x081E, 0x081F, 0x0820, 0x0821, 0x0822,
    0x0823, 0x0825, 0x0826, 0x0827, 0x0829, 0x082A, 0x082B, 0x082C,
};

std::string env_lower(const char* name) {
  const char* v = std::getenv(name);
  if (!v) return "";
  std::string s(v);
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string wrap_apc(const std::string& body, bool wrap_tmux) {
  if (!wrap_tmux) return "\033_G" + body + "\033\\";
  return "\033Ptmux;\033\033_G" + body + "\033\033\\\033\\";
}

inline Rgb sample_rgb(const RgbCanvas& c, int x, int y) {
  if (c.width <= 0 || c.height <= 0 || c.rgb.empty()) return {0, 0, 0};
  x = std::clamp(x, 0, c.width - 1);
  y = std::clamp(y, 0, c.height - 1);
  const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(c.width) + static_cast<size_t>(x)) * 3u;
  if (idx + 2u >= c.rgb.size()) return {0, 0, 0};
  return {c.rgb[idx + 0], c.rgb[idx + 1], c.rgb[idx + 2]};
}

class CanvasNode final : public ftxui::Node {
 public:
  CanvasNode(TermGfxPresenter* presenter, int slot, RgbCanvas canvas,
             int min_cols, int min_rows, GfxMode mode, bool emit_to_stdout,
             std::function<uint32_t(int, const RgbCanvas&, int, int, bool, bool)> upload_fn)
      : presenter_(presenter),
        slot_(slot),
        canvas_(std::move(canvas)),
        min_cols_(min_cols),
        min_rows_(min_rows),
        mode_(mode),
        emit_to_stdout_(emit_to_stdout),
        upload_fn_(std::move(upload_fn)) {}

  void ComputeRequirement() override {
    requirement_.min_x = std::max(8, min_cols_);
    requirement_.min_y = std::max(4, min_rows_);
    requirement_.flex_grow_x = 1;
    requirement_.flex_grow_y = 1;
    requirement_.flex_shrink_x = 1;
    requirement_.flex_shrink_y = 1;
  }

  void Render(ftxui::Screen& screen) override {
    const int x0 = std::max(0, box_.x_min);
    const int y0 = std::max(0, box_.y_min);
    const int x1 = std::min(screen.dimx() - 1, box_.x_max);
    const int y1 = std::min(screen.dimy() - 1, box_.y_max);
    const int cols = x1 - x0 + 1;
    const int rows = y1 - y0 + 1;
    if (cols <= 0 || rows <= 0 || canvas_.width <= 0 || canvas_.height <= 0) return;

    if (mode_ == GfxMode::KittyUnicode) {
      const int eff_rows = std::min(rows, 128);
      const uint32_t img_id = upload_fn_(slot_, canvas_, cols, eff_rows, true, emit_to_stdout_);
      const ftxui::Color id_fg = ftxui::Color::RGB(
          static_cast<uint8_t>((img_id >> 16) & 0xFFu),
          static_cast<uint8_t>((img_id >> 8) & 0xFFu),
          static_cast<uint8_t>(img_id & 0xFFu));
      const std::string pua = encode_utf8(0x10EEEEu);
      const int eff_cols = std::min(cols, 128);
      std::vector<std::string> col_diacs(static_cast<size_t>(eff_cols));
      for (int c = 0; c < eff_cols; ++c) {
        col_diacs[static_cast<size_t>(c)] = encode_utf8(kitty_rowcol_diacritic(c));
      }

      for (int r = 0; r < eff_rows; ++r) {
        const std::string row_prefix = pua + encode_utf8(kitty_rowcol_diacritic(r));
        for (int c = 0; c < cols; ++c) {
          auto& px = screen.PixelAt(x0 + c, y0 + r);
          px.character = (c < eff_cols) ? (row_prefix + col_diacs[static_cast<size_t>(c)]) : pua;
          px.foreground_color = id_fg;
          px.background_color = ftxui::Color::Default;
          px.bold = false;
          px.dim = false;
          px.inverted = false;
          px.underlined = false;
        }
      }
      for (int r = eff_rows; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          auto& px = screen.PixelAt(x0 + c, y0 + r);
          px.character = " ";
          px.foreground_color = ftxui::Color::Default;
          px.background_color = ftxui::Color::Default;
        }
      }
      return;
    }

    if (mode_ == GfxMode::KittyDirect) {
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          auto& px = screen.PixelAt(x0 + c, y0 + r);
          px.character = " ";
          px.background_color = ftxui::Color::Default;
        }
      }
      if (emit_to_stdout_ && presenter_) {
        presenter_->queue_direct_draw(slot_, x0, y0, cols, rows, canvas_);
      }
      return;
    }

    if (mode_ == GfxMode::Braille) {
      const Rgb bg = sample_rgb(canvas_, 2, 2);
      const float bg_lum = 0.299f * bg.r + 0.587f * bg.g + 0.114f * bg.b;
      static constexpr uint32_t kDotBit[4][2] = {
          {0x01, 0x08},
          {0x02, 0x10},
          {0x04, 0x20},
          {0x40, 0x80},
      };
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          uint32_t mask = 0;
          int best_diff = -1;
          Rgb best_col = bg;
          for (int sy = 0; sy < 4; ++sy) {
            const int py = ((r * 4 + sy) * canvas_.height) / std::max(1, rows * 4);
            for (int sx = 0; sx < 2; ++sx) {
              const int px_i = ((c * 2 + sx) * canvas_.width) / std::max(1, cols * 2);
              const Rgb s = sample_rgb(canvas_, px_i, py);
              const float lum = 0.299f * s.r + 0.587f * s.g + 0.114f * s.b;
              const int diff = std::abs(static_cast<int>(lum - bg_lum)) +
                               (std::abs(int(s.r) - int(bg.r)) +
                                std::abs(int(s.g) - int(bg.g)) +
                                std::abs(int(s.b) - int(bg.b))) / 3;
              if (diff > 24) {
                mask |= kDotBit[sy][sx];
                if (diff > best_diff) {
                  best_diff = diff;
                  best_col = s;
                }
              }
            }
          }
          auto& px = screen.PixelAt(x0 + c, y0 + r);
          px.character = encode_utf8(0x2800u | mask);
          px.foreground_color = ftxui::Color::RGB(best_col.r, best_col.g, best_col.b);
          px.background_color = ftxui::Color::RGB(bg.r, bg.g, bg.b);
        }
      }
      return;
    }

    // Default universal mode: 24-bit TrueColor Unicode Half-Blocks ("▀")
    for (int r = 0; r < rows; ++r) {
      const int py_top = ((r * 2 + 0) * canvas_.height) / std::max(1, rows * 2);
      const int py_bot = ((r * 2 + 1) * canvas_.height) / std::max(1, rows * 2);
      for (int c = 0; c < cols; ++c) {
        const int px_i = (c * canvas_.width) / std::max(1, cols);
        const Rgb top = sample_rgb(canvas_, px_i, py_top);
        const Rgb bot = sample_rgb(canvas_, px_i, py_bot);
        auto& px = screen.PixelAt(x0 + c, y0 + r);
        px.character = "\xE2\x96\x80";  // U+2580 UPPER HALF BLOCK
        px.foreground_color = ftxui::Color::RGB(top.r, top.g, top.b);
        px.background_color = ftxui::Color::RGB(bot.r, bot.g, bot.b);
      }
    }
  }

 private:
  TermGfxPresenter* presenter_ = nullptr;
  int slot_ = 0;
  RgbCanvas canvas_;
  int min_cols_ = 20;
  int min_rows_ = 10;
  GfxMode mode_ = GfxMode::HalfBlock;
  bool emit_to_stdout_ = true;
  std::function<uint32_t(int, const RgbCanvas&, int, int, bool, bool)> upload_fn_;
};

}  // namespace

GfxMode detect_best_gfx_mode() {
  if (std::getenv("GHOSTTY_RESOURCES_DIR") != nullptr ||
      std::getenv("KITTY_WINDOW_ID") != nullptr) {
    return GfxMode::KittyUnicode;
  }
  const std::string term = env_lower("TERM");
  const std::string prog = env_lower("TERM_PROGRAM");
  if (term.find("ghostty") != std::string::npos || term.find("kitty") != std::string::npos ||
      prog.find("ghostty") != std::string::npos || prog.find("kitty") != std::string::npos) {
    return GfxMode::KittyUnicode;
  }
  if (std::getenv("KONSOLE_VERSION") != nullptr ||
      std::getenv("WEZTERM_EXECUTABLE") != nullptr ||
      prog.find("wezterm") != std::string::npos) {
    return GfxMode::KittyDirect;
  }
  return GfxMode::HalfBlock;
}

GfxMode parse_gfx_mode(const std::string& arg) {
  std::string s = arg;
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (s == "kitty" || s == "kitty-unicode" || s == "ghostty") return GfxMode::KittyUnicode;
  if (s == "kitty-direct" || s == "direct") return GfxMode::KittyDirect;
  if (s == "halfblock" || s == "half" || s == "unicode") return GfxMode::HalfBlock;
  if (s == "braille") return GfxMode::Braille;
  return detect_best_gfx_mode();
}

const char* gfx_mode_name(GfxMode mode) {
  switch (mode) {
    case GfxMode::KittyUnicode: return "KITTY-GFX";
    case GfxMode::KittyDirect: return "KITTY-DIR";
    case GfxMode::HalfBlock: return "HALFBLOCK";
    case GfxMode::Braille: return "BRAILLE";
    case GfxMode::Auto:
    default: return "AUTO";
  }
}

std::string encode_utf8(uint32_t cp) {
  std::string out;
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
  return out;
}

std::string base64_encode(const uint8_t* data, size_t len) {
  static constexpr char kTab[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  size_t i = 0;
  while (i + 2 < len) {
    const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                       (static_cast<uint32_t>(data[i + 1]) << 8) |
                       static_cast<uint32_t>(data[i + 2]);
    out.push_back(kTab[(v >> 18) & 63]);
    out.push_back(kTab[(v >> 12) & 63]);
    out.push_back(kTab[(v >> 6) & 63]);
    out.push_back(kTab[v & 63]);
    i += 3;
  }
  if (i < len) {
    const uint32_t a = data[i];
    const uint32_t b = (i + 1 < len) ? data[i + 1] : 0u;
    const uint32_t v = (a << 16) | (b << 8);
    out.push_back(kTab[(v >> 18) & 63]);
    out.push_back(kTab[(v >> 12) & 63]);
    out.push_back((i + 1 < len) ? kTab[(v >> 6) & 63] : '=');
    out.push_back('=');
  }
  return out;
}

uint32_t kitty_rowcol_diacritic(int index) {
  return kKittyDiacritics[std::clamp(index, 0, 127)];
}

std::string build_kitty_upload_sequence(uint32_t img_id, const RgbCanvas& canvas,
                                        int cell_cols, int cell_rows,
                                        bool unicode_placeholder, bool wrap_tmux) {
  if (canvas.width <= 0 || canvas.height <= 0) return "";
  const uint64_t expected_u64 =
      static_cast<uint64_t>(canvas.width) * static_cast<uint64_t>(canvas.height) * 3ULL;
  if (expected_u64 == 0ULL ||
      expected_u64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
      canvas.rgb.size() < static_cast<size_t>(expected_u64)) {
    return "";
  }

  const size_t expected_bytes = static_cast<size_t>(expected_u64);
  const uint8_t* payload_ptr = canvas.rgb.data();
  size_t payload_len = expected_bytes;
  bool compressed = false;

  std::vector<uint8_t> zbuf;
  const mz_ulong src_len = static_cast<mz_ulong>(expected_bytes);
  mz_ulong dst_len = mz_compressBound(src_len);
  zbuf.resize(static_cast<size_t>(dst_len));
  if (mz_compress2(zbuf.data(), &dst_len, canvas.rgb.data(), src_len, MZ_BEST_SPEED) == MZ_OK &&
      dst_len < src_len) {
    payload_ptr = zbuf.data();
    payload_len = static_cast<size_t>(dst_len);
    compressed = true;
  }

  const std::string b64 = base64_encode(payload_ptr, payload_len);
  constexpr size_t kChunk = 4096u;
  std::string seq;
  seq.reserve(b64.size() + 256u);

  for (size_t off = 0; off < b64.size(); off += kChunk) {
    const size_t n = std::min(kChunk, b64.size() - off);
    const int more = (off + n < b64.size()) ? 1 : 0;
    std::string chunk(b64.data() + off, n);
    if (off == 0) {
      char hdr[192];
      std::snprintf(hdr, sizeof(hdr),
                    "a=T,%sq=2,i=%u,f=24,s=%d,v=%d,c=%d,r=%d,%sm=%d;",
                    unicode_placeholder ? "U=1," : "p=1,C=1,",
                    img_id, canvas.width, canvas.height,
                    std::max(1, cell_cols), std::max(1, cell_rows),
                    compressed ? "o=z," : "", more);
      seq += wrap_apc(std::string(hdr) + chunk, wrap_tmux);
    } else {
      seq += wrap_apc(std::string("m=") + (more ? "1;" : "0;") + chunk, wrap_tmux);
    }
  }
  return seq;
}

std::string build_kitty_delete_sequence(uint32_t img_id, bool wrap_tmux) {
  char hdr[64];
  std::snprintf(hdr, sizeof(hdr), "a=d,d=I,i=%u,q=2", img_id);
  return wrap_apc(hdr, wrap_tmux);
}

std::string build_kitty_clear_all_sequence(bool wrap_tmux) {
  return wrap_apc("a=d,d=A,q=2", wrap_tmux);
}

TermGfxPresenter::TermGfxPresenter() {
  in_tmux_ = (std::getenv("TMUX") != nullptr);
}

void TermGfxPresenter::begin_frame() {
  frame_rendered_ = true;
  pending_direct_draws_.clear();
}

void TermGfxPresenter::queue_direct_draw(int slot, int x0, int y0, int cols, int rows,
                                         const RgbCanvas& canvas) {
  for (auto& d : pending_direct_draws_) {
    if (d.slot == slot) {
      d.x0 = x0;
      d.y0 = y0;
      d.cols = cols;
      d.rows = rows;
      d.canvas = canvas;
      return;
    }
  }
  pending_direct_draws_.push_back({slot, x0, y0, cols, rows, canvas});
}

uint32_t TermGfxPresenter::ensure_uploaded(int slot, const RgbCanvas& canvas,
                                           int cols, int rows,
                                           bool unicode_placeholder,
                                           bool emit_to_stdout) {
  if (!emit_to_stdout) {
    // Never mutate slot cache when stdout emission is suppressed (headless tests / modal open),
    // leaving the cache dirty until the frame is actually emitted.
    const auto it = slots_.find(slot);
    if (it != slots_.end() && it->second.active_id != 0) {
      return it->second.active_id;
    }
    return 256u + static_cast<uint32_t>(std::max(0, slot) * 2 + 1);
  }

  auto& st = slots_[slot];
  const uint64_t h = canvas.content_hash();
  if (st.active_id != 0 && st.last_hash == h && st.last_cols == cols && st.last_rows == rows) {
    return st.active_id;
  }

  st.flip = 1 - st.flip;
  st.active_id = 256u + static_cast<uint32_t>(std::max(0, slot) * 2 + st.flip);
  st.last_hash = h;
  st.last_cols = cols;
  st.last_rows = rows;

  // Double-buffered IDs (256 + slot*2 + flip): upload into the inactive ID
  // while the previous ID remains live on screen until FTXUI flushes the new
  // U+10EEEE placeholders, avoiding any black-frame flash. Omit std::flush so
  // FTXUI flushes the APC upload and screen diff together cleanly.
  const std::string cmd = build_kitty_upload_sequence(
      st.active_id, canvas, cols, rows, unicode_placeholder, in_tmux_);
  if (!cmd.empty()) {
    std::cout << cmd;
    has_emitted_kitty_ = true;
  }
  return st.active_id;
}

void TermGfxPresenter::flush_direct_draws() {
  if (!frame_rendered_ && pending_direct_draws_.empty()) return;
  frame_rendered_ = false;

  std::unordered_set<int> active_slots;
  active_slots.reserve(pending_direct_draws_.size());
  for (const auto& d : pending_direct_draws_) active_slots.insert(d.slot);

  std::string out;

  // Delete orphaned direct slots that disappeared (workspace/layout change or modal opened).
  for (auto it = direct_slots_.begin(); it != direct_slots_.end();) {
    if (active_slots.find(it->first) == active_slots.end()) {
      if (it->second.active_id != 0) {
        out += build_kitty_delete_sequence(it->second.active_id, in_tmux_);
      }
      it = direct_slots_.erase(it);
    } else {
      ++it;
    }
  }

  for (const auto& d : pending_direct_draws_) {
    if (d.cols <= 0 || d.rows <= 0 || d.canvas.width <= 0 || d.canvas.height <= 0) continue;
    const uint64_t h = d.canvas.content_hash();
    auto& st = direct_slots_[d.slot];
    if (st.active_id != 0 &&
        st.last_hash == h &&
        st.last_cols == d.cols &&
        st.last_rows == d.rows &&
        st.last_x0 == d.x0 &&
        st.last_y0 == d.y0) {
      continue;
    }

    const uint32_t old_id = st.active_id;
    st.flip = 1 - st.flip;
    st.active_id = 256u + static_cast<uint32_t>(std::max(0, d.slot) * 2 + st.flip);
    st.last_hash = h;
    st.last_cols = d.cols;
    st.last_rows = d.rows;
    st.last_x0 = d.x0;
    st.last_y0 = d.y0;

    const std::string upload = build_kitty_upload_sequence(
        st.active_id, d.canvas, d.cols, d.rows, false, in_tmux_);
    if (!upload.empty()) {
      char pos_seq[48];
      std::snprintf(pos_seq, sizeof(pos_seq), "\033[s\033[%d;%dH", d.y0 + 1, d.x0 + 1);
      out += pos_seq;
      out += upload;
      if (old_id != 0 && old_id != st.active_id) {
        out += build_kitty_delete_sequence(old_id, in_tmux_);
      }
      out += "\033[u";
      has_emitted_kitty_ = true;
    }
  }

  pending_direct_draws_.clear();
  if (!out.empty()) {
    std::cout << out << std::flush;
  }
}

ftxui::Element TermGfxPresenter::make_canvas_element(int slot, const RgbCanvas& canvas,
                                                     int min_cols, int min_rows,
                                                     GfxMode mode, bool emit_to_stdout) {
  const GfxMode eff = (mode == GfxMode::Auto) ? detect_best_gfx_mode() : mode;
  auto uploader = [this](int sl, const RgbCanvas& c, int cols, int rows, bool uni, bool emit) {
    return ensure_uploaded(sl, c, cols, rows, uni, emit);
  };
  return std::make_shared<CanvasNode>(this, slot, canvas, min_cols, min_rows, eff,
                                      emit_to_stdout, std::move(uploader));
}

void TermGfxPresenter::clear_all_kitty_images(bool emit_to_stdout) {
  if (emit_to_stdout && has_emitted_kitty_) {
    std::cout << build_kitty_clear_all_sequence(in_tmux_) << std::flush;
  }
  has_emitted_kitty_ = false;
  frame_rendered_ = false;
  slots_.clear();
  direct_slots_.clear();
  pending_direct_draws_.clear();
}

}  // namespace tui
}  // namespace tvb_gui
