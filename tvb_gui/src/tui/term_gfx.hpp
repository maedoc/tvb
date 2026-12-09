// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-TUI ("tvb-tui").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>

#include <ftxui/dom/elements.hpp>

#include "soft_renderer.hpp"

namespace tvb_gui {
namespace tui {

enum class GfxMode {
  Auto = 0,
  KittyUnicode = 1,  // Kitty Graphics Protocol with U+10EEEE virtual placements (Ghostty / Kitty)
  KittyDirect = 2,   // Kitty Graphics Protocol direct cursor placement (WezTerm / Konsole)
  HalfBlock = 3,     // 24-bit TrueColor Unicode half-blocks (universal fallback)
  Braille = 4,       // 2x4 Unicode Braille phosphor dot matrix
};

GfxMode detect_best_gfx_mode();
GfxMode parse_gfx_mode(const std::string& arg);
const char* gfx_mode_name(GfxMode mode);

std::string encode_utf8(uint32_t codepoint);
std::string base64_encode(const uint8_t* data, size_t len);
uint32_t kitty_rowcol_diacritic(int index);

// Builds chunked Kitty Graphics APC sequence (f=24, q=2 silent, zlib o=z via miniz).
std::string build_kitty_upload_sequence(uint32_t img_id, const RgbCanvas& canvas,
                                        int cell_cols, int cell_rows,
                                        bool unicode_placeholder, bool wrap_tmux);

std::string build_kitty_delete_sequence(uint32_t img_id, bool wrap_tmux);
std::string build_kitty_clear_all_sequence(bool wrap_tmux);

class TermGfxPresenter {
 public:
  TermGfxPresenter();

  bool in_tmux() const { return in_tmux_; }

  // Creates an FTXUI Element displaying `canvas` inside a resizable box using `mode`.
  // When `emit_to_stdout` is false (e.g., headless tests or when covered by modal),
  // skips writing escape sequences to stdout while still laying out the element.
  ftxui::Element make_canvas_element(int slot, const RgbCanvas& canvas,
                                     int min_cols, int min_rows,
                                     GfxMode mode, bool emit_to_stdout = true);

  // Invalidates cached image IDs & emits Kitty delete-all (used on shutdown/mode switch/modal).
  void clear_all_kitty_images(bool emit_to_stdout = true);

 private:
  struct SlotState {
    uint32_t active_id = 0;
    uint32_t prev_id = 0;
    int flip = 0;
    uint64_t last_hash = 0;
    int last_cols = 0;
    int last_rows = 0;
  };

  bool in_tmux_ = false;
  bool has_emitted_kitty_ = false;
  std::unordered_map<int, SlotState> slots_;

  uint32_t ensure_uploaded(int slot, const RgbCanvas& canvas,
                           int cols, int rows, bool unicode_placeholder,
                           bool emit_to_stdout);
};

}  // namespace tui
}  // namespace tvb_gui
