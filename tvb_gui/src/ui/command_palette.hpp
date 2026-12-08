// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <functional>
#include <string>
#include <vector>

namespace tvb_gui {
namespace ui {

struct PaletteCommand {
  std::string category;
  std::string label;
  std::string shortcut;
  std::function<void()> action;
};

class CommandPalette {
 public:
  void open() {
    open_ = true;
    just_opened_ = true;
    selected_idx_ = 0;
  }
  void close() { open_ = false; }
  bool is_open() const { return open_; }

  void render(const std::vector<PaletteCommand>& commands);

 private:
  bool open_ = false;
  bool just_opened_ = false;
  char query_[128]{};
  int selected_idx_ = 0;
};

}  // namespace ui
}  // namespace tvb_gui
