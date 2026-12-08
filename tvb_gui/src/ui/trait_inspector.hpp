// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <functional>
#include <string>

#include "../core/neotraits.hpp"

namespace tvb_gui {
namespace ui {

struct TraitInspectorCallbacks {
  std::function<void(const TraitAttr&)> on_pin_sweep;
  std::function<void(const TraitAttr&)> on_pin_prior;
};

// Auto-generates an ImGui property table from any HasTraits object.
bool render_trait_inspector(HasTraits& obj, const TraitInspectorCallbacks& cbs = {});

}  // namespace ui
}  // namespace tvb_gui
