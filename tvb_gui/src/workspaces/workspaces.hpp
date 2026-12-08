// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include "../app/studio_app.hpp"

namespace tvb_gui {
namespace workspaces {

void render_data_workspace(app::AppContext& ctx);
void render_mosaic_workspace(app::AppContext& ctx);
void render_sweep_workspace(app::AppContext& ctx);
void render_sbi_workspace(app::AppContext& ctx);
void render_analyze_workspace(app::AppContext& ctx);
void render_viz_workspace(app::AppContext& ctx);

void run_mosaic_workspace_primary(app::AppContext& ctx);
void run_sweep_workspace_primary(app::AppContext& ctx);
void run_sbi_workspace_primary(app::AppContext& ctx);

}  // namespace workspaces
}  // namespace tvb_gui
