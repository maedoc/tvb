// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

// Enable 32-bit draw indices required by high-density ImPlot heatmaps and 3D overlays.
#define ImDrawIdx unsigned int

// Enable ImVec2 / ImVec4 arithmetic operators cleanly across ImGui & ImPlot.
#define IMGUI_DEFINE_MATH_OPERATORS
