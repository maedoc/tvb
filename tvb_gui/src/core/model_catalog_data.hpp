// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).
// Auto-extracted physiological model defaults, ranges, and state variables for all 30 TVB models.

#pragma once
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace tvb_gui {

struct ModelParamMeta {
  std::string name;
  std::string label;
  std::string doc;
  double default_val = 0.0;
  double lo = -10.0;
  double hi = 10.0;
  double step = 0.01;
};

struct ModelCatalogEntry {
  std::string name;
  int model_id = -1;
  int n_modes = 1;
  std::vector<std::string> svar_names;
  std::vector<double> svar_lo;
  std::vector<double> svar_hi;
  std::vector<int> cvar_indices;
  std::vector<ModelParamMeta> params;
  std::vector<float> default_derived;
};

inline const std::vector<ModelCatalogEntry>& builtin_model_catalog() {
  static const std::vector<ModelCatalogEntry> kCatalog = {
    ModelCatalogEntry{
      "CerebellarMF", 12, 1,
      {"GrC", "GoC", "MLI", "PC", "noise"},
      {500, 5000, 15000, 38000, 0},
      {500, 5000, 15000, 38000, 0},
      {0, 1},
      {
        {"g_L_grc", "g_{L}^{GrC}", "Granule cell leak conductance [nS]", 0.29, 0.25, 0.35, 0.01},
        {"g_L_goc", "g_{L}^{GoC}", "Golgi cell leak conductance [nS]", 3.3, 3.25, 3.35, 0.01},
        {"g_L_mli", "g_{L}^{MLI}", "MLI leak conductance [nS]", 1.6, 1.55, 1.65, 0.01},
        {"g_L_pc", "g_{L}^{PC}", "Purkinje cell leak conductance [nS]", 7.1, 7.05, 7.15, 0.01},
        {"E_L_grc", "E_{L}^{GrC}", "GrC leak reversal potential [mV]", -62, -62.1, -61.9, 0.1},
        {"E_L_goc", "E_{L}^{GoC}", "GoC leak reversal potential [mV]", -62, -73, -51, 0.1},
        {"E_L_mli", "E_{L}^{MLI}", "MLI leak reversal potential [mV]", -68, -68.01, -67.9, 0.1},
        {"E_L_pc", "E_{L}^{PC}", "PC leak reversal potential [mV]", -59, -65, -53, 0.1},
        {"C_m_grc", "C_{m}^{GrC}", "GrC membrane capacitance [pF]", 7, 5, 7.5, 1},
        {"C_m_goc", "C_{m}^{GoC}", "GoC membrane capacitance [pF]", 145, 72, 218, 10},
        {"C_m_mli", "C_{m}^{MLI}", "MLI membrane capacitance [pF]", 14.6, 14.5, 14.7, 0.1},
        {"C_m_pc", "C_{m}^{PC}", "PC membrane capacitance [pF]", 334, 228, 440, 10},
        {"E_e", "E_e", "Excitatory reversal potential [mV]", 0, -20, 20, 0.01},
        {"E_i", "E_i", "Inhibitory reversal potential [mV]", -80, -100, -60, 1},
        {"Q_mf_grc", "Q_{mf\\to GrC}", "Mossy→GrC quantal conductance [nS]", 0.23, 0.225, 0.235, 0.001},
        {"Q_mf_goc", "Q_{mf\\to GoC}", "Mossy→GoC quantal conductance [nS]", 0.24, 0.235, 0.245, 0.001},
        {"Q_grc_goc", "Q_{GrC\\to GoC}", "GrC→GoC quantal conductance [nS]", 0.437, 0.432, 0.542, 0.001},
        {"Q_grc_mli", "Q_{GrC\\to MLI}", "GrC→MLI quantal conductance [nS]", 0.154, 0.149, 0.159, 0.001},
        {"Q_grc_pc", "Q_{GrC\\to PC}", "GrC→PC quantal conductance [nS]", 1.126, 1.12, 1.131, 0.001},
        {"Q_goc_grc", "Q_{GoC\\to GrC}", "GoC→GrC quantal conductance [nS]", 0.336, 0.33, 0.341, 0.001},
        {"Q_goc_goc", "Q_{GoC\\to GoC}", "GoC→GoC quantal conductance [nS]", 1.12, 1.115, 1.13, 0.001},
        {"Q_mli_mli", "Q_{MLI\\to MLI}", "MLI→MLI quantal conductance [nS]", 0.532, 0.527, 0.537, 0.001},
        {"Q_mli_pc", "Q_{MLI\\to PC}", "MLI→PC quantal conductance [nS]", 1.244, 1.24, 1.25, 0.001},
        {"tau_mf_grc", "\\tau_{mf\\to GrC}", "Mossy→GrC decay time [ms]", 1.9, 1.5, 2.3, 0.1},
        {"tau_mf_goc", "\\tau_{mf\\to GoC}", "Mossy→GoC decay time [ms]", 5, 4.5, 5.5, 0.1},
        {"tau_grc_goc", "\\tau_{GrC\\to GoC}", "GrC→GoC decay time [ms]", 1.25, 1.05, 1.45, 0.1},
        {"tau_grc_mli", "\\tau_{GrC\\to MLI}", "GrC→MLI decay time [ms]", 0.64, 0.44, 0.84, 0.1},
        {"tau_grc_pc", "\\tau_{GrC\\to PC}", "GrC→PC decay time [ms]", 1.1, 1, 1.2, 0.1},
        {"tau_goc_grc", "\\tau_{GoC\\to GrC}", "GoC→GrC decay time [ms]", 4.5, 4, 5, 0.1},
        {"tau_goc_goc", "\\tau_{GoC\\to GoC}", "GoC→GoC decay time [ms]", 5, 4.5, 5.5, 0.1},
        {"tau_mli_mli", "\\tau_{MLI\\to MLI}", "MLI→MLI decay time [ms]", 2, 1.5, 2.5, 0.1},
        {"tau_mli_pc", "\\tau_{MLI\\to PC}", "MLI→PC decay time [ms]", 2.8, 2.3, 3.2, 0.1},
        {"K_mossy_grc", "K_{mossy\\to GrC}", "Mossy→GrC convergence [-]", 4, 0, 10, 1},
        {"K_mossy_goc", "K_{mossy\\to GoC}", "Mossy→GoC convergence [-]", 35, 15, 55, 10},
        {"K_grc_goc", "K_{GrC\\to GoC}", "GrC→GoC convergence [-]", 501.98, 451.98, 551, 10},
        {"K_grc_mli", "K_{GrC\\to MLI}", "GrC→MLI convergence [-]", 243.96, 193.96, 293.96, 10},
        {"K_grc_pc", "K_{GrC\\to PC}", "GrC→PC convergence [-]", 374.5, 334.5, 404.5, 10},
        {"K_goc_goc", "K_{GoC\\to GoC}", "GoC→GoC convergence [-]", 16.2, 10.2, 20.2, 1},
        {"K_mli_mli", "K_{MLI\\to MLI}", "MLI→MLI convergence [-]", 14.2, 10.2, 20.2, 1},
        {"K_mli_pc", "K_{MLI\\to PC}", "MLI→PC convergence [-]", 10.28, 5.28, 15.28, 1},
        {"N_grc", "N_{GrC}", "Granule cell count [-]", 28615, 25615, 31615, 1000},
        {"N_goc", "N_{GoC}", "Golgi cell count [-]", 70, 10, 100, 10},
        {"N_mli", "N_{MLI}", "MLI count [-]", 446, 146, 946, 100},
        {"N_pc", "N_{PC}", "Purkinje cell count [-]", 99, 29, 149, 10},
        {"N_mossy", "N_{mossy}", "Mossy fiber count [-]", 2336, 336, 5336, 1000},
        {"alpha_grc", "\\alpha_{GrC}", "GrC alpha gain [-]", 2, -1, 5, 0.06},
        {"alpha_goc", "\\alpha_{GoC}", "GoC alpha gain [-]", 1.3, -1, 3.6, 0.046},
        {"alpha_mli", "\\alpha_{MLI}", "MLI alpha gain [-]", 5, -1, 11, 0.12},
        {"alpha_pc", "\\alpha_{PC}", "PC alpha gain [-]", 5, -1, 11, 0.12},
        {"T", "T", "Time scale of network activity [ms]", 3.5, 3.45, 3.55, 0.01},
        {"tau_OU", "\\tau_{OU}", "OU noise time constant [ms]", 3.5, 0.1, 10, 0.01},
        {"weight_noise", "w_{noise}", "OU noise weight", 0.004, 0, 50, 0.001},
        {"external_input_ex_ex", "\\nu_e^{drive}", "External excitatory drive to GrC. Set to 0.05 for oscillatory dynamics with the GoC Ee bug fixed.", 0, 0, 0.5, 0.001},
        {"external_input_ex_in", "\\nu_i^{drive}", "External inhibitory drive to GrC", 0, 0, 0.1, 0.001},
        {"external_input_in_ex", "\\nu_{in,ex}^{drive}", "External drive to GoC (inhibitory population, excitatory input). Matches the monolithic model's external_input_in_ex parameter.", 0, 0, 0.1, 0.001},
        {"frac_mossy", "Mossy fiber proportion", "Proportion of total long-range coupling carried by mossy fibers. Set to 0.57 to match the CRBL-only monolithic model.", 1, 0, 1, 0.01},
        {"frac_parallel", "Parallel fiber proportion", "Proportion of total long-range coupling carried by parallel fibers. Set to 0.43 to match the CRBL-only monolithic model.", 1, 0, 1, 0.01},
        {"mf_to_grc", "Mossy→GrC split", "Fraction of mossy fiber input received by GrC. Set to 1.0 to match the multimf_ww monolithic model where c_mossy is the full coupling signal", 1, 0, 1, 0.01},
        {"mf_to_goc", "Mossy→GoC split", "Fraction of mossy fiber input received by GoC. Set to 1.0 to match the multimf_ww monolithic model.", 1, 0, 1, 0.01},
        {"pf_to_goc", "Parallel→GoC split", "Fraction of parallel fiber input received by GoC. Set to 1.0 to match the multimf_ww monolithic model.", 1, 0, 1, 0.01},
        {"pf_to_mli", "Parallel→MLI split", "Fraction of parallel fiber input received by MLI. Set to 1.0 to match the multimf_ww monolithic model.", 1, 0, 1, 0.01},
        {"pf_to_pc", "Parallel→PC split", "Fraction of parallel fiber input received by PC. Set to 1.0 to match the multimf_ww monolithic model.", 1, 0, 1, 0.01},
        {"P_grc:0", "P_{GrC}", "GrC phenomenological threshold polynomial (order 5)", -0.426, -1.852, 1, 0.02852},
        {"P_grc:1", "P_{GrC}", "GrC phenomenological threshold polynomial (order 5)", 0.007, -1, 1.014, 0.02014},
        {"P_grc:2", "P_{GrC}", "GrC phenomenological threshold polynomial (order 5)", 0.023, -1, 1.046, 0.02046},
        {"P_grc:3", "P_{GrC}", "GrC phenomenological threshold polynomial (order 5)", 0.482, -1, 1.964, 0.02964},
        {"P_grc:4", "P_{GrC}", "GrC phenomenological threshold polynomial (order 5)", 0.216, -1, 1.432, 0.02432},
        {"P_goc:0", "P_{GoC}", "GoC phenomenological threshold polynomial (order 5)", -0.144, -1.288, 1, 0.02288},
        {"P_goc:1", "P_{GoC}", "GoC phenomenological threshold polynomial (order 5)", 0.003, -1, 1.006, 0.02006},
        {"P_goc:2", "P_{GoC}", "GoC phenomenological threshold polynomial (order 5)", 0.011, -1, 1.022, 0.02022},
        {"P_goc:3", "P_{GoC}", "GoC phenomenological threshold polynomial (order 5)", 0.031, -1, 1.062, 0.02062},
        {"P_goc:4", "P_{GoC}", "GoC phenomenological threshold polynomial (order 5)", 0.011, -1, 1.022, 0.02022},
        {"P_mli:0", "P_{MLI}", "MLI phenomenological threshold polynomial (order 5)", -0.128, -1.256, 1, 0.02256},
        {"P_mli:1", "P_{MLI}", "MLI phenomenological threshold polynomial (order 5)", -0.001, -1.002, 1, 0.02002},
        {"P_mli:2", "P_{MLI}", "MLI phenomenological threshold polynomial (order 5)", 0.012, -1, 1.024, 0.02024},
        {"P_mli:3", "P_{MLI}", "MLI phenomenological threshold polynomial (order 5)", -0.093, -1.186, 1, 0.02186},
        {"P_mli:4", "P_{MLI}", "MLI phenomenological threshold polynomial (order 5)", -0.063, -1.126, 1, 0.02126},
        {"P_pc:0", "P_{PC}", "PC phenomenological threshold polynomial (order 5)", -0.08, -1.16, 1, 0.0216},
        {"P_pc:1", "P_{PC}", "PC phenomenological threshold polynomial (order 5)", 0.009, -1, 1.018, 0.02018},
        {"P_pc:2", "P_{PC}", "PC phenomenological threshold polynomial (order 5)", 0.004, -1, 1.008, 0.02008},
        {"P_pc:3", "P_{PC}", "PC phenomenological threshold polynomial (order 5)", 0.006, -1, 1.012, 0.02012},
        {"P_pc:4", "P_{PC}", "PC phenomenological threshold polynomial (order 5)", 0.014, -1, 1.028, 0.02028},
        {"use_legacy_goc_e_e", "Legacy GoC Ee", "When True, GoC transfer function uses E_i for both excitatory and inhibitory reversal potentials, replicating the bug in parallel_crbl.py /", 1, -1, 3, 0.04},
        {"add_noise_mli_pc", "Noise on MLI/PC", "When True, add weight_noise*noise to Fe_ext for MLI and PC, matching the CRBL-only monolithic model (parallel_crbl.py). The multi-model (par", 0, -1, 1, 0.02},
      },
      {}
    },
    ModelCatalogEntry{
      "CoombesByrne", 100, 1,
      {"r", "V", "g", "q"},
      {0, -10, 1, -0.5},
      {6, 10, 2, 0.7},
      {0, 1, 2, 3},
      {
        {"Delta", "\\Delta", "Half-width of heterogeneous noise distribution", 0.5, 0, 10, 0.01},
        {"alpha", "\\alpha", "Parameter of the alpha-function", 0.95, 0, 10, 0.01},
        {"v_syn", "v_{syn}", "QIF membrane reversal potential", -10, -20, 0, 0.01},
        {"k", "k", "Local coupling strength", 1, 0, 5, 0.01},
        {"eta", "\\eta", "Constant parameter to scale the rate of feedback from the firing rate variable to itself", 20, -10, 10, 0.0001},
      },
      {}
    },
    ModelCatalogEntry{
      "CoombesByrne2D", 101, 1,
      {"r", "V"},
      {0, -2},
      {2, 1.5},
      {0, 1},
      {
        {"Delta", "\\Delta", "Half-width of heterogeneous noise distribution", 1, 0, 10, 0.01},
        {"k", "k", "Local coupling strength", 1, 0, 5, 0.01},
        {"v_syn", "v_syn", "QIF membrane reversal potential", -4, -20, 0, 0.01},
        {"eta", "\\eta", "Constant parameter to scale the rate of feedback from the firing rate variable to itself", 2, -10, 10, 0.0001},
      },
      {}
    },
    ModelCatalogEntry{
      "DecoBalancedExcInh", 102, 1,
      {"S_e", "S_i"},
      {0, 0},
      {1, 1},
      {0},
      {
        {"a_e", "a_e", "[n/C]. Excitatory population input gain parameter, chosen to fit numerical solutions.", 310, 0, 500, 1},
        {"b_e", "b_e", "[Hz]. Excitatory population input shift parameter chosen to fit numerical solutions.", 125, 0, 200, 1},
        {"d_e", "d_e", "[s]. Excitatory population input scaling parameter chosen to fit numerical solutions.", 0.16, 0, 0.2, 0.001},
        {"gamma_e", "\\gamma_e", "Excitatory population kinetic parameter", 0.000641, 0, 0.001, 1e-05},
        {"tau_e", "\\tau_e", "[ms]. Excitatory population NMDA decay time constant.", 100, 50, 150, 1},
        {"w_p", "w_p", "Excitatory population recurrence weight", 1.4, 0, 2, 0.01},
        {"W_e", "W_e", "Excitatory population external input scaling weight", 1, 0, 2, 0.01},
        {"J_N", "J_N", "[nA] NMDA current", 0.15, 0.001, 0.5, 0.001},
        {"a_i", "a_i", "[n/C]. Inhibitory population input gain parameter, chosen to fit numerical solutions.", 615, 0, 1000, 1},
        {"b_i", "b_i", "[Hz]. Inhibitory population input shift parameter chosen to fit numerical solutions.", 177, 0, 200, 1},
        {"d_i", "d_i", "[s]. Inhibitory population input scaling parameter chosen to fit numerical solutions.", 0.087, 0, 0.2, 0.001},
        {"gamma_i", "\\gamma_i", "Inhibitory population kinetic parameter", 0.001, 0, 0.002, 1e-05},
        {"tau_i", "\\tau_i", "[ms]. Inhibitory population NMDA decay time constant.", 10, 5, 100, 1},
        {"J_i", "J_{i}", "[nA] Local inhibitory current", 1, 0.001, 2, 0.001},
        {"W_i", "W_i", "Inhibitory population external input scaling weight", 0.7, 0, 1, 0.01},
        {"I_o", "I_{o}", "[nA]. Effective external input", 0.382, 0, 1, 0.001},
        {"I_ext", "I_{ext}", "[nA]. Effective external stimulus input", 0, 0, 1, 0.001},
        {"G", "G", "Global coupling scaling", 2, 0, 10, 0.01},
        {"lamda", "\\lambda", "Inhibitory global coupling scaling", 0, 0, 1, 0.01},
        {"M_i", "ratio", "Effective gain within a region.", 1, 1, 10, 0.01},
      },
      {}
    },
    ModelCatalogEntry{
      "DumontGutkin", 103, 1,
      {"r_e", "V_e", "s_ee", "s_ei", "r_i", "V_i", "s_ie", "s_ii"},
      {0, -2, -1, -1, 0, -2, -1, -1},
      {2, 1.5, 1, 1, 2, 1.5, 1, 1},
      {0, 1, 4, 5},
      {
        {"I_e", "I_{ext_e}", "External homogeneous current on excitatory population", 0, -10, 10, 0.01},
        {"Delta_e", "\\Delta_e", "Half-width of heterogeneous noise distribution over excitatory population", 1, 0, 10, 0.01},
        {"eta_e", "\\eta_e", "Mean heterogeneous current on excitatory population", -5, -10, 10, 0.0001},
        {"tau_e", "\\tau_e", "Characteristic time of excitatory population", 10, 0, 15, 0.01},
        {"I_i", "I_{ext_i}", "External current on inhibitory population", 0, -10, 10, 0.01},
        {"Delta_i", "\\Delta_i", "Half-width of heterogeneous noise distribution over inhibitory population", 1, 0, 10, 0.01},
        {"eta_i", "\\eta_i", "Mean heterogeneous current on inhibitory population", -5, -10, 10, 0.0001},
        {"tau_i", "\\tau_i", "Characteristic time of inhibitory population", 10, 0, 15, 0.01},
        {"tau_s", "\\tau_s", "Synaptic time constant", 1, 0, 15, 0.01},
        {"J_ee", "J_{ee}", "Synaptic weight e-->e", 0, -25, 25, 0.0001},
        {"J_ei", "J_{ei}", "Synaptic weight i-->e", 10, -25, 25, 0.0001},
        {"J_ie", "J_{ie}", "Synaptic weight e-->i", 0, -25, 25, 0.0001},
        {"J_ii", "J_{ii}", "Synaptic weight i-->i", 15, -25, 25, 0.0001},
        {"Gamma", "\\Gamma", "Ratio of excitatory VS inhibitory global couplings G_ie/G_ee .", 5, 0, 10, 0.1},
      },
      {}
    },
    ModelCatalogEntry{
      "Epileptor", 104, 1,
      {"x1", "y1", "z", "x2", "y2", "g"},
      {-2, -20, 2, -2, 0, -1},
      {1, 2, 5, 0, 2, 1},
      {0, 3},
      {
        {"a", "a", "Coefficient of the cubic term in the first state variable", 1, -1, 3, 0.04},
        {"b", "b", "Coefficient of the squared term in the first state variabel", 3, -1, 7, 0.08},
        {"c", "c", "Additive coefficient for the second state variable, called y_{0} in Jirsa paper", 1, -1, 3, 0.04},
        {"d", "d", "Coefficient of the squared term in the second state variable", 5, -1, 11, 0.12},
        {"r", "r", "Temporal scaling in the third state variable, called 1/\\tau_{0} in Jirsa paper", 0.00035, 0, 0.001, 5e-05},
        {"x0", "x_0", "Epileptogenicity parameter", -1.6, -3, -1, 0.1},
        {"Iext", "I_{ext}", "External input current to the first population", 3.1, 1.5, 5, 0.1},
        {"slope", "slope", "Linear coefficient in the first state variable", 0, -16, 6, 0.1},
        {"Iext2", "I_{ext2}", "External input current to the second population", 0.45, 0, 1, 0.05},
        {"tau", "\\tau", "Temporal scaling coefficient in fifth state variable", 10, -1, 21, 0.22},
        {"aa", "aa", "Linear coefficient in fifth state variable", 6, -1, 13, 0.14},
        {"bb", "bb", "Linear coefficient of lowpass excitatory coupling in fourth state variable", 2, -1, 5, 0.06},
        {"Kvf", "K_{vf}", "Coupling scaling on a very fast time scale.", 0, 0, 4, 0.5},
        {"Kf", "K_{f}", "Correspond to the coupling scaling on a fast time scale.", 0, 0, 4, 0.5},
        {"Ks", "K_{s}", "Permittivity coupling, that is from the fast time scale toward the slow time scale", 0, -4, 4, 0.1},
        {"tt", "K_{tt}", "Time scaling of the whole system", 1, 0.001, 10, 0.001},
        {"modification", "modification", "When modification is True, then use nonlinear influence on z. The default value is False, i.e., linear influence.", 0, -1, 1, 0.02},
      },
      {}
    },
    ModelCatalogEntry{
      "Epileptor2D", 105, 1,
      {"x1", "z"},
      {-2, 2},
      {1, 5},
      {0},
      {
        {"a", "a", "Coefficient of the cubic term in the first state-variable.", 1, -1, 3, 0.04},
        {"b", "b", "Coefficient of the squared term in the first state-variable.", 3, -1, 7, 0.08},
        {"c", "c", "Additive coefficient for the second state-variable x_{2}, called y_{0} in Jirsa paper.", 1, -1, 3, 0.04},
        {"d", "d", "Coefficient of the squared term in the second state-variable x_{2}.", 5, -1, 11, 0.12},
        {"r", "r", "Temporal scaling in the slow state-variable, \\ called 1\\tau_{0} in Jirsa paper (see class Epileptor).", 0.00035, 0, 0.001, 5e-05},
        {"x0", "x_0", "Epileptogenicity parameter.", -1.6, -3, -1, 0.1},
        {"Iext", "I_{ext}", "External input current to the first state-variable.", 3.1, 1.5, 5, 0.1},
        {"slope", "slope", "Linear coefficient in the first state-variable.", 0, -16, 6, 0.1},
        {"Kvf", "K_{vf}", "Coupling scaling on a very fast time scale.", 0, 0, 4, 0.5},
        {"Ks", "K_{s}", "Permittivity coupling, that is from the fast time scale toward the slow time scale.", 0, -4, 4, 0.1},
        {"tt", "tt", "Time scaling of the whole system to the system in real time.", 1, 0.001, 1, 0.001},
        {"modification", "modification", "When modification is True, then use nonlinear influence on z. The default value is False, i.e., linear influence.", 0, -1, 1, 0.02},
      },
      {}
    },
    ModelCatalogEntry{
      "EpileptorCodim3", 106, 1,
      {"x", "y", "z"},
      {0.4, -0.1, 0},
      {0.6, 0.1, 0.15},
      {0},
      {
        {"b", "b", "Unfolding type of the degenerate Takens-Bogdanov bifurcation, default is a focus type", 1, -1, 3, 0.04},
        {"R", "R", "Radius in unfolding", 0.4, 0, 2.5, 1},
        {"c", "c", "Speed of the slow variable", 0.001, 0, 0.01, 0.01},
        {"dstar", "d^*", "Threshold for the inversion of the slow variable", 0.3, -0.1, 0.5, 0.6},
        {"Ks", "K_s", "Slow permittivity coupling strength, the default is no coupling", 0, -1, 1, 0.02},
        {"N", "N", "The branch of the resting state, default is 1", 1, -1, 3, 0.04},
        {"modification", "modification", "When modification is True, then use the modification to stabilise the system for negative values of dstar. If modification is False, then do", 1, -1, 3, 0.04},
        {"E0", "E0", "", 0.8620777993, -1, 2.724155599, 0.03724155599},
        {"E1", "E1", "", 0.05713015578, -1, 1.114260312, 0.02114260312},
        {"E2", "E2", "", 0.5035454431, -1, 2.007090886, 0.03007090886},
        {"F0", "F0", "", -0.1277263722, -1.255452744, 1, 0.02255452744},
        {"F1", "F1", "", 0.9860427529, -1, 2.972085506, 0.03972085506},
        {"F2", "F2", "", 0.1067973, -1, 1.2135946, 0.022135946},
      },
      {}
    },
    ModelCatalogEntry{
      "EpileptorCodim3SlowMod", 107, 1,
      {"x", "y", "z", "uA", "uB"},
      {0.4, -0.1, 0, 0, 0},
      {0.6, 0.1, 0.1, 0, 0},
      {0},
      {
        {"b", "b", "Unfolding type of the degenerate Takens-Bogdanov bifurcation, default is a focus type", 1, -1, 3, 0.04},
        {"R", "R", "Radius in unfolding", 0.4, 0, 2.5, 1},
        {"c", "c", "Speed of the slow variable", 0.002, 0, 0.01, 0.01},
        {"cA", "cA", "Speed of the ultra-slow transition of the initial point", 0.0001, 0, 0.001, 0.001},
        {"cB", "cB", "Speed of the ultra-slow transition of the final point", 0.00012, 0, 0.001, 0.001},
        {"dstar", "dstar", "Threshold for the inversion of the slow variable", 0.3, -0.1, 0.5, 0.6},
        {"Ks", "Ks", "Slow permittivity coupling strength, the default is no coupling", 0, -1, 1, 0.02},
        {"N", "N", "The branch of the resting state, default is 1", 1, -1, 3, 0.04},
        {"modification", "modification", "When modification is True, then use the modification to stabilise the system for negative values of dstar. If modification is False, then do", 1, -1, 3, 0.04},
        {"G0", "G0", "", 0.6828118536, -1, 2.365623707, 0.03365623707},
        {"G1", "G1", "", -0.1373624432, -1.274724886, 1, 0.02274724886},
        {"G2", "G2", "", 0.7175650018, -1, 2.435130004, 0.03435130004},
        {"H0", "H0", "", 0.6668986343, -1, 2.333797269, 0.03333797269},
        {"H1", "H1", "", -0.2839006035, -1.567801207, 1, 0.02567801207},
        {"H2", "H2", "", -0.6889460494, -2.377892099, 1, 0.03377892099},
        {"L0", "L0", "", 0.6074590548, -1, 2.21491811, 0.0321491811},
        {"L1", "L1", "", 0.1152422322, -1, 1.230484464, 0.02230484464},
        {"L2", "L2", "", 0.785947024, -1, 2.571894048, 0.03571894048},
        {"M0", "M0", "", 0.7906599797, -1, 2.581319959, 0.03581319959},
        {"M1", "M1", "", 0.007551253473, -1, 1.015102507, 0.02015102507},
        {"M2", "M2", "", -0.6122089309, -2.224417862, 1, 0.03224417862},
      },
      {}
    },
    ModelCatalogEntry{
      "EpileptorRestingState", 108, 1,
      {"x1", "y1", "z", "x2", "y2", "g", "x_rs", "y_rs"},
      {-1.8, -15, 3.6, -1.1, 0.001, -1, -2, -6},
      {-1.4, -10, 4, -0.9, 0.01, 1, 4, 6},
      {0, 3, 6},
      {
        {"x0", "x_0", "Epileptogenicity parameter.", -1.6, -3, -1, 0.1},
        {"Iext", "I_{ext}", "External input current to the first population (x1, y1).", 3.1, 1.5, 5, 0.1},
        {"Iext2", "I_{ext2}", "External input current to the second population (x2, y2).", 0.45, 0, 1, 0.05},
        {"a", "a", "Coefficient of the cubic term in the first state-variable x1.", 1, -1, 3, 0.04},
        {"b", "b", "Coefficient of the squared term in the first state-variable x1.", 3, -1, 7, 0.08},
        {"slope", "slope", "Linear coefficient in the first state-variable x1.", 0, -16, 6, 0.1},
        {"tt", "tt", "Time scaling of the Epileptor.", 1, 0.001, 10, 0.001},
        {"Kvf", "K_{vf}", "Coupling scaling on a very fast time scale.", 0, 0, 4, 0.5},
        {"c", "c", "Additive coefficient for the second state-variable y1, called :math:'y_{0}' in Jirsa et al. (2014).", 1, -1, 3, 0.04},
        {"d", "d", "Coefficient of the squared term in the second state-variable y1.", 5, -1, 11, 0.12},
        {"r", "r", "Temporal scaling in the third state-variable z, called :math:'1/ au_{0}' in Jirsa et al. (2014).", 0.00035, 0, 0.001, 5e-05},
        {"Ks", "K_s", "Permittivity coupling, that is from the very fast time scale toward the slow time scale.", 0, -4, 4, 0.1},
        {"Kf", "K_f", "Coupling scaling on a fast time scale.", 0, 0, 4, 0.5},
        {"aa", "aa", "Linear coefficient in the fifth state-variable y2.", 6, -1, 13, 0.14},
        {"bb", "bb", "Linear coefficient of lowpass excitatory coupling in the fourth state-variable x2.", 2, -1, 5, 0.06},
        {"tau", "\\tau", "Temporal scaling coefficient in the fifth state-variable y2.", 10, -1, 21, 0.22},
        {"tau_rs", "\\tau_{rs}", "Temporal scaling coefficient in the third population (x_rs, y_rs).", 1, 1, 5, 0.01},
        {"I_rs", "I_{rs}", "External input current to the third population (x_rs, y_rs).", 0, -5, 5, 0.01},
        {"a_rs", "a_{rs}", "Vertical shift of the configurable nullcline in the state-variable y_rs.", -2, -5, 5, 0.01},
        {"b_rs", "b_{rs}", "Linear coefficient of the state-variable y_rs.", -10, -20, 15, 0.01},
        {"d_rs", "d_{rs}", "Temporal scaling of the whole third system (x_rs, y_rs).", 0.02, 0.0001, 1, 0.0001},
        {"e_rs", "e_{rs}", "Coefficient of the squared term in the sixth state-variable x_rs.", 3, -5, 5, 0.0001},
        {"f_rs", "f_{rs}", "Coefficient of the cubic term in the sixth state-variable x_rs.", 1, -5, 5, 0.0001},
        {"alpha_rs", "\\alpha_{rs}", "Constant parameter to scale the rate of feedback from the slow variable y_rs to the fast variable x_rs.", 1, -5, 5, 0.0001},
        {"beta_rs", "\\beta_{rs}", "Constant parameter to scale the rate of feedback from the slow variable y_rs to itself.", 1, -5, 5, 0.0001},
        {"gamma_rs", "\\gamma_{rs}", "Constant parameter to reproduce FHN dynamics where excitatory input currents are negative. Note: It scales both I_rs and the", 1, -1, 1, 0.1},
        {"K_rs", "K_{rs}", "Coupling scaling on a fast time scale.", 1, 0, 10, 0.001},
        {"modification", "modification", "When modification is True, then use nonlinear influence on z. The default value is False. Not supported by the C++ codegen path.", 0, -1, 1, 0.02},
      },
      {}
    },
    ModelCatalogEntry{
      "GastSchmidtKnosche_SD", 109, 1,
      {"r", "V", "A", "B"},
      {0, -3, 0, -0.2},
      {4, 0.3, 0.4, 0.3},
      {0, 1, 2, 3},
      {
        {"tau", "\\tau", "Characteristic time", 1, 0, 15, 0.01},
        {"tau_A", "\\tau_A", "Adaptation time scale", 10, 0, 15, 0.01},
        {"alpha", "\\alpha", "adaptation rate", 0.5, 0, 1, 0.1},
        {"I", "I_{ext}", "External homogeneous current", 0, -10, 10, 0.01},
        {"Delta", "\\Delta", "Half-width of heterogeneous noise distribution", 2, 0, 10, 0.01},
        {"J", "J", "Synaptic weight", 21.2132, -25, 25, 0.01},
        {"eta", "\\eta", "Mean of heterogeneous noise distribution", -6, -10, 10, 0.0001},
        {"cr", "cr", "It is the weight on Coupling through variable r.", 1, 0, 1, 0.1},
        {"cv", "cv", "It is the weight on Coupling through variable V.", 0, 0, 1, 0.1},
      },
      {}
    },
    ModelCatalogEntry{
      "GastSchmidtKnosche_SF", 110, 1,
      {"r", "V", "A", "B"},
      {0, -2, -1, -1},
      {2, 1.5, 1, 1},
      {0, 1, 2, 3},
      {
        {"tau", "\\tau", "Characteristic time", 1, 0, 15, 0.01},
        {"tau_A", "\\tau_A", "Adaptation time scale", 10, 0, 15, 0.01},
        {"alpha", "\\alpha", "adaptation rate", 1, 0, 1, 0.1},
        {"I", "I_{ext}", "External homogeneous current", 0, -10, 10, 0.01},
        {"Delta", "\\Delta", "Half-width of heterogeneous noise distribution", 2, 0, 10, 0.01},
        {"J", "J", "Synaptic weight", 21.2132, -25, 25, 0.01},
        {"eta", "\\eta", "Mean of heterogeneous noise distribution", 1, -10, 10, 0.0001},
        {"cr", "cr", "It is the weight on Coupling through variable r.", 1, 0, 1, 0.1},
        {"cv", "cv", "It is the weight on Coupling through variable V.", 0, 0, 1, 0.1},
      },
      {}
    },
    ModelCatalogEntry{
      "GastSollaKennedy", 111, 1,
      {"r", "v", "u", "s", "r_i", "v_i", "u_i", "s_i"},
      {0, -70, 0, 0, 0, -70, 0, 0},
      {0.5, -40, 20, 5, 0.5, -40, 20, 5},
      {0, 1},
      {
        {"C", "C", "Membrane capacitance of the RS population.", 100, 0.001, 1000, 0.01},
        {"k", "k", "Parameter scaling the quadratic membrane-potential dynamics of the RS population.", 0.7, 0, 10, 0.01},
        {"v_r", "v_r", "Resting membrane potential of the RS population.", -60, -100, 100, 0.01},
        {"v_theta", "v_\\theta", "Centre of the spike-threshold Lorentzian of the RS population.", -40, -100, 100, 0.01},
        {"b", "b", "Sensitivity of the RS recovery/adaptation variable to subthreshold fluctuations of the membrane potential.", -2, -100, 100, 0.01},
        {"tau_u", "\\tau_u", "Recovery time constant of the RS population.", 33.33, 0.001, 1000, 0.01},
        {"tau_s", "\\tau_s", "Synaptic time constant of the RS population.", 6, 0.001, 1000, 0.01},
        {"kappa", "\\kappa", "Firing-rate drive on the RS recovery/adaptation variable (spike-frequency adaptation strength).", 10, -100, 100, 0.0001},
        {"Delta", "\\Delta", "Half-width-at-half-maximum of the Lorentzian distribution of RS spike thresholds.", 0.5, 0, 10, 0.01},
        {"I", "I_{ext}", "External homogeneous current on the RS population.", 0, -100, 100, 0.01},
        {"C_i", "C_i", "Membrane capacitance of the FS (interneuron) population.", 20, 0.001, 1000, 0.01},
        {"k_i", "k_i", "Parameter scaling the quadratic membrane-potential dynamics of the FS population.", 1, 0, 10, 0.01},
        {"v_r_i", "v_{r,i}", "Resting membrane potential of the FS population.", -55, -100, 100, 0.01},
        {"v_theta_i", "v_{\\theta,i}", "Centre of the spike-threshold Lorentzian of the FS population.", -40, -100, 100, 0.01},
        {"b_i", "b_i", "Sensitivity of the FS recovery/adaptation variable to subthreshold voltage.", 0.025, -100, 100, 0.01},
        {"tau_u_i", "\\tau_{u,i}", "Recovery time constant of the FS population.", 5, 0.001, 1000, 0.01},
        {"tau_s_i", "\\tau_{s,i}", "Synaptic time constant (GABA\\ :sub:`A`) of the FS population.", 8, 0.001, 1000, 0.01},
        {"kappa_i", "\\kappa_i", "Firing-rate drive on the FS recovery/adaptation variable (fast-spiking cells have no adaptation).", 0, -100, 100, 0.0001},
        {"Delta_i", "\\Delta_i", "Half-width-at-half-maximum of the Lorentzian distribution of FS spike thresholds (the paper's heterogeneity control knob).", 2, 0, 10, 0.01},
        {"I_i", "I_{ext,i}", "External homogeneous current on the FS population.", 0, -100, 100, 0.01},
        {"J_rr", "J_{rr}", "Synaptic strength RS -> RS (AMPA onto the RS population, from its own rate).", 16, -100, 100, 0.0001},
        {"J_rf", "J_{rf}", "Synaptic strength FS -> RS (GABA\\ :sub:`A` onto the RS population).", 16, -100, 100, 0.0001},
        {"J_fr", "J_{fr}", "Synaptic strength RS -> FS (AMPA onto the FS population, from the RS rate).", 4, -100, 100, 0.0001},
        {"J_ff", "J_{ff}", "Synaptic strength FS -> FS (GABA\\ :sub:`A` onto the FS population).", 4, -100, 100, 0.0001},
        {"E_AMPA", "E_{\\mathrm{AMPA}}", "Synaptic reversal potential of the excitatory (AMPA-like) channels.", 0, -100, 100, 0.01},
        {"E_GABA", "E_{\\mathrm{GABA}}", "Synaptic reversal potential of the inhibitory (GABA\\ :sub:`A`-like) channels.", -65, -100, 100, 0.01},
        {"cr", "c_r", "Weight on the external coupling through the firing-rate variable r.", 1, 0, 1, 0.1},
        {"cv", "c_v", "Weight on the external coupling through the membrane-potential variable v.", 0, 0, 1, 0.1},
      },
      {}
    },
    ModelCatalogEntry{
      "Generic2dOscillator", 112, 1,
      {"V", "W"},
      {-2, -6},
      {4, 6},
      {0},
      {
        {"tau", "\\tau", "A time-scale hierarchy can be introduced for the state variables V and W. Default parameter is 1, which means", 1, 1, 5, 0.01},
        {"I", "I_{ext}", "Baseline shift of the cubic nullcline", 0, -5, 5, 0.01},
        {"a", "a", "Vertical shift of the configurable nullcline", -2, -5, 5, 0.01},
        {"b", "b", "Linear slope of the configurable nullcline", -10, -20, 15, 0.01},
        {"c", "c", "Parabolic term of the configurable nullcline", 0, -10, 10, 0.01},
        {"d", "d", "Temporal scale factor. Warning: do not use it unless you know what you are doing and know about time tides.", 0.02, 0.0001, 1, 0.0001},
        {"e", "e", "Coefficient of the quadratic term of the cubic nullcline.", 3, -5, 5, 0.0001},
        {"f", "f", "Coefficient of the cubic term of the cubic nullcline.", 1, -5, 5, 0.0001},
        {"g", "g", "Coefficient of the linear term of the cubic nullcline.", 0, -5, 5, 0.5},
        {"alpha", "\\alpha", "Constant parameter to scale the rate of feedback from the slow variable to the fast variable.", 1, -5, 5, 0.0001},
        {"beta", "\\beta", "Constant parameter to scale the rate of feedback from the slow variable to itself", 1, -5, 5, 0.0001},
        {"gamma", "\\gamma", "Constant parameter to reproduce FHN dynamics where excitatory input currents are negative. It scales both I an", 1, -1, 1, 0.1},
      },
      {}
    },
    ModelCatalogEntry{
      "Hopfield", 113, 1,
      {"x", "theta"},
      {-1, 0},
      {2, 1},
      {0},
      {
        {"taux", "\\tau_{x}", "The fast time-scale for potential calculus x, state-variable of the model.", 1, 0.01, 100, 0.01},
        {"tauT", "\\tau_{\\theta}", "The slow time-scale for threshold calculus \\theta, state-variable of the model.", 5, 0.01, 100, 0.01},
        {"dynamic", "Dynamic", "Boolean value for static/dynamic threshold theta for (0/1).", 0, 0, 1, 1},
      },
      {}
    },
    ModelCatalogEntry{
      "JansenRit", 114, 1,
      {"y0", "y1", "y2", "y3", "y4", "y5"},
      {-1, -500, -50, -6, -20, -500},
      {1, 500, 50, 6, 20, 500},
      {1, 2},
      {
        {"A", "A", "Maximum amplitude of EPSP [mV]. Also called average synaptic gain.", 3.25, 2.6, 9.75, 0.05},
        {"B", "B", "Maximum amplitude of IPSP [mV]. Also called average synaptic gain.", 22, 17.6, 110, 0.2},
        {"a", "a", "Reciprocal of the time constant of passive membrane and all other spatially distributed delays in the dendritic network [ms^-1].", 0.1, 0.05, 0.15, 0.01},
        {"b", "b", "Reciprocal of the time constant of passive membrane and all other spatially distributed delays in the dendritic network [ms^-1].", 0.05, 0.025, 0.075, 0.005},
        {"v0", "v_0", "Firing threshold (PSP) for which a 50% firing rate is achieved. In other words, it is the value of the average membrane potential", 5.52, 3.12, 6, 0.02},
        {"nu_max", "\\nu_{max}", "Determines the maximum firing rate of the neural population [ms^-1].", 0.0025, 0.00125, 0.00375, 1e-05},
        {"r", "r", "Steepness of the sigmoidal transformation [mV^-1].", 0.56, 0.28, 0.84, 0.01},
        {"J", "J", "Average number of synapses between populations.", 135, 65, 1350, 1},
        {"a_1", "\\alpha_1", "Average probability of synaptic contacts in the feedback excitatory loop.", 1, 0.5, 1.5, 0.1},
        {"a_2", "\\alpha_2", "Average probability of synaptic contacts in the slow feedback excitatory loop.", 0.8, 0.4, 1.2, 0.1},
        {"a_3", "\\alpha_3", "Average probability of synaptic contacts in the feedback inhibitory loop.", 0.25, 0.125, 0.375, 0.005},
        {"a_4", "\\alpha_4", "Average probability of synaptic contacts in the slow feedback inhibitory loop.", 0.25, 0.125, 0.375, 0.005},
        {"mu", "\\mu_{max}", "Mean input firing rate", 0.22, 0, 0.22, 0.01},
      },
      {}
    },
    ModelCatalogEntry{
      "KIonEx", 115, 1,
      {"x", "V", "n", "DKi", "Kg"},
      {0, -90, 0, -10, -20},
      {1, 10, 1, 0, -5},
      {0},
      {
        {"E", "E", "Reversal Potential", 0, -80, 0, 0.5},
        {"K_bath", "K_bath", "Potassium concentration in bath", 5.5, 3, 40, 0.25},
        {"J", "J", "Mean Synaptic weight", 0.1, 0.001, 40, 0.01},
        {"eta", "eta", "Mean heterogeneous noise", 0, -10, 10, 0.1},
        {"Delta", "\\Delta", "HWHM heterogeneous noise", 1, 0, 10, 0.01},
        {"c_minus", "c_minus", "x-coordinate left parabola", -40, -100, -10, 0.5},
        {"R_minus", "R_minus", "curvature left parabola", 0.5, 0.0001, 5, 0.01},
        {"c_plus", "c_plus", "x-coordinate right parabola", -20, -80, 0, 0.5},
        {"R_plus", "R_plus", "curvature right parabola", -0.5, -5, -0.0001, 0.01},
        {"Vstar", "Vstar", "x-coordinate meeting point of parabolas", -31, -55, -15, 0.5},
        {"Cm", "Cm", "membrane capacitance", 1, 0.5, 1.5, 0.1},
        {"tau_n", "tau_n", "time constant of gating variable", 4, 2, 6, 0.5},
        {"gamma", "gamma", "conversion factor", 0.04, 0.02, 0.06, 0.005},
        {"epsilon", "epsilon", "diffusion rate", 0.001, 0.0005, 0.0015, 0.0001},
      },
      {}
    },
    ModelCatalogEntry{
      "Kuramoto", 116, 1,
      {"theta"},
      {0},
      {6.2831853},
      {0},
      {
        {"omega", "\\omega", "\\omega sets the base line frequency for the Kuramoto oscillator in [rad/ms]", 1, 0.01, 200, 0.1},
      },
      {}
    },
    ModelCatalogEntry{
      "LarterBreakspear", 117, 1,
      {"V", "W", "Z"},
      {-1.5, -1.5, -1.5},
      {1.5, 1.5, 1.5},
      {0},
      {
        {"gCa", "g_{Ca}", "Conductance of population of Ca++ channels.", 1.1, 0.9, 1.5, 0.1},
        {"gK", "g_{K}", "Conductance of population of K channels.", 2, 1.95, 2.05, 0.025},
        {"gL", "g_{L}", "Conductance of population of leak channels.", 0.5, 0.45, 0.55, 0.05},
        {"phi", "\\phi", "Temperature scaling factor.", 0.7, 0.3, 0.9, 0.1},
        {"gNa", "g_{Na}", "Conductance of population of Na channels.", 6.7, 0, 10, 0.1},
        {"TK", "T_{K}", "Threshold value for K channels.", 0, 0, 0.0001, 1e-05},
        {"TCa", "T_{Ca}", "Threshold value for Ca channels.", -0.01, -0.02, -0.01, 0.0025},
        {"TNa", "T_{Na}", "Threshold value for Na channels.", 0.3, 0.25, 0.3, 0.025},
        {"VCa", "V_{Ca}", "Ca Nernst potential.", 1, 0.9, 1.1, 0.05},
        {"VK", "V_{K}", "K Nernst potential.", -0.7, -0.8, 1, 0.1},
        {"VL", "V_{L}", "Nernst potential leak channels.", -0.5, -0.7, -0.4, 0.1},
        {"VNa", "V_{Na}", "Na Nernst potential.", 0.53, 0.51, 0.55, 0.01},
        {"d_K", "\\delta_{K}", "Variance of K channel threshold.", 0.3, 0.1, 0.4, 0.1},
        {"d_Na", "\\delta_{Na}", "Variance of Na channel threshold.", 0.15, 0.1, 0.2, 0.05},
        {"d_Ca", "\\delta_{Ca}", "Variance of Ca channel threshold.", 0.15, 0.1, 0.2, 0.05},
        {"tau_K", "\\tau_{K}", "Time constant for K relaxation time (ms)", 1, 1, 10, 1},
        {"aei", "a_{ei}", "Excitatory-to-inhibitory synaptic strength.", 2, 0.1, 2, 0.1},
        {"aie", "a_{ie}", "Inhibitory-to-excitatory synaptic strength.", 2, 0.5, 2, 0.1},
        {"b", "b", "Time constant scaling factor. The original value is 0.1", 0.1, 0.0001, 1, 0.0001},
        {"C", "C", "Strength of excitatory coupling. Balance between internal and local (and global) coupling strength. C > 0 introduces interdependence", 0.1, 0, 1, 0.01},
        {"ane", "a_{ne}", "Non-specific-to-excitatory synaptic strength.", 1, 0.4, 1, 0.05},
        {"ani", "a_{ni}", "Non-specific-to-inhibitory synaptic strength.", 0.4, 0.3, 0.5, 0.05},
        {"aee", "a_{ee}", "Excitatory-to-excitatory synaptic strength.", 0.4, 0, 0.6, 0.05},
        {"Iext", "I_{ext}", "Subcortical input strength. It represents a non-specific excitation or thalamic inputs.", 0.3, 0.165, 0.3, 0.005},
        {"rNMDA", "r_{NMDA}", "Ratio of NMDA to AMPA receptors.", 0.25, 0.2, 0.3, 0.05},
        {"VT", "V_{T}", "Threshold potential (mean) for excitatory neurons. In [Breaksetal_2003_b]_ this value is 0.", 0, 0, 0.7, 0.01},
        {"d_V", "\\delta_{V}", "Variance of the excitatory threshold. It is one of the main parameters explored in [Breaksetal_2003_b]_.", 0.65, 0.49, 0.7, 0.01},
        {"ZT", "Z_{T}", "Threshold potential (mean) for inihibtory neurons.", 0, 0, 0.1, 0.005},
        {"d_Z", "\\delta_{Z}", "Variance of the inhibitory threshold.", 0.7, 0.001, 0.75, 0.05},
        {"QV_max", "QV_{max}", "Maximal firing rate for excitatory populations (kHz)", 1, 0.1, 1, 0.001},
        {"QZ_max", "QZ_{max}", "Maximal firing rate for excitatory populations (kHz)", 1, 0.1, 1, 0.001},
        {"t_scale", "t_{scale}", "Time scale factor", 1, 0.1, 1, 0.001},
      },
      {}
    },
    ModelCatalogEntry{
      "Linear", 118, 1,
      {"x"},
      {-1},
      {1},
      {0},
      {
        {"gamma", "\\gamma", "The damping coefficient specifies how quickly the node's activity relaxes, must be larger than the node's in-degree in order to remain stabl", -10, -100, 0, 1},
      },
      {}
    },
    ModelCatalogEntry{
      "MontbrioPazoRoxin", 119, 1,
      {"r", "V"},
      {0, -2},
      {2, 1.5},
      {0, 1},
      {
        {"tau", "\\tau", "Characteristic time", 1, 0.001, 15, 0.01},
        {"Delta", "\\Delta", "Mean heterogeneous noise", 1, 0, 10, 0.01},
        {"eta", "\\eta", "Constant parameter to scale the rate of feedback from the firing rate variable to itself", -5, -10, 10, 0.0001},
        {"J", "J", "Mean Synaptic weight.", 15, -25, 25, 0.0001},
        {"I", "I_{ext}", "External Current", 0, -10, 10, 0.01},
        {"cr", "cr", "It is the weight on Coupling through variable r.", 1, 0, 1, 0.1},
        {"cv", "cv", "It is the weight on Coupling through variable V.", 0, 0, 1, 0.1},
      },
      {}
    },
    ModelCatalogEntry{
      "ReducedSetFitzHughNagumo", 120, 3,
      {"xi", "eta", "alpha", "beta"},
      {-4, -3, -4, -3},
      {4, 3, 4, 3},
      {0, 2},
      {
        {"tau", "\\tau", "doc...(prob something about timescale seperation)", 3, 1.5, 4.5, 0.01},
        {"a", "a", "doc...", 0.45, 0, 1, 0.01},
        {"b", "b", "doc...", 0.9, 0, 1, 0.01},
        {"K11", "K_{11}", "Internal coupling, excitatory to excitatory", 0.5, 0, 1, 0.01},
        {"K12", "K_{12}", "Internal coupling, inhibitory to excitatory", 0.15, 0, 1, 0.01},
        {"K21", "K_{21}", "Internal coupling, excitatory to inhibitory", 0.15, 0, 1, 0.01},
        {"sigma", "\\sigma", "Standard deviation of Gaussian distribution", 0.35, 0, 1, 0.01},
        {"mu", "\\mu", "Mean of Gaussian distribution", 0, 0, 1, 0.01},
      },
      {0.33281657f, 0.18525241f, 0.33281657f, 0.59845382f, 0.33311144f, 0.59845382f, 0.33281657f, 0.18525241f, 0.33281657f, 0.33281657f, 0.59845382f, 0.33281657f, 0.18525241f, 0.33311144f, 0.18525241f, 0.33281657f, 0.59845382f, 0.33281657f, 0.33281657f, 0.18525241f, 0.33281657f, 0.59845382f, 0.33311144f, 0.59845382f, 0.33281657f, 0.18525241f, 0.33281657f, -0.62805229f, 6.9388939e-18f, 0.62805229f, -0.62805229f, 6.9388939e-18f, 0.62805229f, 1.0283128f, 3.319001f, 1.0283128f, 1.0283128f, 3.319001f, 1.0283128f, 0.44376177f, 0.24700674f, 0.44376177f, 0.44376177f, 0.24700674f, 0.44376177f}
    },
    ModelCatalogEntry{
      "ReducedSetHindmarshRose", 121, 3,
      {"xi", "eta", "tau", "alpha", "beta", "gamma"},
      {-4, -25, 2, -4, -20, 2},
      {4, 20, 10, 4, 20, 10},
      {0, 3},
      {
        {"r", "r", "Adaptation parameter", 0.006, 0, 0.1, 0.0005},
        {"a", "a", "Dimensionless parameter as in the Hindmarsh-Rose model", 1, 0, 1, 0.01},
        {"b", "b", "Dimensionless parameter as in the Hindmarsh-Rose model", 3, 0, 3, 0.01},
        {"c", "c", "Dimensionless parameter as in the Hindmarsh-Rose model", 1, 0, 1, 0.01},
        {"d", "d", "Dimensionless parameter as in the Hindmarsh-Rose model", 5, 2.5, 7.5, 0.01},
        {"s", "s", "Adaptation paramters, governs feedback", 4, 2, 6, 0.01},
        {"xo", "x_{o}", "Leftmost equilibrium point of x", -1.6, -2.4, -0.8, 0.01},
        {"K11", "K_{11}", "Internal coupling, excitatory to excitatory", 0.5, 0, 1, 0.01},
        {"K12", "K_{12}", "Internal coupling, inhibitory to excitatory", 0.1, 0, 1, 0.01},
        {"K21", "K_{21}", "Internal coupling, excitatory to inhibitory", 0.15, 0, 1, 0.01},
        {"sigma", "\\sigma", "Standard deviation of Gaussian distribution", 0.3, 0, 1, 0.01},
        {"mu", "\\mu", "Mean of Gaussian distribution", 3.3, 1.1, 3.3, 0.01},
      },
      {0.33281657f, 0.18525241f, 0.33281657f, 0.59845382f, 0.33311144f, 0.59845382f, 0.33281657f, 0.18525241f, 0.33281657f, 0.33281657f, 0.59845382f, 0.33281657f, 0.18525241f, 0.33311144f, 0.18525241f, 0.33281657f, 0.59845382f, 0.33281657f, 0.33281657f, 0.18525241f, 0.33281657f, 0.59845382f, 0.33311144f, 0.59845382f, 0.33281657f, 0.18525241f, 0.33281657f, 2.5144556f, 1.6770146f, 3.51125f, 2.5144556f, 1.6770146f, 3.51125f, 1.1996982f, 3.8721678f, 1.1996982f, 3.2859221f, 5.9033475f, 3.2859221f, 0.91298574f, 0.50818628f, 0.91298574f, 5.4765368f, 9.838912f, 5.4765368f, 1.1996982f, 3.8721678f, 1.1996982f, 3.2859221f, 5.9033475f, 3.2859221f, 0.91298574f, 0.50818628f, 0.91298574f, -0.035058651f, -0.019514352f, -0.035058651f, -0.035058651f, -0.019514352f, -0.035058651f, 5.4765368f, 9.838912f, 5.4765368f}
    },
    ModelCatalogEntry{
      "ReducedWongWang", 122, 1,
      {"S"},
      {0},
      {1},
      {0},
      {
        {"a", "a", "[n/C]. Input gain parameter, chosen to fit numerical solutions.", 0.27, 0, 0.27, 0.01},
        {"b", "b", "[kHz]. Input shift parameter chosen to fit numerical solutions.", 0.108, 0, 1, 0.01},
        {"d", "d", "[ms]. Parameter chosen to fit numerical solutions.", 154, 0, 200, 0.01},
        {"gamma", "\\gamma", "Kinetic parameter", 0.641, 0, 1, 0.01},
        {"tau_s", "\\tau_S", "Kinetic parameter. NMDA decay time constant.", 100, 50, 150, 1},
        {"w", "w", "Excitatory recurrence", 0.6, 0, 1, 0.01},
        {"J_N", "J_{N}", "Excitatory recurrence", 0.2609, 0.2609, 0.5, 0.001},
        {"I_o", "I_{o}", "[nA] Effective external input", 0.33, 0, 1, 0.01},
      },
      {}
    },
    ModelCatalogEntry{
      "ReducedWongWangExcInh", 123, 1,
      {"S_e", "S_i"},
      {0, 0},
      {1, 1},
      {0},
      {
        {"a_e", "a_e", "[n/C]. Excitatory population input gain parameter, chosen to fit numerical solutions.", 310, 0, 500, 1},
        {"b_e", "b_e", "[Hz]. Excitatory population input shift parameter chosen to fit numerical solutions.", 125, 0, 200, 1},
        {"d_e", "d_e", "[s]. Excitatory population input scaling parameter chosen to fit numerical solutions.", 0.16, 0, 0.2, 0.001},
        {"gamma_e", "\\gamma_e", "Excitatory population kinetic parameter", 0.000641, 0, 0.001, 1e-05},
        {"tau_e", "\\tau_e", "[ms]. Excitatory population NMDA decay time constant.", 100, 50, 150, 1},
        {"w_p", "w_p", "Excitatory population recurrence weight", 1.4, 0, 2, 0.01},
        {"W_e", "W_e", "Excitatory population external input scaling weight", 1, 0, 2, 0.01},
        {"J_N", "J_N", "[nA] NMDA current", 0.15, 0.001, 0.5, 0.001},
        {"a_i", "a_i", "[n/C]. Inhibitory population input gain parameter, chosen to fit numerical solutions.", 615, 0, 1000, 1},
        {"b_i", "b_i", "[Hz]. Inhibitory population input shift parameter chosen to fit numerical solutions.", 177, 0, 200, 1},
        {"d_i", "d_i", "[s]. Inhibitory population input scaling parameter chosen to fit numerical solutions.", 0.087, 0, 0.2, 0.001},
        {"gamma_i", "\\gamma_i", "Inhibitory population kinetic parameter", 0.001, 0, 0.002, 1e-05},
        {"tau_i", "\\tau_i", "[ms]. Inhibitory population NMDA decay time constant.", 10, 5, 100, 1},
        {"J_i", "J_{i}", "[nA] Local inhibitory current", 1, 0.001, 2, 0.001},
        {"W_i", "W_i", "Inhibitory population external input scaling weight", 0.7, 0, 1, 0.01},
        {"I_o", "I_{o}", "[nA]. Effective external input", 0.382, 0, 1, 0.001},
        {"I_ext", "I_{ext}", "[nA]. Effective external stimulus input", 0, 0, 1, 0.001},
        {"G", "G", "Global coupling scaling", 2, 0, 10, 0.01},
        {"lamda", "\\lambda", "Inhibitory global coupling scaling", 0, 0, 1, 0.01},
      },
      {}
    },
    ModelCatalogEntry{
      "SupHopf", 124, 1,
      {"x", "y"},
      {-5, -5},
      {5, 5},
      {0, 1},
      {
        {"a", "a", "Local bifurcation parameter.", -0.5, -10, 10, 0.01},
        {"omega", "\\omega", "Angular frequency.", 1, 0.05, 630, 0.01},
      },
      {}
    },
    ModelCatalogEntry{
      "WilsonCowan", 125, 1,
      {"E", "I"},
      {0, 0},
      {1, 1},
      {0, 1},
      {
        {"c_ee", "c_{ee}", "Excitatory to excitatory coupling coefficient", 12, 11, 16, 0.01},
        {"c_ei", "c_{ei}", "Inhibitory to excitatory coupling coefficient", 4, 2, 15, 0.01},
        {"c_ie", "c_{ie}", "Excitatory to inhibitory coupling coefficient.", 13, 2, 22, 0.01},
        {"c_ii", "c_{ii}", "Inhibitory to inhibitory coupling coefficient.", 11, 2, 15, 0.01},
        {"tau_e", "\\tau_e", "Excitatory population, membrane time-constant [ms]", 10, 0, 150, 0.01},
        {"tau_i", "\\tau_i", "Inhibitory population, membrane time-constant [ms]", 10, 0, 150, 0.01},
        {"a_e", "a_e", "The slope parameter for the excitatory response function", 1.2, 0, 1.4, 0.01},
        {"b_e", "b_e", "Position of the maximum slope of the excitatory sigmoid function", 2.8, 1.4, 6, 0.01},
        {"c_e", "c_e", "The amplitude parameter for the excitatory response function", 1, 1, 20, 1},
        {"theta_e", "\\theta_e", "Excitatory threshold", 0, 0, 60, 0.01},
        {"a_i", "a_i", "The slope parameter for the inhibitory response function", 1, 0, 2, 0.01},
        {"b_i", "b_i", "Position of the maximum slope of a sigmoid function [in threshold units]", 4, 2, 6, 0.01},
        {"c_i", "c_i", "The amplitude parameter for the inhibitory response function", 1, 1, 20, 1},
        {"theta_i", "\\theta_i", "Inhibitory threshold", 0, 0, 60, 0.01},
        {"r_e", "r_e", "Excitatory refractory period", 1, 0.5, 2, 0.01},
        {"r_i", "r_i", "Inhibitory refractory period", 1, 0.5, 2, 0.01},
        {"k_e", "k_e", "Maximum value of the excitatory response function", 1, 0.5, 2, 0.01},
        {"k_i", "k_i", "Maximum value of the inhibitory response function", 1, 0, 2, 0.01},
        {"P", "P", "External stimulus to the excitatory population. Constant intensity.Entry point for coupling.", 0, 0, 20, 0.01},
        {"Q", "Q", "External stimulus to the inhibitory population. Constant intensity.Entry point for coupling.", 0, 0, 20, 0.01},
        {"alpha_e", "\\alpha_e", "External stimulus to the excitatory population. Constant intensity.Entry point for coupling.", 1, 0, 20, 0.01},
        {"alpha_i", "\\alpha_i", "External stimulus to the inhibitory population. Constant intensity.Entry point for coupling.", 1, 0, 20, 0.01},
        {"shift_sigmoid", "shift sigmoid", "In order to have resting state (E=0 and I=0) in absence of external input, the logistic curve are translated downward S(0)=0", 1, -1, 3, 0.04},
      },
      {}
    },
    ModelCatalogEntry{
      "ZerlautAdaptationFirstOrder", 10, 1,
      {"E", "I", "W_e", "W_i", "ou_drift"},
      {0.001, 0.001, 0, 0, 0},
      {0.25, 0.25, 200, 0, 0},
      {0},
      {
        {"g_L", "g_{L}", "leak conductance [nS]", 10, 0.1, 100, 0.1},
        {"E_L_e", "E_{Le}", "leak reversal potential for excitatory [mV]", -65, -90, -60, 0.1},
        {"E_L_i", "E_{Li}", "leak reversal potential for inhibitory [mV]", -65, -90, -60, 0.1},
        {"C_m", "C_{m}", "membrane capacitance [pF]", 200, 10, 500, 10},
        {"b_e", "b_e", "Excitatory adaptation current increment [pA]", 60, 0, 150, 1},
        {"a_e", "a_e", "Excitatory adaptation conductance [nS]", 4, 0, 20, 0.1},
        {"b_i", "b_i", "Inhibitory adaptation current increment [pA]", 0, 0, 100, 0.1},
        {"a_i", "a_i", "Inhibitory adaptation conductance [nS]", 0, 0, 20, 0.1},
        {"tau_w_e", "\\tau_{we}", "Adaptation time constant of excitatory neurons [ms]", 500, 1, 1000, 1},
        {"tau_w_i", "\\tau_{wi}", "Adaptation time constant of inhibitory neurons [ms]", 1, 1, 1000, 1},
        {"E_e", "E_e", "excitatory reversal potential [mV]", 0, -20, 20, 0.01},
        {"E_i", "E_i", "inhibitory reversal potential [mV]", -80, -100, -60, 1},
        {"Q_e", "Q_e", "excitatory quantal conductance [nS]", 1.5, 0, 5, 0.1},
        {"Q_i", "Q_i", "inhibitory quantal conductance [nS]", 5, 0, 10, 0.1},
        {"tau_e", "\\tau_e", "excitatory decay [ms]", 5, 1, 10, 1},
        {"tau_i", "\\tau_i", "inhibitory decay [ms]", 5, 0.5, 10, 0.01},
        {"N_tot", "N_{tot}", "cell number", 10000, 1000, 50000, 1000},
        {"p_connect_e", "\\epsilon", "connectivity probability", 0.05, 0.001, 0.2, 0.001},
        {"p_connect_i", "\\epsilon", "connectivity probability", 0.05, 0.001, 0.2, 0.001},
        {"g", "g", "fraction of inhibitory cells", 0.2, 0.01, 0.4, 0.01},
        {"K_ext_e", "K_ext_e", "Number of excitatory connexions from external population", 400, 0, 10000, 1},
        {"K_ext_i", "K_ext_i", "Number of inhibitory connexions from external population", 0, 0, 10000, 1},
        {"T", "T", "time scale of describing network activity", 20, 1, 20, 0.1},
        {"external_input_ex_ex", "\\nu_e^{drive}", "external drive", 0, 0, 0.1, 0.001},
        {"external_input_ex_in", "\\nu_e^{drive}", "external drive", 0, 0, 0.1, 0.001},
        {"external_input_in_ex", "\\nu_e^{drive}", "external drive", 0, 0, 0.1, 0.001},
        {"external_input_in_in", "\\nu_e^{drive}", "external drive", 0, 0, 0.1, 0.001},
        {"tau_OU", "\\tau noise", "time constant noise", 5, 0.1, 10, 0.01},
        {"weight_noise", "Weight noise", "weight noise", 10.5, 0, 50, 1},
        {"P_e:0", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", -0.04983106, -1.09966212, 1, 0.0209966212},
        {"P_e:1", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", 0.005063550883, -1, 1.010127102, 0.02010127102},
        {"P_e:2", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", -0.02347012181, -1.046940244, 1, 0.02046940244},
        {"P_e:3", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", 0.002295151373, -1, 1.004590303, 0.02004590303},
        {"P_e:4", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", -0.0004105302652, -1.000821061, 1, 0.02000821061},
        {"P_e:5", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", 0.01054705134, -1, 1.021094103, 0.02021094103},
        {"P_e:6", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", -0.03659252821, -1.073185056, 1, 0.02073185056},
        {"P_e:7", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", 0.007437487506, -1, 1.014874975, 0.02014874975},
        {"P_e:8", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", 0.001265064722, -1, 1.002530129, 0.02002530129},
        {"P_e:9", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", -0.04072161294, -1.081443226, 1, 0.02081443226},
        {"P_i:0", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", -0.05149122024, -1.10298244, 1, 0.0210298244},
        {"P_i:1", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", 0.00400368919, -1, 1.008007378, 0.02008007378},
        {"P_i:2", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", -0.008352013669, -1.016704027, 1, 0.02016704027},
        {"P_i:3", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", 0.0002414237993, -1, 1.000482848, 0.02000482848},
        {"P_i:4", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", -0.000507064508, -1.001014129, 1, 0.02001014129},
        {"P_i:5", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", 0.00143453941, -1, 1.002869079, 0.02002869079},
        {"P_i:6", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", -0.0146866895, -1.029373379, 1, 0.02029373379},
        {"P_i:7", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", 0.004502706285, -1, 1.009005413, 0.02009005413},
        {"P_i:8", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", 0.002847219035, -1, 1.005694438, 0.02005694438},
        {"P_i:9", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", -0.01535780459, -1.030715609, 1, 0.02030715609},
      },
      {}
    },
    ModelCatalogEntry{
      "ZerlautAdaptationSecondOrder", 11, 1,
      {"E", "I", "C_ee", "C_ei", "C_ii", "W_e", "W_i", "ou_drift"},
      {0.001, 0.001, 0, -0.0005, 0, 0, 0, 0},
      {0.25, 0.25, 0.0005, 0.0005, 0.0005, 200, 0, 0},
      {0},
      {
        {"g_L", "g_{L}", "leak conductance [nS]", 10, 0.1, 100, 0.1},
        {"E_L_e", "E_{Le}", "leak reversal potential for excitatory [mV]", -65, -90, -60, 0.1},
        {"E_L_i", "E_{Li}", "leak reversal potential for inhibitory [mV]", -65, -90, -60, 0.1},
        {"C_m", "C_{m}", "membrane capacitance [pF]", 200, 10, 500, 10},
        {"b_e", "b_e", "Excitatory adaptation current increment [pA]", 60, 0, 150, 1},
        {"a_e", "a_e", "Excitatory adaptation conductance [nS]", 4, 0, 20, 0.1},
        {"b_i", "b_i", "Inhibitory adaptation current increment [pA]", 0, 0, 100, 0.1},
        {"a_i", "a_i", "Inhibitory adaptation conductance [nS]", 0, 0, 20, 0.1},
        {"tau_w_e", "\\tau_{we}", "Adaptation time constant of excitatory neurons [ms]", 500, 1, 1000, 1},
        {"tau_w_i", "\\tau_{wi}", "Adaptation time constant of inhibitory neurons [ms]", 1, 1, 1000, 1},
        {"E_e", "E_e", "excitatory reversal potential [mV]", 0, -20, 20, 0.01},
        {"E_i", "E_i", "inhibitory reversal potential [mV]", -80, -100, -60, 1},
        {"Q_e", "Q_e", "excitatory quantal conductance [nS]", 1.5, 0, 5, 0.1},
        {"Q_i", "Q_i", "inhibitory quantal conductance [nS]", 5, 0, 10, 0.1},
        {"tau_e", "\\tau_e", "excitatory decay [ms]", 5, 1, 10, 1},
        {"tau_i", "\\tau_i", "inhibitory decay [ms]", 5, 0.5, 10, 0.01},
        {"N_tot", "N_{tot}", "cell number", 10000, 1000, 50000, 1000},
        {"p_connect_e", "\\epsilon", "connectivity probability", 0.05, 0.001, 0.2, 0.001},
        {"p_connect_i", "\\epsilon", "connectivity probability", 0.05, 0.001, 0.2, 0.001},
        {"g", "g", "fraction of inhibitory cells", 0.2, 0.01, 0.4, 0.01},
        {"K_ext_e", "K_ext_e", "Number of excitatory connexions from external population", 400, 0, 10000, 1},
        {"K_ext_i", "K_ext_i", "Number of inhibitory connexions from external population", 0, 0, 10000, 1},
        {"T", "T", "time scale of describing network activity", 20, 1, 20, 0.1},
        {"external_input_ex_ex", "\\nu_e^{drive}", "external drive", 0, 0, 0.1, 0.001},
        {"external_input_ex_in", "\\nu_e^{drive}", "external drive", 0, 0, 0.1, 0.001},
        {"external_input_in_ex", "\\nu_e^{drive}", "external drive", 0, 0, 0.1, 0.001},
        {"external_input_in_in", "\\nu_e^{drive}", "external drive", 0, 0, 0.1, 0.001},
        {"tau_OU", "\\tau noise", "time constant noise", 5, 0.1, 10, 0.01},
        {"weight_noise", "Weight noise", "weight noise", 10.5, 0, 50, 1},
        {"S_i", "Scaling Inh", "Scaling of the remote input for the inhibitory population with respect to the excitatory population.", 1, 0, 2, 0.01},
        {"P_e:0", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", -0.04983106, -1.09966212, 1, 0.0209966212},
        {"P_e:1", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", 0.005063550883, -1, 1.010127102, 0.02010127102},
        {"P_e:2", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", -0.02347012181, -1.046940244, 1, 0.02046940244},
        {"P_e:3", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", 0.002295151373, -1, 1.004590303, 0.02004590303},
        {"P_e:4", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", -0.0004105302652, -1.000821061, 1, 0.02000821061},
        {"P_e:5", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", 0.01054705134, -1, 1.021094103, 0.02021094103},
        {"P_e:6", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", -0.03659252821, -1.073185056, 1, 0.02073185056},
        {"P_e:7", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", 0.007437487506, -1, 1.014874975, 0.02014874975},
        {"P_e:8", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", 0.001265064722, -1, 1.002530129, 0.02002530129},
        {"P_e:9", "P_e", "Polynome of excitatory phenomenological threshold (order 9)", -0.04072161294, -1.081443226, 1, 0.02081443226},
        {"P_i:0", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", -0.05149122024, -1.10298244, 1, 0.0210298244},
        {"P_i:1", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", 0.00400368919, -1, 1.008007378, 0.02008007378},
        {"P_i:2", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", -0.008352013669, -1.016704027, 1, 0.02016704027},
        {"P_i:3", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", 0.0002414237993, -1, 1.000482848, 0.02000482848},
        {"P_i:4", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", -0.000507064508, -1.001014129, 1, 0.02001014129},
        {"P_i:5", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", 0.00143453941, -1, 1.002869079, 0.02002869079},
        {"P_i:6", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", -0.0146866895, -1.029373379, 1, 0.02029373379},
        {"P_i:7", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", 0.004502706285, -1, 1.009005413, 0.02009005413},
        {"P_i:8", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", 0.002847219035, -1, 1.005694438, 0.02005694438},
        {"P_i:9", "P_i", "Polynome of inhibitory phenomenological threshold (order 9)", -0.01535780459, -1.030715609, 1, 0.02030715609},
        {"g_L_e", "g_{Le}", "Excitatory leak conductance override [nS] (0 uses g_L)", 0.0, 0.0, 100.0, 0.1},
        {"g_L_i", "g_{Li}", "Inhibitory leak conductance override [nS] (0 uses g_L)", 0.0, 0.0, 100.0, 0.1},
      },
      {}
    },
    ModelCatalogEntry{
      "ZetterbergJansen", 126, 1,
      {"v1", "y1", "v2", "y2", "v3", "y3", "v4", "y4", "v5", "y5", "v6", "v7"},
      {-100, -500, -100, -100, -100, -100, -100, -100, -100, -500, -100, -100},
      {100, 500, 50, 6, 6, 6, 20, 20, 20, 500, 20, 20},
      {10},
      {
        {"He", "H_e", "Maximum amplitude of EPSP [mV]. Also called average synaptic gain.", 3.25, 2.6, 9.75, 0.05},
        {"Hi", "H_i", "Maximum amplitude of IPSP [mV]. Also called average synaptic gain.", 22, 17.6, 110, 0.2},
        {"ke", "\\kappa_e", "Reciprocal of the time constant of passive membrane and all other spatially distributed delays in the dendritic network [ms^-1].", 0.1, 0.05, 0.15, 0.01},
        {"ki", "\\kappa_i", "Reciprocal of the time constant of passive membrane and all other spatially distributed delays in the dendritic network [ms^-1].", 0.05, 0.025, 0.075, 0.005},
        {"e0", "e_0", "Half of the maximum population mean firing rate [ms^-1].", 0.0025, 0.00125, 0.00375, 1e-05},
        {"rho_1", "\\rho_1", "Steepness of the sigmoidal transformation [mV^-1].", 0.56, 0.28, 0.84, 0.01},
        {"rho_2", "\\rho_2", "Firing threshold (PSP) for which a 50% firing rate is achieved. In other words, it is the value of the average membrane potential", 6, 3.12, 10, 0.02},
        {"gamma_1", "\\gamma_1", "Average number of synapses between populations (pyramidal to stellate).", 135, 65, 1350, 5},
        {"gamma_2", "\\gamma_2", "Average number of synapses between populations (stellate to pyramidal).", 108, 0, 200, 10},
        {"gamma_3", "\\gamma_3", "Connectivity constant (pyramidal to interneurons)", 33.75, 0, 200, 10},
        {"gamma_4", "\\gamma_4", "Connectivity constant (interneurons to pyramidal)", 33.75, 0, 200, 10},
        {"gamma_5", "\\gamma_5", "Connectivity constant (interneurons to interneurons)", 15, 0, 100, 10},
        {"gamma_1T", "\\gamma_{1T}", "Coupling factor from the extrinisic input to the spiny stellate population.", 1, 0, 1000, 5},
        {"gamma_2T", "\\gamma_{2T}", "Coupling factor from the extrinisic input to the pyramidal population.", 1, 0, 1000, 5},
        {"gamma_3T", "\\gamma_{3T}", "Coupling factor from the extrinisic input to the inhibitory population.", 1, 0, 1000, 5},
        {"P", "P", "Maximum firing rate to the pyramidal population [ms^-1]. (External stimulus. Constant intensity.Entry point for coupling.)", 0.12, 0, 0.35, 0.01},
        {"U", "U", "Maximum firing rate to the stellate population [ms^-1]. (External stimulus. Constant intensity.Entry point for coupling.)", 0.12, 0, 0.35, 0.01},
        {"Q", "Q", "Maximum firing rate to the interneurons population [ms^-1]. (External stimulus. Constant intensity.Entry point for coupling.)", 0.12, 0, 0.35, 0.01},
      },
      {}
    },
  };
  return kCatalog;
}

inline std::mutex& runtime_model_catalog_mutex() {
  static std::mutex mtx;
  return mtx;
}

inline std::deque<ModelCatalogEntry>& runtime_model_catalog_storage() {
  static std::deque<ModelCatalogEntry> storage;
  return storage;
}

// Thread-safe upsert of a runtime-compiled custom ExprProgram model catalog entry.
// Backed by std::deque so previously returned pointers stay valid for the process lifetime.
inline const ModelCatalogEntry* upsert_runtime_model_catalog_entry(ModelCatalogEntry entry) {
  std::lock_guard<std::mutex> lk(runtime_model_catalog_mutex());
  auto& store = runtime_model_catalog_storage();
  for (auto& e : store) {
    if (e.name == entry.name) {
      e = std::move(entry);
      return &e;
    }
  }
  store.push_back(std::move(entry));
  return &store.back();
}

inline const ModelCatalogEntry* find_model_catalog_entry(const std::string& name) {
  for (const auto& e : builtin_model_catalog()) {
    if (e.name == name) return &e;
  }
  std::lock_guard<std::mutex> lk(runtime_model_catalog_mutex());
  for (const auto& e : runtime_model_catalog_storage()) {
    if (e.name == name) return &e;
  }
  return nullptr;
}

inline std::vector<ModelCatalogEntry> all_model_catalog_entries() {
  std::vector<ModelCatalogEntry> out = builtin_model_catalog();
  std::lock_guard<std::mutex> lk(runtime_model_catalog_mutex());
  for (const auto& e : runtime_model_catalog_storage()) {
    out.push_back(e);
  }
  return out;
}

inline std::vector<std::string> all_model_catalog_names() {
  std::vector<std::string> out;
  for (const auto& e : builtin_model_catalog()) out.push_back(e.name);
  std::lock_guard<std::mutex> lk(runtime_model_catalog_mutex());
  for (const auto& e : runtime_model_catalog_storage()) out.push_back(e.name);
  return out;
}

}  // namespace tvb_gui
