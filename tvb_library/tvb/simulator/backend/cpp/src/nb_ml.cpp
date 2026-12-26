// Nanobind bindings for TVB C++17 ML submodule (_cpp.ml).

/// @file nb_ml.cpp
/// @brief Nanobind bindings for machine-learning tensor and operator helpers (`ml` submodule).

#include "nb_cde_common.hpp"

namespace tvb::cde {

using namespace detail;

/// @brief Register ML tensor/operator bindings on submodule @p m.
void bind_ml_submodule(nb::module_ &m) {
  using namespace tvb::ml::dl;

  auto ml_m = m.def_submodule(
      "ml",
      "C++17 20-op DL tape builder & CPU executor (with BLAS/Accelerate dispatch)");

  ml_m.def("has_cblas_dispatch", &tvb::cde::linalg::has_cblas_dispatch,
           "Return True if CBLAS / Apple Accelerate GEMM dispatch is enabled.");

  ml_m.def(
      "run_dl_tape_cpu",
      [](nb::handle static_h, nb::handle sim_init_h, nb::handle meta_h,
         nb::handle pc_h, uint32_t sim_total, uint32_t mf_total,
         uint32_t out_total, uint32_t n_iter) -> nb::dict {
        std::vector<float> st = extract_f32_or_u32_bits(static_h);
        std::vector<float> si = extract_f32_or_u32_bits(sim_init_h);
        std::vector<size_t> meta_sh, pc_sh;
        std::vector<uint32_t> meta = extract_u32_array(meta_h, meta_sh);
        std::vector<uint32_t> pc = extract_u32_array(pc_h, pc_sh);
        if (meta.size() % 4u != 0u) {
          throw std::invalid_argument(
              "run_dl_tape_cpu: meta length must be divisible by 4");
        }
        const size_t n_cmds = meta.size() / 4u;
        if (pc.size() != checked_mul_sz(n_cmds, size_t{PC_WORDS},
                                        "run_dl_tape_cpu: pc")) {
          throw std::invalid_argument(
              "run_dl_tape_cpu: pc length must equal n_cmds * 16");
        }
        if (si.size() > static_cast<size_t>(std::max<uint32_t>(1u, sim_total))) {
          throw std::invalid_argument(
              "run_dl_tape_cpu: sim_total < len(sim_init)");
        }
        DlCpuResult res;
        {
          nb::gil_scoped_release nogil;
          res = run_dl_tape_cpu(
              st.empty() ? nullptr : st.data(), st.size(),
              si.empty() ? nullptr : si.data(), si.size(),
              meta.empty() ? nullptr : meta.data(), n_cmds,
              pc.empty() ? nullptr : pc.data(), sim_total, mf_total,
              out_total, n_iter);
        }
        nb::dict out;
        out["out"] = vec_to_ndarray(res.out, {res.out.size()});
        out["device_used"] = res.device_used;
        out["device_name"] = res.device_name;
        return out;
      },
      nb::arg("static"), nb::arg("sim_init"), nb::arg("meta"), nb::arg("pc"),
      nb::arg("sim_total"), nb::arg("mf_total"), nb::arg("out_total"),
      nb::arg("n_iter") = uint32_t{1u});

  nb::class_<Cmd>(ml_m, "Cmd")
      .def(nb::init<uint32_t, const std::vector<uint32_t> &, uint32_t>(),
           nb::arg("pid"), nb::arg("args"), nb::arg("total") = uint32_t{1u})
      .def_rw("pid", &Cmd::pid)
      .def_prop_ro("args",
                   [](const Cmd &c) {
                     return std::vector<uint32_t>(c.args.begin(), c.args.end());
                   })
      .def_rw("total", &Cmd::total);

  ml_m.def(
      "pack_cmds",
      [](const std::vector<Cmd> &cmds, uint32_t max_wg_x) {
        const PackedCmds packed = pack_cmds(cmds, max_wg_x);
        return nb::make_tuple(
            vec_to_ndarray(packed.meta, {packed.n_cmds, size_t{4u}}),
            vec_to_ndarray(packed.pc, {packed.n_cmds, size_t{PC_WORDS}}));
      },
      nb::arg("cmds"), nb::arg("max_wg_x") = uint32_t{65535u});

  nb::class_<DlTensor>(ml_m, "DlTensor")
      .def(nb::init<uint32_t, std::vector<int64_t>, bool, std::string>(),
           nb::arg("off"), nb::arg("shape"), nb::arg("rg") = false,
           nb::arg("name") = std::string{})
      .def_prop_ro("off", &DlTensor::off)
      .def_prop_ro("shape", [](const DlTensor &t) {
        const auto &sh = t.shape();
        nb::list out;
        for (int64_t d : sh) out.append(d);
        return nb::tuple(out);
      })
      .def_prop_ro("size", &DlTensor::size)
      .def_prop_ro("rg", &DlTensor::rg)
      .def_prop_ro("name", &DlTensor::name)
      .def_prop_ro("grad", [](const DlTensor &t) -> std::optional<DlTensor> {
        if (!t.has_grad()) return std::nullopt;
        return t.grad();
      });

  nb::class_<DlTape>(ml_m, "DlTape", nb::dynamic_attr())
      .def(
          "__init__",
          [](DlTape *self) {
            new (self) DlTape();
          })
      .def_rw("pre", &DlTape::pre)
      .def_rw("iter_cmds", &DlTape::iter_cmds)
      .def_rw("post", &DlTape::post)
      .def_rw("n_iter", &DlTape::n_iter)
      .def_prop_rw(
          "static_data",
          [](const DlTape &t) {
            return vec_to_ndarray(t.static_data, {t.static_data.size()});
          },
          [](DlTape &t, nb::handle h) {
            t.static_data = extract_f32_or_u32_bits(h);
          },
          nb::for_getter(nb::rv_policy::automatic))
      .def_prop_rw(
          "static",
          [](const DlTape &t) {
            return vec_to_ndarray(t.static_data, {t.static_data.size()});
          },
          [](DlTape &t, nb::handle h) {
            t.static_data = extract_f32_or_u32_bits(h);
          },
          nb::for_getter(nb::rv_policy::automatic))
      .def_prop_rw(
          "sim_init",
          [](const DlTape &t) {
            return vec_to_ndarray(t.sim_init, {t.sim_init.size()});
          },
          [](DlTape &t, nb::handle h) {
            t.sim_init = extract_f32_or_u32_bits(h);
          },
          nb::for_getter(nb::rv_policy::automatic))
      .def_rw("sim_total", &DlTape::sim_total)
      .def_rw("mf_total", &DlTape::mf_total)
      .def_rw("out_total", &DlTape::out_total)
      .def_rw("P", &DlTape::P)
      .def_ro("final_out_off", &DlTape::final_out_off)
      .def("expand", &DlTape::expand)
      .def("n_cmds", &DlTape::n_cmds);

  ml_m.def(
      "run_tape_cpu",
      [](const DlTape &tape) -> nb::dict {
        DlCpuResult res;
        {
          nb::gil_scoped_release nogil;
          res = run_dl_tape_cpu(tape);
        }
        nb::dict out;
        out["out"] = vec_to_ndarray(res.out, {res.out.size()});
        out["device_used"] = res.device_used;
        out["device_name"] = res.device_name;
        return out;
      },
      nb::arg("tape"));

  nb::class_<DlGraph>(ml_m, "DlGraph", nb::dynamic_attr())
      .def(nb::init<>())
      .def_prop_ro("cur", &DlGraph::cur)
      .def_prop_ro("P", &DlGraph::P)
      .def_prop_ro("params", &DlGraph::params)
      .def_prop_ro("cmds", &DlGraph::cmds)
      .def(
          "param",
          [](DlGraph &g, const std::string &name,
             const std::vector<int64_t> &shape, nb::handle init_h) {
            std::vector<size_t> sh;
            auto init = extract_fp_array<float>(init_h, sh);
            return g.param(name, shape, init);
          },
          nb::arg("name"), nb::arg("shape"), nb::arg("init"))
      .def("seal", &DlGraph::seal)
      .def("tensor", &DlGraph::tensor, nb::arg("shape"),
           nb::arg("name") = std::string{}, nb::arg("rg") = false)
      .def("data", &DlGraph::data, nb::arg("name"), nb::arg("shape"))
      .def("finalize_data", &DlGraph::finalize_data)
      .def("zero", &DlGraph::zero, nb::arg("off"), nb::arg("n"))
      .def("fill", &DlGraph::fill, nb::arg("off"), nb::arg("n"), nb::arg("val"))
      .def("view", &DlGraph::view, nb::arg("t"), nb::arg("elem_off"),
           nb::arg("shape"))
      .def("concat", &DlGraph::concat, nb::arg("tensors"),
           nb::arg("shape") = nb::none(), nb::arg("name") = std::string{})
      .def(
          "unary",
          [](DlGraph &g, const DlTensor &x, nb::handle op_h, float alpha,
             float beta, const std::string &name) {
            if (nb::isinstance<nb::str>(op_h)) {
              return g.unary(x, nb::cast<std::string>(op_h), alpha, beta, name);
            }
            return g.unary(x, nb::cast<uint32_t>(op_h), alpha, beta, name);
          },
          nb::arg("x"), nb::arg("op"), nb::arg("alpha") = 1.0f,
          nb::arg("beta") = 0.0f, nb::arg("name") = std::string{})
      .def("act", &DlGraph::act, nb::arg("x"), nb::arg("kind"),
           nb::arg("name") = std::string{})
      .def("scale", &DlGraph::scale, nb::arg("a"), nb::arg("alpha"),
           nb::arg("name") = std::string{})
      .def("exp", &DlGraph::exp, nb::arg("x"), nb::arg("name") = std::string{})
      .def("log", &DlGraph::log, nb::arg("x"), nb::arg("name") = std::string{})
      .def("square", &DlGraph::square, nb::arg("x"),
           nb::arg("name") = std::string{})
      .def("sqrt", &DlGraph::sqrt, nb::arg("x"),
           nb::arg("name") = std::string{})
      .def(
          "binary",
          [](DlGraph &g, const DlTensor &a, const DlTensor &b, nb::handle op_h,
             float alpha, const std::string &name) {
            if (nb::isinstance<nb::str>(op_h)) {
              return g.binary(a, b, nb::cast<std::string>(op_h), alpha, name);
            }
            return g.binary(a, b, nb::cast<uint32_t>(op_h), alpha, name);
          },
          nb::arg("a"), nb::arg("b"), nb::arg("op"), nb::arg("alpha") = 1.0f,
          nb::arg("name") = std::string{})
      .def("add", &DlGraph::add, nb::arg("a"), nb::arg("b"),
           nb::arg("alpha") = 1.0f, nb::arg("name") = std::string{})
      .def("sub", &DlGraph::sub, nb::arg("a"), nb::arg("b"),
           nb::arg("alpha") = 1.0f, nb::arg("name") = std::string{})
      .def("mul", &DlGraph::mul, nb::arg("a"), nb::arg("b"),
           nb::arg("alpha") = 1.0f, nb::arg("name") = std::string{})
      .def("div", &DlGraph::div, nb::arg("a"), nb::arg("b"),
           nb::arg("alpha") = 1.0f, nb::arg("name") = std::string{})
      .def("matmul", &DlGraph::matmul, nb::arg("A"), nb::arg("B"), nb::arg("M"),
           nb::arg("N"), nb::arg("K"), nb::arg("batch") = uint32_t{1u},
           nb::arg("tA") = false, nb::arg("tB") = false,
           nb::arg("alpha") = 1.0f, nb::arg("bcast_a") = false,
           nb::arg("bcast_b") = false, nb::arg("name") = std::string{},
           nb::arg("out") = nb::none())
      .def("matmul_acc", &DlGraph::matmul_acc, nb::arg("C"), nb::arg("A"),
           nb::arg("B"), nb::arg("M"), nb::arg("N"), nb::arg("K"),
           nb::arg("batch") = uint32_t{1u}, nb::arg("tA") = false,
           nb::arg("tB") = false, nb::arg("alpha") = 1.0f,
           nb::arg("bcast_a") = false, nb::arg("bcast_b") = false)
      .def("linear", &DlGraph::linear, nb::arg("x"), nb::arg("W"),
           nb::arg("b") = nb::none(), nb::arg("name") = std::string{})
      .def(
          "transpose",
          [](DlGraph &g, const DlTensor &x, std::optional<uint32_t> D0,
             std::optional<uint32_t> D1, std::optional<uint32_t> D2,
             std::optional<uint32_t> D3, const std::string &name) {
            if (D0.has_value()) {
              return g.transpose(x, *D0, D1.value_or(1u), D2.value_or(1u),
                                 D3.value_or(1u), name);
            }
            return g.transpose(x, name);
          },
          nb::arg("x"), nb::arg("D0") = nb::none(), nb::arg("D1") = nb::none(),
          nb::arg("D2") = nb::none(), nb::arg("D3") = nb::none(),
          nb::arg("name") = std::string{})
      .def("reduce_sum", &DlGraph::reduce_sum, nb::arg("x"),
           nb::arg("axis") = nb::none(), nb::arg("scale") = 1.0f,
           nb::arg("keepdims") = false, nb::arg("name") = std::string{})
      .def("layernorm", &DlGraph::layernorm, nb::arg("x"), nb::arg("gamma"),
           nb::arg("beta"), nb::arg("eps") = LN_EPS,
           nb::arg("name") = std::string{})
      .def("softmax", &DlGraph::softmax, nb::arg("x"), nb::arg("scale") = 1.0f,
           nb::arg("causal") = false, nb::arg("seq_q") = uint32_t{0u},
           nb::arg("name") = std::string{})
      .def("rope", &DlGraph::rope, nb::arg("x"),
           nb::arg("base_freq") = 10000.0f, nb::arg("t_offset") = uint32_t{0u},
           nb::arg("name") = std::string{})
      .def("embedding", &DlGraph::embedding, nb::arg("table"), nb::arg("idx"),
           nb::arg("name") = std::string{})
      .def("xent", &DlGraph::xent, nb::arg("logits"), nb::arg("labels"),
           nb::arg("name") = std::string{"loss"}, nb::arg("weight") = 1.0f)
      .def("conv2d_3x3", &DlGraph::conv2d_3x3, nb::arg("x"), nb::arg("W"),
           nb::arg("b") = nb::none(), nb::arg("stride") = uint32_t{1u},
           nb::arg("name") = std::string{})
      .def("maxpool2d_2x2", &DlGraph::maxpool2d_2x2, nb::arg("x"),
           nb::arg("name") = std::string{})
      .def("fovea_polar", &DlGraph::fovea_polar, nb::arg("img"),
           nb::arg("gaze"), nb::arg("n_rings"), nb::arg("n_rays"),
           nb::arg("r_max") = 0.6f, nb::arg("alpha_r") = 1.5f,
           nb::arg("name") = std::string{})
      .def("conn_kl", &DlGraph::conn_kl, nb::arg("mu"), nb::arg("lv"),
           nb::arg("mu0"), nb::arg("lv0"), nb::arg("scale") = 1.0f,
           nb::arg("name") = std::string{})
      .def("hazard_nll", &DlGraph::hazard_nll, nb::arg("z"), nb::arg("obs"),
           nb::arg("scale") = 1.0f, nb::arg("name") = std::string{})
      .def("expected_rt", &DlGraph::expected_rt, nb::arg("z"),
           nb::arg("t0") = 0.0f, nb::arg("dt_rt") = 1.0f,
           nb::arg("name") = std::string{})
      .def("rl_lik", &DlGraph::rl_lik, nb::arg("logits"), nb::arg("act_adv"),
           nb::arg("ent_coef") = 0.01f, nb::arg("scale") = 1.0f,
           nb::arg("name") = std::string{})
      .def("bold_step", &DlGraph::bold_step, nb::arg("state_in"),
           nb::arg("dt") = 0.05f, nb::arg("kappa") = 0.65f,
           nb::arg("gamma_bw") = 0.41f, nb::arg("tau") = 0.98f,
           nb::arg("alpha_bw") = 0.32f, nb::arg("E0") = 0.4f,
           nb::arg("V0") = 0.04f, nb::arg("u") = nb::none(),
           nb::arg("name") = std::string{})
      .def("backward", &DlGraph::backward, nb::arg("loss") = nb::none())
      .def(
          "adam",
          [](nb::handle self_h, nb::handle lr_h,
             std::pair<float, float> betas, float eps, float wd) {
            DlGraph &g = nb::cast<DlGraph &>(self_h);
            if (nb::isinstance<nb::bool_>(lr_h)) {
              throw std::invalid_argument(
                  "DlGraph.adam: lr_fn must be a float or callable, not bool");
            }
            float scalar_lr = 0.0f;
            if (nb::try_cast(lr_h, scalar_lr)) {
              g.adam(scalar_lr, betas.first, betas.second, eps, wd);
              return;
            }
            if (!nb::isinstance<nb::callable>(lr_h)) {
              throw std::invalid_argument(
                  "DlGraph.adam: lr_fn must be a float or callable");
            }
            auto py_obj_deleter = [](nb::object *p) {
#if defined(PY_VERSION_HEX) && PY_VERSION_HEX >= 0x030D0000 && \
    (!defined(Py_LIMITED_API) || Py_LIMITED_API >= 0x030D0000)
              const bool py_alive =
                  Py_IsInitialized() && !Py_IsFinalizing();
#else
              const bool py_alive = (Py_IsInitialized() != 0);
#endif
              if (py_alive) {
                nb::gil_scoped_acquire gil;
                delete p;
              } else {
                p->release().ptr();
                delete p;
              }
            };
            // Store callable in Python __dict__ so cyclic GC can break
            // graph/tape <-> closure/__globals__ reference cycles.
            PyObject *raw_wref = PyWeakref_NewRef(lr_h.ptr(), nullptr);
            bool use_weak = (raw_wref != nullptr);
            if (!use_weak) {
              PyErr_Clear();
            } else {
              nb::list fn_list;
              if (nb::hasattr(self_h, "_py_adam_fns")) {
                fn_list = nb::cast<nb::list>(nb::getattr(self_h, "_py_adam_fns"));
              } else {
                nb::setattr(self_h, "_py_adam_fns", fn_list);
              }
              fn_list.append(lr_h);
            }
            auto fn_ptr = std::shared_ptr<nb::object>(
                use_weak ? new nb::object(nb::steal<nb::object>(raw_wref))
                         : new nb::object(nb::borrow<nb::object>(lr_h)),
                py_obj_deleter);
            g.adam(
                [fn_ptr, use_weak](uint32_t k) -> float {
                  nb::gil_scoped_acquire gil;
                  nb::object fn_obj;
                  if (use_weak) {
                    PyObject *target = PyWeakref_GetObject(fn_ptr->ptr());
                    if (target == nullptr || target == Py_None) {
                      throw std::runtime_error(
                          "DlGraph.adam: lr_fn expired after graph/tape was "
                          "destroyed");
                    }
                    fn_obj = nb::borrow<nb::object>(target);
                  } else {
                    fn_obj = *fn_ptr;
                  }
                  nb::object val = fn_obj(k);
                  float out = 0.0f;
                  if (nb::isinstance<nb::bool_>(val) ||
                      !nb::try_cast(val, out)) {
                    throw std::invalid_argument(
                        "DlGraph.adam: lr_fn must return a float");
                  }
                  return out;
                },
                betas.first, betas.second, eps, wd);
          },
          nb::arg("lr_fn"),
          nb::arg("betas") = std::pair<float, float>{0.9f, 0.99f},
          nb::arg("eps") = 1e-8f, nb::arg("wd") = 0.0f)
      .def("log_loss", &DlGraph::log_loss, nb::arg("loss"))
      .def(
          "build",
          [](nb::handle self_h, nb::handle blocks_h, uint32_t n_iter,
             std::optional<DlTensor> final_out, bool store_params) {
            DlGraph &g = nb::cast<DlGraph &>(self_h);
            std::vector<std::map<std::string, std::vector<float>>> blocks;
            if (!blocks_h.is_none()) {
              for (nb::handle blk_h : nb::iter(blocks_h)) {
                if (!nb::isinstance<nb::dict>(blk_h)) {
                  throw std::invalid_argument(
                      "DlGraph.build: static_blocks entries must be dicts");
                }
                std::map<std::string, std::vector<float>> blk;
                nb::dict d = nb::borrow<nb::dict>(blk_h);
                for (auto kv : d) {
                  std::vector<size_t> sh;
                  blk[nb::cast<std::string>(kv.first)] =
                      extract_fp_array<float>(kv.second, sh);
                }
                blocks.push_back(std::move(blk));
              }
            }
            DlTape tp = g.build(blocks, n_iter, final_out, store_params);
            nb::object py_tp = nb::cast(std::move(tp));
            if (nb::hasattr(self_h, "_py_adam_fns")) {
              nb::list src_fns =
                  nb::cast<nb::list>(nb::getattr(self_h, "_py_adam_fns"));
              nb::list dst_fns;
              for (nb::handle f : src_fns) dst_fns.append(f);
              nb::setattr(py_tp, "_py_adam_fns", dst_fns);
            }
            nb::dict meta;
            meta["P"] = g.P();
            meta["n_iter"] = n_iter;
            if (final_out.has_value()) {
              meta["final_out_off"] = nb::cast<DlTape &>(py_tp).final_out_off;
            }
            nb::setattr(py_tp, "meta", meta);
            return py_tp;
          },
          nb::arg("static_blocks"), nb::arg("n_iter"),
          nb::arg("final_out") = nb::none(), nb::arg("store_params") = true);
}

}  // namespace tvb::cde
