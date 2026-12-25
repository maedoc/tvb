## -*- coding: utf-8 -*-
##
##
## TheVirtualBrain-Scientific Package. This package holds all simulators, and
## analysers necessary to run brain-simulations. You can use it stand alone or
## in conjunction with TheVirtualBrain-Framework Package. See content of the
## documentation-folder for more details. See also http://www.thevirtualbrain.org
##
## (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
##
## This program is free software: you can redistribute it and/or modify it under the
## terms of the GNU General Public License as published by the Free Software Foundation,
## either version 3 of the License, or (at your option) any later version.
## This program is distributed in the hope that it will be useful, but WITHOUT ANY
## WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
## PARTICULAR PURPOSE.  See the GNU General Public License for more details.
## You should have received a copy of the GNU General Public License along with this
## program.  If not, see <http://www.gnu.org/licenses/>.
##
##
##   CITATION:
## When using The Virtual Brain for scientific publications, please cite it as explained here:
## https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
##
##

<%
    import ast

    class _IfExpToWhere(ast.NodeTransformer):
        def visit_IfExp(self, node):
            self.generic_visit(node)
            return ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id='np', ctx=ast.Load()),
                    attr='where',
                    ctx=ast.Load(),
                ),
                args=[node.test, node.body, node.orelse],
                keywords=[],
            )

    def _np_expr(expr_str):
        tree = ast.parse(expr_str, mode='eval')
        tree = _IfExpToWhere().visit(tree)
        ast.fix_missing_locations(tree)
        return ast.unparse(tree)
%>

sin, cos, exp, log, where, tanh, sqrt, abs, floor, ceil, clip, minimum, maximum = (
    np.sin, np.cos, np.exp, np.log, np.where,
    np.tanh, np.sqrt, np.abs, np.floor, np.ceil, np.clip, np.minimum, np.maximum,
)

% if hasattr(sim.model, 'dfun_constants'):
% for _cname, _cval in sim.model.dfun_constants.items():
${_cname} = ${_cval}
% endfor
% endif

% if hasattr(sim.model, 'dfun_helpers'):
% for _fname, _fargs, _fexpr in sim.model.dfun_helpers:
def ${_fname}(${_fargs}):
    return ${_np_expr(_fexpr)}

% endfor
% endif

def dfuns(dX, state, cX, parmat):

% for par in sim.model.global_parameter_names:
    ${par} = ${getattr(sim.model, par)[0]}
% endfor

% for par in sim.model.spatial_parameter_names:
    ${par} = parmat[${loop.index}]
% endfor

    pi = np.pi

    # unpack coupling terms and states as in dfuns
% if sim.model.coupling_terms:
    ${','.join(sim.model.coupling_terms)}, = cX
% endif
    ${','.join(sim.model.state_variables)} = state

% if hasattr(sim.model, 'dfun_intermediates'):
    # compute shared intermediates
% for _iname, _iexpr in sim.model.dfun_intermediates:
    ${_iname} = ${_np_expr(_iexpr)}
% endfor
% endif

    # compute dfuns
% for svar in sim.model.state_variables:
    dX[${loop.index}] = ${_np_expr(sim.model.state_variable_dfuns[svar])};
% endfor
