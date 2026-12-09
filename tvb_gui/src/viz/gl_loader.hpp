// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <SDL.h>
#include <SDL_opengl.h>
#include <SDL_opengl_glext.h>

namespace tvb_gui {
namespace viz {

struct GlFunctions {
  bool loaded = false;

  PFNGLGENFRAMEBUFFERSPROC GenFramebuffers = nullptr;
  PFNGLBINDFRAMEBUFFERPROC BindFramebuffer = nullptr;
  PFNGLDELETEFRAMEBUFFERSPROC DeleteFramebuffers = nullptr;
  PFNGLFRAMEBUFFERTEXTURE2DPROC FramebufferTexture2D = nullptr;
  PFNGLFRAMEBUFFERRENDERBUFFERPROC FramebufferRenderbuffer = nullptr;
  PFNGLCHECKFRAMEBUFFERSTATUSPROC CheckFramebufferStatus = nullptr;

  PFNGLGENRENDERBUFFERSPROC GenRenderbuffers = nullptr;
  PFNGLBINDRENDERBUFFERPROC BindRenderbuffer = nullptr;
  PFNGLDELETERENDERBUFFERSPROC DeleteRenderbuffers = nullptr;
  PFNGLRENDERBUFFERSTORAGEPROC RenderbufferStorage = nullptr;

  PFNGLGENVERTEXARRAYSPROC GenVertexArrays = nullptr;
  PFNGLBINDVERTEXARRAYPROC BindVertexArray = nullptr;
  PFNGLDELETEVERTEXARRAYSPROC DeleteVertexArrays = nullptr;

  PFNGLGENBUFFERSPROC GenBuffers = nullptr;
  PFNGLBINDBUFFERPROC BindBuffer = nullptr;
  PFNGLDELETEBUFFERSPROC DeleteBuffers = nullptr;
  PFNGLBUFFERDATAPROC BufferData = nullptr;
  PFNGLVERTEXATTRIBPOINTERPROC VertexAttribPointer = nullptr;
  PFNGLENABLEVERTEXATTRIBARRAYPROC EnableVertexAttribArray = nullptr;

  PFNGLCREATESHADERPROC CreateShader = nullptr;
  PFNGLSHADERSOURCEPROC ShaderSource = nullptr;
  PFNGLCOMPILESHADERPROC CompileShader = nullptr;
  PFNGLGETSHADERIVPROC GetShaderiv = nullptr;
  PFNGLGETSHADERINFOLOGPROC GetShaderInfoLog = nullptr;
  PFNGLDELETESHADERPROC DeleteShader = nullptr;

  PFNGLCREATEPROGRAMPROC CreateProgram = nullptr;
  PFNGLATTACHSHADERPROC AttachShader = nullptr;
  PFNGLLINKPROGRAMPROC LinkProgram = nullptr;
  PFNGLGETPROGRAMIVPROC GetProgramiv = nullptr;
  PFNGLGETPROGRAMINFOLOGPROC GetProgramInfoLog = nullptr;
  PFNGLUSEPROGRAMPROC UseProgram = nullptr;
  PFNGLDELETEPROGRAMPROC DeleteProgram = nullptr;

  PFNGLGETUNIFORMLOCATIONPROC GetUniformLocation = nullptr;
  PFNGLUNIFORMMATRIX4FVPROC UniformMatrix4fv = nullptr;
  PFNGLUNIFORM3FPROC Uniform3f = nullptr;
  PFNGLUNIFORM1FPROC Uniform1f = nullptr;
  PFNGLUNIFORM1IPROC Uniform1i = nullptr;
};

inline GlFunctions& gl_procs() {
  static GlFunctions fn;
  return fn;
}

inline bool init_gl_functions() {
  GlFunctions& fn = gl_procs();
  if (fn.loaded) return true;
  if (!SDL_GL_GetCurrentContext()) return false;

  auto load = [](const char* name) -> void* { return SDL_GL_GetProcAddress(name); };

  fn.GenFramebuffers = reinterpret_cast<PFNGLGENFRAMEBUFFERSPROC>(load("glGenFramebuffers"));
  fn.BindFramebuffer = reinterpret_cast<PFNGLBINDFRAMEBUFFERPROC>(load("glBindFramebuffer"));
  fn.DeleteFramebuffers = reinterpret_cast<PFNGLDELETEFRAMEBUFFERSPROC>(load("glDeleteFramebuffers"));
  fn.FramebufferTexture2D = reinterpret_cast<PFNGLFRAMEBUFFERTEXTURE2DPROC>(load("glFramebufferTexture2D"));
  fn.FramebufferRenderbuffer = reinterpret_cast<PFNGLFRAMEBUFFERRENDERBUFFERPROC>(load("glFramebufferRenderbuffer"));
  fn.CheckFramebufferStatus = reinterpret_cast<PFNGLCHECKFRAMEBUFFERSTATUSPROC>(load("glCheckFramebufferStatus"));

  fn.GenRenderbuffers = reinterpret_cast<PFNGLGENRENDERBUFFERSPROC>(load("glGenRenderbuffers"));
  fn.BindRenderbuffer = reinterpret_cast<PFNGLBINDRENDERBUFFERPROC>(load("glBindRenderbuffer"));
  fn.DeleteRenderbuffers = reinterpret_cast<PFNGLDELETERENDERBUFFERSPROC>(load("glDeleteRenderbuffers"));
  fn.RenderbufferStorage = reinterpret_cast<PFNGLRENDERBUFFERSTORAGEPROC>(load("glRenderbufferStorage"));

  fn.GenVertexArrays = reinterpret_cast<PFNGLGENVERTEXARRAYSPROC>(load("glGenVertexArrays"));
  fn.BindVertexArray = reinterpret_cast<PFNGLBINDVERTEXARRAYPROC>(load("glBindVertexArray"));
  fn.DeleteVertexArrays = reinterpret_cast<PFNGLDELETEVERTEXARRAYSPROC>(load("glDeleteVertexArrays"));

  fn.GenBuffers = reinterpret_cast<PFNGLGENBUFFERSPROC>(load("glGenBuffers"));
  fn.BindBuffer = reinterpret_cast<PFNGLBINDBUFFERPROC>(load("glBindBuffer"));
  fn.DeleteBuffers = reinterpret_cast<PFNGLDELETEBUFFERSPROC>(load("glDeleteBuffers"));
  fn.BufferData = reinterpret_cast<PFNGLBUFFERDATAPROC>(load("glBufferData"));
  fn.VertexAttribPointer = reinterpret_cast<PFNGLVERTEXATTRIBPOINTERPROC>(load("glVertexAttribPointer"));
  fn.EnableVertexAttribArray = reinterpret_cast<PFNGLENABLEVERTEXATTRIBARRAYPROC>(load("glEnableVertexAttribArray"));

  fn.CreateShader = reinterpret_cast<PFNGLCREATESHADERPROC>(load("glCreateShader"));
  fn.ShaderSource = reinterpret_cast<PFNGLSHADERSOURCEPROC>(load("glShaderSource"));
  fn.CompileShader = reinterpret_cast<PFNGLCOMPILESHADERPROC>(load("glCompileShader"));
  fn.GetShaderiv = reinterpret_cast<PFNGLGETSHADERIVPROC>(load("glGetShaderiv"));
  fn.GetShaderInfoLog = reinterpret_cast<PFNGLGETSHADERINFOLOGPROC>(load("glGetShaderInfoLog"));
  fn.DeleteShader = reinterpret_cast<PFNGLDELETESHADERPROC>(load("glDeleteShader"));

  fn.CreateProgram = reinterpret_cast<PFNGLCREATEPROGRAMPROC>(load("glCreateProgram"));
  fn.AttachShader = reinterpret_cast<PFNGLATTACHSHADERPROC>(load("glAttachShader"));
  fn.LinkProgram = reinterpret_cast<PFNGLLINKPROGRAMPROC>(load("glLinkProgram"));
  fn.GetProgramiv = reinterpret_cast<PFNGLGETPROGRAMIVPROC>(load("glGetProgramiv"));
  fn.GetProgramInfoLog = reinterpret_cast<PFNGLGETPROGRAMINFOLOGPROC>(load("glGetProgramInfoLog"));
  fn.UseProgram = reinterpret_cast<PFNGLUSEPROGRAMPROC>(load("glUseProgram"));
  fn.DeleteProgram = reinterpret_cast<PFNGLDELETEPROGRAMPROC>(load("glDeleteProgram"));

  fn.GetUniformLocation = reinterpret_cast<PFNGLGETUNIFORMLOCATIONPROC>(load("glGetUniformLocation"));
  fn.UniformMatrix4fv = reinterpret_cast<PFNGLUNIFORMMATRIX4FVPROC>(load("glUniformMatrix4fv"));
  fn.Uniform3f = reinterpret_cast<PFNGLUNIFORM3FPROC>(load("glUniform3f"));
  fn.Uniform1f = reinterpret_cast<PFNGLUNIFORM1FPROC>(load("glUniform1f"));
  fn.Uniform1i = reinterpret_cast<PFNGLUNIFORM1IPROC>(load("glUniform1i"));

  fn.loaded = fn.GenFramebuffers && fn.BindFramebuffer && fn.DeleteFramebuffers &&
              fn.FramebufferTexture2D && fn.FramebufferRenderbuffer &&
              fn.CheckFramebufferStatus && fn.GenRenderbuffers &&
              fn.BindRenderbuffer && fn.DeleteRenderbuffers &&
              fn.RenderbufferStorage && fn.GenVertexArrays &&
              fn.BindVertexArray && fn.DeleteVertexArrays && fn.GenBuffers &&
              fn.BindBuffer && fn.DeleteBuffers && fn.BufferData &&
              fn.VertexAttribPointer && fn.EnableVertexAttribArray &&
              fn.CreateShader && fn.ShaderSource && fn.CompileShader &&
              fn.GetShaderiv && fn.DeleteShader && fn.CreateProgram &&
              fn.AttachShader && fn.LinkProgram && fn.GetProgramiv &&
              fn.UseProgram && fn.DeleteProgram && fn.GetUniformLocation &&
              fn.UniformMatrix4fv && fn.Uniform3f && fn.Uniform1i;
  return fn.loaded;
}

}  // namespace viz
}  // namespace tvb_gui
