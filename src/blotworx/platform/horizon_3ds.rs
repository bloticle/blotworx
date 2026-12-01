//! Native Nintendo 3DS (`target_os = "horizon"`) platform driver for the real Blotworx Engine.
//! Runs the full Rust `World`, Lua 5.1 scripting, Havok/Box3D physics, skeletal animation,
//! Paint/Thinner simulation, quests, dialogues, and level transitions directly on 3DS,
//! rendering `World::draws` on the PICA200 GPU via `citro3d` (`3ds/c3d_bridge.c`).

use super::{
    ability_value, assets, authored_preview, brush, brush_preview, brush_runtime, checkpoint,
    checkpoint_time, clip_preview, controller, cursor, ears, frame_clock, health, horizon_3ds_ui as ui,
    level_session, native_angle, native_ui, physics, render_options, save_service, score_state,
    skin, STEP,
};
use crate::render_support::viewport3d::{self, GpuDrawCommand};
use anyhow::{Context, Result};
use std::{
    collections::HashMap,
    ffi::{c_char, c_void, CString},
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
};

// FileDialog stub (matches src/android_app.rs)
pub(crate) struct FileDialog;
impl FileDialog {
    pub fn new() -> Self {
        Self
    }
    pub fn add_filter(self, _: &str, _: &[&str]) -> Self {
        self
    }
    pub fn set_directory(self, _: impl AsRef<Path>) -> Self {
        self
    }
    pub fn set_file_name(self, _: &str) -> Self {
        self
    }
    pub fn pick_file(self) -> Option<PathBuf> {
        None
    }
    pub fn pick_folder(self) -> Option<PathBuf> {
        None
    }
    pub fn save_file(self) -> Option<PathBuf> {
        None
    }
}

// libctru key bitmasks (3ds/services/hid.h)
const KEY_A: u32 = 1 << 0;
const KEY_B: u32 = 1 << 1;
const KEY_SELECT: u32 = 1 << 2;
const KEY_START: u32 = 1 << 3;
const KEY_DRIGHT: u32 = 1 << 4;
const KEY_DLEFT: u32 = 1 << 5;
const KEY_DUP: u32 = 1 << 6;
const KEY_DDOWN: u32 = 1 << 7;
const KEY_R: u32 = 1 << 8;
const KEY_L: u32 = 1 << 9;
const KEY_X: u32 = 1 << 10;
const KEY_Y: u32 = 1 << 11;
const KEY_ZL: u32 = 1 << 14;
const KEY_ZR: u32 = 1 << 15;

const SYSCLOCK_ARM11: f64 = 268_111_856.0;

pub(crate) fn sys_tick() -> u64 {
    unsafe { bw3ds_system_tick() }
}

static AM_PROF: [std::sync::atomic::AtomicU32; 6] = [
    std::sync::atomic::AtomicU32::new(0),
    std::sync::atomic::AtomicU32::new(0),
    std::sync::atomic::AtomicU32::new(0),
    std::sync::atomic::AtomicU32::new(0),
    std::sync::atomic::AtomicU32::new(0),
    std::sync::atomic::AtomicU32::new(0),
];

pub(crate) fn record_am_prof(ticks: [u64; 6]) {
    for (dst, v) in AM_PROF.iter().zip(ticks) {
        dst.fetch_add((v >> 8) as u32, std::sync::atomic::Ordering::Relaxed);
    }
}

fn take_am_prof() -> [u64; 6] {
    std::array::from_fn(|i| (AM_PROF[i].swap(0, std::sync::atomic::Ordering::Relaxed) as u64) << 8)
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Bw3dsInput {
    k_down: u32,
    k_held: u32,
    k_up: u32,
    cpad_x: i16,
    cpad_y: i16,
    cstick_x: i16,
    cstick_y: i16,
    touch_x: u16,
    touch_y: u16,
    touching: u8,
    _pad: [u8; 3],
    slider_3d: f32,
}

/// Compact 28-byte PICA200 vertex (matches `3ds/c3d_bridge.c` and `3ds/vshader.pica`).
#[repr(C)]
#[derive(Clone, Copy)]
struct Bw3dsVertex {
    pos: [f32; 3],
    uv: [f32; 2],
    rgba: [u8; 4],
    nrm: [i8; 4],
}

extern "C" {
    fn bw3ds_init();
    fn bw3ds_fini();
    fn bw3ds_apt_main_loop() -> u8;
    fn bw3ds_system_tick() -> u64;
    fn bw3ds_poll_input(out: *mut Bw3dsInput);
    fn bw3ds_ram_free(app_free_mb: *mut u32, lin_free_mb: *mut u32);
    fn bw3ds_debug_log(text: *const c_char);
    fn bw3ds_tex_create_rgba8(
        rgba: *const u8,
        width: u32,
        height: u32,
        max_dim: u32,
        wrap_u_repeat: i32,
        wrap_v_repeat: i32,
    ) -> u32;
    fn bw3ds_tex_create_preswizzled(
        tiled_data: *const u8,
        byte_len: u32,
        tw: u32,
        th: u32,
        is_rgba4: i32,
        wrap_u_repeat: i32,
        wrap_v_repeat: i32,
    ) -> u32;
    fn bw3ds_tex_free_all();
    fn bw3ds_linear_alloc(bytes: u32) -> *mut c_void;
    fn bw3ds_linear_free(ptr: *mut c_void);
    fn bw3ds_flush_cache(ptr: *const c_void, bytes: u32);
    fn bw3ds_frame_sync();
    fn bw3ds_frame_begin();
    fn bw3ds_set_blend_mode(mode: i32, alpha_ref: u8);
    fn bw3ds_set_projection(fov_deg: f32, near_z: f32, far_z: f32, iod: f32);
    fn bw3ds_begin_eye(
        eye_idx: i32,
        clear_rgba: u32,
        fov_deg: f32,
        near_z: f32,
        far_z: f32,
        iod: f32,
        view_col_major_16: *const f32,
    );
    fn bw3ds_draw_indexed(
        vbo_linear: *const c_void,
        ibo_linear: *const u16,
        index_count: u32,
        tex_handle: u32,
        model_col_major_16: *const f32,
        tint_rgba_4: *const f32,
        uv_scale_bias_4: *const f32,
        light_amb: f32,
        light_diff: f32,
        cull_mode: i32,
    );
    fn bw3ds_frame_end();
    fn bw3ds_dump_top_bmp(path: *const c_char);
    fn bw3ds_dump_bottom_bmp(path: *const c_char);
    fn bw3ds_audio_backend_id() -> i32;
    fn bw3ds_audio_silence();
}

static LOADING_ASSETS: std::sync::Mutex<Option<LoadingHudState>> = std::sync::Mutex::new(None);

struct LoadingHudState {
    assets_ptr: usize, // valid while run_inner owns UiAssets on main thread
    level_label: String,
    step: u32,
    total_steps: u32,
    captured_bmp: bool,
}

static LOADING_AUTOTEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn present_loading_frame(assets: &ui::UiAssets, level_label: &str, stage: &str, progress: f32, phase: f32) {
    let mut app_mb = 0u32;
    let mut lin_mb = 0u32;
    unsafe {
        bw3ds_ram_free(&mut app_mb, &mut lin_mb);
        bw3ds_frame_begin();
    }
    ui::render_loading(assets, level_label, stage, progress, phase, app_mb, lin_mb);
    unsafe { bw3ds_frame_end() };
    if LOADING_AUTOTEST.load(std::sync::atomic::Ordering::Relaxed) {
        perf_log_line(&format!("[3DS] LOAD {level_label}: {stage} ({:.0}% lin={lin_mb}M)", progress * 100.0));
    }
}

fn dump_both_bmps(prefix: &str) {
    if let (Ok(ct), Ok(cb)) = (
        CString::new(format!("sdmc:/blotworx/{prefix}_top.bmp")),
        CString::new(format!("sdmc:/blotworx/{prefix}_bot.bmp")),
    ) {
        unsafe {
            bw3ds_dump_top_bmp(ct.as_ptr());
            bw3ds_dump_bottom_bmp(cb.as_ptr());
        }
    }
}

fn perf_log_line(line: &str) {
    debug_log(line);
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("sdmc:/blotworx/3ds_perf.log")
    {
        let _ = writeln!(f, "{line}");
    }
}

fn is_identity_matrix(m: &[f32; 16]) -> bool {
    (m[0] - 1.0).abs() < 1e-5
        && m[1].abs() < 1e-5
        && m[2].abs() < 1e-5
        && m[3].abs() < 1e-5
        && m[4].abs() < 1e-5
        && (m[5] - 1.0).abs() < 1e-5
        && m[6].abs() < 1e-5
        && m[7].abs() < 1e-5
        && m[8].abs() < 1e-5
        && m[9].abs() < 1e-5
        && (m[10] - 1.0).abs() < 1e-5
        && m[11].abs() < 1e-5
        && m[12].abs() < 1e-5
        && m[13].abs() < 1e-5
        && m[14].abs() < 1e-5
        && (m[15] - 1.0).abs() < 1e-5
}

#[inline]
fn mat3_det(m: &[f32; 16]) -> f32 {
    m[0] * (m[5] * m[10] - m[6] * m[9])
        - m[4] * (m[1] * m[10] - m[2] * m[9])
        + m[8] * (m[1] * m[6] - m[2] * m[5])
}

#[inline]
fn max_axis_scale(m: &[f32; 16]) -> f32 {
    let s0 = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
    let s1 = (m[4] * m[4] + m[5] * m[5] + m[6] * m[6]).sqrt();
    let s2 = (m[8] * m[8] + m[9] * m[9] + m[10] * m[10]).sqrt();
    s0.max(s1).max(s2).max(0.01)
}

#[inline]
fn world_sphere_from_aabb(aabb_min: [f32; 3], aabb_max: [f32; 3], m: &[f32; 16]) -> ([f32; 3], f32) {
    let cx = 0.5 * (aabb_min[0] + aabb_max[0]);
    let cy = 0.5 * (aabb_min[1] + aabb_max[1]);
    let cz = 0.5 * (aabb_min[2] + aabb_max[2]);
    let hx = 0.5 * (aabb_max[0] - aabb_min[0]);
    let hy = 0.5 * (aabb_max[1] - aabb_min[1]);
    let hz = 0.5 * (aabb_max[2] - aabb_min[2]);
    let wx = m[0] * cx + m[4] * cy + m[8] * cz + m[12];
    let wy = m[1] * cx + m[5] * cy + m[9] * cz + m[13];
    let wz = m[2] * cx + m[6] * cy + m[10] * cz + m[14];
    let r = (hx * hx + hy * hy + hz * hz).sqrt() * max_axis_scale(m);
    ([wx, wy, wz], r)
}

struct Frustum {
    planes: [[f32; 4]; 6],
}

impl Frustum {
    fn from_view_proj(fov_deg: f32, aspect: f32, near: f32, far: f32, view: &[f32; 16]) -> Self {
        // Add a small margin so stereo 3D / edge bounds never pop
        let f = 1.0 / ((fov_deg + 5.0).to_radians() * 0.5).tan();
        let nf = 1.0 / (near - far);
        let proj = [
            f / aspect,
            0.0,
            0.0,
            0.0,
            0.0,
            f,
            0.0,
            0.0,
            0.0,
            0.0,
            (far + near) * nf,
            -1.0,
            0.0,
            0.0,
            (2.0 * far * near) * nf,
            0.0,
        ];
        let mut vp = [0.0f32; 16];
        for c in 0..4 {
            for r in 0..4 {
                vp[c * 4 + r] = proj[r] * view[c * 4]
                    + proj[4 + r] * view[c * 4 + 1]
                    + proj[8 + r] * view[c * 4 + 2]
                    + proj[12 + r] * view[c * 4 + 3];
            }
        }
        let row = |r: usize| [vp[r], vp[4 + r], vp[8 + r], vp[12 + r]];
        let r0 = row(0);
        let r1 = row(1);
        let r2 = row(2);
        let r3 = row(3);
        let norm = |p: [f32; 4]| {
            let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            if len > 1e-6 {
                let inv = 1.0 / len;
                [p[0] * inv, p[1] * inv, p[2] * inv, p[3] * inv]
            } else {
                p
            }
        };
        let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
        let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
        Self {
            planes: [
                norm(add(r3, r0)), // left
                norm(sub(r3, r0)), // right
                norm(add(r3, r1)), // bottom
                norm(sub(r3, r1)), // top
                norm(add(r3, r2)), // near
                norm(sub(r3, r2)), // far
            ],
        }
    }

    #[inline]
    fn contains_sphere(&self, center: [f32; 3], radius: f32) -> bool {
        for p in &self.planes {
            if p[0] * center[0] + p[1] * center[1] + p[2] * center[2] + p[3] < -radius {
                return false;
            }
        }
        true
    }
}

struct CachedMesh {
    vbo: *mut Bw3dsVertex,
    ibo: *mut u16,
    v_ptr: usize,
    v_len: usize,
    i_ptr: usize,
    index_count: u32,
    local_center: [f32; 3],
    local_radius: f32,
    /// Once a mesh's vertex buffer changes at runtime (animated NPC / morph), keep its
    /// static validated IBO in linear RAM and only re-pack vertices into the bump arena
    /// (or cache a double-buffered dynamic VBO slot so unchanged 15Hz frames pack 0 verts!).
    became_dynamic: bool,
    cpu_released: bool,
    dyn_vbo_pair: [*mut Bw3dsVertex; 2],
    dyn_vbo_cap: usize,
    dyn_slot: u8,
    dyn_last_v_ptr: usize,
}

/// Precomputed per-draw metadata so the render hot loop does zero string checks or HashMap lookups.
#[derive(Clone, Copy)]
struct DrawMeta {
    hidden_surface: bool,
    modulates_vcol: bool,
    baked: bool,
    /// 0 = opaque, 1 = alpha-cutout, 2 = alpha-blended, 3 = additive
    base_mode: u8,
    alpha_ref: u8,
    /// 0 = none (double-sided), 1 = front, 2 = back
    stencil_cull: u8,
    tex_handle: u32,
    tex_ptr: usize,
    tex_released: bool,
    cached_pos: [f32; 3],
    cached_w_center: [f32; 3],
    cached_w_radius: f32,
    cached_is_identity: bool,
    cached_det_neg: bool,
}

#[derive(Clone, Copy)]
struct QueuedDraw {
    draw_idx: usize,
    tex_handle: u32,
    mode: u8,
    alpha_ref: u8,
    cull_mode: i32,
    is_dynamic: bool,
    is_identity: bool,
    modulates_vcol: bool,
    light_amb: f32,
    light_diff: f32,
    tint: [f32; 4],
    uv_sb: [f32; 4],
}

struct PicaCache {
    textures: HashMap<(usize, bool, bool), u32>,
    meshes: Vec<Option<CachedMesh>>,
    metas: Vec<Option<DrawMeta>>,
    pending_frees: Vec<*mut c_void>,
    /// Per-frame linear bump arena for all dynamic geometry (player, brush, FX, animated NPCs, stereo eye 2).
    /// Reset ONLY after `bw3ds_frame_begin()` (`C3D_FRAME_SYNCDRAW`) so PICA200 never reads overwritten memory!
    dyn_vbo: *mut Bw3dsVertex,
    dyn_vbo_cap: usize,
    dyn_vbo_used: usize,
    dyn_ibo: *mut u16,
    dyn_ibo_cap: usize,
    dyn_ibo_used: usize,
    /// Reusable per-frame pass buckets (zero per-frame allocations)
    sky_queue: Vec<QueuedDraw>,
    opaque_queue: Vec<QueuedDraw>,
    cutout_queue: Vec<QueuedDraw>,
    trans_queue: Vec<QueuedDraw>,
}

impl PicaCache {
    fn new() -> Self {
        let dyn_vbo_cap = 49_152; // 49152 * 28 = 1.37 MB
        let dyn_ibo_cap = 98_304; // 98304 * 2  = 196 KB
        let dyn_vbo = unsafe {
            bw3ds_linear_alloc((dyn_vbo_cap * std::mem::size_of::<Bw3dsVertex>()) as u32)
                .cast::<Bw3dsVertex>()
        };
        let dyn_ibo = unsafe {
            bw3ds_linear_alloc((dyn_ibo_cap * std::mem::size_of::<u16>()) as u32).cast::<u16>()
        };
        Self {
            textures: HashMap::new(),
            meshes: Vec::new(),
            metas: Vec::new(),
            pending_frees: Vec::new(),
            dyn_vbo,
            dyn_vbo_cap,
            dyn_vbo_used: 0,
            dyn_ibo,
            dyn_ibo_cap,
            dyn_ibo_used: 0,
            sky_queue: Vec::with_capacity(32),
            opaque_queue: Vec::with_capacity(512),
            cutout_queue: Vec::with_capacity(128),
            trans_queue: Vec::with_capacity(128),
        }
    }

    fn begin_frame(&mut self) {
        // Called right after `bw3ds_frame_begin()` (`C3D_FRAME_SYNCDRAW`), so the previous
        // frame's PICA200 command buffer has finished executing. Safe to reset & reclaim.
        self.dyn_vbo_used = 0;
        self.dyn_ibo_used = 0;
        for ptr in self.pending_frees.drain(..) {
            if !ptr.is_null() {
                unsafe { bw3ds_linear_free(ptr) };
            }
        }
    }

    fn clear_level(&mut self) {
        unsafe { bw3ds_frame_sync() };
        for slot in self.meshes.drain(..) {
            if let Some(m) = slot {
                unsafe {
                    if !m.vbo.is_null() {
                        bw3ds_linear_free(m.vbo.cast());
                    }
                    if !m.ibo.is_null() {
                        bw3ds_linear_free(m.ibo.cast());
                    }
                    for p in m.dyn_vbo_pair {
                        if !p.is_null() {
                            bw3ds_linear_free(p.cast());
                        }
                    }
                }
            }
        }
        for ptr in self.pending_frees.drain(..) {
            if !ptr.is_null() {
                unsafe { bw3ds_linear_free(ptr) };
            }
        }
        self.metas.clear();
        self.textures.clear();
        self.dyn_vbo_used = 0;
        self.dyn_ibo_used = 0;
        unsafe { bw3ds_tex_free_all() };
    }

    fn upload_texture_for_draw(&mut self, draw: &GpuDrawCommand) -> (u32, usize) {
        let best = draw
            .tex_bytes
            .as_ref()
            .filter(|(rgba, w, h)| !rgba.is_empty() && *w > 0 && *h > 0)
            .map(|(rgba, w, h)| (rgba, *w, *h))
            .or_else(|| {
                draw.material_images
                    .iter()
                    .find(|img| !img.rgba.is_empty() && img.width > 0 && img.height > 0)
                    .map(|img| (&img.rgba, img.width, img.height))
            });
        let Some((rgba, w, h)) = best else {
            return (0, 0);
        };
        let ptr = Arc::as_ptr(rgba) as usize;
        let wrap_u = draw.sampler.wrap_u == glow::REPEAT;
        let wrap_v = draw.sampler.wrap_v == glow::REPEAT;
        let key = (ptr, wrap_u, wrap_v);
        if let Some(&hnd) = self.textures.get(&key) {
            return (hnd, ptr);
        }
        let hnd = if (w & crate::render_support::cache_3ds::BW3T_WIDTH_FLAG) != 0 {
            if let Some((tw, th, is_rgba4, tiled)) =
                crate::render_support::cache_3ds::parse_bw3t(rgba)
            {
                unsafe {
                    bw3ds_tex_create_preswizzled(
                        tiled.as_ptr(),
                        tiled.len() as u32,
                        tw,
                        th,
                        i32::from(is_rgba4),
                        i32::from(wrap_u),
                        i32::from(wrap_v),
                    )
                }
            } else {
                0
            }
        } else {
            unsafe {
                bw3ds_tex_create_rgba8(
                    rgba.as_ptr(),
                    w,
                    h,
                    64,
                    i32::from(wrap_u),
                    i32::from(wrap_v),
                )
            }
        };
        self.textures.insert(key, hnd);
        (hnd, ptr)
    }

    fn compute_meta(&mut self, draw: &GpuDrawCommand) -> DrawMeta {
        let shader = draw.material.as_ref().and_then(|m| m.shader.as_deref());
        let hidden_surface = shader.is_some_and(|s| s.eq_ignore_ascii_case("SPL_hiddenSurface"));
        // Wii character shaders (Gen3_Char_*) store skinning/rim masks or zeros in COLOR0, not diffuse color.
        // Also ignore vertex color on unbaked meshes whose vertex colors are dark/black (< 0.15).
        let is_char_shader = shader.is_some_and(|s| {
            let b = s.as_bytes();
            b.windows(4).any(|w| w.eq_ignore_ascii_case(b"char"))
        });
        let mut modulates_vcol = !is_char_shader;
        if modulates_vcol && !draw.baked && draw.material.is_some() && draw.v_data.len() >= 12 {
            let v_count = draw.v_data.len() / 12;
            let step = (v_count / 16).max(1);
            let mut max_rgb = 0.0f32;
            let mut i = 0;
            while i < v_count {
                let b = i * 12;
                max_rgb = max_rgb
                    .max(draw.v_data[b + 8])
                    .max(draw.v_data[b + 9])
                    .max(draw.v_data[b + 10]);
                if max_rgb >= 0.15 {
                    break;
                }
                i += step;
            }
            if max_rgb < 0.15 {
                modulates_vcol = false;
            }
        }
        let alpha_flags = draw
            .material
            .as_ref()
            .and_then(|m| m.legacy_alpha_flags)
            .unwrap_or(0);
        let alpha_test = (alpha_flags & 0x200) != 0 && ((alpha_flags >> 10) & 7) != 0;
        let alpha_blend = (alpha_flags & 1) != 0;
        let alpha_ref = draw
            .material
            .as_ref()
            .and_then(|m| m.legacy_alpha_threshold)
            .unwrap_or(64)
            .max(16);
        let depth_write = draw
            .material
            .as_ref()
            .and_then(|m| m.legacy_depth_flags.as_ref())
            .and_then(|res| res.as_ref().ok().copied())
            .map(|flags| (flags & 2) != 0)
            .unwrap_or(true);
        let dst_factor = (alpha_flags >> 5) & 15;
        // Respect NiZBufferProperty depth_write! Many solid/paintable Wii walls set NiAlphaProperty
        // blend bit while keeping depth_write=true; keeping depth write ON prevents seeing objects through walls!
        let base_mode = if alpha_test && depth_write {
            1 // Alpha-tested cutout WITH depth write ON
        } else if alpha_blend {
            if dst_factor == 0 {
                3 // Additive FX (dst = ONE, depth write OFF)
            } else if depth_write {
                4 // Alpha-blended solid/paintable wall WITH depth write ON
            } else {
                2 // Translucent FX (depth write OFF)
            }
        } else if alpha_test {
            1 // Alpha-tested cutout
        } else {
            0 // Solid opaque (NO alpha test, depth write ON)
        };
        let stencil_cull = draw
            .material
            .as_ref()
            .and_then(|mat| mat.legacy_stencil_flags.as_ref())
            .and_then(|res| res.as_ref().ok().copied())
            .map(|flags| match (flags >> 10) & 3 {
                0 | 1 => 2u8, // BACK
                2 => 1u8,     // FRONT
                _ => 0u8,     // NONE (double-sided)
            })
            .unwrap_or(2u8);
        let (tex_handle, tex_ptr) = self.upload_texture_for_draw(draw);
        let (cached_w_center, cached_w_radius) =
            world_sphere_from_aabb(draw.aabb_min, draw.aabb_max, &draw.trans_mat);
        DrawMeta {
            hidden_surface,
            modulates_vcol,
            baked: draw.baked,
            base_mode,
            alpha_ref,
            stencil_cull,
            tex_handle,
            tex_ptr,
            tex_released: false,
            cached_pos: [draw.trans_mat[12], draw.trans_mat[13], draw.trans_mat[14]],
            cached_w_center,
            cached_w_radius,
            cached_is_identity: is_identity_matrix(&draw.trans_mat),
            cached_det_neg: mat3_det(&draw.trans_mat) < 0.0,
        }
    }

    #[inline]
    fn meta_for(&mut self, idx: usize, draw: &GpuDrawCommand) -> DrawMeta {
        if idx >= self.metas.len() {
            self.metas.resize(idx + 1, None);
        }
        if let Some(m) = self.metas[idx] {
            // Check if texture Arc changed dynamically (e.g. painted texture swap)
            let cur_ptr = draw
                .tex_bytes
                .as_ref()
                .map(|(rgba, _, _)| Arc::as_ptr(rgba) as usize)
                .unwrap_or(0);
            if cur_ptr == m.tex_ptr || (m.tex_released && cur_ptr == 0) {
                return m;
            }
        }
        let m = self.compute_meta(draw);
        self.metas[idx] = Some(m);
        m
    }

    /// Pre-upload static world textures & geometry into PICA200 Linear RAM right after level load,
    /// then immediately release the duplicate CPU App Heap buffers (`v_data`, `indices`, `tex_bytes`)
    /// so large hub levels like Mean Street keep generous free App RAM!
    fn preupload_and_free_static_cpu(&mut self, world: &mut assets::World) {
        let count = world.draws.len();
        if count == 0 {
            return;
        }
        let empty_f32: Arc<Vec<f32>> = Arc::new(Vec::new());
        let empty_u32: Arc<Vec<u32>> = Arc::new(Vec::new());
        let empty_imgs: Arc<Vec<crate::render_support::material_preview::MaterialImage>> =
            Arc::new(Vec::new());

        let mut is_dynamic_draw = vec![false; count];
        for &pi in &world.player_draws {
            if pi < count {
                is_dynamic_draw[pi] = true;
            }
        }
        for (e_idx, ent) in world.entities.iter().enumerate() {
            let skinned_or_havok = world.authored_havok.contains(e_idx)
                || world.havok_actors.contains_key(&e_idx)
                || ent.model_asset.as_ref().is_some_and(|a| {
                    world.skins.get(a).is_some_and(|s| !s.is_empty())
                });
            if skinned_or_havok {
                for di in ent.draws.clone() {
                    if di < count {
                        is_dynamic_draw[di] = true;
                    }
                }
            }
        }

        // Drop duplicate geometry/texture Arcs held by model_paint & jigsaw endpoint states
        for model in world.model_paint.values_mut() {
            for pair in model.states.values_mut() {
                for st in pair.iter_mut() {
                    st.v_data = empty_f32.clone();
                    st.indices = empty_u32.clone();
                    st.tex_bytes = None;
                }
            }
        }
        for inst in &mut world.jigsaw_instances {
            for pair in inst.render_states.values_mut() {
                for st in pair.iter_mut() {
                    st.v_data = empty_f32.clone();
                    st.indices = empty_u32.clone();
                    st.tex_bytes = None;
                }
            }
        }

        if self.metas.len() < count {
            self.metas.resize(count, None);
        }
        if self.meshes.len() < count {
            self.meshes.resize_with(count, || None);
        }

        let mut tex_freed = 0usize;
        let mut mesh_freed = 0usize;

        for idx in 0..count {
            let draw = &mut world.draws[idx];
            if draw.projected_shadow {
                continue;
            }
            let mut m = self.compute_meta(draw);
            if !is_dynamic_draw[idx] && m.tex_handle != 0 {
                m.tex_released = true;
                draw.tex_bytes = None;
                draw.material_images = empty_imgs.clone();
                tex_freed += 1;
            }
            self.metas[idx] = Some(m);
        }

        for idx in 0..count {
            if is_dynamic_draw[idx] {
                continue;
            }
            let mut app_mb = 0u32;
            let mut lin_mb = 0u32;
            unsafe { bw3ds_ram_free(&mut app_mb, &mut lin_mb) };
            if lin_mb < 4 {
                break;
            }
            let draw = &mut world.draws[idx];
            let v_count = draw.v_data.len() / 12;
            if draw.projected_shadow || v_count == 0 || v_count > 65_000 || draw.indices.len() < 3 {
                continue;
            }
            let meta = match self.metas[idx] {
                Some(m) if !m.hidden_surface => m,
                _ => continue,
            };
            let ibo_bytes = (draw.indices.len() * std::mem::size_of::<u16>()) as u32;
            let vbo_bytes = (v_count * std::mem::size_of::<Bw3dsVertex>()) as u32;
            let ibo = unsafe { bw3ds_linear_alloc(ibo_bytes).cast::<u16>() };
            if ibo.is_null() {
                break;
            }
            let vbo = unsafe { bw3ds_linear_alloc(vbo_bytes).cast::<Bw3dsVertex>() };
            if vbo.is_null() {
                unsafe { bw3ds_linear_free(ibo.cast()) };
                break;
            }
            let mut valid_idx = 0usize;
            for tri in draw.indices.chunks_exact(3) {
                if (tri[0] as usize) < v_count
                    && (tri[1] as usize) < v_count
                    && (tri[2] as usize) < v_count
                {
                    unsafe {
                        ibo.add(valid_idx).write(tri[0] as u16);
                        ibo.add(valid_idx + 1).write(tri[1] as u16);
                        ibo.add(valid_idx + 2).write(tri[2] as u16);
                    }
                    valid_idx += 3;
                }
            }
            let use_va = meta.base_mode >= 2 || draw.material.is_none();
            let (local_center, local_radius) =
                Self::pack_vertices(&draw.v_data, vbo, v_count, meta.modulates_vcol, use_va);
            unsafe {
                bw3ds_flush_cache(ibo.cast(), (valid_idx * std::mem::size_of::<u16>()) as u32);
                bw3ds_flush_cache(vbo.cast(), vbo_bytes);
            }
            self.meshes[idx] = Some(CachedMesh {
                vbo,
                ibo,
                v_ptr: 0,
                v_len: 0,
                i_ptr: 0,
                index_count: valid_idx as u32,
                local_center,
                local_radius,
                became_dynamic: false,
                cpu_released: true,
                dyn_vbo_pair: [std::ptr::null_mut(); 2],
                dyn_vbo_cap: 0,
                dyn_slot: 0,
                dyn_last_v_ptr: 0,
            });
            draw.v_data = empty_f32.clone();
            draw.indices = empty_u32.clone();
            mesh_freed += 1;
        }
        let mut app_mb = 0u32;
        let mut lin_mb = 0u32;
        unsafe { bw3ds_ram_free(&mut app_mb, &mut lin_mb) };
        perf_log_line(&format!(
            "[3DS] GPU pre-upload freed CPU copies: tex={tex_freed}/{count}, mesh={mesh_freed}/{count} (lin={lin_mb}M)"
        ));
    }

    /// Pack 12-float `GpuDrawCommand::v_data` into compact 28-byte PICA200 `Bw3dsVertex`.
    /// Layout in `viewport3d.rs:2399-2405`:
    ///   b+0..3  = position (xyz)
    ///   b+3..6  = normal   (xyz)
    ///   b+6..8  = uv       (uv)
    ///   b+8..12 = color    (rgba)
    fn pack_vertices(
        v_data: &[f32],
        dst: *mut Bw3dsVertex,
        v_count: usize,
        modulates_vcol: bool,
        use_vertex_alpha: bool,
    ) -> ([f32; 3], f32) {
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];
        for i in 0..v_count {
            let b = i * 12;
            let px = v_data[b];
            let py = v_data[b + 1];
            let pz = v_data[b + 2];
            if px < min_p[0] { min_p[0] = px; }
            if py < min_p[1] { min_p[1] = py; }
            if pz < min_p[2] { min_p[2] = pz; }
            if px > max_p[0] { max_p[0] = px; }
            if py > max_p[1] { max_p[1] = py; }
            if pz > max_p[2] { max_p[2] = pz; }

            let nx = (v_data[b + 3].clamp(-1.0, 1.0) * 127.0) as i8;
            let ny = (v_data[b + 4].clamp(-1.0, 1.0) * 127.0) as i8;
            let nz = (v_data[b + 5].clamp(-1.0, 1.0) * 127.0) as i8;

            // OpenGL row-0 == v=0 matches PICA200 upload (no vertical flip)
            let u = v_data[b + 6];
            let v = v_data[b + 7];

            let rgba = if modulates_vcol {
                let r = (v_data[b + 8].clamp(0.0, 1.0) * 255.0) as u8;
                let g = (v_data[b + 9].clamp(0.0, 1.0) * 255.0) as u8;
                let bl = (v_data[b + 10].clamp(0.0, 1.0) * 255.0) as u8;
                let a = if use_vertex_alpha {
                    (v_data[b + 11].clamp(0.0, 1.0) * 255.0) as u8
                } else {
                    255u8
                };
                [r, g, bl, a]
            } else {
                [255, 255, 255, 255]
            };

            unsafe {
                dst.add(i).write(Bw3dsVertex {
                    pos: [px, py, pz],
                    uv: [u, v],
                    rgba,
                    nrm: [nx, ny, nz, 0],
                });
            }
        }
        let center = [
            0.5 * (min_p[0] + max_p[0]),
            0.5 * (min_p[1] + max_p[1]),
            0.5 * (min_p[2] + max_p[2]),
        ];
        let dx = max_p[0] - center[0];
        let dy = max_p[1] - center[1];
        let dz = max_p[2] - center[2];
        (center, (dx * dx + dy * dy + dz * dz).sqrt())
    }

    fn submit_queued(&mut self, q: &QueuedDraw, draw: &GpuDrawCommand) -> u32 {
        let model_ptr = if q.is_identity {
            std::ptr::null()
        } else {
            draw.trans_mat.as_ptr()
        };
        // Fast path for pre-uploaded static meshes whose CPU vertex/index copies were freed!
        if let Some(Some(m)) = self.meshes.get(q.draw_idx) {
            if m.cpu_released {
                if m.vbo.is_null() || m.ibo.is_null() || m.index_count < 3 {
                    return 0;
                }
                unsafe {
                    bw3ds_draw_indexed(
                        m.vbo.cast(),
                        m.ibo,
                        m.index_count,
                        q.tex_handle,
                        model_ptr,
                        q.tint.as_ptr(),
                        q.uv_sb.as_ptr(),
                        q.light_amb,
                        q.light_diff,
                        q.cull_mode,
                    );
                }
                return m.index_count / 3;
            }
        }
        let v_count = draw.v_data.len() / 12;
        if v_count == 0 || v_count > 65_000 || draw.indices.len() < 3 {
            return 0;
        }

        let v_ptr = Arc::as_ptr(&draw.v_data) as usize;
        let i_ptr = Arc::as_ptr(&draw.indices) as usize;
        let mut use_bump_arena = q.draw_idx >= self.metas.len() && q.is_dynamic;

        if !use_bump_arena {
            if q.draw_idx >= self.meshes.len() {
                self.meshes.resize_with(q.draw_idx + 1, || None);
            }
            if self.meshes[q.draw_idx].is_none() {
                // First-time upload: static VBO (or double-buffered VBO if already dynamic like Mickey) + static validated IBO!
                let ibo_bytes = (draw.indices.len() * std::mem::size_of::<u16>()) as u32;
                let ibo = unsafe { bw3ds_linear_alloc(ibo_bytes).cast::<u16>() };
                let vbo_bytes = (v_count * std::mem::size_of::<Bw3dsVertex>()) as u32;
                if ibo.is_null() {
                    use_bump_arena = true;
                } else {
                    let mut valid_idx = 0usize;
                    for tri in draw.indices.chunks_exact(3) {
                        if (tri[0] as usize) < v_count
                            && (tri[1] as usize) < v_count
                            && (tri[2] as usize) < v_count
                        {
                            unsafe {
                                ibo.add(valid_idx).write(tri[0] as u16);
                                ibo.add(valid_idx + 1).write(tri[1] as u16);
                                ibo.add(valid_idx + 2).write(tri[2] as u16);
                            }
                            valid_idx += 3;
                        }
                    }
                    unsafe {
                        bw3ds_flush_cache(ibo.cast(), (valid_idx * std::mem::size_of::<u16>()) as u32);
                    }
                    if q.is_dynamic {
                        let b0 = unsafe { bw3ds_linear_alloc(vbo_bytes).cast::<Bw3dsVertex>() };
                        let b1 = unsafe { bw3ds_linear_alloc(vbo_bytes).cast::<Bw3dsVertex>() };
                        if b0.is_null() || b1.is_null() {
                            unsafe {
                                if !b0.is_null() { bw3ds_linear_free(b0.cast()); }
                                if !b1.is_null() { bw3ds_linear_free(b1.cast()); }
                                bw3ds_linear_free(ibo.cast());
                            }
                            use_bump_arena = true;
                        } else {
                            let use_va = q.mode >= 2 || draw.material.is_none();
                            let (local_center, local_radius) =
                                Self::pack_vertices(&draw.v_data, b0, v_count, q.modulates_vcol, use_va);
                            unsafe { bw3ds_flush_cache(b0.cast(), vbo_bytes) };
                            self.meshes[q.draw_idx] = Some(CachedMesh {
                                vbo: std::ptr::null_mut(),
                                ibo,
                                v_ptr,
                                v_len: draw.v_data.len(),
                                i_ptr,
                                index_count: valid_idx as u32,
                                local_center,
                                local_radius,
                                became_dynamic: true,
                                cpu_released: false,
                                dyn_vbo_pair: [b0, b1],
                                dyn_vbo_cap: v_count,
                                dyn_slot: 0,
                                dyn_last_v_ptr: v_ptr,
                            });
                        }
                    } else {
                        let vbo = unsafe { bw3ds_linear_alloc(vbo_bytes).cast::<Bw3dsVertex>() };
                        if vbo.is_null() {
                            unsafe { bw3ds_linear_free(ibo.cast()) };
                            use_bump_arena = true;
                        } else {
                            let use_va = q.mode >= 2 || draw.material.is_none();
                            let (local_center, local_radius) =
                                Self::pack_vertices(&draw.v_data, vbo, v_count, q.modulates_vcol, use_va);
                            unsafe { bw3ds_flush_cache(vbo.cast(), vbo_bytes) };
                            self.meshes[q.draw_idx] = Some(CachedMesh {
                                vbo,
                                ibo,
                                v_ptr,
                                v_len: draw.v_data.len(),
                                i_ptr,
                                index_count: valid_idx as u32,
                                local_center,
                                local_radius,
                                became_dynamic: false,
                                cpu_released: false,
                                dyn_vbo_pair: [std::ptr::null_mut(); 2],
                                dyn_vbo_cap: 0,
                                dyn_slot: 0,
                                dyn_last_v_ptr: v_ptr,
                            });
                        }
                    }
                }
            }

            if !use_bump_arena {
                if let Some(m) = self.meshes[q.draw_idx].as_mut() {
                    if m.i_ptr != i_ptr || m.v_len != draw.v_data.len() {
                        use_bump_arena = true;
                    } else if m.became_dynamic {
                        // Only re-pack vertices when `v_ptr` actually changed! (0 work on 15Hz cached frames!)
                        if m.dyn_last_v_ptr != v_ptr {
                            if v_count <= m.dyn_vbo_cap && !m.dyn_vbo_pair[0].is_null() && !m.dyn_vbo_pair[1].is_null() {
                                m.dyn_slot ^= 1;
                                let dst = m.dyn_vbo_pair[m.dyn_slot as usize];
                                let use_va = q.mode >= 2 || draw.material.is_none();
                                Self::pack_vertices(&draw.v_data, dst, v_count, q.modulates_vcol, use_va);
                                unsafe {
                                    bw3ds_flush_cache(
                                        dst.cast(),
                                        (v_count * std::mem::size_of::<Bw3dsVertex>()) as u32,
                                    );
                                }
                                m.dyn_last_v_ptr = v_ptr;
                            } else {
                                use_bump_arena = true;
                            }
                        }
                        if !use_bump_arena {
                            let active_vbo = m.dyn_vbo_pair[m.dyn_slot as usize];
                            if !active_vbo.is_null() && m.index_count >= 3 {
                                unsafe {
                                    bw3ds_draw_indexed(
                                        active_vbo.cast(),
                                        m.ibo,
                                        m.index_count,
                                        q.tex_handle,
                                        model_ptr,
                                        q.tint.as_ptr(),
                                        q.uv_sb.as_ptr(),
                                        q.light_amb,
                                        q.light_diff,
                                        q.cull_mode,
                                    );
                                }
                                return m.index_count / 3;
                            }
                            return 0;
                        }
                    } else if m.v_ptr != v_ptr {
                        // Static mesh turned dynamic (e.g. animated NPC): promote to double-buffered VBO, keep static IBO!
                        m.became_dynamic = true;
                        let vbo_bytes = (v_count * std::mem::size_of::<Bw3dsVertex>()) as u32;
                        let b1 = unsafe { bw3ds_linear_alloc(vbo_bytes).cast::<Bw3dsVertex>() };
                        if !m.vbo.is_null() && !b1.is_null() {
                            m.dyn_vbo_pair = [m.vbo, b1];
                            m.vbo = std::ptr::null_mut();
                            m.dyn_vbo_cap = v_count;
                            m.dyn_slot = 1;
                            let use_va = q.mode >= 2 || draw.material.is_none();
                            Self::pack_vertices(&draw.v_data, b1, v_count, q.modulates_vcol, use_va);
                            unsafe { bw3ds_flush_cache(b1.cast(), vbo_bytes) };
                            m.dyn_last_v_ptr = v_ptr;
                            if m.index_count >= 3 {
                                unsafe {
                                    bw3ds_draw_indexed(
                                        b1.cast(),
                                        m.ibo,
                                        m.index_count,
                                        q.tex_handle,
                                        model_ptr,
                                        q.tint.as_ptr(),
                                        q.uv_sb.as_ptr(),
                                        q.light_amb,
                                        q.light_diff,
                                        q.cull_mode,
                                    );
                                }
                                return m.index_count / 3;
                            }
                            return 0;
                        } else {
                            if !b1.is_null() { unsafe { bw3ds_linear_free(b1.cast()) }; }
                            if !m.vbo.is_null() {
                                self.pending_frees.push(m.vbo.cast());
                                m.vbo = std::ptr::null_mut();
                            }
                            use_bump_arena = true;
                        }
                    } else {
                        // Pure static mesh! Zero CPU packing, direct PICA200 draw!
                        if m.index_count < 3 {
                            return 0;
                        }
                        unsafe {
                            bw3ds_draw_indexed(
                                m.vbo.cast(),
                                m.ibo,
                                m.index_count,
                                q.tex_handle,
                                model_ptr,
                                q.tint.as_ptr(),
                                q.uv_sb.as_ptr(),
                                q.light_amb,
                                q.light_diff,
                                q.cull_mode,
                            );
                        }
                        return m.index_count / 3;
                    }
                }
            }
        }

        if use_bump_arena {
            if self.dyn_vbo.is_null() || self.dyn_ibo.is_null() {
                return 0;
            }
            let v_aligned = (v_count + 3) & !3;
            let i_max = (draw.indices.len() + 3) & !3;
            if self.dyn_vbo_used + v_aligned > self.dyn_vbo_cap
                || self.dyn_ibo_used + i_max > self.dyn_ibo_cap
            {
                return 0;
            }
            let vbo_slice = unsafe { self.dyn_vbo.add(self.dyn_vbo_used) };
            let ibo_slice = unsafe { self.dyn_ibo.add(self.dyn_ibo_used) };
            let use_va = q.mode >= 2 || draw.material.is_none();
            Self::pack_vertices(&draw.v_data, vbo_slice, v_count, q.modulates_vcol, use_va);
            let mut valid_idx = 0usize;
            for tri in draw.indices.chunks_exact(3) {
                if (tri[0] as usize) < v_count
                    && (tri[1] as usize) < v_count
                    && (tri[2] as usize) < v_count
                {
                    unsafe {
                        ibo_slice.add(valid_idx).write(tri[0] as u16);
                        ibo_slice.add(valid_idx + 1).write(tri[1] as u16);
                        ibo_slice.add(valid_idx + 2).write(tri[2] as u16);
                    }
                    valid_idx += 3;
                }
            }
            if valid_idx < 3 {
                return 0;
            }
            self.dyn_vbo_used += v_aligned;
            self.dyn_ibo_used += (valid_idx + 3) & !3;
            unsafe {
                bw3ds_flush_cache(
                    vbo_slice.cast(),
                    (v_count * std::mem::size_of::<Bw3dsVertex>()) as u32,
                );
                bw3ds_flush_cache(
                    ibo_slice.cast(),
                    (valid_idx * std::mem::size_of::<u16>()) as u32,
                );
                bw3ds_draw_indexed(
                    vbo_slice.cast(),
                    ibo_slice,
                    valid_idx as u32,
                    q.tex_handle,
                    model_ptr,
                    q.tint.as_ptr(),
                    q.uv_sb.as_ptr(),
                    q.light_amb,
                    q.light_diff,
                    q.cull_mode,
                );
            }
            return (valid_idx / 3) as u32;
        }
        0
    }
}

impl Drop for PicaCache {
    fn drop(&mut self) {
        self.clear_level();
        unsafe {
            if !self.dyn_vbo.is_null() {
                bw3ds_linear_free(self.dyn_vbo.cast());
            }
            if !self.dyn_ibo.is_null() {
                bw3ds_linear_free(self.dyn_ibo.cast());
            }
        }
    }
}

struct LiveSession {
    world: assets::World,
    /// Tracked draw count to refresh `player_draw_mask` when scenes stream in/out (ZERO draw cloning!).
    cached_draw_count: usize,
    /// Cached skybox entity indices + player draw lookup mask (avoids scanning 808 entities/frame!)
    skybox_entities: Vec<usize>,
    cached_entity_count: usize,
    player_draw_mask: Vec<bool>,
    controller: controller::Controller,
    authored_preview: authored_preview::Preview,
    ear_pose: ears::Pose,
    player_skin_frame: clip_preview::SkinFrame,
    hose_active: bool,
    hose_phase: Option<brush::Firing>,
    hose_clock: brush::EmissionClock,
    hose_emitters: [bool; 2],
    brush_action_respawns: u32,
    ink_hold: Option<(usize, f32)>,
    blast_cooldown: [f32; 2],
    spin_pending: bool,
    camera_yaw: f32,
    camera_pitch: f32,
    zoom: f32,
    aim_norm: [f32; 2],
    gpu_preuploaded: bool,
}

fn level_display_name(level_path: &str) -> &str {
    ui::LEVEL_CATALOG
        .iter()
        .find(|e| e.path.eq_ignore_ascii_case(level_path))
        .map(|e| e.name)
        .unwrap_or_else(|| {
            level_path
                .rsplit('/')
                .next()
                .unwrap_or(level_path)
                .trim_end_matches(".level")
                .trim_end_matches(".Level")
        })
}

fn find_saved_checkpoint() -> Option<(String, Arc<checkpoint::Snapshot>)> {
    let dir = save_service::default_directory().ok()?;
    let snap = save_service::Service::read_checkpoint(&dir, 0).ok()?;
    let level = snap
        .level()
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Levels/GV_ZoneA_Start.level".to_string());
    Some((level, snap))
}

fn load_level_session(
    data_root: &Path,
    level: &str,
    egui_ctx: &egui::Context,
    ui_assets: &ui::UiAssets,
    prev_scores: Option<score_state::InitialState>,
    capture_loading_bmp: bool,
) -> Result<LiveSession> {
    let label = level_display_name(level).to_string();
    unsafe { bw3ds_audio_silence() };
    {
        if let Ok(mut guard) = LOADING_ASSETS.lock() {
            *guard = Some(LoadingHudState {
                assets_ptr: ui_assets as *const ui::UiAssets as usize,
                level_label: label.clone(),
                step: 1,
                total_steps: 14,
                captured_bmp: !capture_loading_bmp,
            });
        }
    }
    present_loading_frame(ui_assets, &label, "Opening Wii packfiles...", 0.08, 0.3);
    if capture_loading_bmp {
        dump_both_bmps("verify_02_loading");
    }

    let mut app_mb = 0u32;
    let mut lin_mb = 0u32;
    unsafe { bw3ds_ram_free(&mut app_mb, &mut lin_mb) };
    perf_log_line(&format!("[3DS] Loading {level} (app={app_mb}MB lin={lin_mb}MB)"));

    let scores = prev_scores.unwrap_or_else(|| {
        let frame_clock = frame_clock::Context::boot(None);
        let mut playtime = checkpoint_time::Playtime::default();
        playtime.set(0, &frame_clock.clock);
        let service = save_service::default_directory()
            .and_then(|dir| save_service::Service::open(dir, 0, frame_clock.hardware_sample()))
            .ok();
        score_state::InitialState {
            playtime,
            frame_clock: Some(frame_clock),
            checkpoint: checkpoint::State {
                service,
                ..Default::default()
            },
            ..Default::default()
        }
    });

    let load_result = assets::load_with_bootstrap_mode(
        data_root,
        level,
        egui_ctx,
        None,
        None,
        Default::default(),
        render_options::State::default(),
        scores,
        true,
        false,
    );
    let mut world = match load_result {
        Ok(w) => w,
        Err(e) => {
            if let Ok(mut guard) = LOADING_ASSETS.lock() {
                *guard = None;
            }
            return Err(e);
        }
    };
    let _ = world.camera_lens.set_renderer_aspect(400.0 / 240.0);
    world.recover_failed_preview_script(0);

    // Pre-warm dynamic reward palette scenes behind the loading screen so spinning breakable props
    // mid-gameplay NEVER freezes the 3DS parsing _Dynamic.pak palette .bin files!
    present_loading_frame(ui_assets, &label, "Caching reward palettes...", 0.90, 4.8);
    let _ = world.named_fx.resource_store().palette_scenes();

    present_loading_frame(ui_assets, &label, "Preparing Mickey & camera...", 0.97, 5.8);
    let ear_pose = ears::Pose::new(&world.player_animations.rig.bones)?;
    let authored_preview = authored_preview::Preview::new(&mut world)?;
    world.attach_player_body()?;
    let controller = controller::Controller::new(world.take_startup_player());
    let cached_draw_count = world.draws.len();
    let skybox_entities = world
        .entities
        .iter()
        .enumerate()
        .filter_map(|(i, e)| {
            e.components
                .iter()
                .any(|c| c.class_name == "SkyboxComponent")
                .then_some(i)
        })
        .collect();
    let cached_entity_count = world.entities.len();
    let mut player_draw_mask = vec![false; cached_draw_count];
    for &pi in &world.player_draws {
        if pi < player_draw_mask.len() {
            player_draw_mask[pi] = true;
        }
    }

    if let Ok(mut guard) = LOADING_ASSETS.lock() {
        *guard = None;
    }

    Ok(LiveSession {
        world,
        cached_draw_count,
        skybox_entities,
        cached_entity_count,
        player_draw_mask,
        controller,
        authored_preview,
        ear_pose,
        player_skin_frame: Default::default(),
        hose_active: false,
        hose_phase: None,
        hose_clock: Default::default(),
        hose_emitters: [false; 2],
        brush_action_respawns: 0,
        ink_hold: None,
        blast_cooldown: [0.0; 2],
        spin_pending: false,
        camera_yaw: 1.6,
        camera_pitch: 0.28,
        zoom: 5.0,
        aim_norm: [0.5, 0.5],
        gpu_preuploaded: false,
    })
}

fn debug_log(msg: &str) {
    if let Ok(c) = CString::new(msg) {
        unsafe { bw3ds_debug_log(c.as_ptr()) };
    }
}

pub(crate) fn debug_stage(stage: &str) {
    let mut app_mb = 0u32;
    let mut lin_mb = 0u32;
    unsafe { bw3ds_ram_free(&mut app_mb, &mut lin_mb) };
    let msg = format!("[3DS] {stage} (app={app_mb}MB lin={lin_mb}MB)");
    debug_log(&msg);
    if let Ok(mut guard) = LOADING_ASSETS.lock() {
        if let Some(st) = guard.as_mut() {
            st.step = st.step.saturating_add(1);
            let frac = (st.step as f32 / st.total_steps as f32).clamp(0.10, 0.88);
            let phase = (st.step as f32) * 0.55;
            if st.assets_ptr != 0 {
                let assets = unsafe { &*(st.assets_ptr as *const ui::UiAssets) };
                present_loading_frame(assets, &st.level_label, stage, frac, phase);
                if !st.captured_bmp && st.step >= 3 {
                    st.captured_bmp = true;
                    dump_both_bmps("verify_02_loading");
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AppScreen {
    Title,
    MissingData,
    LevelSelect { from_pause: bool },
    Options { from_pause: bool },
    Gameplay,
    Pause,
}

/// Normalize 3DS Circle Pad radially so full tilt in ANY direction (including diagonals & Azahar keyboard)
/// cleanly reaches magnitude 1.0 (full run speed) instead of getting stuck at walk speed!
fn normalize_circle_pad(dx: i16, dy: i16) -> [f32; 2] {
    let rx = dx as f32 / 156.0;
    let ry = dy as f32 / 156.0;
    let len = rx.hypot(ry);
    const DEADZONE: f32 = 0.14;
    const FULL_TILT: f32 = 0.72; // 112/156 -> guarantees 1.0 full run speed on all 3DS pads & Azahar
    if len < DEADZONE {
        return [0.0, 0.0];
    }
    let scaled = ((len - DEADZONE) / (FULL_TILT - DEADZONE)).clamp(0.0, 1.0);
    let inv = scaled / len;
    [rx * inv, ry * inv]
}

fn render_3d_scene(
    pica: &mut PicaCache,
    frame_draws: &[GpuDrawCommand],
    view: &[f32; 16],
    fov_deg: f32,
    iod: f32,
    clear_rgba: u32,
) -> (u32, u32) {
    let eyes = if iod > 0.005 { 2 } else { 1 };
    let mut frame_calls = 0u32;
    let mut frame_tris = 0u32;

    for eye_idx in 0..eyes {
        let eye_iod = if eye_idx == 0 { -iod } else { iod };
        let has_sky = !pica.sky_queue.is_empty();
        unsafe {
            bw3ds_begin_eye(
                eye_idx,
                clear_rgba,
                fov_deg,
                if has_sky { 0.5 } else { 0.35 },
                if has_sky { 2500.0 } else { 350.0 },
                eye_iod,
                view.as_ptr(),
            );
        }

        // Pass -1: Skybox (mode -1 = depth test OFF, depth write OFF -> zero mid-frame GX clear race!)
        if has_sky {
            unsafe { bw3ds_set_blend_mode(-1, 0) };
            for qi in 0..pica.sky_queue.len() {
                let q = pica.sky_queue[qi];
                if let Some(d) = frame_draws.get(q.draw_idx) {
                    let tris = pica.submit_queued(&q, d);
                    if tris > 0 {
                        frame_calls += 1;
                        frame_tris += tris;
                    }
                }
            }
            unsafe {
                bw3ds_set_projection(fov_deg, 0.35, 350.0, eye_iod);
            }
        }

        // Pass 0: Solid Opaque (depth write ON, alpha test OFF)
        unsafe { bw3ds_set_blend_mode(0, 0) };
        for qi in 0..pica.opaque_queue.len() {
            let q = pica.opaque_queue[qi];
            if let Some(d) = frame_draws.get(q.draw_idx) {
                let tris = pica.submit_queued(&q, d);
                if tris > 0 {
                    frame_calls += 1;
                    frame_tris += tris;
                }
            }
        }

        // Pass 1: Cutouts (mode 1) & depth-writing solid/paintable blended walls (mode 4)
        for qi in 0..pica.cutout_queue.len() {
            let q = pica.cutout_queue[qi];
            if let Some(d) = frame_draws.get(q.draw_idx) {
                unsafe { bw3ds_set_blend_mode(q.mode as i32, q.alpha_ref) };
                let tris = pica.submit_queued(&q, d);
                if tris > 0 {
                    frame_calls += 1;
                    frame_tris += tris;
                }
            }
        }

        // Pass 2: True translucent / additive FX (depth write OFF)
        for qi in 0..pica.trans_queue.len() {
            let q = pica.trans_queue[qi];
            if let Some(d) = frame_draws.get(q.draw_idx) {
                unsafe { bw3ds_set_blend_mode(q.mode as i32, q.alpha_ref) };
                let tris = pica.submit_queued(&q, d);
                if tris > 0 {
                    frame_calls += 1;
                    frame_tris += tris;
                }
            }
        }
    }
    (frame_calls, frame_tris)
}

pub fn run() -> Result<()> {
    unsafe { bw3ds_init() };
    let _ = std::fs::write("sdmc:/blotworx/3ds_perf.log", "=== Blotworx 3DS Boot ===\n");
    std::panic::set_hook(Box::new(|info| {
        let msg = format!("PANIC: {info}");
        perf_log_line(&msg);
        let fallback_ui = ui::UiAssets::init(None);
        loop {
            unsafe { bw3ds_frame_begin() };
            ui::render_error_screen(&fallback_ui, "BLOTWORX 3DS PANIC", &msg);
            unsafe { bw3ds_frame_end() };
            let mut inp = Bw3dsInput::default();
            unsafe { bw3ds_poll_input(&mut inp) };
            if (inp.k_down & KEY_START) != 0 || unsafe { bw3ds_apt_main_loop() } == 0 {
                break;
            }
        }
    }));
    let audio_id = unsafe { bw3ds_audio_backend_id() };
    let audio_name = match audio_id {
        1 => "NDSP",
        2 => "CSND (direct PCM16, no dspfirm.cdc required)",
        _ => "NONE",
    };
    perf_log_line(&format!(
        "[3DS] Booting Blotworx Engine (Graphical Dual-Screen UI, Audio={audio_name})..."
    ));

    let result = run_inner();
    if let Err(err) = &result {
        let msg = format!("ERROR: {err:#}");
        perf_log_line(&msg);
        let fallback_ui = ui::UiAssets::init(None);
        while unsafe { bw3ds_apt_main_loop() } != 0 {
            let mut inp = Bw3dsInput::default();
            unsafe {
                bw3ds_poll_input(&mut inp);
                bw3ds_frame_begin();
            }
            ui::render_error_screen(&fallback_ui, "BLOTWORX 3DS ERROR", &msg);
            unsafe { bw3ds_frame_end() };
            if (inp.k_down & KEY_START) != 0 {
                break;
            }
        }
    }

    unsafe { bw3ds_fini() };
    result
}

fn run_inner() -> Result<()> {
    let egui_ctx = egui::Context::default();
    let mut data_root = assets::default_root();
    let mut ui_assets = ui::UiAssets::init(data_root.as_deref());
    let mut pica = PicaCache::new();
    let mut session: Option<LiveSession> = None;
    let mut options = ui::UserOptions::default();

    let mut saved_checkpoint = find_saved_checkpoint();
    let mut screen = if data_root.is_some() {
        AppScreen::Title
    } else {
        AppScreen::MissingData
    };
    let mut title_cursor: usize = if saved_checkpoint.is_some() { 0 } else { 1 };
    let mut pause_cursor: usize = 0;
    let mut level_cursor: usize = 0;
    let mut level_scroll: usize = 0;
    let mut opt_cursor: usize = 0;
    let mut prev_touching = false;
    let mut anim_time = 0.0f32;
    let mut active_level_path = String::from("Levels/GV_ZoneA_Start.level");

    // Optional automated verification harness (active ONLY when sdmc:/blotworx/autotest.flag exists!)
    let autotest = Path::new("sdmc:/blotworx/autotest.flag").is_file();
    let mut autotest_stage = 0u32;
    let mut autotest_frames = 0u32;
    if autotest {
        LOADING_AUTOTEST.store(true, std::sync::atomic::Ordering::Relaxed);
        perf_log_line("[3DS] AUTOTEST mode active (sdmc:/blotworx/autotest.flag)");
    }

    let mut last_tick = unsafe { bw3ds_system_tick() };
    let mut hud_counter = 0u32;
    let mut fps_accum_frames = 0u32;
    let mut fps_window_start = last_tick;
    let mut current_fps = 30.0f32;
    let mut last_drawn_calls = 0u32;
    let mut last_drawn_tris = 0u32;
    let mut last_view = [0.0f32; 16];
    let mut last_fov = 55.0f32;
    let mut last_clear_rgba = 0x182238FFu32;
    let mut skipped_movie_banner: Option<(String, u32)> = None;
    let mut manual_shot_idx = 0u32;

    let mut cached_hud_snap: Option<native_ui::HudSnapshot> = None;
    let mut prof_frames = 0u32;
    let mut prof_sim = 0u64;
    let mut prof_audio = 0u64;
    let mut prof_prep = 0u64;
    let mut prof_vsync = 0u64;
    let mut prof_gsub = 0u64;
    let mut prof_ui = 0u64;
    let mut prof_buckets = [0u64; 12]; // ph, ai, tr, sm, am, pc, br, cp, ps, mg, mc, cu

    while unsafe { bw3ds_apt_main_loop() } != 0 {
        let frame_start_tick = unsafe { bw3ds_system_tick() };
        let mut inp = Bw3dsInput::default();
        unsafe { bw3ds_poll_input(&mut inp) };
        let touch_tap = inp.touching != 0 && !prev_touching;
        prev_touching = inp.touching != 0;
        let tx = inp.touch_x as f32;
        let ty = inp.touch_y as f32;

        // Manual dual-screen screenshot combo (L + R + SELECT)
        if (inp.k_held & KEY_L) != 0 && (inp.k_held & KEY_R) != 0 && (inp.k_down & KEY_SELECT) != 0 {
            manual_shot_idx += 1;
            dump_both_bmps(&format!("shot_{manual_shot_idx:02}"));
        }

        anim_time += 1.0 / 30.0;

        // ── NON-GAMEPLAY SCREENS (Title, MissingData, LevelSelect, Options, Pause) ──
        match screen {
            AppScreen::MissingData => {
                if (inp.k_down & KEY_START) != 0
                    || (touch_tap && ui::UiRect::new(56.0, 168.0, 208.0, 30.0).contains(tx, ty))
                {
                    break;
                }
                if (inp.k_down & KEY_A) != 0
                    || (touch_tap && ui::UiRect::new(56.0, 128.0, 208.0, 32.0).contains(tx, ty))
                {
                    data_root = assets::default_root();
                    if data_root.is_some() {
                        ui_assets = ui::UiAssets::init(data_root.as_deref());
                        saved_checkpoint = find_saved_checkpoint();
                        title_cursor = if saved_checkpoint.is_some() { 0 } else { 1 };
                        screen = AppScreen::Title;
                    }
                }
                unsafe { bw3ds_frame_begin() };
                ui::render_missing_data(&ui_assets);
                unsafe { bw3ds_frame_end() };
                last_tick = unsafe { bw3ds_system_tick() };
                continue;
            }
            AppScreen::Title => {
                let has_cont = saved_checkpoint.is_some();
                let mut activate: Option<usize> = None;
                if (inp.k_down & KEY_DUP) != 0 {
                    if title_cursor > 0 {
                        title_cursor -= 1;
                    }
                    if title_cursor == 0 && !has_cont {
                        title_cursor = 1;
                    }
                }
                if (inp.k_down & KEY_DDOWN) != 0 && title_cursor < 4 {
                    title_cursor += 1;
                }
                if (inp.k_down & KEY_A) != 0 {
                    activate = Some(title_cursor);
                }
                if touch_tap {
                    for (i, r) in ui::title_menu_rects().iter().enumerate() {
                        if r.contains(tx, ty) && (i != 0 || has_cont) {
                            title_cursor = i;
                            activate = Some(i);
                        }
                    }
                }

                // Autotest stage 0: render 5 frames of Title Screen, dump BMPs, then auto-start GV Zone A!
                if autotest && autotest_stage == 0 {
                    autotest_frames += 1;
                    if autotest_frames == 6 {
                        unsafe { bw3ds_frame_begin() };
                        ui::render_title_top(&ui_assets, anim_time);
                        ui::render_title_bottom(
                            &ui_assets,
                            title_cursor,
                            has_cont,
                            saved_checkpoint.as_ref().map(|(l, _)| level_display_name(l)),
                        );
                        unsafe { bw3ds_frame_end() };
                        dump_both_bmps("verify_01_title");
                        perf_log_line("[3DS] AUTOTEST captured verify_01_title -> loading GV Zone A");
                        autotest_stage = 1;
                        autotest_frames = 0;
                        activate = Some(1); // New Game -> GV Zone A
                    }
                }

                if let Some(choice) = activate {
                    match choice {
                        0 => {
                            if let (Some(root), Some((lvl, snap))) =
                                (data_root.as_ref(), saved_checkpoint.clone())
                            {
                                let frame_clock = frame_clock::Context::boot(None);
                                let service = save_service::default_directory()
                                    .and_then(|dir| {
                                        save_service::Service::open(dir, 0, frame_clock.hardware_sample())
                                    })
                                    .ok();
                                let scores = score_state::InitialState {
                                    resume: Some(score_state::CampaignResume::Checkpoint),
                                    frame_clock: Some(frame_clock),
                                    checkpoint: checkpoint::State {
                                        service,
                                        latest: Some(snap),
                                        ..Default::default()
                                    },
                                    ..Default::default()
                                };
                                session = None;
                                pica.clear_level();
                                active_level_path = lvl.clone();
                                session = Some(load_level_session(
                                    root,
                                    &lvl,
                                    &egui_ctx,
                                    &ui_assets,
                                    Some(scores),
                                    autotest,
                                )?);
                                screen = AppScreen::Gameplay;
                                hud_counter = 0;
                                last_tick = unsafe { bw3ds_system_tick() };
                                fps_window_start = last_tick;
                                fps_accum_frames = 0;
                                continue;
                            }
                        }
                        1 => {
                            if let Some(root) = data_root.as_ref() {
                                let start_level = "Levels/GV_ZoneA_Start.level";
                                session = None;
                                pica.clear_level();
                                active_level_path = start_level.to_string();
                                session = Some(load_level_session(
                                    root,
                                    start_level,
                                    &egui_ctx,
                                    &ui_assets,
                                    None,
                                    autotest,
                                )?);
                                if let Some(s) = &session {
                                    perf_log_line(&format!(
                                        "[3DS] LIVE! Draws={} Entities={}",
                                        s.world.draws.len(),
                                        s.world.entities.len()
                                    ));
                                }
                                screen = AppScreen::Gameplay;
                                hud_counter = 0;
                                last_tick = unsafe { bw3ds_system_tick() };
                                fps_window_start = last_tick;
                                fps_accum_frames = 0;
                                continue;
                            }
                        }
                        2 => {
                            screen = AppScreen::LevelSelect { from_pause: false };
                            continue;
                        }
                        3 => {
                            opt_cursor = 0;
                            screen = AppScreen::Options { from_pause: false };
                            continue;
                        }
                        _ => break,
                    }
                }

                unsafe { bw3ds_frame_begin() };
                ui::render_title_top(&ui_assets, anim_time);
                ui::render_title_bottom(
                    &ui_assets,
                    title_cursor,
                    has_cont,
                    saved_checkpoint.as_ref().map(|(l, _)| level_display_name(l)),
                );
                unsafe { bw3ds_frame_end() };
                last_tick = unsafe { bw3ds_system_tick() };
                continue;
            }
            AppScreen::LevelSelect { from_pause } => {
                let mut load_selected = false;
                let mut go_back = (inp.k_down & KEY_B) != 0;
                if (inp.k_down & KEY_DUP) != 0 && level_cursor > 0 {
                    level_cursor -= 1;
                    if level_cursor < level_scroll {
                        level_scroll = level_cursor;
                    }
                }
                if (inp.k_down & KEY_DDOWN) != 0 && level_cursor + 1 < ui::LEVEL_CATALOG.len() {
                    level_cursor += 1;
                    if level_cursor >= level_scroll + ui::LEVEL_ROWS_VISIBLE {
                        level_scroll = level_cursor + 1 - ui::LEVEL_ROWS_VISIBLE;
                    }
                }
                if (inp.k_down & KEY_A) != 0 {
                    load_selected = true;
                }
                if touch_tap {
                    for vis in 0..ui::LEVEL_ROWS_VISIBLE {
                        let idx = level_scroll + vis;
                        if idx < ui::LEVEL_CATALOG.len() && ui::level_row_rect(vis).contains(tx, ty) {
                            if level_cursor == idx {
                                load_selected = true;
                            } else {
                                level_cursor = idx;
                            }
                        }
                    }
                    if ui::level_scroll_up_rect().contains(tx, ty) && level_scroll > 0 {
                        level_scroll -= 1;
                    }
                    if ui::level_scroll_down_rect().contains(tx, ty)
                        && level_scroll + ui::LEVEL_ROWS_VISIBLE < ui::LEVEL_CATALOG.len()
                    {
                        level_scroll += 1;
                    }
                    if ui::level_back_rect().contains(tx, ty) {
                        go_back = true;
                    }
                    if ui::level_load_rect().contains(tx, ty) {
                        load_selected = true;
                    }
                }
                if go_back {
                    screen = if from_pause { AppScreen::Pause } else { AppScreen::Title };
                    continue;
                }
                if load_selected {
                    if let Some(root) = data_root.as_ref() {
                        let target = ui::LEVEL_CATALOG[level_cursor].path.to_string();
                        let prev_scores = session.take().map(|s| score_state::InitialState {
                            playtime: s.world.playtime,
                            frame_clock: Some(s.world.frame_clock),
                            checkpoint: s.world.checkpoint.clone(),
                            ..Default::default()
                        });
                        pica.clear_level();
                        active_level_path = target.clone();
                        session = Some(load_level_session(
                            root,
                            &target,
                            &egui_ctx,
                            &ui_assets,
                            prev_scores,
                            false,
                        )?);
                        screen = AppScreen::Gameplay;
                        hud_counter = 0;
                        last_tick = unsafe { bw3ds_system_tick() };
                        fps_window_start = last_tick;
                        fps_accum_frames = 0;
                        continue;
                    }
                }
                unsafe { bw3ds_frame_begin() };
                ui::render_level_select(&ui_assets, level_cursor, level_scroll);
                unsafe { bw3ds_frame_end() };
                last_tick = unsafe { bw3ds_system_tick() };
                continue;
            }
            AppScreen::Options { from_pause } => {
                let mut toggle_row: Option<usize> = None;
                let mut go_back = (inp.k_down & KEY_B) != 0;
                if (inp.k_down & KEY_DUP) != 0 && opt_cursor > 0 {
                    opt_cursor -= 1;
                }
                if (inp.k_down & KEY_DDOWN) != 0 && opt_cursor < 5 {
                    opt_cursor += 1;
                }
                if (inp.k_down & (KEY_A | KEY_DLEFT | KEY_DRIGHT)) != 0 {
                    if opt_cursor == 5 {
                        go_back = true;
                    } else {
                        toggle_row = Some(opt_cursor);
                    }
                }
                if touch_tap {
                    for row in 0..5 {
                        if ui::options_row_rect(row).contains(tx, ty) {
                            opt_cursor = row;
                            toggle_row = Some(row);
                        }
                    }
                    if ui::options_back_rect().contains(tx, ty) {
                        go_back = true;
                    }
                }
                if let Some(row) = toggle_row {
                    match row {
                        0 => {
                            options.depth_3d_scale = if options.depth_3d_scale < 0.1 {
                                0.5
                            } else if options.depth_3d_scale < 0.75 {
                                1.0
                            } else {
                                0.0
                            };
                        }
                        1 => options.invert_cam_y = !options.invert_cam_y,
                        2 => options.quality = options.quality.next(),
                        3 => {
                            options.audio_level = match options.audio_level {
                                0 => 5,
                                5 => 10,
                                _ => 0,
                            };
                        }
                        4 => options.show_fps = !options.show_fps,
                        _ => {}
                    }
                }
                if go_back {
                    screen = if from_pause { AppScreen::Pause } else { AppScreen::Title };
                    continue;
                }
                unsafe { bw3ds_frame_begin() };
                ui::render_options(&ui_assets, &options, opt_cursor);
                unsafe { bw3ds_frame_end() };
                last_tick = unsafe { bw3ds_system_tick() };
                continue;
            }
            AppScreen::Pause => {
                if let Some(s) = session.as_mut() {
                    let _ = s.world.audio_playback.set_game_audio(true, options.audio_level, options.audio_level);
                }
                let mut activate: Option<usize> = None;
                if (inp.k_down & (KEY_START | KEY_B)) != 0 {
                    activate = Some(0); // Resume
                }
                if (inp.k_down & KEY_DUP) != 0 && pause_cursor > 0 {
                    pause_cursor -= 1;
                }
                if (inp.k_down & KEY_DDOWN) != 0 && pause_cursor < 5 {
                    pause_cursor += 1;
                }
                if (inp.k_down & KEY_A) != 0 {
                    activate = Some(pause_cursor);
                }
                if touch_tap {
                    for (i, r) in ui::pause_menu_rects().iter().enumerate() {
                        if r.contains(tx, ty) {
                            pause_cursor = i;
                            activate = Some(i);
                        }
                    }
                }

                // Render frozen 3D view + dimmed PAUSED overlay on top, Pause Menu on bottom!
                let lvl_label = level_display_name(&active_level_path);
                unsafe { bw3ds_frame_begin() };
                pica.begin_frame();
                if let Some(s) = session.as_ref() {
                    let _ = render_3d_scene(&mut pica, &s.world.draws, &last_view, last_fov, 0.0, last_clear_rgba);
                    ui::render_pause_top_overlay(&ui_assets, 0, lvl_label);
                } else {
                    ui::render_title_top(&ui_assets, anim_time);
                }
                ui::render_pause_bottom(&ui_assets, pause_cursor);
                unsafe { bw3ds_frame_end() };

                // Autotest stage 2: capture Pause Menu, then switch to Mean Street (second level)!
                if autotest && autotest_stage == 2 {
                    autotest_frames += 1;
                    if autotest_frames == 4 {
                        dump_both_bmps("verify_04_pause");
                        perf_log_line("[3DS] AUTOTEST captured verify_04_pause -> loading MeanStreet_V3.Level");
                        autotest_stage = 3;
                        autotest_frames = 0;
                        if let Some(root) = data_root.as_ref() {
                            session = None;
                            pica.clear_level();
                            active_level_path = "Levels/MeanStreet_V3.Level".to_string();
                            session = Some(load_level_session(
                                root,
                                &active_level_path,
                                &egui_ctx,
                                &ui_assets,
                                None,
                                false,
                            )?);
                            if let Some(s) = &session {
                                perf_log_line(&format!(
                                    "[3DS] MEAN STREET LIVE! Draws={} Entities={}",
                                    s.world.draws.len(),
                                    s.world.entities.len()
                                ));
                            }
                            screen = AppScreen::Gameplay;
                            hud_counter = 0;
                            last_tick = unsafe { bw3ds_system_tick() };
                            fps_window_start = last_tick;
                            fps_accum_frames = 0;
                            continue;
                        }
                    }
                }

                if let Some(choice) = activate {
                    match choice {
                        0 => {
                            screen = AppScreen::Gameplay;
                            last_tick = unsafe { bw3ds_system_tick() };
                            fps_window_start = last_tick;
                            fps_accum_frames = 0;
                        }
                        1 => {
                            if let Some(root) = data_root.as_ref() {
                                let target = active_level_path.clone();
                                session = None;
                                pica.clear_level();
                                session = Some(load_level_session(
                                    root,
                                    &target,
                                    &egui_ctx,
                                    &ui_assets,
                                    None,
                                    false,
                                )?);
                                screen = AppScreen::Gameplay;
                                hud_counter = 0;
                                last_tick = unsafe { bw3ds_system_tick() };
                            }
                        }
                        2 => screen = AppScreen::LevelSelect { from_pause: true },
                        3 => {
                            opt_cursor = 0;
                            screen = AppScreen::Options { from_pause: true };
                        }
                        4 => {
                            session = None;
                            pica.clear_level();
                            saved_checkpoint = find_saved_checkpoint();
                            title_cursor = if saved_checkpoint.is_some() { 0 } else { 1 };
                            screen = AppScreen::Title;
                        }
                        _ => break,
                    }
                }
                last_tick = unsafe { bw3ds_system_tick() };
                continue;
            }
            AppScreen::Gameplay => {}
        }

        // ── LIVE GAMEPLAY LOOP ───────────────────────────────────────────────────
        let Some(sess) = session.as_mut() else {
            screen = AppScreen::Title;
            continue;
        };

        // START opens Graphical Pause Menu (never exits immediately!)
        if (inp.k_down & KEY_START) != 0 {
            unsafe { bw3ds_audio_silence() };
            pause_cursor = 0;
            screen = AppScreen::Pause;
            continue;
        }
        if (inp.k_down & KEY_SELECT) != 0 && (inp.k_held & (KEY_L | KEY_R)) == 0 {
            screen = AppScreen::LevelSelect { from_pause: true };
            continue;
        }

        let mut elapsed = (frame_start_tick.wrapping_sub(last_tick) as f64) / SYSCLOCK_ARM11;
        last_tick = frame_start_tick;
        // Retail Epic Mickey runs at 30 Hz (STEP = 1/30s). Cap to 1 tick/frame so 3DS never spirals.
        if !(elapsed.is_finite() && elapsed > 0.0) {
            elapsed = f64::from(STEP);
        } else if elapsed > f64::from(STEP) {
            elapsed = f64::from(STEP);
        }

        // Update FPS counter over 0.5s windows
        fps_accum_frames += 1;
        let fps_dt = (frame_start_tick.wrapping_sub(fps_window_start) as f64) / SYSCLOCK_ARM11;
        if fps_dt >= 0.5 {
            current_fps = (fps_accum_frames as f64 / fps_dt) as f32;
            fps_accum_frames = 0;
            fps_window_start = frame_start_tick;
        }

        // Auto-complete any queued Bink movie requests on 3DS so scripts never stall
        if let Some(movie_req) = sess.world.movies.take_next() {
            perf_log_line(&format!("[3DS] Auto-completed movie: {}", movie_req.filename));
            sess.world.movies.completed += 1;
            sess.world.movies.last_completed = Some(movie_req.filename.clone());
            sess.world.frame_clock.suspend_for_loading();
            skipped_movie_banner = Some((format!("Cutscene skipped: {}", movie_req.filename), 75));
        }

        // Handle interactive story dialogue on bottom screen (Touch buttons + A/B)
        let mut dialogue_active = false;
        let mut dialogue_info: Option<(String, String, bool, usize)> = None;
        if let Some((dlg, interactive)) = sess.world.story_runtime.presented_dialogue() {
            dialogue_active = interactive;
            let choices = dlg.choices.len();
            dialogue_info = Some((dlg.speaker.clone(), dlg.text.clone(), interactive, choices));
            if interactive {
                let mut ack: Option<usize> = None;
                if choices >= 2 && (inp.k_down & KEY_B) != 0 {
                    ack = Some(1);
                } else if (inp.k_down & (KEY_A | KEY_X)) != 0 {
                    ack = Some(0);
                } else if touch_tap {
                    if choices >= 2 {
                        if ui::dialogue_choice_rect(0, 2).contains(tx, ty) {
                            ack = Some(0);
                        } else if ui::dialogue_choice_rect(1, 2).contains(tx, ty) {
                            ack = Some(1);
                        }
                    } else if ui::dialogue_choice_rect(0, 1).contains(tx, ty) {
                        ack = Some(0);
                    }
                }
                if let Some(c) = ack {
                    sess.world.acknowledge_story(c);
                }
            }
        }

        // Check bottom-screen quick-action touch buttons when dialogue is not open
        if touch_tap && !dialogue_active {
            let acts = ui::hud_action_rects();
            if acts[0].contains(tx, ty) {
                pause_cursor = 0;
                screen = AppScreen::Pause;
                continue;
            } else if acts[1].contains(tx, ty) {
                screen = AppScreen::LevelSelect { from_pause: true };
                continue;
            } else if acts[2].contains(tx, ty) {
                sess.spin_pending = true;
            } else if acts[3].contains(tx, ty) {
                sess.controller.request_camera_recenter();
            } else if acts[4].contains(tx, ty) {
                sess.aim_norm = [0.5, 0.5];
            }
        }

        // Check if Lua scripts / projector triggers requested a real level transition!
        if let Some((next_level, _)) = sess.world.level_transition.take() {
            perf_log_line(&format!("[3DS] Level transition -> {next_level}"));
            let transferred = level_session::Session::capture(&mut sess.world).ok();
            let scores = score_state::InitialState {
                session: transferred,
                resume: None,
                playstyle_points: sess.world.playstyle_points,
                playthrough: sess.world.playthrough,
                playtime: sess.world.playtime,
                checkpoint: sess.world.checkpoint.clone(),
                frame_clock: Some(sess.world.frame_clock),
            };
            session = None;
            pica.clear_level();
            if let Some(root) = data_root.as_ref() {
                active_level_path = next_level.clone();
                session = Some(load_level_session(
                    root,
                    &next_level,
                    &egui_ctx,
                    &ui_assets,
                    Some(scores),
                    false,
                )?);
                hud_counter = 0;
                last_tick = unsafe { bw3ds_system_tick() };
                fps_window_start = last_tick;
                fps_accum_frames = 0;
            }
            continue;
        }

        // Map 3DS Circle Pad (radial full-run normalization!), C-Stick, D-Pad, Buttons & Touch Aim Pad -> Real Engine Input
        let cstick_dz = |v: i16| -> f32 {
            let f = (v as f32 / 140.0).clamp(-1.0, 1.0);
            if f.abs() < 0.14 { 0.0 } else { f }
        };
        let input_blocked = dialogue_active;
        let [move_x, move_y] = if input_blocked {
            [0.0, 0.0]
        } else {
            normalize_circle_pad(inp.cpad_x, inp.cpad_y)
        };
        let mut cam_x = cstick_dz(inp.cstick_x);
        let mut cam_y = cstick_dz(inp.cstick_y);
        if !input_blocked {
            if (inp.k_held & KEY_DLEFT) != 0 { cam_x -= 0.85; }
            if (inp.k_held & KEY_DRIGHT) != 0 { cam_x += 0.85; }
            if (inp.k_held & KEY_DUP) != 0 { cam_y += 0.65; }
            if (inp.k_held & KEY_DDOWN) != 0 { cam_y -= 0.65; }
        }
        if options.invert_cam_y {
            cam_y = -cam_y;
        }
        let aim_pad = ui::hud_aim_pad_rect();
        let touching_aim_pad = inp.touching != 0 && !input_blocked && aim_pad.contains(tx, ty);
        if touching_aim_pad {
            sess.aim_norm = [
                ((tx - aim_pad.x) / aim_pad.w).clamp(0.05, 0.95),
                ((ty - aim_pad.y) / aim_pad.h).clamp(0.05, 0.95),
            ];
        }
        if (inp.k_down & KEY_Y) != 0 && !input_blocked {
            sess.spin_pending = true;
        }
        if (inp.k_down & KEY_X) != 0 && !input_blocked {
            sess.controller.request_camera_recenter();
        }

        let raw_requested_hose = if input_blocked {
            None
        } else if (inp.k_held & (KEY_R | KEY_ZR)) != 0 {
            Some(0usize)
        } else if (inp.k_held & (KEY_L | KEY_ZL)) != 0 {
            Some(1usize)
        } else {
            None
        };

        let ctrl_input = controller::Input {
            movement: [move_x, move_y],
            camera_stick: [cam_x, cam_y],
            camera_delta: [0.0, 0.0],
            jump_pressed: !input_blocked && (inp.k_down & KEY_B) != 0,
            jump_held: !input_blocked && (inp.k_held & KEY_B) != 0,
        };

        let sim_start = unsafe { bw3ds_system_tick() };
        let LiveSession {
            world,
            cached_draw_count,
            skybox_entities,
            cached_entity_count,
            player_draw_mask,
            controller,
            authored_preview,
            ear_pose,
            player_skin_frame,
            hose_active,
            hose_phase,
            hose_clock,
            hose_emitters,
            brush_action_respawns,
            ink_hold,
            blast_cooldown,
            spin_pending,
            camera_yaw,
            camera_pitch,
            zoom,
            aim_norm,
            gpu_preuploaded,
        } = sess;

        if !*gpu_preuploaded {
            pica.preupload_and_free_static_cpu(world);
            *gpu_preuploaded = true;
        }

        let aim_size = [400u32, 240u32];
        let aim_pixel = [(aim_norm[0] * 400.0) as i32, (aim_norm[1] * 240.0) as i32];
        let mut requested_hose: Option<usize> = None;

        let mut cached_player_pose: Option<Vec<[f32; 16]>> = None;
        let mut t_phys = 0u64;
        let mut t_ai = 0u64;
        let mut t_trig = 0u64;
        let mut t_scnmot = 0u64;
        let mut t_amod = 0u64;
        let mut t_pctrl = 0u64;
        let mut t_brush = 0u64;
        let mut frame_ticks_ran = 0u32;

        if let Err(err) = controller.advance_with_tick_phases_and_camera(
            world,
            |w| &w.collision,
            elapsed,
            true,
            ctrl_input,
            |w| w.published_camera_frame().map(|f| f.map(|f| f.direction)),
            |phase, player, tick, c_yaw, c_pitch, world| -> Result<()> {
                if phase == controller::TickPhase::SimulatePhysics {
                    let s0 = unsafe { bw3ds_system_tick() };
                    world.advance_player_physics(player, STEP)?;
                    t_phys += unsafe { bw3ds_system_tick() }.wrapping_sub(s0);
                    return Ok(());
                }
                if phase == controller::TickPhase::BeforeMovement {
                    frame_ticks_ran += 1;
                    world.with_live_player(player, |w| w.prepare_gameplay_scene_requests())?;
                    let s0 = unsafe { bw3ds_system_tick() };
                    world.advance_spline_followers(STEP)?;
                    world.with_live_player(player, |w| w.advance_combat_ai(STEP))?;
                    let s1 = unsafe { bw3ds_system_tick() };
                    t_ai += s1.wrapping_sub(s0);
                    let trig_pos = player.position;
                    world.with_live_player(player, |w| w.advance_triggers(trig_pos, STEP))?;
                    world.advance_counter_states()?;
                    let s2 = unsafe { bw3ds_system_tick() };
                    t_trig += s2.wrapping_sub(s1);
                    if let Some(spawn) = world.player_spawn.override_transform {
                        player.spawn = spawn.position;
                    }
                    let dead = world
                        .runtime_health
                        .get(&world.player_entity)
                        .is_some_and(|s| s.health <= 0);
                    let authored_death = dead && world.player_checkpoint_death_available();
                    if dead && !authored_death {
                        player.respawn();
                        if let Some(authored) = world.authored_health.get(&world.player_entity) {
                            let restored = health::Runtime::new(authored);
                            world.runtime_health.insert(world.player_entity, restored);
                        }
                    }
                    world.prepare_side_scroller(player);
                    player.script_input_restricted = authored_death
                        || world.cutscene_input.restricted
                        || world
                            .player_physics
                            .as_ref()
                            .is_some_and(|b| b.suspended_motion.is_some());
                    if player.script_input_restricted {
                        *spin_pending = false;
                    }
                    let s3 = unsafe { bw3ds_system_tick() };
                    if (tick % 3) == 0 {
                        world.advance_pressure_plates(player, STEP * 3.0)?;
                    }
                    world.prepare_scene_motion(STEP)?;
                    t_scnmot += unsafe { bw3ds_system_tick() }.wrapping_sub(s3);

                    for cd in blast_cooldown.iter_mut() {
                        if *cd > 0.0 {
                            *cd = (*cd - STEP).max(0.0);
                        }
                    }
                    let allowed_ink = raw_requested_hose.filter(|_| {
                        !player.script_input_restricted
                            && !world.side_scroll_disables("SideScrollDisablePaint")
                    });
                    let mut tap_ink: Option<usize> = None;
                    requested_hose = match allowed_ink {
                        Some(ink) => {
                            let channel = if ink == 0 { brush::Ink::Paint } else { brush::Ink::Thinner };
                            let held_t = match *ink_hold {
                                Some((prev, t)) if prev == ink => {
                                    let next = t + STEP;
                                    *ink_hold = Some((ink, next));
                                    next
                                }
                                _ => {
                                    *ink_hold = Some((ink, 0.0));
                                    0.0
                                }
                            };
                            if held_t >= 0.16 && world.player_ability_enabled("Brush", channel)? {
                                Some(ink)
                            } else {
                                None
                            }
                        }
                        None => {
                            if let Some((ink, held_t)) = ink_hold.take() {
                                if held_t <= 0.25 && !*hose_active {
                                    tap_ink = Some(ink);
                                }
                            }
                            None
                        }
                    };
                    if let Some(ink) = tap_ink {
                        let channel = if ink == 0 { brush::Ink::Paint } else { brush::Ink::Thinner };
                        if blast_cooldown[ink] <= 0.0
                            && world.player_ability_enabled("Brush", channel).unwrap_or(false)
                        {
                            let cost = world
                                .report
                                .brush_settings
                                .as_ref()
                                .and_then(|s| {
                                    s.value(channel, "BlastCost", 0, ability_value::NEUTRAL_PLAYSTYLE).ok()
                                })
                                .unwrap_or(1.5);
                            if world.ammo.available(ink) >= cost {
                                let _ = world.ammo.change(ink, -cost, &mut |_, _, _| Ok(()));
                                blast_cooldown[ink] = 0.55;
                                let (sy, cy) = player.yaw.sin_cos();
                                let fwd = [sy, 0.0, cy];
                                let origin = [
                                    player.position[0] + fwd[0] * 0.65,
                                    player.position[1] + 0.85,
                                    player.position[2] + fwd[2] * 0.65,
                                ];
                                let _ = world.dispatch_blast_cone(origin, fwd, channel);
                                let _ = authored_preview
                                    .queue_named_event(&world.player_behavior, "EVENT_Start_Blast");
                            }
                        }
                    }

                    if *brush_action_respawns != player.respawns {
                        authored_preview.synchronize_player(
                            player,
                            &world.player_behavior,
                            &mut world.player_graph,
                            &mut world.player_animations,
                        )?;
                        player.end_brush_motion();
                        if let Some(previous) = hose_phase.take() {
                            *hose_clock = previous.stop_effects(true, |ink| {
                                hose_emitters[usize::from(ink == brush::Ink::Thinner)] = false;
                                Ok(())
                            })?;
                        }
                        *hose_emitters = [false; 2];
                        *hose_active = false;
                        *brush_action_respawns = player.respawns;
                    }
                    if requested_hose.is_some() != *hose_active {
                        authored_preview.brush_transition(
                            requested_hose.is_some(),
                            &world.player_behavior,
                            &mut world.player_graph,
                            &mut world.player_animations,
                        )?;
                        if requested_hose.is_some() {
                            if let Some(settings) = &world.report.brush_settings {
                                player.begin_brush_motion(settings.run_speed, settings.turn_rate)?;
                            }
                        } else {
                            player.end_brush_motion();
                        }
                        if let Some(previous) = hose_phase.take() {
                            *hose_clock = previous.stop_effects(true, |ink| {
                                hose_emitters[usize::from(ink == brush::Ink::Thinner)] = false;
                                Ok(())
                            })?;
                        }
                        *hose_phase = requested_hose.map(|ink| {
                            brush::Firing::begin(
                                if ink == 0 { brush::Ink::Paint } else { brush::Ink::Thinner },
                                std::mem::take(hose_clock),
                            )
                        });
                        *hose_emitters = [false; 2];
                        *hose_active = requested_hose.is_some();
                    }
                    world.publish_player_ground_record(player)?;
                    world.advance_player_knockback(player, STEP)?;
                    return Ok(());
                }

                // AfterMovement phase
                let am0 = unsafe { bw3ds_system_tick() };
                world.refresh_player_stairs_after_physics(player)?;
                let script_report_start = world.report.diagnostics.len();
                world.with_live_player(player, |w| w.advance_contact_stimuli(STEP))?;
                world.with_live_player(player, |w| w.advance_ai_projectile_impacts())?;
                world.advance_player_models(player, tick as f32 * STEP)?;
                let am1 = unsafe { bw3ds_system_tick() };
                t_amod += am1.wrapping_sub(am0);
                if world.recover_failed_preview_script(script_report_start) {
                    for msg in &world.report.diagnostics[script_report_start..] {
                        perf_log_line(&format!("[3DS] SCRIPT DIAG: {msg}"));
                    }
                    player.script_input_restricted = false;
                }
                if player.script_input_restricted {
                    requested_hose = None;
                    *spin_pending = false;
                }
                world.brush_runtime.recharge(&mut world.ammo)?;

                if std::mem::take(spin_pending) {
                    if world.player_ability_enabled("Spin", brush::Ink::Paint)? {
                        authored_preview.request_spin();
                    }
                }
                let downward_spray = requested_hose.is_some() && player.can_spray_below();
                authored_preview.brush_jump_transition(downward_spray, &world.player_behavior)?;
                let mut aim_target = None;
                if downward_spray {
                    authored_preview.brush_aim(&mut world.player_graph.state, -1.0, 0.0)?;
                } else if let Some(ink) = requested_hose {
                    let cam = if let Some(frame) = world.published_camera_frame()? {
                        frame.cursor_camera()
                    } else {
                        let (sy, cy) = c_yaw.sin_cos();
                        let (sp, cp) = c_pitch.sin_cos();
                        let dir = [cy * cp, sp, sy * cp];
                        let center = physics::add(player.position, [0.0, 1.0, 0.0]);
                        let dist = world.camera_preview_distance(center, dir, *zoom)?;
                        let extent = (55.0f32.to_radians() * 0.5).tan();
                        let aspect = 400.0 / 240.0;
                        cursor::Camera {
                            position: std::array::from_fn(|i| center[i] + dir[i] * dist),
                            left: [-sy, 0.0, cy],
                            up: [-cy * sp, cp, -sy * sp],
                            forward: [-cy * cp, -sp, -sy * cp],
                            viewport: cursor::Rect { left: 0.0, right: 1.0, top: 1.0, bottom: 0.0 },
                            frustum: cursor::Rect {
                                left: -extent * aspect,
                                right: extent * aspect,
                                top: extent,
                                bottom: -extent,
                            },
                            orthographic: false,
                        }
                    };
                    if let Some(ray) = cam.window_ray(aim_pixel, aim_size)? {
                        let range = world
                            .report
                            .brush_settings
                            .as_ref()
                            .and_then(|s| {
                                s.value(
                                    if ink == 0 { brush::Ink::Paint } else { brush::Ink::Thinner },
                                    "Range",
                                    0,
                                    ability_value::NEUTRAL_PLAYSTYLE,
                                )
                                .ok()
                            })
                            .unwrap_or(14.0);
                        let target = brush_preview::target(&world.collision, ray, player.position, range)?;
                        let aim = brush::target_direction(player.position, target);
                        let yaw = native_angle::atan2(aim.direction[0] as f64, aim.direction[2] as f64) as f32;
                        player.set_aim_facing_target(yaw);
                        authored_preview.brush_aim(
                            &mut world.player_graph.state,
                            aim.elevation_dot,
                            brush::aim_yaw_delta(player.yaw, yaw),
                        )?;
                        if let Some(settings) = &world.report.brush_settings {
                            aim_target = Some(settings.emission_target(target));
                        }
                    }
                }
                let pc0 = unsafe { bw3ds_system_tick() };
                world.player_controller_tick(authored_preview, player)?;
                world.export_player_animation_frames(std::mem::take(
                    &mut authored_preview.playback.emitted_frames,
                ))?;
                world.synchronize_player_knockback(player);
                world.entities[world.player_entity].set_controller_pose(player.position, player.yaw);
                if (tick & 1) == 0 {
                    world.update_skeletal_children(Some(&authored_preview.playback.pose))?;
                }
                for _ in 0..std::mem::take(&mut authored_preview.pending_combat_queries) {
                    world.dispatch_live_spin(&mut authored_preview.spin_hits)?;
                }
                let pc1 = unsafe { bw3ds_system_tick() };
                t_pctrl += pc1.wrapping_sub(pc0);
                let actor = world.entities[world.player_entity]
                    .controller_matrix(player.position, player.yaw);
                let _ = ear_pose.animation_events(
                    &world.player_behavior,
                    &authored_preview.delivered_events,
                );
                if let Some(ear_settings) = world.report.ear_settings.as_ref() {
                    let ear_cam = if let Ok(Some(frame)) = world.published_camera_frame() {
                        frame.ear_camera()
                    } else {
                        let (sy, cy) = c_yaw.sin_cos();
                        let (sp, cp) = c_pitch.sin_cos();
                        let dir = [cy * cp, sp, sy * cp];
                        let target = physics::add(player.position, [0.0, 1.0, 0.0]);
                        // Avoid duplicate Box3D camera raycast; ear billboarding uses camera ray direction!
                        let dist = *zoom;
                        ears::EarTransform {
                            rotation: [
                                [-sy, -cy * sp, -cy * cp],
                                [0.0, cp, -sp],
                                [cy, -sy * sp, -sy * cp],
                            ],
                            position: std::array::from_fn(|i| target[i] + dir[i] * dist),
                        }
                    };
                    let _ = ear_pose.update(ear_settings, &authored_preview.pose, actor, ear_cam);
                }
                let pose = skin::model_pose(&authored_preview.pose, &ear_pose.overrides)?;
                let origin = world.brush.emitter_position(&pose, actor, player.position)?;
                cached_player_pose = Some(pose);
                if let Some(ink) = requested_hose.filter(|_| downward_spray) {
                    let channel = if ink == 0 { brush::Ink::Paint } else { brush::Ink::Thinner };
                    let range = world
                        .report
                        .brush_settings
                        .as_ref()
                        .and_then(|s| s.value(channel, "Range", 0, ability_value::NEUTRAL_PLAYSTYLE).ok())
                        .unwrap_or(14.0);
                    aim_target = Some([origin[0], origin[1] - range, origin[2]]);
                }
                let direction = aim_target
                    .map(|p| brush::target_direction(origin, p).direction)
                    .unwrap_or([player.yaw.sin(), 0.0, player.yaw.cos()]);
                let mut funded_hose = None;
                if let (Some(phase), Some(ink)) = (hose_phase.as_mut(), requested_hose) {
                    if let Some(target) = aim_target {
                        if let Some(settings) = &world.report.brush_settings {
                            let channel = if ink == 0 { brush::Ink::Paint } else { brush::Ink::Thinner };
                            let cost = settings
                                .value(channel, "Cost", 0, ability_value::NEUTRAL_PLAYSTYLE)
                                .unwrap_or(1.0);
                            let mut effects = brush_runtime::Effects {
                                runtime: &mut world.brush_runtime,
                                emitters: hose_emitters,
                                projectiles: &mut world.projectile_preview,
                                report: &world.report,
                                owner: world.player_entity as u64,
                                origin,
                                target,
                            };
                            if let Ok(firing) = phase.update(
                                channel,
                                true,
                                STEP,
                                settings.projectile_interval,
                                settings.burst,
                                cost,
                                &mut brush::AmmoFiringHost {
                                    ammo: &mut world.ammo,
                                    effects: &mut effects,
                                },
                            ) {
                                if firing.debit.is_some() {
                                    funded_hose = Some(usize::from(channel == brush::Ink::Thinner));
                                }
                            }
                        }
                    }
                }
                let _ = world.advance_brush_projectiles(STEP);
                for index in 0..world.projectile_preview.step_contacts.len() {
                    let contact = world.projectile_preview.step_contacts[index].clone();
                    let _ = world.dispatch_brush_contact(&contact, player.position);
                }
                for (index, hose) in world.brush.hoses.iter_mut().enumerate() {
                    let _ = hose.advance(
                        STEP,
                        hose_emitters[index] && funded_hose == Some(index),
                        origin,
                        direction,
                    );
                }
                if let Err(err) = world.advance_jigsaw_effects(STEP) {
                    perf_log_line(&format!("[3DS] jigsaw err: {err:#}"));
                }
                t_brush += unsafe { bw3ds_system_tick() }.wrapping_sub(pc1);
                Ok(())
            },
        ) {
            perf_log_line(&format!("[3DS] SIM ERR tick={}: {err:?}", controller.ticks));
        }

        world.entities[world.player_entity]
            .set_controller_pose(controller.player.position, controller.player.yaw);
        let _ = world.advance_screen_fade_frame();
        let sim_end = unsafe { bw3ds_system_tick() };

        // ── Zero-Clone Per-Frame Draw Preparation ────────────────────────────────
        *camera_yaw = controller.camera_yaw;
        *camera_pitch = controller.camera_pitch;
        let shake = world.script_feedback.angles();
        let cam_yaw = *camera_yaw + shake[0];
        let cam_pitch = *camera_pitch + shake[1];
        let (sy, cy) = cam_yaw.sin_cos();
        let (sp, cp) = cam_pitch.sin_cos();
        let cam_dir = [cy * cp, sp, sy * cp];
        let cam_target = physics::add(controller.player.position, [0.0, 1.0, 0.0]);

        let (eye, view, fov_deg, cam_fwd, cam_up) = if let Ok(Some(frame)) = world.published_camera_frame() {
            (frame.eye, frame.view(), 55.0f32, frame.direction, frame.up)
        } else {
            let dist = world
                .camera_preview_distance(cam_target, cam_dir, *zoom)
                .unwrap_or(*zoom);
            let eye = std::array::from_fn(|i| cam_target[i] + cam_dir[i] * dist);
            let view = viewport3d::look_at_matrix(eye, cam_target, [0.0, 1.0, 0.0]);
            let fwd = [-cam_dir[0], -cam_dir[1], -cam_dir[2]];
            (eye, view, 55.0f32, fwd, [0.0, 1.0, 0.0])
        };
        last_view = view;
        last_fov = fov_deg;

        // Tick 3DS Hardware Audio (NDSP / CSND synchronous main-thread mixer)
        let audio_start = unsafe { bw3ds_system_tick() };
        if (hud_counter % 6) == 0 {
            let _ = world.update_audio_view(eye, cam_fwd, cam_up);
            let _ = world.update_automatic_music(world.frame_clock.clock.scaled_seconds);
            let muted = options.audio_level <= 0;
            let _ = world.audio_playback.set_game_audio(muted, options.audio_level, options.audio_level);
            if let Err(err) = world.audio_playback.poll_with_random(&mut || world.game_random.draw() as u16) {
                if hud_counter < 6 {
                    perf_log_line(&format!("[3DS] Audio poll note: {err:#}"));
                }
            }
        }
        let _ = world.audio_playback.pump_horizon_audio();

        let p0 = unsafe { bw3ds_system_tick() };
        let audio_end = p0;
        let prep_start = p0;
        let orig_draw_count = world.draws.len();
        if orig_draw_count != *cached_draw_count {
            *cached_draw_count = orig_draw_count;
            player_draw_mask.clear();
            player_draw_mask.resize(orig_draw_count, false);
            for &pi in &world.player_draws {
                if pi < player_draw_mask.len() {
                    player_draw_mask[pi] = true;
                }
            }
        }
        if world.entities.len() != *cached_entity_count {
            skybox_entities.clear();
            for (i, e) in world.entities.iter().enumerate() {
                if e.components.iter().any(|c| c.class_name == "SkyboxComponent") {
                    skybox_entities.push(i);
                }
            }
            *cached_entity_count = world.entities.len();
        }
        // Take ownership of world.draws in-place for this frame (ZERO cloning -> saves 10-15 MiB on Mean Street!)
        let mut owned_draws = std::mem::take(&mut world.draws);
        let frame_draws = &mut owned_draws;
        let p1 = unsafe { bw3ds_system_tick() };
        let t_copy = p1.wrapping_sub(p0);

        let player_matrix = world.entities[world.player_entity]
            .controller_matrix(controller.player.position, controller.player.yaw);
        for &i in &world.player_draws {
            if let Some(d) = frame_draws.get_mut(i) {
                d.trans_mat = player_matrix;
            }
        }
        let billboard_right = [sy, 0.0, -cy];
        let billboard_up = [-cy * sp, cp, -sy * sp];
        let pose_res = match cached_player_pose {
            Some(p) => Ok(p),
            None => skin::model_pose(&authored_preview.pose, &ear_pose.overrides),
        };
        if let Ok(pose) = pose_res {
            // Always reskin Mickey at full 30 Hz so run/jump/spin animations are silky smooth!
            let allow_reskin = true;
            let _ = player_skin_frame.apply_with_reskin(world, &pose, frame_draws, allow_reskin);
            if !world.hidden_entities.contains(&world.player_entity) {
                if let Some(&first_p) = world.player_draws.first() {
                    let actor = frame_draws[first_p].trans_mat;
                    let canonical = matches!(
                        world.child_entity_by_name(world.player_entity, "magicbrush"),
                        Ok(Some(child)) if !world.entities[child].draws.is_empty()
                    );
                    if !canonical {
                        let _ = world.brush.append(&pose, actor, frame_draws);
                    }
                    if let Some(ribbon) = &world.spin_ribbon {
                        let _ = ribbon.append(billboard_right, billboard_up, frame_draws);
                    }
                    for hose in &world.brush.hoses {
                        let _ = hose.append(billboard_right, billboard_up, frame_draws);
                    }
                }
            }
        }
        // Save base trans_mats for animated actors/models before apply_model_geometry mutates them in-place
        // (avoids cloning 1700+ GpuDrawCommands while preventing cumulative delta multiplication!).
        let mut anim_saved_mats: Vec<(usize, [f32; 16])> = Vec::with_capacity(64);
        for &entity in world.model_animation.keys().chain(world.actors.keys()) {
            if let Some(ent) = world.entities.get(entity) {
                for &idx in ent.mesh_draws.values().flatten() {
                    if let Some(d) = frame_draws.get(idx) {
                        anim_saved_mats.push((idx, d.trans_mat));
                    }
                }
            }
        }
        let p2 = unsafe { bw3ds_system_tick() };
        let t_pskin = p2.wrapping_sub(p1);
        let _ = world.apply_model_geometry(frame_draws);
        let p3 = unsafe { bw3ds_system_tick() };
        let t_mgeo = p3.wrapping_sub(p2);

        let mut skybox_saved: Vec<(usize, [f32; 3])> = Vec::new();
        for &owner in skybox_entities.iter() {
            if let Some(entity) = world.entities.get(owner) {
                if !world.removed_entities.contains(&owner) && world.entity_scene_active(owner) {
                    for index in entity.draws.clone() {
                        if let Some(d) = frame_draws.get_mut(index) {
                            skybox_saved.push((index, [d.trans_mat[12], d.trans_mat[13], d.trans_mat[14]]));
                            d.skybox = true;
                            for axis in 0..3 {
                                d.trans_mat[12 + axis] += eye[axis] - entity.transform[12 + axis];
                            }
                        }
                    }
                }
            }
        }
        let _ = world.apply_model_constant_colors(frame_draws);
        let p4 = unsafe { bw3ds_system_tick() };
        let t_mcam = p4.wrapping_sub(p3);

        // ── Frustum Culling, Pass Classification & Texture Batching ──────────────
        let frustum = Frustum::from_view_proj(fov_deg, 400.0 / 240.0, 0.35, 350.0, &view);
        pica.sky_queue.clear();
        pica.opaque_queue.clear();
        pica.cutout_queue.clear();
        pica.trans_queue.clear();

        let lod_scale = options.quality.lod_scale();
        let has_hidden_jigsaw = !world.hidden_jigsaw_draws.is_empty();
        let has_hidden_entity = !world.hidden_entity_draws.is_empty();
        let has_removed = !world.removed_draws.is_empty();
        let has_culled = !world.level_streams.culled_draws.is_empty();
        let has_sketches = !world.sketch_draws.is_empty();

        for (idx, draw) in frame_draws.iter().enumerate() {
            if draw.projected_shadow {
                continue;
            }
            let has_gpu_mesh = pica
                .meshes
                .get(idx)
                .and_then(|m| m.as_ref())
                .is_some_and(|m| m.cpu_released);
            if !has_gpu_mesh && (draw.indices.len() < 3 || draw.v_data.len() < 12) {
                continue;
            }

            let is_player = idx >= orig_draw_count || player_draw_mask.get(idx).copied().unwrap_or(false);
            let meta = if idx < orig_draw_count {
                if let Some(Some(m)) = pica.metas.get(idx) {
                    if m.tex_released && draw.tex_bytes.is_none() {
                        *m
                    } else {
                        pica.meta_for(idx, draw)
                    }
                } else {
                    pica.meta_for(idx, draw)
                }
            } else {
                pica.compute_meta(draw)
            };
            if meta.hidden_surface {
                continue;
            }

            let moved = (draw.trans_mat[12] - meta.cached_pos[0]).abs() > 1e-4
                || (draw.trans_mat[13] - meta.cached_pos[1]).abs() > 1e-4
                || (draw.trans_mat[14] - meta.cached_pos[2]).abs() > 1e-4;

            // Reject by cheap sphere distance & frustum BEFORE HashSet lookups!
            if !draw.skybox && !is_player {
                let (w_center, w_radius) = if !moved {
                    (meta.cached_w_center, meta.cached_w_radius)
                } else {
                    world_sphere_from_aabb(draw.aabb_min, draw.aabb_max, &draw.trans_mat)
                };
                if w_radius.is_finite() && w_center[0].is_finite() {
                    let dx = w_center[0] - eye[0];
                    let dy = w_center[1] - eye[1];
                    let dz = w_center[2] - eye[2];
                    let dist_sq = dx * dx + dy * dy + dz * dz;
                    // Generous building/street draw distances with lean micro-clutter culling
                    let max_d = if w_radius >= 8.0 {
                        w_radius + 95.0 * lod_scale
                    } else if w_radius >= 2.0 {
                        w_radius + 42.0 * lod_scale
                    } else if w_radius >= 0.8 {
                        w_radius + 22.0 * lod_scale
                    } else if w_radius >= 0.3 {
                        w_radius + 14.0 * lod_scale
                    } else {
                        w_radius + 10.0 * lod_scale
                    };
                    if dist_sq > max_d * max_d {
                        continue;
                    }
                    if !frustum.contains_sphere(w_center, w_radius + 0.4) {
                        continue;
                    }
                }
            }

            if idx < orig_draw_count
                && ((has_hidden_jigsaw && world.hidden_jigsaw_draws.contains(&idx))
                    || (has_hidden_entity && world.hidden_entity_draws.contains(&idx))
                    || (has_removed && world.removed_draws.contains(&idx))
                    || (has_culled && world.level_streams.culled_draws.contains(&idx)))
            {
                continue;
            }

            let is_sketch = has_sketches && idx < orig_draw_count && world.sketch_draws.contains(&idx);
            let mode = if is_sketch || draw.color[3] < 0.99 || draw.material.is_none() {
                if meta.base_mode == 3 { 3 } else { 2 }
            } else {
                meta.base_mode
            };

            let det_neg = if !moved { meta.cached_det_neg } else { mat3_det(&draw.trans_mat) < 0.0 };
            let cull_mode = if mode == 2 || mode == 3 || draw.skybox || draw.material.is_none() {
                0
            } else {
                match meta.stencil_cull {
                    0 => 0,
                    1 => if det_neg { 2 } else { 1 },
                    _ => if det_neg { 1 } else { 2 },
                }
            };

            let tint = if is_sketch {
                [0.35, 0.85, 1.0, 0.50]
            } else if mode == 0 || mode == 1 {
                [draw.color[0], draw.color[1], draw.color[2], 1.0]
            } else {
                draw.color
            };

            let uv_sb = draw
                .uv_transform
                .and_then(|t| t.matrix())
                .map(|m| [m[0], m[4], m[6], m[7]])
                .unwrap_or([1.0, 1.0, 0.0, 0.0]);

            let (light_amb, light_diff) = if meta.baked || draw.skybox || draw.material.is_none() {
                (1.0, 0.0)
            } else {
                (0.65, 0.35)
            };

            let q = QueuedDraw {
                draw_idx: idx,
                tex_handle: meta.tex_handle,
                mode,
                alpha_ref: meta.alpha_ref,
                cull_mode,
                is_dynamic: is_player,
                is_identity: if !moved { meta.cached_is_identity } else { is_identity_matrix(&draw.trans_mat) },
                modulates_vcol: meta.modulates_vcol,
                light_amb,
                light_diff,
                tint,
                uv_sb,
            };

            if draw.skybox {
                pica.sky_queue.push(q);
            } else if mode == 0 {
                pica.opaque_queue.push(q);
            } else if mode == 1 || mode == 4 {
                pica.cutout_queue.push(q);
            } else {
                pica.trans_queue.push(q);
            }
        }

        pica.opaque_queue.sort_unstable_by_key(|q| (q.tex_handle, q.draw_idx));
        pica.cutout_queue.sort_unstable_by_key(|q| (q.mode, q.tex_handle, q.alpha_ref));

        let prep_end = unsafe { bw3ds_system_tick() };
        let t_cull = prep_end.wrapping_sub(p4);

        // ── Render 3D Top Screen + 2D Overlays + Graphical Bottom Touch HUD ──────
        let vsync_start = prep_end;
        let iod = inp.slider_3d * 0.18 * options.depth_3d_scale;
        let clear_rgba = 0x182238FFu32;
        last_clear_rgba = clear_rgba;

        unsafe { bw3ds_frame_begin() };
        let gsub_start = unsafe { bw3ds_system_tick() };
        pica.begin_frame();

        let (frame_calls, frame_tris) =
            render_3d_scene(&mut pica, frame_draws, &view, fov_deg, iod, clear_rgba);

        // Restore world.draws in-place (drop transient brush/ribbon draws + restore skybox & animated mats)
        for (idx, mat) in anim_saved_mats.into_iter().rev() {
            if let Some(d) = owned_draws.get_mut(idx) {
                d.trans_mat = mat;
            }
        }
        for (idx, pos) in skybox_saved {
            if let Some(d) = owned_draws.get_mut(idx) {
                d.trans_mat[12] = pos[0];
                d.trans_mat[13] = pos[1];
                d.trans_mat[14] = pos[2];
            }
        }
        owned_draws.truncate(orig_draw_count);
        world.draws = owned_draws;

        let ui_start = unsafe { bw3ds_system_tick() };
        let fade_opacity = world.screen_fade.opacity.clamp(0.0, 1.0);
        let show_reticle = raw_requested_hose.is_some() || touching_aim_pad;
        let movie_banner_str = skipped_movie_banner.as_ref().map(|(s, _)| s.as_str());
        let eyes = if iod > 0.005 { 2 } else { 1 };
        for eye_idx in 0..eyes {
            ui::render_top_gameplay_overlay(
                &ui_assets,
                eye_idx,
                fade_opacity,
                *aim_norm,
                show_reticle,
                raw_requested_hose,
                options.show_fps,
                current_fps,
                movie_banner_str,
            );
        }

        if (hud_counter % 6) == 0 || cached_hud_snap.is_none() {
            cached_hud_snap = Some(native_ui::em1_snapshot(world));
        }
        let snap = cached_hud_snap.as_ref().unwrap();
        let hud_data = ui::HudData {
            hp: snap.health.round() as i32,
            max_hp: snap.max_health.round() as i32,
            paint: snap.paint,
            paint_max: snap.paint_max,
            thinner: snap.thinner,
            thinner_max: snap.thinner_max,
            e_tickets: snap.e_tickets,
            level_name: level_display_name(&active_level_path),
            fps: current_fps,
            show_fps: options.show_fps,
            aim_norm: *aim_norm,
            aiming: touching_aim_pad,
            active_ink: raw_requested_hose,
            dialogue: dialogue_info
                .as_ref()
                .map(|(sp, tx, i, c)| (sp.as_str(), tx.as_str(), *i, *c)),
        };
        ui::render_bottom_gameplay_hud(&ui_assets, &hud_data);

        unsafe { bw3ds_frame_end() };
        let frame_end = unsafe { bw3ds_system_tick() };

        last_drawn_calls = frame_calls;
        last_drawn_tris = frame_tris;

        if let Some((_, ttl)) = &mut skipped_movie_banner {
            if *ttl > 0 {
                *ttl -= 1;
            } else {
                skipped_movie_banner = None;
            }
        }

        // Autotest verification capture stages during live gameplay!
        if autotest {
            if autotest_stage == 1 && hud_counter == 180 {
                dump_both_bmps("verify_03_gv_gameplay");
                perf_log_line("[3DS] AUTOTEST captured verify_03_gv_gameplay -> opening Pause Menu");
                autotest_stage = 2;
                autotest_frames = 0;
                pause_cursor = 0;
                screen = AppScreen::Pause;
            } else if autotest_stage == 3 && hud_counter == 120 {
                dump_both_bmps("verify_05_meanstreet");
                perf_log_line("[3DS] AUTOTEST captured verify_05_meanstreet -> ALL 5 CAPTURES COMPLETE!");
                autotest_stage = 4;
            }
        }

        hud_counter = hud_counter.wrapping_add(1);
        prof_frames += 1;
        prof_sim += sim_end.wrapping_sub(sim_start);
        prof_audio += audio_end.wrapping_sub(audio_start);
        prof_prep += prep_end.wrapping_sub(prep_start);
        prof_vsync += gsub_start.wrapping_sub(vsync_start);
        prof_gsub += ui_start.wrapping_sub(gsub_start);
        prof_ui += frame_end.wrapping_sub(ui_start);
        prof_buckets[0] += t_phys;
        prof_buckets[1] += t_ai;
        prof_buckets[2] += t_trig;
        prof_buckets[3] += t_scnmot;
        prof_buckets[4] += t_amod;
        prof_buckets[5] += t_pctrl;
        prof_buckets[6] += t_brush;
        prof_buckets[7] += t_copy;
        prof_buckets[8] += t_pskin;
        prof_buckets[9] += t_mgeo;
        prof_buckets[10] += t_mcam;
        prof_buckets[11] += t_cull;

        if autotest && hud_counter % 60 == 1 && prof_frames > 0 {
            let mut app_mb = 0u32;
            let mut lin_mb = 0u32;
            unsafe { bw3ds_ram_free(&mut app_mb, &mut lin_mb) };
            let inv = 1000.0 / (SYSCLOCK_ARM11 * prof_frames as f64);
            let am_sub = take_am_prof();
            perf_log_line(&format!(
                "[3DS] tick={} n={} fps={:.1} sim={:.1}ms(ph={:.1} ai={:.1} tr={:.1} sm={:.1} am={:.1}[{:.1}/{:.1}/{:.1}/{:.1}/{:.1}/{:.1}] pc={:.1} br={:.1}) au={:.1}ms prep={:.1}ms(cp={:.1} ps={:.1} mg={:.1} mc={:.1} cu={:.1}) sub={:.1}ms ui={:.1}ms vsync={:.1}ms dc={}/{} tris={} lin={}M",
                controller.ticks,
                frame_ticks_ran,
                current_fps,
                prof_sim as f64 * inv,
                prof_buckets[0] as f64 * inv,
                prof_buckets[1] as f64 * inv,
                prof_buckets[2] as f64 * inv,
                prof_buckets[3] as f64 * inv,
                prof_buckets[4] as f64 * inv,
                am_sub[0] as f64 * inv,
                am_sub[1] as f64 * inv,
                am_sub[2] as f64 * inv,
                am_sub[3] as f64 * inv,
                am_sub[4] as f64 * inv,
                am_sub[5] as f64 * inv,
                prof_buckets[5] as f64 * inv,
                prof_buckets[6] as f64 * inv,
                prof_audio as f64 * inv,
                prof_prep as f64 * inv,
                prof_buckets[7] as f64 * inv,
                prof_buckets[8] as f64 * inv,
                prof_buckets[9] as f64 * inv,
                prof_buckets[10] as f64 * inv,
                prof_buckets[11] as f64 * inv,
                prof_gsub as f64 * inv,
                prof_ui as f64 * inv,
                prof_vsync as f64 * inv,
                last_drawn_calls,
                world.draws.len(),
                last_drawn_tris,
                lin_mb,
            ));
            prof_frames = 0;
            prof_sim = 0;
            prof_audio = 0;
            prof_prep = 0;
            prof_vsync = 0;
            prof_gsub = 0;
            prof_ui = 0;
            prof_buckets = [0; 12];
        }
    }

    Ok(())
}
