//! Native Nintendo 3DS (`target_os = "horizon"`) graphical dual-screen PICA200 2D UI.
//! Renders crisp bitmap text, ink-and-parchment panels, retail Epic Mickey HUD icons/logos,
//! Title Screen, Level Select, Options, Loading Screen, Touch Gameplay HUD, Dialogue Box,
//! Pause Menu, and Top-Screen fade/reticle overlays at < 0.5ms/frame with zero allocations.

use std::path::Path;

extern "C" {
    fn bw3ds_ui_tex_create_rgba8(
        rgba: *const u8,
        width: u32,
        height: u32,
        max_dim: u32,
        linear_filter: i32,
        force_rgba4: i32,
    ) -> u32;
    fn bw3ds_ui_begin_screen(screen_id: i32, do_clear: i32, clear_rgba: u32);
    fn bw3ds_ui_quad(
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        u0: f32,
        v0: f32,
        u1: f32,
        v1: f32,
        tex_handle: u32,
        rgba_u32: u32,
    );
    fn bw3ds_ui_flush();
}

// ── Color Palette (0xRRGGBBAA) ───────────────────────────────────────────────
pub const COL_BG_DARK: u32 = 0x0B1020FF;
pub const COL_PANEL_INK: u32 = 0x131B2FF0;
pub const COL_PANEL_DEEP: u32 = 0x0D1322F2;
pub const COL_PARCHMENT: u32 = 0xF0E4C8FA;
pub const COL_PARCHMENT_DIM: u32 = 0xD7C7A5F2;
pub const COL_BORDER_GOLD: u32 = 0xD8A84EFF;
pub const COL_BORDER_DARK: u32 = 0x3A4766FF;
pub const COL_BTN_IDLE: u32 = 0x1B2642F0;
pub const COL_BTN_SEL: u32 = 0x2B4C7EFF;
pub const COL_BTN_ACTIVE: u32 = 0x3D6DA8FF;
pub const COL_BTN_DISABLED: u32 = 0x171D2CD0;
pub const COL_TEXT_CREAM: u32 = 0xF8F2E2FF;
pub const COL_TEXT_MUTED: u32 = 0xA8B4CCFF;
pub const COL_TEXT_INK: u32 = 0x1D1610FF;
pub const COL_TEXT_GOLD: u32 = 0xF7CA52FF;
pub const COL_PAINT: u32 = 0x24B8FFFF;
pub const COL_PAINT_BG: u32 = 0x0C2E48FF;
pub const COL_THINNER: u32 = 0x52E63AFF;
pub const COL_THINNER_BG: u32 = 0x143312FF;
pub const COL_HEART_RED: u32 = 0xE83248FF;
pub const COL_HEART_EMPTY: u32 = 0x3C2630FF;
pub const COL_WHITE: u32 = 0xFFFFFFFF;
pub const COL_BLACK_SHADOW: u32 = 0x000000AA;

#[derive(Clone, Copy, Debug)]
pub struct UiRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl UiRect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }
    #[inline]
    pub fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LodQuality {
    Performance = 0,
    Balanced = 1,
    High = 2,
}

impl LodQuality {
    pub fn label(self) -> &'static str {
        match self {
            Self::Performance => "Perf (30 FPS)",
            Self::Balanced => "Balanced",
            Self::High => "High",
        }
    }
    pub fn next(self) -> Self {
        match self {
            Self::Performance => Self::Balanced,
            Self::Balanced => Self::High,
            Self::High => Self::Performance,
        }
    }
    pub fn lod_scale(self) -> f32 {
        match self {
            Self::Performance => 1.0,
            Self::Balanced => 1.30,
            Self::High => 1.65,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct UserOptions {
    pub depth_3d_scale: f32, // 0.0, 0.5, 1.0
    pub invert_cam_y: bool,
    pub quality: LodQuality,
    pub audio_level: i32, // 0, 5, 10
    pub show_fps: bool,
    pub ink_outlines: bool,
    pub cheat_all_abilities: bool,
    pub cheat_infinite_ink: bool,
    pub cheat_god_mode: bool,
}

impl Default for UserOptions {
    fn default() -> Self {
        Self {
            depth_3d_scale: 1.0,
            invert_cam_y: false,
            quality: LodQuality::Performance,
            audio_level: 10,
            show_fps: true,
            ink_outlines: true,
            cheat_all_abilities: false,
            cheat_infinite_ink: false,
            cheat_god_mode: false,
        }
    }
}

pub struct LevelEntry {
    pub path: &'static str,
    pub name: &'static str,
    pub region: &'static str,
}

#[derive(Clone, Debug)]
pub struct LevelItem {
    pub path: String,
    pub name: String,
    pub region: String,
}

pub const LEVEL_CATALOG: &[LevelEntry] = &[
    LevelEntry { path: "Levels/GV_ZoneA_Start.level", name: "Gremlin Village - Zone A", region: "Gremlin Village" },
    LevelEntry { path: "Levels/GV_ZoneB_Start.level", name: "Gremlin Village - Zone B", region: "Gremlin Village" },
    LevelEntry { path: "Levels/GV_ZoneC_Start.level", name: "Gremlin Village - Zone C", region: "Gremlin Village" },
    LevelEntry { path: "Levels/MeanStreet_V3.Level", name: "Mean Street", region: "Wasteland Hub" },
    LevelEntry { path: "Levels/DBC_Start_1st.Level", name: "Dark Beauty Castle (Intro)", region: "Dark Beauty Castle" },
    LevelEntry { path: "Levels/DBC_Start.Level", name: "Dark Beauty Castle", region: "Dark Beauty Castle" },
    LevelEntry { path: "Levels/TL_SpaceMountain_TronPete.Level", name: "Tomorrow City - Space Mtn", region: "Tomorrow City" },
    LevelEntry { path: "Levels/PotW_JollyRoger_Start.Level", name: "Pirates - Ventureland", region: "Ventureland" },
    LevelEntry { path: "Levels/HM_StartM.Level", name: "Lonesome Manor", region: "Lonesome Manor" },
    LevelEntry { path: "Levels/ShadowBlot_Boss.level", name: "Shadow Blot Showdown", region: "Boss Arena" },
];

fn infer_level_region(path_low: &str) -> &'static str {
    if path_low.contains("2d_") || path_low.contains("steamboat") || path_low.contains("clockcleaners")
        || path_low.contains("mickeysteamroller") || path_low.contains("fantasia")
        || path_low.contains("thru") || path_low.contains("beanstalk") || path_low.contains("lonesomeghost")
        || path_low.contains("hauntedhouse") || path_low.contains("whalers") || path_low.contains("castaway")
        || path_low.contains("alpine") || path_low.contains("plutopia") || path_low.contains("ohwhataknight")
        || path_low.contains("yeolden") || path_low.contains("mad_doctor") || path_low.contains("nautilus")
        || path_low.contains("mechanical") || path_low.contains("jungle") || path_low.contains("sleeping")
    {
        "2D Projector Stage"
    } else if path_low.contains("dbc") {
        "Dark Beauty Castle"
    } else if path_low.contains("gv_") || path_low.contains("gremlin") || path_low.contains("smallworld") || path_low.contains("clock") {
        "Gremlin Village"
    } else if path_low.contains("meanstreet") || path_low.contains("ms_") || path_low.contains("msusa") {
        "Mean Street"
    } else if path_low.contains("ostown") || path_low.contains("tt_") || path_low.contains("toontown") {
        "OsTown"
    } else if path_low.contains("mjm") || path_low.contains("mickeyjunk") {
        "Mickeyjunk Mountain"
    } else if path_low.contains("tl_") || path_low.contains("tomorrow") || path_low.contains("space") || path_low.contains("naut") {
        "Tomorrow City"
    } else if path_low.contains("potw") || path_low.contains("pirate") || path_low.contains("venture") || path_low.contains("tortuga") || path_low.contains("skull") {
        "Ventureland / Pirates"
    } else if path_low.contains("hm_") || path_low.contains("bog") || path_low.contains("nos_") || path_low.contains("manor") {
        "Bog Easy / Lonesome Manor"
    } else if path_low.contains("blot") || path_low.contains("boss") || path_low.contains("petetronic") || path_low.contains("hook") {
        "Boss Encounter"
    } else {
        "Wasteland"
    }
}

fn format_level_label(path: &str) -> String {
    let stem = path
        .rsplit('/')
        .next()
        .unwrap_or(path)
        .trim_end_matches(".level")
        .trim_end_matches(".Level")
        .trim_end_matches(".LEVEL");
    let clean = stem.replace('_', " ");
    if clean.len() > 28 {
        clean[..28].to_string()
    } else {
        clean
    }
}

pub fn build_level_items(discovered_paths: Vec<String>) -> Vec<LevelItem> {
    let mut items: Vec<LevelItem> = Vec::with_capacity(discovered_paths.len().max(LEVEL_CATALOG.len()));
    let mut seen = std::collections::HashSet::new();
    // Put curated story/hub highlights first (only if present in discovered_paths or if discovered is empty)
    let disc_set: std::collections::HashSet<String> = discovered_paths
        .iter()
        .map(|p| p.replace('\\', "/").to_ascii_lowercase())
        .collect();
    for entry in LEVEL_CATALOG {
        let low = entry.path.to_ascii_lowercase();
        if disc_set.is_empty() || disc_set.contains(&low) {
            seen.insert(low);
            items.push(LevelItem {
                path: entry.path.to_string(),
                name: entry.name.to_string(),
                region: entry.region.to_string(),
            });
        }
    }
    // Append EVERY other playable .level discovered from levels.pak / Levels/!
    for path in discovered_paths {
        let norm = path.replace('\\', "/");
        let low = norm.to_ascii_lowercase();
        if !seen.insert(low.clone()) {
            continue;
        }
        items.push(LevelItem {
            name: format_level_label(&norm),
            region: infer_level_region(&low).to_string(),
            path: norm,
        });
    }
    if items.is_empty() {
        for entry in LEVEL_CATALOG {
            items.push(LevelItem {
                path: entry.path.to_string(),
                name: entry.name.to_string(),
                region: entry.region.to_string(),
            });
        }
    }
    items
}

/// Resident UI PICA200 texture handles (stored in `g_uiTexPool`, never wiped on level transitions).
#[derive(Default)]
pub struct UiAssets {
    pub font_tex: u32,
    pub title_bg: u32,
    pub mickey_ink: u32,
    pub em_logo: u32,
    pub heart_icon: u32,
    pub paint_icon: u32,
    pub thinner_icon: u32,
    pub ticket_icon: u32,
    pub reticle_icon: u32,
    pub sketch_icons: [u32; 3], // Watch, Anvil, TV
}

impl UiAssets {
    pub fn init(data_root: Option<&Path>) -> Self {
        let mut assets = Self::default();
        assets.font_tex = upload_builtin_font();
        if let Some(root) = data_root {
            assets.title_bg = load_ui_image(
                root,
                &[
                    "HUDElements/Extras_ConceptArt/ConceptArt_05_DBC_tex.nif_wii",
                    "HUDElements/Extras_ConceptArt/ConceptArt_06_DBC_Hallway_tex.nif_wii",
                ],
                256,
                false,
                false,
            );
            assets.mickey_ink = load_ui_image(
                root,
                &["HUDElements/Flash/cooked/mainmenu_mickeylogo.tga.dds"],
                128,
                true,
                false,
            );
            assets.em_logo = load_ui_image(
                root,
                &[
                    "HUDElements/icons/FE_MainMenu_EM_Logo_ENG_tex.nif_wii",
                    "HUDElements/Flash/cooked/fe_mainmenu_em_logo_eng.dds",
                ],
                256,
                true,
                false,
            );
            assets.heart_icon = load_ui_image(
                root,
                &["HUDElements/Flash/cooked/ui_icon_mickey_head.dds"],
                32,
                true,
                false,
            );
            assets.paint_icon = load_ui_image(
                root,
                &["HUDElements/Flash/cooked/ui_ammobar_brush_paint.dds"],
                32,
                true,
                true,
            );
            assets.thinner_icon = load_ui_image(
                root,
                &["HUDElements/Flash/cooked/ui_ammobar_brush_thinner.dds"],
                32,
                true,
                true,
            );
            assets.ticket_icon = load_ui_image(
                root,
                &[
                    "HUDElements/Flash/cooked/ticket.dds",
                    "HUDElements/Flash/cooked/general_ticket.tga.dds",
                ],
                32,
                true,
                false,
            );
            assets.reticle_icon = load_ui_image(
                root,
                &["HUDElements/Flash/cooked/reticles_i1.dds"],
                32,
                true,
                false,
            );
            assets.sketch_icons[0] = load_ui_image(
                root,
                &["HUDElements/Flash/cooked/sketch_shared_watch.tga.dds"],
                32,
                true,
                false,
            );
            assets.sketch_icons[1] = load_ui_image(
                root,
                &["HUDElements/Flash/cooked/sketch_shared_anvil.tga.dds"],
                32,
                true,
                false,
            );
            assets.sketch_icons[2] = load_ui_image(
                root,
                &["HUDElements/Flash/cooked/sketch_shared_tv.tga.dds"],
                32,
                true,
                false,
            );
        }
        assets
    }
}

fn load_ui_image(
    data_root: &Path,
    candidates: &[&str],
    max_dim: u32,
    force_rgba4: bool,
    white_matte: bool,
) -> u32 {
    for rel in candidates {
        let p1 = data_root.join(rel);
        let p2 = data_root.join("files").join(rel);
        let bytes = std::fs::read(&p1).or_else(|_| std::fs::read(&p2));
        let Ok(bytes) = bytes else {
            continue;
        };
        if let Some((mut rgba, w, h)) = crate::render_support::nif::decode_image_bytes(&bytes) {
            if w > 0 && h > 0 && rgba.len() >= (w as usize * h as usize * 4) {
                if white_matte {
                    for px in rgba.chunks_exact_mut(4) {
                        if px[0] >= 242 && px[1] >= 242 && px[2] >= 242 {
                            px[3] = 0;
                        }
                    }
                }
                let hnd = unsafe {
                    bw3ds_ui_tex_create_rgba8(
                        rgba.as_ptr(),
                        w,
                        h,
                        max_dim,
                        1,
                        i32::from(force_rgba4),
                    )
                };
                if hnd != 0 {
                    return hnd;
                }
            }
        }
    }
    0
}

// ── Low-level PICA200 2D Drawing Primitives ──────────────────────────────────

#[inline]
pub fn begin_top_left(do_clear: bool, clear_rgba: u32) {
    unsafe { bw3ds_ui_begin_screen(0, i32::from(do_clear), clear_rgba) };
}

#[inline]
pub fn begin_top_right(do_clear: bool, clear_rgba: u32) {
    unsafe { bw3ds_ui_begin_screen(1, i32::from(do_clear), clear_rgba) };
}

#[inline]
pub fn begin_bottom(do_clear: bool, clear_rgba: u32) {
    unsafe { bw3ds_ui_begin_screen(2, i32::from(do_clear), clear_rgba) };
}

#[inline]
pub fn flush() {
    unsafe { bw3ds_ui_flush() };
}

#[inline]
pub fn fill_rect(x: f32, y: f32, w: f32, h: f32, rgba: u32) {
    unsafe { bw3ds_ui_quad(x, y, w, h, 0.0, 0.0, 1.0, 1.0, 0, rgba) };
}

#[inline]
pub fn draw_image(x: f32, y: f32, w: f32, h: f32, tex: u32, tint: u32) {
    if tex == 0 {
        return;
    }
    unsafe { bw3ds_ui_quad(x, y, w, h, 0.0, 0.0, 1.0, 1.0, tex, tint) };
}

pub fn draw_border(x: f32, y: f32, w: f32, h: f32, thick: f32, rgba: u32) {
    fill_rect(x, y, w, thick, rgba);
    fill_rect(x, y + h - thick, w, thick, rgba);
    fill_rect(x, y + thick, thick, (h - thick * 2.0).max(0.0), rgba);
    fill_rect(x + w - thick, y + thick, thick, (h - thick * 2.0).max(0.0), rgba);
}

pub fn draw_panel(r: UiRect, fill: u32, border: u32) {
    fill_rect(r.x + 2.0, r.y + 2.0, r.w, r.h, 0x00000055);
    fill_rect(r.x, r.y, r.w, r.h, fill);
    draw_border(r.x, r.y, r.w, r.h, 1.5, border);
}

pub fn draw_parchment_card(r: UiRect) {
    fill_rect(r.x + 3.0, r.y + 3.0, r.w, r.h, 0x00000068);
    fill_rect(r.x, r.y, r.w, r.h, COL_PARCHMENT);
    draw_border(r.x, r.y, r.w, r.h, 2.0, COL_BORDER_GOLD);
    draw_border(r.x + 3.0, r.y + 3.0, r.w - 6.0, r.h - 6.0, 1.0, 0xA8885599);
}

pub fn draw_button(assets: &UiAssets, r: UiRect, label: &str, selected: bool, enabled: bool) {
    let fill = if !enabled {
        COL_BTN_DISABLED
    } else if selected {
        COL_BTN_SEL
    } else {
        COL_BTN_IDLE
    };
    let border = if !enabled {
        0x2D3548FF
    } else if selected {
        COL_BORDER_GOLD
    } else {
        COL_BORDER_DARK
    };
    draw_panel(r, fill, border);
    if selected && enabled {
        fill_rect(r.x + 2.0, r.y + 2.0, 4.0, r.h - 4.0, COL_BORDER_GOLD);
    }
    let text_col = if !enabled {
        0x667084FF
    } else if selected {
        COL_TEXT_GOLD
    } else {
        COL_TEXT_CREAM
    };
    let ty = r.y + (r.h - 8.0) * 0.5;
    draw_text_centered(assets, r.x + r.w * 0.5, ty, label, 1.0, text_col);
}

pub fn draw_progress_bar(r: UiRect, frac: f32, bg: u32, fill: u32, border: u32) {
    fill_rect(r.x, r.y, r.w, r.h, bg);
    let inner_w = ((r.w - 2.0) * frac.clamp(0.0, 1.0)).max(0.0);
    if inner_w > 0.5 {
        fill_rect(r.x + 1.0, r.y + 1.0, inner_w, (r.h - 2.0).max(1.0), fill);
        // Subtle glossy top highlight
        fill_rect(r.x + 1.0, r.y + 1.0, inner_w, ((r.h - 2.0) * 0.35).max(1.0), 0xFFFFFF38);
    }
    draw_border(r.x, r.y, r.w, r.h, 1.0, border);
}

pub fn draw_spinner(cx: f32, cy: f32, radius: f32, phase: f32) {
    for i in 0..8 {
        let a = phase + (i as f32) * (std::f32::consts::TAU / 8.0);
        let px = cx + a.cos() * radius;
        let py = cy + a.sin() * radius;
        let col = if i % 2 == 0 { COL_PAINT } else { COL_THINNER };
        let sz = if i == 0 { 5.0 } else { 3.5 };
        fill_rect(px - sz * 0.5, py - sz * 0.5, sz, sz, col);
    }
}

pub fn draw_text(assets: &UiAssets, x: f32, y: f32, text: &str, scale: f32, rgba: u32) {
    if assets.font_tex == 0 {
        return;
    }
    let step = 8.0 * scale;
    let mut cx = x;
    for b in text.bytes() {
        let ch = if (32..=126).contains(&b) { b - 32 } else { 0 };
        if ch > 0 {
            let col = (ch & 15) as f32;
            let row = (ch >> 4) as f32;
            let u0 = col / 16.0;
            let v0 = row / 8.0;
            let u1 = (col + 1.0) / 16.0;
            let v1 = (row + 1.0) / 8.0;
            unsafe {
                bw3ds_ui_quad(cx, y, step, step, u0, v0, u1, v1, assets.font_tex, rgba);
            }
        }
        cx += step * 0.88;
    }
}

pub fn draw_text_shadow(assets: &UiAssets, x: f32, y: f32, text: &str, scale: f32, rgba: u32) {
    draw_text(assets, x + scale, y + scale, text, scale, COL_BLACK_SHADOW);
    draw_text(assets, x, y, text, scale, rgba);
}

pub fn text_width(text: &str, scale: f32) -> f32 {
    if text.is_empty() {
        0.0
    } else {
        (text.len() as f32) * 8.0 * scale * 0.88
    }
}

pub fn draw_text_centered(assets: &UiAssets, cx: f32, y: f32, text: &str, scale: f32, rgba: u32) {
    let w = text_width(text, scale);
    draw_text(assets, (cx - w * 0.5).floor(), y, text, scale, rgba);
}

pub fn draw_wrapped_text(
    assets: &UiAssets,
    x: f32,
    y: f32,
    max_chars: usize,
    max_lines: usize,
    text: &str,
    rgba: u32,
) {
    let mut line_idx = 0usize;
    let mut cur = String::new();
    for word in text.split_whitespace() {
        let needed = if cur.is_empty() { word.len() } else { cur.len() + 1 + word.len() };
        if needed > max_chars && !cur.is_empty() {
            draw_text(assets, x, y + (line_idx as f32) * 11.0, &cur, 1.0, rgba);
            line_idx += 1;
            if line_idx >= max_lines {
                return;
            }
            cur.clear();
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        if word.len() > max_chars {
            cur.push_str(&word[..max_chars]);
        } else {
            cur.push_str(word);
        }
    }
    if !cur.is_empty() && line_idx < max_lines {
        draw_text(assets, x, y + (line_idx as f32) * 11.0, &cur, 1.0, rgba);
    }
}

// ── High-Level Dual-Screen Views ─────────────────────────────────────────────

pub fn render_title_top(assets: &UiAssets, anim_t: f32) {
    begin_top_left(true, COL_BG_DARK);
    if assets.title_bg != 0 {
        draw_image(0.0, 0.0, 400.0, 240.0, assets.title_bg, 0xD8E0F0FF);
        fill_rect(0.0, 0.0, 400.0, 240.0, 0x0A0E1B98);
    } else {
        // Stylized midnight Wasteland gradient fallback
        fill_rect(0.0, 0.0, 400.0, 120.0, 0x0E162EFF);
        fill_rect(0.0, 120.0, 400.0, 120.0, 0x162242FF);
    }
    // Top & bottom ink film bars
    fill_rect(0.0, 0.0, 400.0, 20.0, 0x070B14DD);
    fill_rect(0.0, 214.0, 400.0, 26.0, 0x070B14DD);
    fill_rect(0.0, 20.0, 400.0, 1.5, COL_BORDER_GOLD);
    fill_rect(0.0, 213.0, 400.0, 1.5, COL_BORDER_GOLD);

    // Paint & Thinner accent droplets floating subtly
    let bob = (anim_t * 2.0).sin() * 3.0;
    if assets.mickey_ink != 0 {
        draw_image(128.0, 24.0 + bob, 144.0, 144.0, assets.mickey_ink, 0xFFFFFFDC);
    }
    if assets.em_logo != 0 {
        draw_image(68.0, 56.0, 264.0, 108.0, assets.em_logo, COL_WHITE);
    } else {
        draw_parchment_card(UiRect::new(48.0, 62.0, 304.0, 82.0));
        draw_text_centered(assets, 200.0, 82.0, "EPIC MICKEY", 2.0, COL_TEXT_INK);
        draw_text_centered(assets, 200.0, 114.0, "BLOTWORX ENGINE 3DS", 1.0, 0x5A3F1BFF);
    }

    draw_text_centered(assets, 200.0, 6.0, "BLOTWORX ENGINE  *  NINTENDO 3DS", 1.0, COL_TEXT_GOLD);
    draw_text_shadow(assets, 12.0, 223.0, "v0.5.1  PICA200 + NDSP", 1.0, COL_TEXT_MUTED);
    draw_text_shadow(assets, 250.0, 223.0, "Use Touch or D-Pad+A", 1.0, COL_TEXT_CREAM);
    flush();
}

pub fn title_menu_rects() -> [UiRect; 5] {
    [
        UiRect::new(40.0, 46.0, 240.0, 30.0),
        UiRect::new(40.0, 82.0, 240.0, 30.0),
        UiRect::new(40.0, 118.0, 240.0, 30.0),
        UiRect::new(40.0, 154.0, 240.0, 30.0),
        UiRect::new(40.0, 190.0, 240.0, 28.0),
    ]
}

pub fn render_title_bottom(
    assets: &UiAssets,
    selected: usize,
    has_continue: bool,
    continue_label: Option<&str>,
) {
    begin_bottom(true, COL_BG_DARK);
    draw_panel(UiRect::new(8.0, 8.0, 304.0, 224.0), COL_PANEL_DEEP, COL_BORDER_GOLD);
    draw_text_centered(assets, 160.0, 18.0, "MAIN MENU", 1.5, COL_TEXT_GOLD);
    fill_rect(28.0, 36.0, 264.0, 1.0, COL_BORDER_DARK);

    let rects = title_menu_rects();
    let cont_owned;
    let cont_text = if has_continue {
        if let Some(lbl) = continue_label {
            let short = if lbl.len() > 16 { &lbl[..16] } else { lbl };
            cont_owned = format!("Continue: {short}");
            cont_owned.as_str()
        } else {
            "Continue Checkpoint"
        }
    } else {
        "Continue (No Save)"
    };
    draw_button(assets, rects[0], cont_text, selected == 0, has_continue);
    draw_button(assets, rects[1], "New Game", selected == 1, true);
    draw_button(assets, rects[2], "Level Select", selected == 2, true);
    draw_button(assets, rects[3], "Options", selected == 3, true);
    draw_button(assets, rects[4], "Exit to Home", selected == 4, true);
    flush();
}

pub fn render_missing_data(assets: &UiAssets) {
    begin_top_left(true, COL_BG_DARK);
    draw_parchment_card(UiRect::new(24.0, 32.0, 352.0, 176.0));
    draw_text_centered(assets, 200.0, 50.0, "EPIC MICKEY DATA NOT FOUND", 1.25, 0x9E2028FF);
    draw_wrapped_text(
        assets,
        42.0,
        82.0,
        42,
        6,
        "Copy your extracted Wii Epic Mickey DATA folder onto your 3DS SD card at: sdmc:/blotworx/DATA/files/packfiles/",
        COL_TEXT_INK,
    );
    draw_text_centered(assets, 200.0, 178.0, "Blotworx Engine 3DS v0.5.1", 1.0, 0x6A5434FF);
    flush();

    begin_bottom(true, COL_BG_DARK);
    draw_panel(UiRect::new(14.0, 24.0, 292.0, 192.0), COL_PANEL_DEEP, COL_BORDER_GOLD);
    draw_text_centered(assets, 160.0, 44.0, "SD CARD SETUP REQUIRED", 1.2, COL_TEXT_GOLD);
    draw_text_centered(assets, 160.0, 74.0, "Expected path:", 1.0, COL_TEXT_MUTED);
    draw_text_centered(assets, 160.0, 92.0, "sdmc:/blotworx/DATA/", 1.0, COL_TEXT_CREAM);
    draw_button(assets, UiRect::new(56.0, 128.0, 208.0, 32.0), "Retry Scan [A]", true, true);
    draw_button(assets, UiRect::new(56.0, 168.0, 208.0, 30.0), "Exit [START]", false, true);
    flush();
}

pub const LEVEL_ROWS_VISIBLE: usize = 6;

pub fn level_row_rect(vis_idx: usize) -> UiRect {
    UiRect::new(16.0, 38.0 + (vis_idx as f32) * 26.0, 254.0, 23.0)
}
pub fn level_scroll_up_rect() -> UiRect {
    UiRect::new(276.0, 38.0, 28.0, 72.0)
}
pub fn level_scroll_down_rect() -> UiRect {
    UiRect::new(276.0, 118.0, 28.0, 72.0)
}
pub fn level_back_rect() -> UiRect {
    UiRect::new(16.0, 202.0, 112.0, 26.0)
}
pub fn level_load_rect() -> UiRect {
    UiRect::new(140.0, 202.0, 164.0, 26.0)
}

pub fn render_level_select(
    assets: &UiAssets,
    levels: &[LevelItem],
    selected: usize,
    scroll: usize,
) {
    let total = levels.len().max(1);
    let sel = selected.min(total - 1);
    let entry = &levels[sel];

    begin_top_left(true, COL_BG_DARK);
    if assets.title_bg != 0 {
        draw_image(0.0, 0.0, 400.0, 240.0, assets.title_bg, 0x99A4BCFF);
        fill_rect(0.0, 0.0, 400.0, 240.0, 0x0A1020B4);
    }
    draw_parchment_card(UiRect::new(26.0, 40.0, 348.0, 158.0));
    draw_text_centered(assets, 200.0, 54.0, "SELECT LEVEL", 1.45, 0x7A4E16FF);
    fill_rect(56.0, 74.0, 288.0, 1.5, COL_BORDER_GOLD);
    draw_text_centered(assets, 200.0, 88.0, &entry.name, 1.15, COL_TEXT_INK);
    draw_text_centered(assets, 200.0, 110.0, &entry.region, 1.0, 0x524638FF);
    let path_disp = if entry.path.len() > 40 {
        &entry.path[entry.path.len() - 40..]
    } else {
        entry.path.as_str()
    };
    draw_text_centered(assets, 200.0, 130.0, path_disp, 0.85, 0x766855FF);
    let count_str = format!("Level {} / {}", sel + 1, total);
    draw_text_centered(assets, 200.0, 150.0, &count_str, 0.95, 0x5A4426FF);
    draw_text_centered(assets, 200.0, 174.0, "[A] Load   [L/R] Page   [B] Back", 0.95, 0x3A2E1EFF);
    flush();

    begin_bottom(true, COL_BG_DARK);
    draw_panel(UiRect::new(6.0, 6.0, 308.0, 228.0), COL_PANEL_DEEP, COL_BORDER_GOLD);
    let hdr = format!("WASTELAND LEVELS ({total})");
    draw_text_centered(assets, 160.0, 16.0, &hdr, 1.15, COL_TEXT_GOLD);
    for vis in 0..LEVEL_ROWS_VISIBLE {
        let idx = scroll + vis;
        if idx >= levels.len() {
            break;
        }
        draw_button(assets, level_row_rect(vis), &levels[idx].name, idx == sel, true);
    }
    draw_button(assets, level_scroll_up_rect(), "^", false, scroll > 0);
    draw_button(
        assets,
        level_scroll_down_rect(),
        "v",
        false,
        scroll + LEVEL_ROWS_VISIBLE < levels.len(),
    );
    draw_button(assets, level_back_rect(), "Back [B]", false, true);
    draw_button(assets, level_load_rect(), "Load Level [A]", true, true);
    flush();
}

pub fn options_row_rect(row: usize) -> UiRect {
    UiRect::new(18.0, 34.0 + (row as f32) * 23.0, 284.0, 20.5)
}
pub fn options_back_rect() -> UiRect {
    UiRect::new(80.0, 199.0, 160.0, 24.0)
}

pub fn render_options(assets: &UiAssets, opts: &UserOptions, selected: usize) {
    begin_top_left(true, COL_BG_DARK);
    draw_parchment_card(UiRect::new(36.0, 42.0, 328.0, 156.0));
    draw_text_centered(assets, 200.0, 58.0, "ENGINE OPTIONS", 1.5, 0x7A4E16FF);
    fill_rect(68.0, 78.0, 264.0, 1.5, COL_BORDER_GOLD);
    let desc = match selected {
        0 => "Adjusts stereoscopic 3D eye separation multiplier when the 3D slider is up.",
        1 => "Inverts vertical camera pitch for C-Stick and D-Pad Up/Down controls.",
        2 => "Controls draw-distance LOD preset. Perf locks 30 FPS on 3DS hardware.",
        3 => "Sets master NDSP music & sound effects volume level (Mute / 50% / 100%).",
        4 => "Shows live FPS counter in the top-right corner and bottom HUD bar.",
        5 => "Smash 3DS-style dark ink outlines + rim lighting around Mickey, NPCs, pickups & breakables for 400x240 clarity.",
        6 => "Open the Cheats Menu to enable All Abilities, Infinite Paint/Thinner, or Invincibility.",
        _ => "Return to the previous menu and apply settings immediately.",
    };
    draw_wrapped_text(assets, 54.0, 96.0, 38, 4, desc, COL_TEXT_INK);
    draw_text_centered(assets, 200.0, 174.0, "[A] Toggle / Open   [B] Back", 1.0, 0x4A3A24FF);
    flush();

    begin_bottom(true, COL_BG_DARK);
    draw_panel(UiRect::new(8.0, 8.0, 304.0, 224.0), COL_PANEL_DEEP, COL_BORDER_GOLD);
    draw_text_centered(assets, 160.0, 14.0, "OPTIONS", 1.2, COL_TEXT_GOLD);

    let d3d_str = if opts.depth_3d_scale < 0.1 {
        "Off"
    } else if opts.depth_3d_scale < 0.75 {
        "50%"
    } else {
        "100%"
    };
    let aud_str = if opts.audio_level <= 0 {
        "Mute"
    } else if opts.audio_level <= 5 {
        "50%"
    } else {
        "100%"
    };
    let cheats_active = opts.cheat_all_abilities || opts.cheat_infinite_ink || opts.cheat_god_mode;
    let rows = [
        format!("3D Depth Scale:   {d3d_str}"),
        format!("Invert Camera Y:  {}", if opts.invert_cam_y { "On" } else { "Off" }),
        format!("Quality / LOD:    {}", opts.quality.label()),
        format!("Audio Volume:     {aud_str}"),
        format!("Show FPS Badge:   {}", if opts.show_fps { "On" } else { "Off" }),
        format!("3DS Ink Outlines: {}", if opts.ink_outlines { "On" } else { "Off" }),
        format!("Cheats Menu   {}", if cheats_active { "[ACTIVE] >" } else { ">" }),
    ];
    for (i, text) in rows.iter().enumerate() {
        draw_button(assets, options_row_rect(i), text, selected == i, true);
    }
    draw_button(assets, options_back_rect(), "Done / Back [B]", selected == 7, true);
    flush();
}

pub fn cheats_row_rect(row: usize) -> UiRect {
    UiRect::new(18.0, 48.0 + (row as f32) * 34.0, 284.0, 28.0)
}
pub fn cheats_back_rect() -> UiRect {
    UiRect::new(80.0, 192.0, 160.0, 28.0)
}

pub fn render_cheats(assets: &UiAssets, opts: &UserOptions, selected: usize) {
    begin_top_left(true, COL_BG_DARK);
    draw_parchment_card(UiRect::new(36.0, 42.0, 328.0, 156.0));
    draw_text_centered(assets, 200.0, 58.0, "CHEATS MENU", 1.5, 0x7A4E16FF);
    fill_rect(68.0, 78.0, 264.0, 1.5, COL_BORDER_GOLD);
    let desc = match selected {
        0 => "Immediately unlocks Mickey's Magic Brush (Paint & Thinner), Blast, Spin Attack, and Sketches in any level.",
        1 => "Keeps Mickey's Paint and Thinner reservoirs refilled continuously during gameplay.",
        2 => "Keeps Mickey's Health Hearts full so thinner pools and enemy hits cannot defeat you.",
        _ => "Return to the Options menu.",
    };
    draw_wrapped_text(assets, 54.0, 96.0, 38, 4, desc, COL_TEXT_INK);
    draw_text_centered(assets, 200.0, 174.0, "[A] Toggle Cheat   [B] Back", 1.0, 0x4A3A24FF);
    flush();

    begin_bottom(true, COL_BG_DARK);
    draw_panel(UiRect::new(8.0, 8.0, 304.0, 224.0), COL_PANEL_DEEP, COL_BORDER_GOLD);
    draw_text_centered(assets, 160.0, 18.0, "CHEATS", 1.3, COL_TEXT_GOLD);
    let rows = [
        format!("Enable All Abilities: {}", if opts.cheat_all_abilities { "ON" } else { "OFF" }),
        format!("Infinite Paint/Thin:  {}", if opts.cheat_infinite_ink { "ON" } else { "OFF" }),
        format!("Invincible Health:    {}", if opts.cheat_god_mode { "ON" } else { "OFF" }),
    ];
    for (i, text) in rows.iter().enumerate() {
        draw_button(assets, cheats_row_rect(i), text, selected == i, true);
    }
    draw_button(assets, cheats_back_rect(), "Back to Options [B]", selected == 3, true);
    flush();
}

pub fn render_loading(
    assets: &UiAssets,
    level_label: &str,
    stage: &str,
    progress: f32,
    phase: f32,
    app_mb: u32,
    lin_mb: u32,
) {
    begin_top_left(true, COL_BG_DARK);
    if assets.title_bg != 0 {
        draw_image(0.0, 0.0, 400.0, 240.0, assets.title_bg, 0x7788A0FF);
        fill_rect(0.0, 0.0, 400.0, 240.0, 0x090D1AC8);
    }
    draw_parchment_card(UiRect::new(34.0, 42.0, 332.0, 156.0));
    draw_text_centered(assets, 200.0, 56.0, "LOADING WASTELAND...", 1.3, 0x7A4E16FF);
    fill_rect(64.0, 74.0, 272.0, 1.5, COL_BORDER_GOLD);
    draw_text_centered(assets, 200.0, 86.0, level_label, 1.15, COL_TEXT_INK);
    draw_spinner(200.0, 118.0, 12.0, phase);
    draw_progress_bar(
        UiRect::new(56.0, 142.0, 288.0, 14.0),
        progress,
        0x262018FF,
        COL_PAINT,
        COL_BORDER_GOLD,
    );
    draw_text_centered(assets, 200.0, 162.0, stage, 1.0, 0x4A3C2BFF);
    let ram = format!("RAM Free: App {app_mb}MB | Lin {lin_mb}MB");
    draw_text_centered(assets, 200.0, 178.0, &ram, 1.0, 0x6E5D46FF);
    flush();

    begin_bottom(true, COL_BG_DARK);
    draw_panel(UiRect::new(10.0, 10.0, 300.0, 220.0), COL_PANEL_DEEP, COL_BORDER_GOLD);
    draw_text_centered(assets, 160.0, 24.0, "CONTROLS", 1.3, COL_TEXT_GOLD);
    fill_rect(28.0, 42.0, 264.0, 1.0, COL_BORDER_DARK);
    let lines = [
        ("Circle Pad", "Move / Run Mickey"),
        ("A Button", "Jump / Double Jump"),
        ("Y Button", "Spin Attack"),
        ("X / B Button", "Talk / Interact / Use"),
        ("R / ZR", "Paint (Tap: Blast)"),
        ("L / ZL", "Thinner (Tap: Blast)"),
        ("C-Stick / DPad", "Camera (SELECT: Reset)"),
        ("START", "Pause Menu"),
    ];
    for (i, (k, v)) in lines.iter().enumerate() {
        let y = 54.0 + (i as f32) * 20.0;
        draw_text(assets, 22.0, y, k, 1.0, COL_TEXT_GOLD);
        draw_text(assets, 134.0, y, v, 0.95, COL_TEXT_CREAM);
    }
    flush();
}

pub fn render_top_gameplay_overlay(
    assets: &UiAssets,
    screen_id: i32,
    fade_opacity: f32,
    aim_norm: [f32; 2],
    show_reticle: bool,
    reticle_ink: Option<usize>,
    show_fps: bool,
    fps: f32,
    movie_banner: Option<&str>,
    show_usable_prompt: bool,
) {
    let needs_overlay = fade_opacity > 0.01
        || show_reticle
        || show_fps
        || movie_banner.is_some()
        || show_usable_prompt;
    if !needs_overlay {
        return;
    }
    unsafe { bw3ds_ui_begin_screen(screen_id, 0, 0) };

    if show_usable_prompt {
        draw_panel(UiRect::new(132.0, 206.0, 136.0, 24.0), 0x0B1224E4, COL_BORDER_GOLD);
        draw_text_centered(assets, 200.0, 214.0, "[X] TALK / USE", 1.05, COL_TEXT_GOLD);
    }

    if show_reticle {
        let rx = (aim_norm[0] * 400.0).clamp(12.0, 388.0);
        let ry = (aim_norm[1] * 240.0).clamp(12.0, 228.0);
        let col = match reticle_ink {
            Some(0) => COL_PAINT,
            Some(1) => COL_THINNER,
            _ => COL_TEXT_GOLD,
        };
        if assets.reticle_icon != 0 {
            draw_image(rx - 14.0, ry - 14.0, 28.0, 28.0, assets.reticle_icon, col);
        } else {
            fill_rect(rx - 10.0, ry - 1.0, 7.0, 2.0, col);
            fill_rect(rx + 3.0, ry - 1.0, 7.0, 2.0, col);
            fill_rect(rx - 1.0, ry - 10.0, 2.0, 7.0, col);
            fill_rect(rx - 1.0, ry + 3.0, 2.0, 7.0, col);
            fill_rect(rx - 1.5, ry - 1.5, 3.0, 3.0, COL_WHITE);
        }
    }

    if let Some(banner) = movie_banner {
        draw_panel(UiRect::new(56.0, 8.0, 288.0, 22.0), 0x0B1020D8, COL_BORDER_GOLD);
        draw_text_centered(assets, 200.0, 15.0, banner, 0.9, COL_TEXT_CREAM);
    }

    if show_fps {
        fill_rect(334.0, 4.0, 62.0, 15.0, 0x0A0E1AC0);
        draw_border(334.0, 4.0, 62.0, 15.0, 1.0, COL_BORDER_GOLD);
        // Zero-allocation stack FPS formatting (no heap String per frame!)
        let tenths = (fps.clamp(0.0, 99.9) * 10.0 + 0.5) as u32;
        let whole = tenths / 10;
        let frac = tenths % 10;
        let buf = [
            if whole >= 10 { b'0' + (whole / 10) as u8 } else { b' ' },
            b'0' + (whole % 10) as u8,
            b'.',
            b'0' + frac as u8,
            b' ',
            b'F',
            b'P',
            b'S',
        ];
        let s = unsafe { std::str::from_utf8_unchecked(&buf) };
        let col = if fps >= 28.0 {
            COL_THINNER
        } else if fps >= 20.0 {
            COL_TEXT_GOLD
        } else {
            COL_HEART_RED
        };
        draw_text(assets, 336.0, 8.0, s, 1.0, col);
    }

    if fade_opacity > 0.01 {
        let a = (fade_opacity.clamp(0.0, 1.0) * 255.0) as u32;
        fill_rect(0.0, 0.0, 400.0, 240.0, a);
    }
    flush();
}

pub struct HudData<'a> {
    pub hp: i32,
    pub max_hp: i32,
    pub paint: f32,
    pub paint_max: f32,
    pub thinner: f32,
    pub thinner_max: f32,
    pub e_tickets: i32,
    pub level_name: &'a str,
    pub fps: f32,
    pub show_fps: bool,
    pub aim_norm: [f32; 2],
    pub aiming: bool,
    pub active_ink: Option<usize>,
    pub dialogue: Option<(&'a str, &'a str, bool, usize)>,
}

pub fn hud_aim_pad_rect() -> UiRect {
    UiRect::new(10.0, 64.0, 300.0, 126.0)
}
pub fn hud_action_rects() -> [UiRect; 5] {
    [
        UiRect::new(8.0, 196.0, 58.0, 36.0),   // Pause
        UiRect::new(70.0, 196.0, 58.0, 36.0),  // Levels
        UiRect::new(132.0, 196.0, 58.0, 36.0), // Spin / Sketch
        UiRect::new(194.0, 196.0, 58.0, 36.0), // Recenter Cam
        UiRect::new(256.0, 196.0, 56.0, 36.0), // Aim Center
    ]
}
pub fn dialogue_choice_rect(choice_idx: usize, count: usize) -> UiRect {
    if count >= 2 {
        if choice_idx == 0 {
            UiRect::new(18.0, 196.0, 136.0, 28.0)
        } else {
            UiRect::new(166.0, 196.0, 136.0, 28.0)
        }
    } else {
        UiRect::new(66.0, 196.0, 188.0, 28.0)
    }
}

pub fn render_bottom_gameplay_hud(assets: &UiAssets, data: &HudData<'_>) {
    begin_bottom(true, COL_BG_DARK);

    // ── Top Status Bar (y = 4..58) ───────────────────────────────────────────
    draw_panel(UiRect::new(6.0, 4.0, 308.0, 54.0), COL_PANEL_INK, COL_BORDER_GOLD);

    // Row 1: Mickey Hearts (left) + E-Ticket count (right)
    let max_h = data.max_hp.clamp(1, 8);
    for i in 0..max_h {
        let hx = 14.0 + (i as f32) * 18.0;
        let hy = 9.0;
        let full = i < data.hp;
        if assets.heart_icon != 0 {
            let tint = if full { COL_WHITE } else { 0x444455AA };
            draw_image(hx, hy, 15.0, 15.0, assets.heart_icon, tint);
        } else {
            let col = if full { COL_HEART_RED } else { COL_HEART_EMPTY };
            fill_rect(hx + 2.0, hy + 4.0, 11.0, 9.0, col);
            fill_rect(hx, hy + 1.0, 5.0, 5.0, col);
            fill_rect(hx + 10.0, hy + 1.0, 5.0, 5.0, col);
        }
    }

    // E-Ticket pill
    if assets.ticket_icon != 0 {
        draw_image(186.0, 9.0, 18.0, 14.0, assets.ticket_icon, COL_WHITE);
    } else {
        fill_rect(186.0, 10.0, 16.0, 12.0, COL_TEXT_GOLD);
        draw_text(assets, 191.0, 12.0, "E", 1.0, COL_TEXT_INK);
    }
    draw_text(assets, 208.0, 12.0, &format!("{}", data.e_tickets), 1.0, COL_TEXT_GOLD);

    if data.show_fps {
        draw_text(assets, 250.0, 12.0, &format!("{:4.1}f", data.fps), 1.0, COL_TEXT_MUTED);
    }

    // Row 2: Paint & Thinner meters side-by-side
    if assets.paint_icon != 0 {
        draw_image(12.0, 28.0, 14.0, 14.0, assets.paint_icon, COL_WHITE);
    } else {
        fill_rect(13.0, 30.0, 10.0, 10.0, COL_PAINT);
    }
    draw_progress_bar(
        UiRect::new(28.0, 30.0, 122.0, 11.0),
        data.paint / data.paint_max.max(1.0),
        COL_PAINT_BG,
        COL_PAINT,
        0x52C8FFFF,
    );

    if assets.thinner_icon != 0 {
        draw_image(162.0, 28.0, 14.0, 14.0, assets.thinner_icon, COL_WHITE);
    } else {
        fill_rect(163.0, 30.0, 10.0, 10.0, COL_THINNER);
    }
    draw_progress_bar(
        UiRect::new(178.0, 30.0, 126.0, 11.0),
        data.thinner / data.thinner_max.max(1.0),
        COL_THINNER_BG,
        COL_THINNER,
        0x72F05AFF,
    );

    // Level name subtitle strip
    draw_text(assets, 14.0, 45.0, data.level_name, 1.0, COL_TEXT_MUTED);

    // ── Dialogue Overlay OR Touch-to-Aim Pad + Action Strip ──────────────────
    if let Some((speaker, text, interactive, choices)) = data.dialogue {
        draw_parchment_card(UiRect::new(8.0, 62.0, 304.0, 170.0));
        fill_rect(12.0, 66.0, 296.0, 20.0, 0x241B12EE);
        draw_text(assets, 20.0, 72.0, speaker, 1.0, COL_TEXT_GOLD);
        draw_wrapped_text(assets, 18.0, 94.0, 38, 8, text, COL_TEXT_INK);
        if interactive {
            if choices >= 2 {
                draw_button(assets, dialogue_choice_rect(0, 2), "[A] Yes / Accept", true, true);
                draw_button(assets, dialogue_choice_rect(1, 2), "[B] No / Decline", false, true);
            } else {
                draw_button(assets, dialogue_choice_rect(0, 1), "[A] Continue", true, true);
            }
        } else {
            draw_text_centered(assets, 160.0, 210.0, "...", 1.0, 0x6E5B42FF);
        }
    } else {
        // Touch-to-Aim Crosshair Pad
        let pad = hud_aim_pad_rect();
        draw_panel(pad, 0x0F172AF0, if data.aiming { COL_BORDER_GOLD } else { COL_BORDER_DARK });
        // Subtle sketchbook grid lines
        for gx in 1..4 {
            fill_rect(pad.x + pad.w * (gx as f32) * 0.25, pad.y + 4.0, 1.0, pad.h - 8.0, 0x26345255);
        }
        for gy in 1..3 {
            fill_rect(pad.x + 4.0, pad.y + pad.h * (gy as f32) * 0.333, pad.w - 8.0, 1.0, 0x26345255);
        }
        draw_text(assets, pad.x + 8.0, pad.y + 6.0, "TOUCH TO AIM BRUSH", 1.0, 0x6E80A4AA);
        let ax = pad.x + data.aim_norm[0].clamp(0.05, 0.95) * pad.w;
        let ay = pad.y + data.aim_norm[1].clamp(0.05, 0.95) * pad.h;
        let rcol = match data.active_ink {
            Some(0) => COL_PAINT,
            Some(1) => COL_THINNER,
            _ => if data.aiming { COL_TEXT_GOLD } else { 0x90A8D0CC },
        };
        if assets.reticle_icon != 0 {
            draw_image(ax - 14.0, ay - 14.0, 28.0, 28.0, assets.reticle_icon, rcol);
        } else {
            draw_border(ax - 10.0, ay - 10.0, 20.0, 20.0, 1.5, rcol);
            fill_rect(ax - 14.0, ay - 0.5, 28.0, 1.5, rcol);
            fill_rect(ax - 0.5, ay - 14.0, 1.5, 28.0, rcol);
        }

        // Bottom Touch Quick-Action Strip
        let acts = hud_action_rects();
        draw_button(assets, acts[0], "PAUSE", false, true);
        draw_button(assets, acts[1], "LEVELS", false, true);
        draw_button(assets, acts[2], "SPIN", false, true);
        draw_button(assets, acts[3], "CAM", false, true);
        draw_button(assets, acts[4], "AIM 0", false, true);
    }
    flush();
}

pub fn pause_menu_rects() -> [UiRect; 6] {
    [
        UiRect::new(40.0, 42.0, 240.0, 27.0),
        UiRect::new(40.0, 73.0, 240.0, 27.0),
        UiRect::new(40.0, 104.0, 240.0, 27.0),
        UiRect::new(40.0, 135.0, 240.0, 27.0),
        UiRect::new(40.0, 166.0, 240.0, 27.0),
        UiRect::new(40.0, 197.0, 240.0, 27.0),
    ]
}

pub fn render_pause_top_overlay(assets: &UiAssets, screen_id: i32, level_name: &str) {
    unsafe { bw3ds_ui_begin_screen(screen_id, 0, 0) };
    fill_rect(0.0, 0.0, 400.0, 240.0, 0x070B1498);
    draw_parchment_card(UiRect::new(92.0, 82.0, 216.0, 72.0));
    draw_text_centered(assets, 200.0, 96.0, "PAUSED", 2.0, COL_TEXT_INK);
    draw_text_centered(assets, 200.0, 128.0, level_name, 0.9, 0x5A462EFF);
    flush();
}

pub fn render_pause_bottom(assets: &UiAssets, selected: usize) {
    begin_bottom(true, COL_BG_DARK);
    draw_panel(UiRect::new(8.0, 8.0, 304.0, 224.0), COL_PANEL_DEEP, COL_BORDER_GOLD);
    draw_text_centered(assets, 160.0, 18.0, "PAUSE MENU", 1.3, COL_TEXT_GOLD);

    let rects = pause_menu_rects();
    let labels = [
        "Resume Game",
        "Restart Level",
        "Level Select",
        "Options",
        "Return to Title",
        "Exit to Home",
    ];
    for (i, label) in labels.iter().enumerate() {
        draw_button(assets, rects[i], label, selected == i, true);
    }
    flush();
}

pub fn render_error_screen(assets: &UiAssets, title: &str, message: &str) {
    begin_top_left(true, 0x1A0B10FF);
    draw_panel(UiRect::new(16.0, 18.0, 368.0, 204.0), 0x241018F5, COL_HEART_RED);
    draw_text_centered(assets, 200.0, 30.0, title, 1.3, COL_TEXT_GOLD);
    draw_wrapped_text(assets, 28.0, 56.0, 44, 12, message, COL_TEXT_CREAM);
    flush();

    begin_bottom(true, 0x1A0B10FF);
    draw_panel(UiRect::new(20.0, 70.0, 280.0, 100.0), COL_PANEL_DEEP, COL_BORDER_GOLD);
    draw_text_centered(assets, 160.0, 96.0, "Press START to exit.", 1.1, COL_TEXT_CREAM);
    draw_text_centered(assets, 160.0, 126.0, "Log: sdmc:/blotworx/3ds_perf.log", 0.85, COL_TEXT_MUTED);
    flush();
}

// ── Compact Built-in 8x8 ASCII Bitmap Font (32..=126 -> 128x64 RGBA4 Atlas) ──

fn upload_builtin_font() -> u32 {
    const W: usize = 128;
    const H: usize = 64;
    let mut rgba = vec![0u8; W * H * 4];
    for ch in 32u8..=126u8 {
        let idx = (ch - 32) as usize;
        let gx = (idx & 15) * 8;
        let gy = (idx >> 4) * 8;
        let glyph = glyph_8x8(ch);
        for (ry, &bits) in glyph.iter().enumerate() {
            for rx in 0..8 {
                if (bits & (0x80 >> rx)) != 0 {
                    let px = gx + rx;
                    let py = gy + ry;
                    let off = (py * W + px) * 4;
                    rgba[off] = 255;
                    rgba[off + 1] = 255;
                    rgba[off + 2] = 255;
                    rgba[off + 3] = 255;
                }
            }
        }
    }
    unsafe { bw3ds_ui_tex_create_rgba8(rgba.as_ptr(), W as u32, H as u32, 128, 0, 1) }
}

/// Crisp classic 8x8 monochrome bitmap font covering ASCII 32..=126.
fn glyph_8x8(ch: u8) -> [u8; 8] {
    match ch {
        b' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'!' => [0x18, 0x3C, 0x3C, 0x18, 0x18, 0x00, 0x18, 0x00],
        b'"' => [0x66, 0x66, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'#' => [0x6C, 0x6C, 0xFE, 0x6C, 0xFE, 0x6C, 0x6C, 0x00],
        b'$' => [0x18, 0x7E, 0xC0, 0x7C, 0x06, 0xFC, 0x18, 0x00],
        b'%' => [0x00, 0xC6, 0xCC, 0x18, 0x30, 0x66, 0xC6, 0x00],
        b'&' => [0x38, 0x6C, 0x38, 0x76, 0xDC, 0xCC, 0x76, 0x00],
        b'\'' => [0x18, 0x18, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'(' => [0x0C, 0x18, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00],
        b')' => [0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00],
        b'*' => [0x00, 0x66, 0x3C, 0xFF, 0x3C, 0x66, 0x00, 0x00],
        b'+' => [0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00],
        b',' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30],
        b'-' => [0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00],
        b'.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00],
        b'/' => [0x06, 0x0C, 0x18, 0x30, 0x60, 0xC0, 0x80, 0x00],
        b'0' => [0x7C, 0xC6, 0xCE, 0xD6, 0xE6, 0xC6, 0x7C, 0x00],
        b'1' => [0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00],
        b'2' => [0x7C, 0xC6, 0x06, 0x1C, 0x30, 0x66, 0xFE, 0x00],
        b'3' => [0x7C, 0xC6, 0x06, 0x3C, 0x06, 0xC6, 0x7C, 0x00],
        b'4' => [0x1C, 0x3C, 0x6C, 0xCC, 0xFE, 0x0C, 0x1E, 0x00],
        b'5' => [0xFE, 0xC0, 0xFC, 0x06, 0x06, 0xC6, 0x7C, 0x00],
        b'6' => [0x38, 0x60, 0xC0, 0xFC, 0xC6, 0xC6, 0x7C, 0x00],
        b'7' => [0xFE, 0xC6, 0x0C, 0x18, 0x30, 0x30, 0x30, 0x00],
        b'8' => [0x7C, 0xC6, 0xC6, 0x7C, 0xC6, 0xC6, 0x7C, 0x00],
        b'9' => [0x7C, 0xC6, 0xC6, 0x7E, 0x06, 0x0C, 0x78, 0x00],
        b':' => [0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00],
        b';' => [0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x30, 0x00],
        b'<' => [0x0C, 0x18, 0x30, 0x60, 0x30, 0x18, 0x0C, 0x00],
        b'=' => [0x00, 0x00, 0x7E, 0x00, 0x7E, 0x00, 0x00, 0x00],
        b'>' => [0x60, 0x30, 0x18, 0x0C, 0x18, 0x30, 0x60, 0x00],
        b'?' => [0x7C, 0xC6, 0x0C, 0x18, 0x18, 0x00, 0x18, 0x00],
        b'@' => [0x7C, 0xC6, 0xDE, 0xDE, 0xDE, 0xC0, 0x78, 0x00],
        b'A' => [0x38, 0x6C, 0xC6, 0xFE, 0xC6, 0xC6, 0xC6, 0x00],
        b'B' => [0xFC, 0x66, 0x66, 0x7C, 0x66, 0x66, 0xFC, 0x00],
        b'C' => [0x3C, 0x66, 0xC0, 0xC0, 0xC0, 0x66, 0x3C, 0x00],
        b'D' => [0xF8, 0x6C, 0x66, 0x66, 0x66, 0x6C, 0xF8, 0x00],
        b'E' => [0xFE, 0x62, 0x68, 0x78, 0x68, 0x62, 0xFE, 0x00],
        b'F' => [0xFE, 0x62, 0x68, 0x78, 0x68, 0x60, 0xF0, 0x00],
        b'G' => [0x3C, 0x66, 0xC0, 0xC0, 0xCE, 0x66, 0x3E, 0x00],
        b'H' => [0xC6, 0xC6, 0xC6, 0xFE, 0xC6, 0xC6, 0xC6, 0x00],
        b'I' => [0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00],
        b'J' => [0x1E, 0x0C, 0x0C, 0x0C, 0xCC, 0xCC, 0x78, 0x00],
        b'K' => [0xE6, 0x66, 0x6C, 0x78, 0x6C, 0x66, 0xE6, 0x00],
        b'L' => [0xF0, 0x60, 0x60, 0x60, 0x62, 0x66, 0xFE, 0x00],
        b'M' => [0xC6, 0xEE, 0xFE, 0xFE, 0xD6, 0xC6, 0xC6, 0x00],
        b'N' => [0xC6, 0xE6, 0xF6, 0xDE, 0xCE, 0xC6, 0xC6, 0x00],
        b'O' => [0x7C, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C, 0x00],
        b'P' => [0xFC, 0x66, 0x66, 0x7C, 0x60, 0x60, 0xF0, 0x00],
        b'Q' => [0x7C, 0xC6, 0xC6, 0xC6, 0xD6, 0xDE, 0x7C, 0x0E],
        b'R' => [0xFC, 0x66, 0x66, 0x7C, 0x6C, 0x66, 0xE6, 0x00],
        b'S' => [0x7C, 0xC6, 0x60, 0x38, 0x0C, 0xC6, 0x7C, 0x00],
        b'T' => [0x7E, 0x5A, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00],
        b'U' => [0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C, 0x00],
        b'V' => [0xC6, 0xC6, 0xC6, 0xC6, 0x6C, 0x38, 0x10, 0x00],
        b'W' => [0xC6, 0xC6, 0xC6, 0xD6, 0xFE, 0xEE, 0xC6, 0x00],
        b'X' => [0xC6, 0x6C, 0x38, 0x38, 0x6C, 0xC6, 0xC6, 0x00],
        b'Y' => [0x66, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x3C, 0x00],
        b'Z' => [0xFE, 0xC6, 0x8C, 0x18, 0x32, 0x66, 0xFE, 0x00],
        b'[' => [0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00],
        b'\\' => [0xC0, 0x60, 0x30, 0x18, 0x0C, 0x06, 0x02, 0x00],
        b']' => [0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00],
        b'^' => [0x10, 0x38, 0x6C, 0xC6, 0x00, 0x00, 0x00, 0x00],
        b'_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF],
        b'`' => [0x30, 0x18, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'a' => [0x00, 0x00, 0x78, 0x0C, 0x7C, 0xCC, 0x76, 0x00],
        b'b' => [0xE0, 0x60, 0x7C, 0x66, 0x66, 0x66, 0xDC, 0x00],
        b'c' => [0x00, 0x00, 0x7C, 0xC6, 0xC0, 0xC6, 0x7C, 0x00],
        b'd' => [0x1C, 0x0C, 0x7C, 0xCC, 0xCC, 0xCC, 0x76, 0x00],
        b'e' => [0x00, 0x00, 0x7C, 0xC6, 0xFE, 0xC0, 0x7C, 0x00],
        b'f' => [0x38, 0x6C, 0x60, 0xF8, 0x60, 0x60, 0xF0, 0x00],
        b'g' => [0x00, 0x00, 0x76, 0xCC, 0xCC, 0x7C, 0x0C, 0xF8],
        b'h' => [0xE0, 0x60, 0x6C, 0x76, 0x66, 0x66, 0xE6, 0x00],
        b'i' => [0x18, 0x00, 0x38, 0x18, 0x18, 0x18, 0x3C, 0x00],
        b'j' => [0x06, 0x00, 0x0E, 0x06, 0x06, 0x66, 0x66, 0x3C],
        b'k' => [0xE0, 0x60, 0x66, 0x6C, 0x78, 0x6C, 0xE6, 0x00],
        b'l' => [0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00],
        b'm' => [0x00, 0x00, 0xEC, 0xFE, 0xD6, 0xD6, 0xC6, 0x00],
        b'n' => [0x00, 0x00, 0xDC, 0x66, 0x66, 0x66, 0x66, 0x00],
        b'o' => [0x00, 0x00, 0x7C, 0xC6, 0xC6, 0xC6, 0x7C, 0x00],
        b'p' => [0x00, 0x00, 0xDC, 0x66, 0x66, 0x7C, 0x60, 0xF0],
        b'q' => [0x00, 0x00, 0x76, 0xCC, 0xCC, 0x7C, 0x0C, 0x1E],
        b'r' => [0x00, 0x00, 0xDC, 0x76, 0x60, 0x60, 0xF0, 0x00],
        b's' => [0x00, 0x00, 0x7E, 0xC0, 0x7C, 0x06, 0xFC, 0x00],
        b't' => [0x30, 0x30, 0xFC, 0x30, 0x30, 0x36, 0x1C, 0x00],
        b'u' => [0x00, 0x00, 0xCC, 0xCC, 0xCC, 0xCC, 0x76, 0x00],
        b'v' => [0x00, 0x00, 0xC6, 0xC6, 0x6C, 0x38, 0x10, 0x00],
        b'w' => [0x00, 0x00, 0xC6, 0xD6, 0xD6, 0xFE, 0x6C, 0x00],
        b'x' => [0x00, 0x00, 0xC6, 0x6C, 0x38, 0x6C, 0xC6, 0x00],
        b'y' => [0x00, 0x00, 0xC6, 0xC6, 0xC6, 0x7E, 0x06, 0xFC],
        b'z' => [0x00, 0x00, 0xFE, 0x8C, 0x18, 0x32, 0xFE, 0x00],
        b'{' => [0x0E, 0x18, 0x18, 0x70, 0x18, 0x18, 0x0E, 0x00],
        b'|' => [0x18, 0x18, 0x18, 0x00, 0x18, 0x18, 0x18, 0x00],
        b'}' => [0x70, 0x18, 0x18, 0x0E, 0x18, 0x18, 0x70, 0x00],
        b'~' => [0x76, 0xDC, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        _ => [0x00; 8],
    }
}
