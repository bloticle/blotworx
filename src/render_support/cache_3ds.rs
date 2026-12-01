//! Pre-processed Nintendo 3DS asset cache codecs (`BW3T` textures + `BW3M` QEM-decimated meshes).
//!
//! Shared between the offline PC pre-processor (`blotworx_3ds_prep`) and the `target_os = "horizon"`
//! runtime. Uses zero extra dependencies so 3DS ARM11, Android, and Web builds stay lean.
use super::{
    nif::MaterialBindings,
    scene::CachedNifMesh,
    viewport3d::TextureSampler,
};
use crate::nif_textures::UvTransform;
use std::sync::Arc;

pub const BW3T_MAGIC: &[u8; 4] = b"BW3T";
pub const BW3T_HEADER_LEN: usize = 16;
/// Bit flag packed into decoded texture `width` to signal pre-swizzled `BW3T` bytes on 3DS.
pub const BW3T_WIDTH_FLAG: u32 = 0x8000_0000;

pub const BW3M_MAGIC: &[u8; 4] = b"BW3M";
pub const BW3M_VERSION: u16 = 1;

#[inline]
pub fn is_bw3t(data: &[u8]) -> bool {
    data.len() >= BW3T_HEADER_LEN && &data[0..4] == BW3T_MAGIC
}

#[inline]
pub fn is_bw3m(data: &[u8]) -> bool {
    data.len() >= 8 && &data[0..4] == BW3M_MAGIC
}

/// Parse a `BW3T` header and return `(width, height, is_rgba4444, tiled_bytes)`.
pub fn parse_bw3t(data: &[u8]) -> Option<(u32, u32, bool, &[u8])> {
    if !is_bw3t(data) {
        return None;
    }
    let w = u16::from_le_bytes([data[4], data[5]]) as u32;
    let h = u16::from_le_bytes([data[6], data[7]]) as u32;
    let is_rgba4 = data[8] != 0;
    let expected = (w as usize).checked_mul(h as usize)?.checked_mul(2)?;
    let tiled = data.get(BW3T_HEADER_LEN..BW3T_HEADER_LEN + expected)?;
    if w < 8 || h < 8 {
        return None;
    }
    Some((w, h, is_rgba4, tiled))
}

#[inline]
fn morton_8x8(px: u32, py: u32) -> usize {
    let x = px & 7;
    let y = py & 7;
    ((x & 1) | ((y & 1) << 1) | ((x & 2) << 1) | ((y & 2) << 2) | ((x & 4) << 2) | ((y & 4) << 3))
        as usize
}

#[inline]
pub fn clamp_pow2_dim(v: u32, max_dim: u32) -> u32 {
    let mut p = 8u32;
    while (p << 1) <= v && (p << 1) <= max_dim {
        p <<= 1;
    }
    p.min(max_dim).max(8)
}

/// Encode RGBA8 pixels into a pre-swizzled PICA200 `BW3T` payload (RGB565 or RGBA4444, Y-flipped
/// to match `bw3ds_tex_create_rgba8` / `upload_tex_morton` for 3D NIF textures).
/// Uses high-quality Lanczos3 downsampling when dimensions exceed `max_dim`.
pub fn encode_bw3t_rgba8(rgba: &[u8], width: u32, height: u32, max_dim: u32) -> Option<Vec<u8>> {
    if width == 0 || height == 0 || rgba.len() < (width as usize) * (height as usize) * 4 {
        return None;
    }
    let tw = clamp_pow2_dim(width, max_dim);
    let th = clamp_pow2_dim(height, max_dim);

    let resized_buf: Vec<u8>;
    let src: &[u8] = if width == tw && height == th {
        rgba
    } else if let Some(img) =
        image::RgbaImage::from_raw(width, height, rgba[..(width * height * 4) as usize].to_vec())
    {
        resized_buf =
            image::imageops::resize(&img, tw, th, image::imageops::FilterType::Lanczos3).into_raw();
        &resized_buf
    } else {
        return None;
    };

    let has_alpha = src.chunks_exact(4).any(|px| px[3] < 248);
    let mut out = vec![0u8; BW3T_HEADER_LEN + (tw * th * 2) as usize];
    out[0..4].copy_from_slice(BW3T_MAGIC);
    out[4..6].copy_from_slice(&(tw as u16).to_le_bytes());
    out[6..8].copy_from_slice(&(th as u16).to_le_bytes());
    out[8] = u8::from(has_alpha);

    let tiles_x = tw / 8;
    let tiles_y = th / 8;
    let pix_out = &mut out[BW3T_HEADER_LEN..];

    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let tile_base = ((ty * tiles_x + tx) * 64) as usize;
            for py in 0..8 {
                let dy = ty * 8 + py;
                let sy = th - 1 - dy; // single Y-flip matching upload_tex_morton(flip_y = 1)
                let row_off = (sy * tw) as usize;
                for px in 0..8 {
                    let dx = tx * 8 + px;
                    let idx = (row_off + dx as usize) * 4;
                    let texel: u16 = if has_alpha {
                        let r = (src[idx] >> 4) as u16;
                        let g = (src[idx + 1] >> 4) as u16;
                        let b = (src[idx + 2] >> 4) as u16;
                        let a = (src[idx + 3] >> 4) as u16;
                        (r << 12) | (g << 8) | (b << 4) | a
                    } else {
                        let r = (src[idx] >> 3) as u16;
                        let g = (src[idx + 1] >> 2) as u16;
                        let b = (src[idx + 2] >> 3) as u16;
                        (r << 11) | (g << 5) | b
                    };
                    let off = (tile_base + morton_8x8(px, py)) * 2;
                    pix_out[off..off + 2].copy_from_slice(&texel.to_le_bytes());
                }
            }
        }
    }
    Some(out)
}

fn write_opt_str(out: &mut Vec<u8>, s: Option<&str>) {
    match s {
        Some(text) => {
            let b = text.as_bytes();
            out.extend_from_slice(&(b.len() as u16).to_le_bytes());
            out.extend_from_slice(b);
        }
        None => out.extend_from_slice(&u16::MAX.to_le_bytes()),
    }
}

fn read_opt_str(cur: &mut &[u8]) -> Option<Option<String>> {
    let len = read_u16(cur)?;
    if len == u16::MAX {
        return Some(None);
    }
    let len = len as usize;
    if cur.len() < len {
        return None;
    }
    let s = std::str::from_utf8(&cur[..len]).ok()?.to_owned();
    *cur = &cur[len..];
    Some(Some(s))
}

#[inline]
fn read_u8(cur: &mut &[u8]) -> Option<u8> {
    let (&b, rest) = cur.split_first()?;
    *cur = rest;
    Some(b)
}

#[inline]
fn read_u16(cur: &mut &[u8]) -> Option<u16> {
    if cur.len() < 2 {
        return None;
    }
    let v = u16::from_le_bytes([cur[0], cur[1]]);
    *cur = &cur[2..];
    Some(v)
}

#[inline]
fn read_u32(cur: &mut &[u8]) -> Option<u32> {
    if cur.len() < 4 {
        return None;
    }
    let v = u32::from_le_bytes([cur[0], cur[1], cur[2], cur[3]]);
    *cur = &cur[4..];
    Some(v)
}

#[inline]
fn read_f32(cur: &mut &[u8]) -> Option<f32> {
    Some(f32::from_bits(read_u32(cur)?))
}

/// Convert a `nif::CachedSubmesh` into a lean `CachedNifMesh` ready for 3DS optimization & encoding.
pub fn submesh_to_cached(m: super::nif::CachedSubmesh) -> CachedNifMesh {
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for p in &m.positions {
        for ax in 0..3 {
            mn[ax] = mn[ax].min(p[ax]);
            mx[ax] = mx[ax].max(p[ax]);
        }
    }
    CachedNifMesh {
        source_attributes: None,
        extra_uvs: None,
        mesh_index: m.mesh_index,
        source_indices: m.source_indices,
        mesh_to_model: m.mesh_to_model,
        hierarchy_path: m.hierarchy_path,
        colour_indices: m.colour_indices,
        colour_count: m.colour_count,
        uv_transform: m.uv_transform,
        material: m.material,
        sampler: m.sampler,
        positions: Vec::new(),
        normals: None,
        uvs: None,
        indices: m.indices,
        texture_name: m.texture_name,
        aabb_min: mn,
        aabb_max: mx,
        v_data: m.v_data,
    }
}

/// Encode pre-extracted (and optionally QEM-decimated) static submeshes into compact `BW3M` bytes.
/// Each vertex is stored in 28 bytes (pos `3*f32`, norm `3*i8`, pad `u8`, uv `2*f32`, col `4*u8`),
/// and indices are stored as `u16` when `vert_count <= 65535` (virtually all Wii submeshes).
pub fn encode_bw3m(meshes: &[CachedNifMesh]) -> Option<Vec<u8>> {
    if meshes.len() > u16::MAX as usize {
        return None;
    }
    let mut out = Vec::with_capacity(4096);
    out.extend_from_slice(BW3M_MAGIC);
    out.extend_from_slice(&BW3M_VERSION.to_le_bytes());
    out.extend_from_slice(&(meshes.len() as u16).to_le_bytes());

    for m in meshes {
        let v_count = m.v_data.len() / 12;
        if v_count > u16::MAX as usize {
            return None;
        }
        out.extend_from_slice(&(m.mesh_index as u32).to_le_bytes());
        for row in &m.mesh_to_model {
            for &f in row {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        for &f in &m.aabb_min {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for &f in &m.aabb_max {
            out.extend_from_slice(&f.to_le_bytes());
        }
        // hierarchy_path
        match &m.hierarchy_path {
            Some(path) if path.len() < u16::MAX as usize => {
                out.extend_from_slice(&(path.len() as u16).to_le_bytes());
                for &id in path {
                    out.extend_from_slice(&id.to_le_bytes());
                }
            }
            _ => out.extend_from_slice(&u16::MAX.to_le_bytes()),
        }
        // colour_count
        out.extend_from_slice(&(m.colour_count.map(|c| c as u32).unwrap_or(u32::MAX)).to_le_bytes());
        // texture_name & material summary
        write_opt_str(&mut out, m.texture_name.as_deref());
        write_opt_str(&mut out, m.material.shader.as_deref());
        let mut mat_bits = 0u8;
        if m.material.legacy_alpha_flags.is_some() {
            mat_bits |= 1;
        }
        if m.material.legacy_alpha_threshold.is_some() {
            mat_bits |= 2;
        }
        if matches!(m.material.legacy_depth_flags, Some(Ok(_))) {
            mat_bits |= 4;
        }
        if matches!(m.material.legacy_stencil_flags, Some(Ok(_))) {
            mat_bits |= 8;
        }
        if m.material.has_vertex_colors {
            mat_bits |= 16;
        }
        if m.uv_transform.is_some() {
            mat_bits |= 32;
        }
        if m.colour_indices.is_some() {
            mat_bits |= 64;
        }
        out.push(mat_bits);
        if let Some(v) = m.material.legacy_alpha_flags {
            out.extend_from_slice(&v.to_le_bytes());
        }
        if let Some(v) = m.material.legacy_alpha_threshold {
            out.push(v);
        }
        if let Some(Ok(v)) = m.material.legacy_depth_flags {
            out.extend_from_slice(&v.to_le_bytes());
        }
        if let Some(Ok(v)) = m.material.legacy_stencil_flags {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&m.sampler.wrap_u.to_le_bytes());
        out.extend_from_slice(&m.sampler.wrap_v.to_le_bytes());
        if let Some(uvt) = &m.uv_transform {
            for f in [
                uvt.translation[0],
                uvt.translation[1],
                uvt.scale[0],
                uvt.scale[1],
                uvt.rotation,
                uvt.center[0],
                uvt.center[1],
            ] {
                out.extend_from_slice(&f.to_le_bytes());
            }
            out.extend_from_slice(&uvt.method.to_le_bytes());
        }

        // Vertices (28 bytes each)
        out.extend_from_slice(&(v_count as u32).to_le_bytes());
        for v in m.v_data.chunks_exact(12) {
            out.extend_from_slice(&v[0].to_le_bytes());
            out.extend_from_slice(&v[1].to_le_bytes());
            out.extend_from_slice(&v[2].to_le_bytes());
            let nx = (v[3].clamp(-1.0, 1.0) * 127.0).round() as i8;
            let ny = (v[4].clamp(-1.0, 1.0) * 127.0).round() as i8;
            let nz = (v[5].clamp(-1.0, 1.0) * 127.0).round() as i8;
            out.push(nx as u8);
            out.push(ny as u8);
            out.push(nz as u8);
            out.push(0);
            out.extend_from_slice(&v[6].to_le_bytes());
            out.extend_from_slice(&v[7].to_le_bytes());
            out.push((v[8].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((v[9].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((v[10].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((v[11].clamp(0.0, 1.0) * 255.0).round() as u8);
        }

        // Indices (u16)
        out.extend_from_slice(&(m.indices.len() as u32).to_le_bytes());
        for &idx in m.indices.iter() {
            if idx > u16::MAX as u32 {
                return None;
            }
            out.extend_from_slice(&(idx as u16).to_le_bytes());
        }

        // colour_indices (for 100% authentic baked vertex lighting!)
        if let Some(ci) = &m.colour_indices {
            let max_ci = ci.iter().copied().max().unwrap_or(0);
            let wide = max_ci > u16::MAX as u32;
            out.push(u8::from(wide));
            out.extend_from_slice(&(ci.len() as u32).to_le_bytes());
            if wide {
                for &c in ci {
                    out.extend_from_slice(&c.to_le_bytes());
                }
            } else {
                for &c in ci {
                    out.extend_from_slice(&(c as u16).to_le_bytes());
                }
            }
        }
    }
    Some(out)
}

/// Fast-decode a `BW3M` payload directly into `Vec<CachedNifMesh>` with zero NIF/GX parsing.
pub fn decode_bw3m(data: &[u8]) -> Option<Vec<CachedNifMesh>> {
    if !is_bw3m(data) {
        return None;
    }
    let mut cur = &data[4..];
    let version = read_u16(&mut cur)?;
    if version != BW3M_VERSION {
        return None;
    }
    let count = read_u16(&mut cur)? as usize;
    let mut meshes = Vec::with_capacity(count);

    for _ in 0..count {
        let mesh_index = read_u32(&mut cur)? as usize;
        let mut mesh_to_model = [[0.0f32; 4]; 4];
        for row in &mut mesh_to_model {
            for cell in row {
                *cell = read_f32(&mut cur)?;
            }
        }
        let aabb_min = [read_f32(&mut cur)?, read_f32(&mut cur)?, read_f32(&mut cur)?];
        let aabb_max = [read_f32(&mut cur)?, read_f32(&mut cur)?, read_f32(&mut cur)?];
        let hp_len = read_u16(&mut cur)?;
        let hierarchy_path = if hp_len == u16::MAX {
            None
        } else {
            let mut path = Vec::with_capacity(hp_len as usize);
            for _ in 0..hp_len {
                path.push(read_u32(&mut cur)?);
            }
            Some(path)
        };
        let cc_raw = read_u32(&mut cur)?;
        let colour_count = (cc_raw != u32::MAX).then_some(cc_raw as usize);
        let texture_name = read_opt_str(&mut cur)?;
        let shader = read_opt_str(&mut cur)?;
        let mat_bits = read_u8(&mut cur)?;

        let legacy_alpha_flags = if (mat_bits & 1) != 0 {
            Some(read_u16(&mut cur)?)
        } else {
            None
        };
        let legacy_alpha_threshold = if (mat_bits & 2) != 0 {
            Some(read_u8(&mut cur)?)
        } else {
            None
        };
        let legacy_depth_flags = if (mat_bits & 4) != 0 {
            Some(Ok(read_u16(&mut cur)?))
        } else {
            None
        };
        let legacy_stencil_flags = if (mat_bits & 8) != 0 {
            Some(Ok(read_u16(&mut cur)?))
        } else {
            None
        };
        let has_vertex_colors = (mat_bits & 16) != 0;
        let wrap_u = read_u32(&mut cur)?;
        let wrap_v = read_u32(&mut cur)?;
        let mut sampler = TextureSampler::default();
        sampler.wrap_u = wrap_u;
        sampler.wrap_v = wrap_v;

        let uv_transform = if (mat_bits & 32) != 0 {
            let tx = read_f32(&mut cur)?;
            let ty = read_f32(&mut cur)?;
            let sx = read_f32(&mut cur)?;
            let sy = read_f32(&mut cur)?;
            let rot = read_f32(&mut cur)?;
            let cx = read_f32(&mut cur)?;
            let cy = read_f32(&mut cur)?;
            let method = read_u32(&mut cur)?;
            Some(UvTransform {
                translation: [tx, ty],
                scale: [sx, sy],
                rotation: rot,
                method,
                center: [cx, cy],
            })
        } else {
            None
        };

        let v_count = read_u32(&mut cur)? as usize;
        if cur.len() < v_count.checked_mul(28)? {
            return None;
        }
        let mut v_data = Vec::with_capacity(v_count * 12);
        let inv127 = 1.0f32 / 127.0;
        let inv255 = 1.0f32 / 255.0;
        for _ in 0..v_count {
            let px = read_f32(&mut cur)?;
            let py = read_f32(&mut cur)?;
            let pz = read_f32(&mut cur)?;
            let nx = (read_u8(&mut cur)? as i8) as f32 * inv127;
            let ny = (read_u8(&mut cur)? as i8) as f32 * inv127;
            let nz = (read_u8(&mut cur)? as i8) as f32 * inv127;
            let _pad = read_u8(&mut cur)?;
            let u = read_f32(&mut cur)?;
            let v = read_f32(&mut cur)?;
            let r = read_u8(&mut cur)? as f32 * inv255;
            let g = read_u8(&mut cur)? as f32 * inv255;
            let b = read_u8(&mut cur)? as f32 * inv255;
            let a = read_u8(&mut cur)? as f32 * inv255;
            v_data.extend_from_slice(&[px, py, pz, nx, ny, nz, u, v, r, g, b, a]);
        }

        let i_count = read_u32(&mut cur)? as usize;
        if cur.len() < i_count.checked_mul(2)? {
            return None;
        }
        let mut indices = Vec::with_capacity(i_count);
        for _ in 0..i_count {
            indices.push(read_u16(&mut cur)? as u32);
        }

        let colour_indices = if (mat_bits & 64) != 0 {
            let wide = read_u8(&mut cur)? != 0;
            let ci_len = read_u32(&mut cur)? as usize;
            let mut ci = Vec::with_capacity(ci_len);
            if wide {
                for _ in 0..ci_len {
                    ci.push(read_u32(&mut cur)?);
                }
            } else {
                for _ in 0..ci_len {
                    ci.push(read_u16(&mut cur)? as u32);
                }
            }
            Some(ci)
        } else {
            None
        };

        let mut material = MaterialBindings::default();
        material.shader = shader;
        material.legacy_alpha_flags = legacy_alpha_flags;
        material.legacy_alpha_threshold = legacy_alpha_threshold;
        material.legacy_depth_flags = legacy_depth_flags;
        material.legacy_stencil_flags = legacy_stencil_flags;
        material.has_vertex_colors = has_vertex_colors;

        meshes.push(CachedNifMesh {
            source_attributes: None,
            extra_uvs: None,
            mesh_index,
            source_indices: None,
            mesh_to_model,
            hierarchy_path,
            colour_indices,
            colour_count,
            uv_transform,
            material: Arc::new(material),
            sampler,
            positions: Vec::new(),
            normals: None,
            uvs: None,
            indices: Arc::new(indices),
            texture_name,
            aabb_min,
            aabb_max,
            v_data: Arc::new(v_data),
        });
    }
    Some(meshes)
}
