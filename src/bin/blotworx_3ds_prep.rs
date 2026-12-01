//! Offline Nintendo 3DS Asset Pre-Processor for Blotworx Engine.
//!
//! Reads extracted Wii `DATA/files/packfiles/*.pak` and writes optimized 3DS cache packfiles to
//! `DATA/files/3ds_cache/packfiles/*.pak` (leaving original Wii data 100% untouched):
//!   1. Strips unused desktop/Wii payloads (`.bnk`, `.gsa`, `.bik`, `.r3mt`, `.rcla`).
//!   2. Stores packfile entries uncompressed (`compress = false`) to eliminate slow ARM11 zlib inflate.
//!   3. Pre-decodes, Lanczos3-downscales, and Morton-swizzles textures into PICA200 native `BW3T`
//!      (64x64 world / 128x128 hero & HUD, RGB565 / RGBA4444).
//!   4. Simplifies dense static environment/prop meshes using `meshopt` (Garland-Heckbert QEM with
//!      normal + UV attribute weights and `LockBorder` seam protection) + vertex cache/fetch
//!      optimization, emitting compact `<nif>.bw3m` sidecar payloads while preserving baked lighting
//!      `colour_indices` and keeping characters/small props untouched.

#[cfg(any(target_os = "android", target_os = "horizon", target_os = "emscripten"))]
fn main() {
    eprintln!("blotworx_3ds_prep is a desktop PC offline asset pre-processor.");
}

#[cfg(not(any(target_os = "android", target_os = "horizon", target_os = "emscripten")))]
fn main() -> anyhow::Result<()> {
    desktop::run()
}

#[cfg(not(any(target_os = "android", target_os = "horizon", target_os = "emscripten")))]
mod desktop {
    use anyhow::{Context, Result};
    use blotworx::pack_io;
    use blotworx::render_support::{cache_3ds, nif, scene::CachedNifMesh};
    use epic_mickey_lib_rs::nif_file::NifFile;
    use epic_mickey_lib_rs::packfile::{EndianDependentString, Packfile, VirtualFile};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Instant;

    #[derive(Clone)]
    struct Config {
        out_pack_dir: PathBuf,
        pack_filter: Option<Vec<String>>,
        world_tex_dim: u32,
        hero_tex_dim: u32,
        enable_decimation: bool,
    }

    #[derive(Default)]
    struct Stats {
        packs_done: AtomicUsize,
        files_stripped: AtomicUsize,
        textures_baked: AtomicUsize,
        meshes_baked: AtomicUsize,
        tris_before: AtomicU64,
        tris_after: AtomicU64,
        bytes_in: AtomicU64,
        bytes_out: AtomicU64,
    }

    pub fn run() -> Result<()> {
        let mut args = std::env::args().skip(1);
        let mut root_arg: Option<String> = None;
        let mut pack_filter: Option<Vec<String>> = None;
        let mut world_tex_dim = 64u32;
        let mut hero_tex_dim = 128u32;
        let mut enable_decimation = true;

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--packs" => {
                    let list = args.next().context("--packs requires comma-separated pack names")?;
                    pack_filter = Some(
                        list.split(',')
                            .map(|s| s.trim().to_ascii_lowercase())
                            .filter(|s| !s.is_empty())
                            .collect(),
                    );
                }
                "--max-tex" => {
                    world_tex_dim = args
                        .next()
                        .context("--max-tex requires a power of two (32/64/128)")?
                        .parse()?;
                }
                "--hero-tex" => {
                    hero_tex_dim = args
                        .next()
                        .context("--hero-tex requires a power of two (64/128)")?
                        .parse()?;
                }
                "--no-decimate" => {
                    enable_decimation = false;
                }
                "-h" | "--help" => {
                    println!(
                        "Usage: blotworx_3ds_prep <DATA_OR_FILES_DIR> [--packs a.pak,b.pak] [--max-tex 64] [--hero-tex 128] [--no-decimate]"
                    );
                    return Ok(());
                }
                _ if root_arg.is_none() => root_arg = Some(arg),
                other => anyhow::bail!("Unknown argument: {other}"),
            }
        }

        let raw_root = PathBuf::from(
            root_arg.context("Pass path to extracted Wii DATA or DATA/files directory")?,
        );
        let files_root = resolve_files_root(&raw_root)?;
        let src_pack_dir = files_root.join("packfiles");
        let out_pack_dir = files_root.join("3ds_cache").join("packfiles");
        std::fs::create_dir_all(&out_pack_dir)?;

        let cfg = Config {
            out_pack_dir: out_pack_dir.clone(),
            pack_filter,
            world_tex_dim,
            hero_tex_dim,
            enable_decimation,
        };

        let mut pak_paths: Vec<PathBuf> = std::fs::read_dir(&src_pack_dir)?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("pak"))
            })
            .filter(|p| {
                let Some(filter) = &cfg.pack_filter else {
                    return true;
                };
                let name = p
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_ascii_lowercase();
                filter.iter().any(|f| name == *f || name.starts_with(f))
            })
            .collect();
        pak_paths.sort();

        let total = pak_paths.len();
        println!(
            "Blotworx 3DS Asset Pre-Processor: {} packfile(s) -> {}",
            total,
            out_pack_dir.display()
        );
        println!(
            "  Texture budget: world={}px, hero/HUD={}px (Lanczos3 + PICA200 Morton RGB565/RGBA4444)",
            cfg.world_tex_dim, cfg.hero_tex_dim
        );
        println!(
            "  Mesh decimation: {}",
            if cfg.enable_decimation {
                "meshopt QEM (LockBorder + Normal/UV weighted, characters untouched)"
            } else {
                "disabled"
            }
        );

        let started = Instant::now();
        let stats = Arc::new(Stats::default());
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4);
        let next_idx = AtomicUsize::new(0);

        std::thread::scope(|scope| {
            for _ in 0..threads {
                let cfg = &cfg;
                let pak_paths = &pak_paths;
                let next_idx = &next_idx;
                let stats = &stats;
                scope.spawn(move || {
                    loop {
                        let i = next_idx.fetch_add(1, Ordering::Relaxed);
                        if i >= pak_paths.len() {
                            break;
                        }
                        let path = &pak_paths[i];
                        let name = path
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .into_owned();
                        if let Err(err) = process_pack(path, cfg, stats) {
                            eprintln!("  [WARN] {name}: {err:#}");
                        } else {
                            let done = stats.packs_done.fetch_add(1, Ordering::Relaxed) + 1;
                            if done % 10 == 0 || done == total {
                                println!("  [{done}/{total}] processed {name}");
                            }
                        }
                    }
                });
            }
        });

        let elapsed = started.elapsed().as_secs_f32();
        let tb = stats.tris_before.load(Ordering::Relaxed);
        let ta = stats.tris_after.load(Ordering::Relaxed);
        let pct = if tb > 0 {
            (ta as f64 / tb as f64) * 100.0
        } else {
            100.0
        };
        println!(
            "\nDone in {:.1}s! Packs: {}, Stripped: {}, BW3T textures: {}, BW3M NIFs: {}",
            elapsed,
            stats.packs_done.load(Ordering::Relaxed),
            stats.files_stripped.load(Ordering::Relaxed),
            stats.textures_baked.load(Ordering::Relaxed),
            stats.meshes_baked.load(Ordering::Relaxed),
        );
        println!(
            "  Static mesh triangles: {} -> {} ({:.1}% kept)",
            tb, ta, pct
        );
        println!(
            "  Packfile disk size: {:.1} MiB -> {:.1} MiB (uncompressed fast-load)",
            stats.bytes_in.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0),
            stats.bytes_out.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0),
        );
        Ok(())
    }

    fn resolve_files_root(raw: &Path) -> Result<PathBuf> {
        if raw.join("packfiles").is_dir() {
            Ok(raw.to_path_buf())
        } else if raw.join("DATA/files/packfiles").is_dir() {
            Ok(raw.join("DATA/files"))
        } else if raw.join("files/packfiles").is_dir() {
            Ok(raw.join("files"))
        } else {
            anyhow::bail!(
                "Could not find packfiles/ under {} (pass DATA or DATA/files)",
                raw.display()
            );
        }
    }

    fn should_strip(path_lower: &str) -> bool {
        // Keep .r3mt and .rcla (tiny 1-3 KB XMLs needed by particle emitters, brush hose, blast FX, and pickups!)
        path_lower.ends_with(".bnk")
            || path_lower.ends_with(".gsa")
            || path_lower.ends_with(".bik")
    }

    fn is_hero_or_hud_texture(path_lower: &str) -> bool {
        path_lower.contains("mickey")
            || path_lower.contains("gremlin")
            || path_lower.contains("oswald")
            || path_lower.contains("hud")
            || path_lower.contains("font")
            || path_lower.contains("ui_")
            || path_lower.contains("/ui/")
    }

    fn is_texture_candidate(path_lower: &str) -> bool {
        path_lower.ends_with(".dds")
            || path_lower.ends_with(".dds_wii")
            || path_lower.ends_with(".tga")
            || path_lower.ends_with(".tex")
            || path_lower.ends_with(".nif_wii") && (path_lower.contains("/textures/") || path_lower.starts_with("textures/"))
    }

    fn is_static_mesh_candidate(path_lower: &str) -> bool {
        if !(path_lower.ends_with(".nif_wii") || path_lower.ends_with(".nif")) {
            return false;
        }
        // Keep characters, animations, FX, HUD, and phantom/collision helpers untouched!
        let excluded = path_lower.contains("character")
            || path_lower.contains("mickey")
            || path_lower.contains("gremlin")
            || path_lower.contains("oswald")
            || path_lower.contains("blotling")
            || path_lower.contains("spatter")
            || path_lower.contains("sweeper")
            || path_lower.contains("seers")
            || path_lower.contains("phantom")
            || path_lower.contains("particles")
            || path_lower.contains("/fx/")
            || path_lower.contains("_fx")
            || path_lower.contains("/ui/")
            || path_lower.contains("/hud/")
            || path_lower.contains("/textures/")
            || path_lower.starts_with("textures/");
        !excluded
    }

    /// Simplify a single submesh using `meshopt::simplify_with_attributes` with LockBorder
    /// + Normal/UV attribute weights, then optimize vertex cache & compact vertex buffer
    /// while preserving `colour_indices` and `colour_count` for authentic baked lighting!
    fn optimize_submesh(
        mesh: &mut CachedNifMesh,
        enable_decimation: bool,
        stats: &Stats,
    ) {
        let v_count = mesh.v_data.len() / 12;
        let orig_indices = mesh.indices.as_ref();
        let orig_tris = orig_indices.len() / 3;
        if v_count < 3 || orig_tris < 1 || v_count > u16::MAX as usize {
            return;
        }
        stats.tris_before.fetch_add(orig_tris as u64, Ordering::Relaxed);

        // Build position-only byte slice + 5-float normal+UV attribute slice for meshopt
        let mut pos_bytes = Vec::with_capacity(v_count * 12);
        let mut attrs = Vec::with_capacity(v_count * 5);
        for v in mesh.v_data.chunks_exact(12) {
            pos_bytes.extend_from_slice(&v[0].to_le_bytes());
            pos_bytes.extend_from_slice(&v[1].to_le_bytes());
            pos_bytes.extend_from_slice(&v[2].to_le_bytes());
            attrs.extend_from_slice(&[v[3], v[4], v[5], v[6], v[7]]);
        }

        let adapter = match meshopt::VertexDataAdapter::new(&pos_bytes, 12, 0) {
            Ok(a) => a,
            Err(_) => {
                stats.tris_after.fetch_add(orig_tris as u64, Ordering::Relaxed);
                return;
            }
        };

        let simplified_indices: Vec<u32> = if enable_decimation && orig_tris > 60 {
            let (ratio, max_err, min_tris) = if orig_tris > 450 {
                (0.34f32, 0.028f32, 84usize)
            } else if orig_tris > 150 {
                (0.48f32, 0.022f32, 64usize)
            } else {
                (0.68f32, 0.015f32, 42usize)
            };
            let target_indices = (((orig_tris as f32 * ratio).round() as usize).max(min_tris)) * 3;
            let weights = [0.5f32, 0.5, 0.5, 0.5, 0.5];
            let locks = vec![false; v_count];
            let mut result_err = 0.0f32;
            let out = meshopt::simplify_with_attributes_and_locks(
                orig_indices,
                &adapter,
                &attrs,
                &weights,
                5 * std::mem::size_of::<f32>(),
                &locks,
                target_indices,
                max_err,
                meshopt::SimplifyOptions::LockBorder,
                Some(&mut result_err),
            );
            if out.len() >= 3 && out.len() < orig_indices.len() {
                out
            } else {
                orig_indices.clone()
            }
        } else {
            orig_indices.clone()
        };

        // Optimize triangle order for PICA200 post-transform vertex cache
        let vcache_indices = meshopt::optimize_vertex_cache(&simplified_indices, v_count);

        // Compact surviving vertices in first-use order (optimal vertex fetch locality!)
        // and preserve exact `colour_indices` provenance for retail Wii baked lighting.
        let mut old_to_new = vec![u32::MAX; v_count];
        let mut new_to_old: Vec<usize> = Vec::with_capacity(v_count);
        let mut final_indices = Vec::with_capacity(vcache_indices.len());
        for &old_i in &vcache_indices {
            let oi = old_i as usize;
            if oi >= v_count {
                continue;
            }
            let ni = if old_to_new[oi] == u32::MAX {
                let id = new_to_old.len() as u32;
                old_to_new[oi] = id;
                new_to_old.push(oi);
                id
            } else {
                old_to_new[oi]
            };
            final_indices.push(ni);
        }
        let new_v_count = new_to_old.len();
        if new_v_count == 0 || new_v_count > u16::MAX as usize || final_indices.len() < 3 {
            stats
                .tris_after
                .fetch_add((vcache_indices.len() / 3) as u64, Ordering::Relaxed);
            mesh.indices = Arc::new(vcache_indices);
            return;
        }

        let mut new_v_data = Vec::with_capacity(new_v_count * 12);
        let mut new_colour_indices = mesh
            .colour_indices
            .as_ref()
            .map(|_| Vec::with_capacity(new_v_count));
        for &oi in &new_to_old {
            new_v_data.extend_from_slice(&mesh.v_data[oi * 12..(oi + 1) * 12]);
            if let (Some(dst_ci), Some(src_ci)) =
                (new_colour_indices.as_mut(), mesh.colour_indices.as_ref())
            {
                dst_ci.push(src_ci.get(oi).copied().unwrap_or(0));
            }
        }

        stats
            .tris_after
            .fetch_add((final_indices.len() / 3) as u64, Ordering::Relaxed);
        mesh.v_data = Arc::new(new_v_data);
        mesh.indices = Arc::new(final_indices);
        mesh.colour_indices = new_colour_indices;
        mesh.positions.clear();
        mesh.normals = None;
        mesh.uvs = None;
    }

    fn process_pack(src_path: &Path, cfg: &Config, stats: &Stats) -> Result<()> {
        let in_len = std::fs::metadata(src_path)?.len();
        stats.bytes_in.fetch_add(in_len, Ordering::Relaxed);

        let members = pack_io::index(src_path)?;
        let mut archive = std::fs::File::open(src_path)?;
        let mut out_files: Vec<VirtualFile> = Vec::with_capacity(members.len());

        for member in members {
            let p_lower = member.path.replace('\\', "/").to_ascii_lowercase();
            if should_strip(&p_lower) {
                stats.files_stripped.fetch_add(1, Ordering::Relaxed);
                continue;
            }

            let raw_data = member.read_from(&mut archive)?;

            // 1. Pre-bake textures into Lanczos3 Morton-swizzled BW3T
            if is_texture_candidate(&p_lower) {
                if let Some((rgba, w, h)) = nif::decode_image_bytes(&raw_data) {
                    let max_dim = if is_hero_or_hud_texture(&p_lower) {
                        cfg.hero_tex_dim
                    } else {
                        cfg.world_tex_dim
                    };
                    if let Some(bw3t) = cache_3ds::encode_bw3t_rgba8(&rgba, w, h, max_dim) {
                        stats.textures_baked.fetch_add(1, Ordering::Relaxed);
                        out_files.push(VirtualFile::new(
                            EndianDependentString::new(member.tag),
                            false,
                            0,
                            member.path,
                            bw3t,
                        ));
                        continue;
                    }
                }
            }

            // 2. Pre-extract + meshopt QEM-decimate static environment/prop NIFs into companion .bw3m
            let mut bw3m_sidecar: Option<(String, Vec<u8>)> = None;
            if is_static_mesh_candidate(&p_lower) {
                if let Ok(parsed) = NifFile::load_bytes(&raw_data) {
                    let has_skin_or_anim = parsed.block_types.iter().any(|k| {
                        k.contains("Skin")
                            || k.contains("Morph")
                            || k == "NiTransformController"
                            || k == "NiControllerSequence"
                    });
                    if !has_skin_or_anim {
                        if let Ok(scene) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            nif::build_cached_scene(&parsed)
                        })) {
                            if !scene.submeshes.is_empty() {
                                let mut cached: Vec<CachedNifMesh> = scene
                                    .submeshes
                                    .into_iter()
                                    .map(cache_3ds::submesh_to_cached)
                                    .collect();
                                for m in &mut cached {
                                    optimize_submesh(m, cfg.enable_decimation, stats);
                                }
                                if let Some(encoded) = cache_3ds::encode_bw3m(&cached) {
                                    stats.meshes_baked.fetch_add(1, Ordering::Relaxed);
                                    bw3m_sidecar =
                                        Some((format!("{}.bw3m", member.path), encoded));
                                }
                            }
                        }
                    }
                }
            }

            // Keep original entry uncompressed (`compress = false`) for instant ARM11 reads
            out_files.push(VirtualFile::new(
                EndianDependentString::new(member.tag),
                false,
                0,
                member.path,
                raw_data,
            ));
            if let Some((side_path, side_bytes)) = bw3m_sidecar {
                out_files.push(VirtualFile::new(
                    EndianDependentString::new("BW3M".into()),
                    false,
                    0,
                    side_path,
                    side_bytes,
                ));
            }
        }

        let out_name = src_path.file_name().context("Missing packfile name")?;
        let out_path = cfg.out_pack_dir.join(out_name);
        let pak = Packfile::new(EndianDependentString::new(" KAP".into()), 2, out_files);
        pack_io::write(&pak, None, &out_path)?;
        let out_len = std::fs::metadata(&out_path)?.len();
        stats.bytes_out.fetch_add(out_len, Ordering::Relaxed);
        Ok(())
    }
}
