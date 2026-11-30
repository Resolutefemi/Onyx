//! Render the Onyx visual-QA frame offscreen and write it as a PNG.
//!
//! The engine has no window/UI yet (the editor shell is a later milestone),
//! so this is what "see the engine" looks like today: the M2 render graph —
//! clear, `Sprites2d`, separable tent blur — executed offscreen through the
//! real wgpu pipeline with GPU readback. Writes two images:
//!
//! - `engine_frame.png` — the crisp scene: a dusk city, painted as one
//!   batched sprite draw (sky bands, layered sun, building silhouettes,
//!   lit windows),
//! - `engine_glow.png` — the same scene through the M2 separable blur
//!   chain (horizontal then vertical tent), the glow/bloom base.
//!
//! Run: `cargo run -p onyx-render --example engine_frame -- <out-dir>`
//! (default `<out-dir>` is `.`). No third-party image crate: the PNG
//! encoder below is a minimal stored-deflate writer, enough for RGBA8.

use std::path::PathBuf;

use onyx_render::executor::{execute_offscreen, PassKind, ResourceSpec};
use onyx_render::graph::{RenderGraph, RenderGraphNode};
use onyx_render::sprite::Sprite2d;
use onyx_render::{Renderer, RendererConfig};

const WIDTH: u32 = 960;
const HEIGHT: u32 = 540;
const GROUND_Y: f64 = 440.0;

/// The dusk-city sprite batch: every rect is drawn in order with no
/// blending, so later sprites overwrite earlier ones.
fn scene_sprites() -> Vec<Sprite2d> {
    let mut sprites = Vec::new();

    // Sky: six bands from night blue down to sunset amber.
    let sky_top = [
        [0.03, 0.06, 0.16],
        [0.06, 0.08, 0.22],
        [0.12, 0.09, 0.26],
        [0.22, 0.10, 0.22],
        [0.34, 0.11, 0.15],
        [0.44, 0.13, 0.09],
    ];
    let band_h = GROUND_Y / sky_top.len() as f64;
    for (index, color) in sky_top.iter().enumerate() {
        let y = band_h * index as f64;
        sprites.push(Sprite2d {
            rect: [0.0, y, WIDTH as f64, band_h],
            uv: [0.0, 0.0, 1.0, 1.0],
            tint: [color[0], color[1], color[2], 1.0],
        });
    }

    // The sun: three layered squares (the blur chain turns them into a
    // soft glow in the second image).
    for (half, tint) in [
        (75.0, [0.55, 0.40, 0.16]),
        (55.0, [0.85, 0.60, 0.22]),
        (35.0, [1.00, 0.84, 0.48]),
    ] {
        sprites.push(Sprite2d {
            rect: [250.0 - half, 190.0 - half, 2.0 * half, 2.0 * half],
            uv: [0.0, 0.0, 1.0, 1.0],
            tint: [tint[0], tint[1], tint[2], 1.0],
        });
    }

    // Building silhouettes: `[x, width, height]` from the ground line up.
    let buildings: [(f64, f64, f64); 11] = [
        (30.0, 90.0, 210.0),
        (140.0, 70.0, 150.0),
        (230.0, 100.0, 250.0),
        (350.0, 80.0, 120.0),
        (450.0, 90.0, 200.0),
        (560.0, 70.0, 280.0),
        (650.0, 100.0, 160.0),
        (770.0, 80.0, 230.0),
        (870.0, 60.0, 140.0),
        (20.0, 130.0, 90.0),
        (800.0, 120.0, 100.0),
    ];
    for (x, width, height) in buildings {
        sprites.push(Sprite2d {
            rect: [x, GROUND_Y - height, width, height],
            uv: [0.0, 0.0, 1.0, 1.0],
            tint: [0.012, 0.016, 0.028, 1.0],
        });
    }

    // Lit windows: small amber rects on a few buildings.
    let windows: [(f64, f64, f64, f64); 24] = [
        (55.0, 320.0, 8.0, 10.0),
        (80.0, 300.0, 8.0, 10.0),
        (100.0, 340.0, 8.0, 10.0),
        (250.0, 300.0, 9.0, 11.0),
        (280.0, 270.0, 9.0, 11.0),
        (310.0, 330.0, 9.0, 11.0),
        (255.0, 350.0, 9.0, 11.0),
        (470.0, 290.0, 8.0, 10.0),
        (500.0, 320.0, 8.0, 10.0),
        (585.0, 300.0, 8.0, 10.0),
        (605.0, 270.0, 8.0, 10.0),
        (590.0, 340.0, 8.0, 10.0),
        (670.0, 320.0, 9.0, 11.0),
        (700.0, 290.0, 9.0, 11.0),
        (790.0, 300.0, 8.0, 10.0),
        (815.0, 330.0, 8.0, 10.0),
        (890.0, 330.0, 8.0, 10.0),
        (45.0, 380.0, 9.0, 11.0),
        (90.0, 395.0, 9.0, 11.0),
        (35.0, 410.0, 9.0, 11.0),
        (830.0, 380.0, 10.0, 12.0),
        (860.0, 395.0, 10.0, 12.0),
        (155.0, 350.0, 8.0, 10.0),
        (185.0, 370.0, 8.0, 10.0),
    ];
    for (x, y, w, h) in windows {
        sprites.push(Sprite2d {
            rect: [x, y, w, h],
            uv: [0.0, 0.0, 1.0, 1.0],
            tint: [0.95, 0.72, 0.25, 1.0],
        });
    }

    // Ground strip.
    sprites.push(Sprite2d {
        rect: [0.0, GROUND_Y, WIDTH as f64, HEIGHT as f64 - GROUND_Y],
        uv: [0.0, 0.0, 1.0, 1.0],
        tint: [0.010, 0.014, 0.022, 1.0],
    });

    sprites
}

fn main() {
    let out_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&out_dir).expect("create output directory");
    let renderer = match Renderer::try_new(&RendererConfig::default()) {
        Ok(renderer) => renderer,
        Err(error) => {
            eprintln!("no GPU adapter available in this environment: {error}");
            std::process::exit(1);
        }
    };

    let mut graph = RenderGraph::new();
    for (name, reads, writes) in [
        // Sprites sample a texture (tint × texel): paint a small white
        // source first so the tints come out as authored.
        ("paint", &[][..], &["white"][..]),
        ("scene", &["white"], &["scene"]),
        ("glow-h", &["scene"], &["glow-h"]),
        ("glow-v", &["glow-h"], &["glow-v"]),
    ] {
        graph
            .try_add_node(RenderGraphNode {
                name,
                reads,
                writes,
            })
            .expect("acyclic demo graph");
    }

    let resources = [
        ResourceSpec::new("white", 4, 4),
        ResourceSpec::new("scene", WIDTH, HEIGHT),
        ResourceSpec::new("glow-h", WIDTH, HEIGHT),
        ResourceSpec::new("glow-v", WIDTH, HEIGHT),
    ];
    let kinds = |name: &str| match name {
        "paint" => Some(PassKind::Clear([1.0, 1.0, 1.0, 1.0])),
        "scene" => Some(PassKind::Sprites2d {
            sprites: scene_sprites(),
            background: [0.02, 0.03, 0.06, 1.0],
        }),
        "glow-h" => Some(PassKind::Blur {
            direction: [3.0, 0.0],
            background: [0.0, 0.0, 0.0, 1.0],
        }),
        "glow-v" => Some(PassKind::Blur {
            direction: [0.0, 3.0],
            background: [0.0, 0.0, 0.0, 1.0],
        }),
        _ => None,
    };

    let frames = execute_offscreen(&renderer, &graph, &resources, &kinds)
        .expect("offscreen execution of the demo graph");

    for (name, frame) in &frames {
        let file_name = match *name {
            "scene" => "engine_frame.png",
            "glow-v" => "engine_glow.png",
            _ => continue, // the white paint source is internal
        };
        let path = out_dir.join(file_name);
        write_png(&path, frame.width, frame.height, &frame.pixels);
        println!(
            "{name}: {}x{}, checksum 0x{:016x}, wrote {}",
            frame.width,
            frame.height,
            frame.checksum(),
            path.display()
        );
    }
}

/// Write `rgba` (`width * height * 4`, sRGB-encoded) as a PNG using
/// uncompressed stored deflate blocks — dependency-free and universally
/// decodable.
fn write_png(path: &std::path::Path, width: u32, height: u32, rgba: &[u8]) {
    let mut body = Vec::with_capacity(rgba.len() + usize::try_from(height).unwrap() * 8);
    let row = width as usize * 4;
    for y in 0..usize::try_from(height).unwrap() {
        body.push(0); // filter type 0 (None) per scanline
        body.extend_from_slice(&rgba[y * row..(y + 1) * row]);
    }

    let mut png = Vec::with_capacity(body.len() + 128);
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA, no interlace
    let mut idat = Vec::with_capacity(body.len() + 16);
    push_stored_zlib(&mut idat, &body);
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &idat);
    push_chunk(&mut png, b"IEND", &[]);

    std::fs::write(path, &png).expect("write png");
}

/// One PNG chunk: length, type, data, CRC-32.
fn push_chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend_from_slice(&u32::try_from(data.len()).unwrap().to_be_bytes());
    let mut crc = 0xFFFF_FFFFu32;
    for byte in kind.iter().copied().chain(data.iter().copied()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    png.extend_from_slice(kind);
    png.extend_from_slice(data);
    png.extend_from_slice(&(!crc).to_be_bytes());
}

/// zlib stream with stored (uncompressed) deflate blocks, ≤ 65535 bytes each.
fn push_stored_zlib(png: &mut Vec<u8>, raw: &[u8]) {
    png.extend_from_slice(&[0x78, 0x01]); // zlib header, fastest deflate
    let mut offset = 0;
    while offset < raw.len() {
        let end = (offset + 65_535).min(raw.len());
        let chunk = &raw[offset..end];
        png.push(u8::from(end == raw.len()));
        png.extend_from_slice(&(chunk.len() as u16).to_le_bytes());
        png.extend_from_slice(&(!(chunk.len() as u16)).to_le_bytes());
        png.extend_from_slice(chunk);
        offset = end;
    }
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in raw {
        a = (a + u32::from(byte)) % 65521;
        b = (b + a) % 65521;
    }
    png.extend_from_slice(&((b << 16) | a).to_be_bytes());
}
