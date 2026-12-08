// ==/// <remarks>==}
// ==/// Code généré par :  Anthropic. (2026) Claude (version 7 décembre 2026) [Modèle massif de langage].
// ==/// de langage]. https://claude.ai
// ==/// </remarks>==}
// Thread de vision : nokhwa (webcam) -> tract (MediaPipe Hand Landmark ONNX) -> pose de la main.
// Version 2 : suivi avec recadrage autour de la main (beaucoup plus précis) + caméra 640x480.

use anyhow::Result;
use nokhwa::{
    pixel_format::RgbFormat,
    utils::{
        CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType, Resolution,
    },
    Camera,
};
use std::sync::mpsc::SyncSender;
use tract_onnx::prelude::*;

const IN: usize = 224;
/// Ton modèle attend du NCHW (1,3,224,224).
const NHWC: bool = false;

/// Gestes reconnus (en plus du pinceau). Pour en ajouter un : une entrée ici, un PNG dans assets/.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Gesture {
    Peace,
    ThumbsUp,
    Fist,
    OpenPalm,
    Rock,
}

impl Gesture {
    pub const ALL: [Gesture; 5] = [
        Gesture::Peace,
        Gesture::ThumbsUp,
        Gesture::Fist,
        Gesture::OpenPalm,
        Gesture::Rock,
    ];

    /// Nom du fichier image dans assets/ (sans .png)
    pub fn file(self) -> &'static str {
        match self {
            Gesture::Peace => "peace",
            Gesture::ThumbsUp => "thumbs_up",
            Gesture::Fist => "fist",
            Gesture::OpenPalm => "open_palm",
            Gesture::Rock => "rock",
        }
    }

    /// Texte affiché dans le popup
    pub fn label(self) -> &'static str {
        match self {
            Gesture::Peace => "Peace !",
            Gesture::ThumbsUp => "Super !",
            Gesture::Fist => "Poing !",
            Gesture::OpenPalm => "Salut !",
            Gesture::Rock => "Rock !",
        }
    }
}

pub struct Pose {
    /// Seul l'index est levé (geste « pinceau »).
    pub index_up: bool,
    /// Autre geste reconnu (paix, pouce, poing, main ouverte, rock), s'il y en a un.
    pub gesture: Option<Gesture>,
    /// Bout de l'index (landmark 8), normalisé 0..1, déjà en miroir. Origine en haut à gauche.
    pub tip: (f32, f32),
}

pub struct FrameMsg {
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>, // déjà en miroir
    pub pose: Option<Pose>,
}

pub fn run(tx: SyncSender<FrameMsg>, model_path: &str) -> Result<()> {
    // --- Modèle ---
    let model = tract_onnx::onnx()
        .model_for_path(model_path)?
        .with_input_fact(
            0,
            InferenceFact::dt_shape(
                f32::datum_type(),
                if NHWC {
                    tvec!(1, IN, IN, 3)
                } else {
                    tvec!(1, 3, IN, IN)
                },
            ),
        )?
        .into_optimized()?
        .into_runnable()?;

    // --- Webcam : on demande 640x480 en MJPEG (beaucoup plus rapide à décoder qu'une HD) ---
    let wanted = CameraFormat::new(Resolution::new(640, 480), FrameFormat::MJPEG, 30);
    let mut cam = Camera::new(
        CameraIndex::Index(0),
        RequestedFormat::new::<RgbFormat>(RequestedFormatType::Closest(wanted)),
    )
    .or_else(|_| {
        Camera::new(
            CameraIndex::Index(0),
            RequestedFormat::new::<RgbFormat>(RequestedFormatType::AbsoluteHighestFrameRate),
        )
    })?;
    cam.open_stream()?;
    eprintln!("Caméra : {:?}", cam.camera_format());

    // Zone d'intérêt (carré) autour de la main : (centre x, centre y, côté) en pixels de l'image
    let mut roi: Option<(f32, f32, f32)> = None;

    loop {
        let frame = cam.frame()?;
        let img = frame.decode_image::<RgbFormat>()?;
        let (w, h) = (img.width() as usize, img.height() as usize);
        let rgb = img.as_raw();

        // RGBA en miroir pour l'affichage
        let mut rgba = vec![255u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let s = (y * w + (w - 1 - x)) * 3;
                let d = (y * w + x) * 4;
                rgba[d..d + 3].copy_from_slice(&rgb[s..s + 3]);
            }
        }

        // Carré à découper : autour de la main si on la suit, sinon toute l'image (sans déformation)
        let (cx, cy, side) = roi.unwrap_or((w as f32 / 2.0, h as f32 / 2.0, w.max(h) as f32));
        let x0 = cx - side / 2.0;
        let y0 = cy - side / 2.0;
        let step = side / IN as f32;

        let px = |y: usize, x: usize, c: usize| -> f32 {
            let sx = (x0 + (x as f32 + 0.5) * step) as i32;
            let sy = (y0 + (y as f32 + 0.5) * step) as i32;
            if sx < 0 || sy < 0 || sx >= w as i32 || sy >= h as i32 {
                0.0
            } else {
                rgb[(sy as usize * w + sx as usize) * 3 + c] as f32 / 255.0
            }
        };
        let input: Tensor = if NHWC {
            tract_ndarray::Array4::from_shape_fn((1, IN, IN, 3), |(_, y, x, c)| px(y, x, c)).into()
        } else {
            tract_ndarray::Array4::from_shape_fn((1, 3, IN, IN), |(_, c, y, x)| px(y, x, c)).into()
        };

        let outs = model.run(tvec!(input.into()))?;
        // sortie 0 = 21 landmarks (pixels 0..224), sortie 1 = présence de la main
        let v: Vec<f32> = outs[0].to_array_view::<f32>()?.iter().cloned().collect();
        let presence: f32 = *outs[1].to_array_view::<f32>()?.iter().next().unwrap();

        let mut pose = None;
        if presence > 0.5 && v.len() >= 63 {
            let scale = if v.iter().cloned().fold(0.0, f32::max) > 2.0 {
                IN as f32
            } else {
                1.0
            };
            // Landmarks en pixels de l'image d'origine (non miroir)
            let pts: Vec<(f32, f32)> = (0..21)
                .map(|i| {
                    (
                        x0 + v[i * 3] / scale * side,
                        y0 + v[i * 3 + 1] / scale * side,
                    )
                })
                .collect();

            // Nouveau ROI : boîte englobante de la main, agrandie
            let minx = pts.iter().map(|p| p.0).fold(f32::MAX, f32::min);
            let maxx = pts.iter().map(|p| p.0).fold(f32::MIN, f32::max);
            let miny = pts.iter().map(|p| p.1).fold(f32::MAX, f32::min);
            let maxy = pts.iter().map(|p| p.1).fold(f32::MIN, f32::max);
            let new_side = ((maxx - minx).max(maxy - miny) * 1.9).max(120.0);
            roi = Some(((minx + maxx) / 2.0, (miny + maxy) / 2.0, new_side));

            // Geste : index tendu, au moins 2 des 3 autres doigts repliés (distances au poignet,
            // donc ça marche même si la main est inclinée)
            let d = |a: usize, b: usize| {
                ((pts[a].0 - pts[b].0).powi(2) + (pts[a].1 - pts[b].1).powi(2)).sqrt()
            };
            // Un doigt est « tendu » si son bout est plus loin du poignet que son articulation
            let ext = |tip: usize, pip: usize| d(0, tip) >= d(0, pip) * 1.1;
            let index_e = ext(8, 6);
            let middle_e = ext(12, 10);
            let ring_e = ext(16, 14);
            let pinky_e = ext(20, 18);
            // Pouce tendu : son bout est loin de la base de l'auriculaire
            let thumb_e = d(4, 17) > d(2, 17) * 1.1;
            let thumb_up = thumb_e && pts[4].1 < pts[5].1; // bout du pouce au-dessus de l'index

            // Pinceau : index seul tendu
            let index_up = index_e && !middle_e && !ring_e && !pinky_e;

            let spread = d(8, 12) > d(5, 9) * 0.8; // index et majeur écartés
            let gesture = if index_e && middle_e && ring_e && pinky_e {
                Some(Gesture::OpenPalm)
            } else if index_e && middle_e && !ring_e && !pinky_e && spread {
                Some(Gesture::Peace)
            } else if index_e && !middle_e && !ring_e && pinky_e {
                Some(Gesture::Rock)
            } else if !index_e && !middle_e && !ring_e && !pinky_e {
                if thumb_up {
                    Some(Gesture::ThumbsUp)
                } else if !thumb_e {
                    Some(Gesture::Fist)
                } else {
                    None
                }
            } else {
                None
            };

            pose = Some(Pose {
                index_up,
                gesture,
                tip: (1.0 - pts[8].0 / w as f32, pts[8].1 / h as f32),
            });
        } else {
            roi = None; // main perdue : on rechercher dans toute l'image
        }

        // try_send : on laisse tomber l'image si l'interface n'a pas suivi (pas de blocage)
        if let Err(std::sync::mpsc::TrySendError::Disconnected(_)) = tx.try_send(FrameMsg {
            w: w as u32,
            h: h as u32,
            rgba,
            pose,
        }) {
            break;
        }
    }
    Ok(())
}
