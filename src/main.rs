/// <remarks>
/// Code généré par : Google. (2026). Gemini (version du 8 décembre 2026) [Modèle massif de langage]. https://gemini.google.com
/// </remarks>
mod recognizer;
mod vision;

use nannou::image::{DynamicImage, ImageBuffer};
use nannou::prelude::*;
use nannou_egui::{self, egui, Egui};
use recognizer::{shape_points, Recognizer};
use std::collections::HashMap;
use std::sync::mpsc::{sync_channel, Receiver};
use std::time::Instant;
use vision::{FrameMsg, Gesture};

struct Model {
    egui: Egui,
    rx: Receiver<FrameMsg>,
    tex: Option<wgpu::Texture>,
    stroke: Vec<Vec2>,
    brush: Option<Vec2>,
    smoothed: Option<Vec2>,
    last_active: Instant,
    recognizer: Recognizer,
    result: Option<(String, f64, Instant)>,
    // Gestes de la main (popup avec emoji)
    gesture_tex: HashMap<Gesture, wgpu::Texture>,
    gesture_cur: Option<Gesture>,
    gesture_count: u32,
    gesture_latched: bool,
    popup: Option<(Gesture, Instant)>,
    // Réglages (panneau egui)
    show_video: bool,
    show_markers: bool,
    min_score: f64,
    smoothing: f32,
    // FPS
    frames: u32,
    fps: f32,
    fps_t: Instant,
}

fn main() {
    nannou::app(model).update(update).run();
}

fn model(app: &App) -> Model {
    let wid = app
        .new_window()
        .title("Hand Draw")
        .size(960, 720)
        .view(view)
        .raw_event(raw_window_event)
        .build()
        .unwrap();
    let egui = Egui::from_window(&app.window(wid).unwrap());

    let (tx, rx) = sync_channel::<FrameMsg>(2);
    std::thread::spawn(move || {
        if let Err(e) = vision::run(tx, "models/hand_landmark.onnx") {
            eprintln!("Erreur du thread de vision : {e:?}");
        }
    });

    Model {
        egui,
        rx,
        tex: None,
        stroke: vec![],
        brush: None,
        smoothed: None,
        last_active: Instant::now(),
        recognizer: Recognizer::new(),
        result: None,
        gesture_tex: Gesture::ALL
            .iter()
            .filter_map(|g| {
                wgpu::Texture::from_path(app, format!("assets/{}.png", g.file()))
                    .ok()
                    .map(|t| (*g, t))
            })
            .collect(),
        gesture_cur: None,
        gesture_count: 0,
        gesture_latched: false,
        popup: None,
        show_video: true,
        show_markers: true,
        min_score: 0.7,
        smoothing: 0.5,
        frames: 0,
        fps: 0.0,
        fps_t: Instant::now(),
    }
}

fn raw_window_event(_app: &App, m: &mut Model, event: &nannou::winit::event::WindowEvent) {
    m.egui.handle_raw_event(event);
}

fn update(app: &App, m: &mut Model, update: Update) {
    m.egui.set_elapsed_time(update.since_start);

    // Dernière image reçue seulement
    let mut latest = None;
    while let Ok(f) = m.rx.try_recv() {
        latest = Some(f);
    }
    if let Some(f) = latest {
        let r = app.window_rect();
        if let Some(buf) = ImageBuffer::from_raw(f.w, f.h, f.rgba) {
            m.tex = Some(wgpu::Texture::from_image(
                app,
                &DynamicImage::ImageRgba8(buf),
            ));
        }
        match f.pose {
            Some(p) => {
                let target = vec2((p.tip.0 - 0.5) * r.w(), (0.5 - p.tip.1) * r.h());
                let pos = match m.smoothed {
                    Some(prev) => prev + (target - prev) * m.smoothing,
                    None => target,
                };
                m.smoothed = Some(pos);
                m.brush = Some(pos);

                // 1. Dessin : index levé et aucun popup actif
                if p.index_up && m.popup.is_none() {
                    m.stroke.push(pos);
                    m.last_active = Instant::now();

                    // Détection immédiate si le tracé se referme sur lui-même
                    if m.stroke.len() >= 25 {
                        let start = m.stroke[0];
                        if start.distance(pos) < 35.0 {
                            let pts: Vec<(f64, f64)> = m
                                .stroke
                                .iter()
                                .map(|pt| (pt.x as f64, pt.y as f64))
                                .collect();
                            if let Some((name, score)) = m.recognizer.recognize(&pts) {
                                if score >= m.min_score {
                                    m.result = Some((name, score, Instant::now()));
                                    m.stroke.clear();
                                }
                            }
                        }
                    }
                }

                // 2. Gestes (émojis) : uniquement lorsqu'aucun tracé n'est en cours
                if m.stroke.is_empty() {
                    match p.gesture {
                        Some(g) => {
                            if m.gesture_cur == Some(g) {
                                m.gesture_count += 1;
                            } else {
                                m.gesture_cur = Some(g);
                                m.gesture_count = 1;
                                m.gesture_latched = false;
                            }
                            if m.gesture_count >= 8 && !m.gesture_latched {
                                m.gesture_latched = true;
                                m.popup = Some((g, Instant::now()));
                                m.result = None;
                            }
                        }
                        None => {
                            m.gesture_cur = None;
                            m.gesture_count = 0;
                            m.gesture_latched = false;
                        }
                    }
                } else {
                    m.gesture_cur = None;
                    m.gesture_count = 0;
                    m.gesture_latched = false;
                }
            }
            None => {
                m.brush = None;
                m.smoothed = None;
                m.gesture_cur = None;
                m.gesture_count = 0;
                m.gesture_latched = false;
            }
        }
        // FPS
        m.frames += 1;
        if m.fps_t.elapsed().as_secs_f32() >= 1.0 {
            m.fps = m.frames as f32 / m.fps_t.elapsed().as_secs_f32();
            m.frames = 0;
            m.fps_t = Instant::now();
        }
    }

    // Fin du tracé ouvert (ex. ligne ou V) : index baissé depuis plus de 1,2 s
    if !m.stroke.is_empty() && m.last_active.elapsed().as_secs_f32() > 1.2 {
        if m.stroke.len() >= 12 {
            let pts: Vec<(f64, f64)> = m.stroke.iter().map(|p| (p.x as f64, p.y as f64)).collect();
            if let Some((name, score)) = m.recognizer.recognize(&pts) {
                if score >= m.min_score {
                    m.result = Some((name, score, Instant::now()));
                }
            }
        }
        m.stroke.clear();
    }
    if let Some((_, _, t)) = &m.result {
        if t.elapsed().as_secs_f32() > 4.0 {
            m.result = None;
        }
    }

    if let Some((_, t)) = &m.popup {
        if t.elapsed().as_secs_f32() > 3.0 {
            m.popup = None;
        }
    }

    // Panneau egui
    let ctx = m.egui.begin_frame();
    egui::Window::new("Contrôles").show(&ctx, |ui| {
        ui.checkbox(&mut m.show_video, "Afficher la webcam");
        ui.checkbox(&mut m.show_markers, "Afficher repères");
        ui.add(egui::Slider::new(&mut m.min_score, 0.5..=0.95).text("Sensibilité (score min)"));
        ui.add(egui::Slider::new(&mut m.smoothing, 0.05..=1.0).text("Lissage"));
        ui.label(format!("FPS : {:.0}", m.fps));
        if ui.button("Effacer").clicked() {
            m.stroke.clear();
            m.result = None;
        }
    });
}

fn view(app: &App, m: &Model, frame: Frame) {
    let draw = app.draw();
    let r = app.window_rect();
    draw.background().color(BLACK);

    if m.show_video {
        if let Some(t) = &m.tex {
            draw.texture(t).w_h(r.w(), r.h());
        }
    }

    // Traînée du pinceau
    if m.stroke.len() > 1 {
        draw.polyline()
            .weight(8.0)
            .color(CYAN)
            .points(m.stroke.iter().cloned());
    }
    if m.show_markers && m.popup.is_none() {
        if let Some(b) = m.brush {
            draw.ellipse()
                .xy(b)
                .radius(10.0)
                .color(rgba(1.0, 0.2, 0.4, 0.9));
        }
    }

    // Réponse du système : la forme reconnue, animée à l'apparition
    if let Some((name, score, t)) = &m.result {
        let age = t.elapsed().as_secs_f32();
        let k = (age / 0.3).min(1.0);
        let size = 140.0 * (1.0 - (1.0 - k).powi(3));
        let pts: Vec<Vec2> = shape_points(name)
            .into_iter()
            .map(|(x, y)| vec2(x as f32 * size, y as f32 * size))
            .collect();
        if pts.len() > 1 {
            draw.polyline().weight(10.0).color(LIME).points(pts);
        }
        draw.text(&format!("{} ({:.0} %)", name, score * 100.0))
            .xy(vec2(0.0, -size - 50.0))
            .w_h(600.0, 60.0)
            .font_size(36)
            .color(WHITE);
    }

    // Popup du geste reconnu : emoji avec petite animation de rebond
    if let Some((g, t)) = &m.popup {
        let age = t.elapsed().as_secs_f32();
        let k = (age / 0.35).min(1.0);
        let bounce = 1.0 + 0.15 * (1.0 - k) * (age * 18.0).sin();
        let s = (1.0 - (1.0 - k).powi(3)) * bounce;
        draw.rect()
            .xy(vec2(0.0, 0.0))
            .w_h(340.0 * s, 380.0 * s)
            .color(rgba(0.05, 0.05, 0.1, 0.8));
        match m.gesture_tex.get(g) {
            Some(tex) => {
                draw.texture(tex)
                    .xy(vec2(0.0, 25.0 * s))
                    .w_h(240.0 * s, 240.0 * s);
            }
            None => {
                draw.text(g.file())
                    .xy(vec2(0.0, 25.0 * s))
                    .w_h(300.0, 80.0)
                    .font_size(48)
                    .color(WHITE);
            }
        }
        draw.text(g.label())
            .xy(vec2(0.0, -140.0 * s))
            .w_h(300.0, 60.0)
            .font_size((36.0 * s) as u32)
            .color(WHITE);
    }

    draw.to_frame(app, &frame).unwrap();
    m.egui.draw_to_frame(&frame).unwrap();
}
