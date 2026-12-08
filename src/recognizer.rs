// ==/// <remarks>==}
// ==/// Code généré par :  Anthropic. (2026) Claude (version 7 décembre 2026) [Modèle massif de langage].
// ==/// de langage]. https://claude.ai
// ==/// </remarks>==}
// Implémentation de l'algorithme $1 Unistroke Recognizer (Wobbrock et al., 2007).

#[derive(Clone, Copy, Debug)]
pub struct P {
    pub x: f64,
    pub y: f64,
}

const N: usize = 64;
const SIZE: f64 = 250.0;

fn dist(a: P, b: P) -> f64 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2)).sqrt()
}

fn path_length(p: &[P]) -> f64 {
    p.windows(2).map(|w| dist(w[0], w[1])).sum()
}

fn centroid(p: &[P]) -> P {
    let n = p.len() as f64;
    P {
        x: p.iter().map(|q| q.x).sum::<f64>() / n,
        y: p.iter().map(|q| q.y).sum::<f64>() / n,
    }
}

fn resample(pts: &[P], n: usize) -> Vec<P> {
    let step = path_length(pts) / (n as f64 - 1.0);
    let mut pts = pts.to_vec();
    let mut out = vec![pts[0]];
    let mut acc = 0.0;
    let mut i = 1;
    while i < pts.len() {
        let d = dist(pts[i - 1], pts[i]);
        if d > 0.0 && acc + d >= step {
            let t = (step - acc) / d;
            let q = P {
                x: pts[i - 1].x + t * (pts[i].x - pts[i - 1].x),
                y: pts[i - 1].y + t * (pts[i].y - pts[i - 1].y),
            };
            out.push(q);
            pts.insert(i, q);
            acc = 0.0;
        } else {
            acc += d;
        }
        i += 1;
    }
    while out.len() < n {
        out.push(*pts.last().unwrap());
    }
    out.truncate(n);
    out
}

fn rotate_by(p: &[P], a: f64) -> Vec<P> {
    let c = centroid(p);
    let (s, co) = a.sin_cos();
    p.iter()
        .map(|q| P {
            x: (q.x - c.x) * co - (q.y - c.y) * s + c.x,
            y: (q.x - c.x) * s + (q.y - c.y) * co + c.y,
        })
        .collect()
}

/// Mise à l'échelle uniforme (évite la division par zéro pour les lignes droites).
fn scale_uniform(p: &[P], size: f64) -> Vec<P> {
    let minx = p.iter().map(|q| q.x).fold(f64::MAX, f64::min);
    let maxx = p.iter().map(|q| q.x).fold(f64::MIN, f64::max);
    let miny = p.iter().map(|q| q.y).fold(f64::MAX, f64::min);
    let maxy = p.iter().map(|q| q.y).fold(f64::MIN, f64::max);
    let m = (maxx - minx).max(maxy - miny).max(1e-9);
    p.iter()
        .map(|q| P {
            x: q.x * size / m,
            y: q.y * size / m,
        })
        .collect()
}

fn translate_to_origin(p: &[P]) -> Vec<P> {
    let c = centroid(p);
    p.iter()
        .map(|q| P {
            x: q.x - c.x,
            y: q.y - c.y,
        })
        .collect()
}

fn normalize(raw: &[P]) -> Vec<P> {
    let r = resample(raw, N);
    let c = centroid(&r);
    let angle = (c.y - r[0].y).atan2(c.x - r[0].x);
    let r = rotate_by(&r, -angle);
    let r = scale_uniform(&r, SIZE);
    translate_to_origin(&r)
}

fn path_distance(a: &[P], b: &[P]) -> f64 {
    a.iter().zip(b).map(|(p, q)| dist(*p, *q)).sum::<f64>() / a.len() as f64
}

fn dist_at(p: &[P], t: &[P], angle: f64) -> f64 {
    path_distance(&rotate_by(p, angle), t)
}

fn best_angle_dist(p: &[P], t: &[P]) -> f64 {
    let phi = 0.5 * (-1.0 + 5f64.sqrt());
    let (mut a, mut b) = (-45f64.to_radians(), 45f64.to_radians());
    let th = 2f64.to_radians();
    let mut x1 = phi * a + (1.0 - phi) * b;
    let mut f1 = dist_at(p, t, x1);
    let mut x2 = (1.0 - phi) * a + phi * b;
    let mut f2 = dist_at(p, t, x2);
    while (b - a).abs() > th {
        if f1 < f2 {
            b = x2;
            x2 = x1;
            f2 = f1;
            x1 = phi * a + (1.0 - phi) * b;
            f1 = dist_at(p, t, x1);
        } else {
            a = x1;
            x1 = x2;
            f1 = f2;
            x2 = (1.0 - phi) * a + phi * b;
            f2 = dist_at(p, t, x2);
        }
    }
    f1.min(f2)
}

/// Points « idéaux » d'une forme dans [-1, 1] (y vers le haut).
/// Sert à la fois de modèle de reconnaissance et d'image affichée à l'écran.
pub fn shape_points(name: &str) -> Vec<(f64, f64)> {
    let verts: Vec<P> = match name {
        "cercle" => (0..=64)
            .map(|i| {
                let a = i as f64 / 64.0 * std::f64::consts::TAU;
                P {
                    x: a.cos(),
                    y: a.sin(),
                }
            })
            .collect(),
        "carré" => vec![(-1., -1.), (1., -1.), (1., 1.), (-1., 1.), (-1., -1.)]
            .into_iter()
            .map(|(x, y)| P { x, y })
            .collect(),
        "triangle" => vec![(0., 1.), (1., -1.), (-1., -1.), (0., 1.)]
            .into_iter()
            .map(|(x, y)| P { x, y })
            .collect(),
        "ligne" => vec![(-1., 0.), (1., 0.)]
            .into_iter()
            .map(|(x, y)| P { x, y })
            .collect(),
        "V" => vec![(-1., 1.), (0., -1.), (1., 1.)]
            .into_iter()
            .map(|(x, y)| P { x, y })
            .collect(),
        _ => vec![],
    };
    if verts.len() < 2 {
        return vec![];
    }
    resample(&verts, N)
        .into_iter()
        .map(|p| (p.x, p.y))
        .collect()
}

pub const SHAPES: [&str; 5] = ["cercle", "carré", "triangle", "ligne", "V"];
const CLOSED: [&str; 3] = ["cercle", "carré", "triangle"];

struct Template {
    name: &'static str,
    pts: Vec<P>,
}

pub struct Recognizer {
    templates: Vec<Template>,
}

impl Recognizer {
    pub fn new() -> Self {
        let mut templates = Vec::new();
        for &name in SHAPES.iter() {
            let base: Vec<P> = shape_points(name)
                .into_iter()
                .map(|(x, y)| P { x, y })
                .collect();
            let mut variants: Vec<Vec<P>> = Vec::new();
            if CLOSED.contains(&name) {
                // Formes fermées : l'utilisateur peut commencer n'importe où, dans les deux sens.
                let core = &base[..base.len() - 1];
                for k in 0..8 {
                    let mut v = core.to_vec();
                    v.rotate_left(k * core.len() / 8);
                    v.push(v[0]);
                    variants.push(v.clone());
                    v.reverse();
                    variants.push(v);
                }
            } else {
                let mut r = base.clone();
                variants.push(base);
                r.reverse();
                variants.push(r);
            }
            for v in variants {
                templates.push(Template {
                    name,
                    pts: normalize(&v),
                });
            }
        }
        Self { templates }
    }

    /// Retourne (nom, score entre 0 et 1).
    pub fn recognize(&self, stroke: &[(f64, f64)]) -> Option<(String, f64)> {
        let raw: Vec<P> = stroke.iter().map(|&(x, y)| P { x, y }).collect();
        if raw.len() < 2 || path_length(&raw) < 1.0 {
            return None;
        }
        let cand = normalize(&raw);
        let mut best = f64::MAX;
        let mut best_name = "";
        for t in &self.templates {
            let d = best_angle_dist(&cand, &t.pts);
            if d < best {
                best = d;
                best_name = t.name;
            }
        }
        let score = 1.0 - best / (0.5 * (2.0 * SIZE * SIZE).sqrt());
        Some((best_name.to_string(), score))
    }
}
